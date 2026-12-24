"""Quantitatively evaluate Grad-CAM localization against NIH ground-truth bounding boxes.

Joins data/external/nih_full/BBox_List_2017.csv with nih_metadata_verified.csv via
'Image Index' == 'image_id', runs Grad-CAM for each annotated pathology, and reports:
  - Pointing-game accuracy (heatmap peak pixel inside GT box)
  - Mean IoU, IoU@0.10, and IoU@0.25 (largest Grad-CAM contour box vs. GT box)
  - Per-class localization summary table
  - Saves JSON report -> outputs/gradcam_bbox_report.json

Usage (PowerShell, inside .venv-win):
    python scripts/eval_gradcam_bbox.py
    python scripts/eval_gradcam_bbox.py --checkpoint models\\best_model_multilabel.pt --cam-thr 0.5
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from src.dataset import get_inference_transform, get_transforms
from src.gradcam import GradCAM
from src.model import ChestXRayModel

BBOX_LABEL_TO_CANONICAL = {
    "Atelectasis": "atelectasis",
    "Cardiomegaly": "cardiomegaly",
    "Effusion": "pleural_effusion",
    "Infiltrate": "infiltration",
    "Infiltration": "infiltration",
    "Mass": "tumor_mass",
    "Nodule": "nodule",
    "Pneumonia": "pneumonia",
    "Pneumothorax": "pneumothorax",
}


def compute_iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def heatmap_top_box(heatmap: np.ndarray, width: int, height: int, thr: float = 0.5) -> tuple[float, float, float, float] | None:
    hm = cv2.resize(heatmap, (width, height), interpolation=cv2.INTER_CUBIC)
    mask = (hm >= thr).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    best_cnt = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(best_cnt)
    return (float(x), float(y), float(x + w), float(y + h))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Grad-CAM localization on NIH BBox_List_2017.csv.")
    parser.add_argument("--checkpoint", type=str, default="models/best_model_multilabel.pt")
    parser.add_argument("--bbox-csv", type=str, default="data/external/nih_full/BBox_List_2017.csv")
    parser.add_argument("--meta-csv", type=str, default="data/external/nih_full/nih_metadata_verified.csv")
    parser.add_argument("--cam-thr", type=float, default=0.5, help="Normalized heatmap threshold for predicted box.")
    parser.add_argument("--out-json", type=str, default="outputs/gradcam_bbox_report.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise SystemExit(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    class_names: list[str] = ckpt["class_names"]
    cls_to_idx = {c: i for i, c in enumerate(class_names)}
    img_size = int(ckpt.get("img_size", 320))
    use_clahe = bool(ckpt.get("clahe", False))
    border_crop = float(ckpt.get("border_crop", 0.0))

    # Build image_id -> image_path map from verified NIH metadata
    id_to_path: dict[str, str] = {}
    with open(args.meta_csv, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row.get("image_id") and row.get("image_path"):
                key = Path(row["image_id"].strip()).stem
                id_to_path[key] = row["image_path"].strip()

    # Load bbox rows
    bbox_items = []
    with open(args.bbox_csv, "r", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        for cols in reader:
            if len(cols) < 6:
                continue
            img_id = cols[0].strip()
            raw_lbl = cols[1].strip()
            canon = BBOX_LABEL_TO_CANONICAL.get(raw_lbl)
            if canon is None or canon not in cls_to_idx:
                continue
            img_path = id_to_path.get(Path(img_id).stem)
            if not img_path or not Path(img_path).exists():
                continue
            try:
                x, y, w, h = float(cols[2]), float(cols[3]), float(cols[4]), float(cols[5])
            except ValueError:
                continue
            bbox_items.append((img_id, img_path, canon, (x, y, w, h)))

    if not bbox_items:
        raise SystemExit("No matched bounding-box images found. Check --bbox-csv and --meta-csv paths.")

    print(f"Loaded {ckpt_path} | matched bbox rows: {len(bbox_items)} | cam_thr={args.cam_thr} | device={device}")

    if use_clahe or border_crop > 0.0:
        _, transform = get_transforms(img_size=img_size, horizontal_flip=False, use_clahe=use_clahe, border_crop=border_crop)
    else:
        transform = get_inference_transform(img_size=img_size)

    model = ChestXRayModel(
        num_classes=len(class_names),
        backbone=ckpt["backbone"],
        pretrained=False,
        dropout=ckpt.get("dropout", 0.3),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.eval()
    cam_engine = GradCAM(model, model.gradcam_layer)

    stats: dict[str, dict[str, list[float]]] = defaultdict(lambda: {"point": [], "iou": [], "iou10": [], "iou25": []})
    all_point, all_iou, all_iou10, all_iou25 = [], [], [], []

    try:
        for img_id, img_path, canon, (bx, by, bw, bh) in tqdm(bbox_items, desc="Scoring Grad-CAM boxes"):
            pil_img = Image.open(img_path).convert("RGB")
            orig_w, orig_h = pil_img.size
            # NIH BBox_List_2017 coordinates are in the 1024x1024 image frame
            sx, sy = orig_w / 1024.0, orig_h / 1024.0
            gt_box = (bx * sx, by * sy, (bx + bw) * sx, (by + bh) * sy)

            tensor = transform(pil_img).unsqueeze(0).to(device)
            heatmap, _, _ = cam_engine.generate(tensor, class_idx=cls_to_idx[canon])

            # Pointing-game: peak pixel inside GT box
            hm_full = cv2.resize(heatmap, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
            py, px = np.unravel_index(np.argmax(hm_full), hm_full.shape)
            hit = float(gt_box[0] <= px <= gt_box[2] and gt_box[1] <= py <= gt_box[3])

            pred_box = heatmap_top_box(heatmap, orig_w, orig_h, thr=args.cam_thr)
            iou = compute_iou(pred_box, gt_box) if pred_box is not None else 0.0
            i10 = float(iou >= 0.10)
            i25 = float(iou >= 0.25)

            stats[canon]["point"].append(hit)
            stats[canon]["iou"].append(iou)
            stats[canon]["iou10"].append(i10)
            stats[canon]["iou25"].append(i25)
            all_point.append(hit)
            all_iou.append(iou)
            all_iou10.append(i10)
            all_iou25.append(i25)
    finally:
        cam_engine.remove_hooks()

    print("\n================ GRAD-CAM LOCALIZATION REPORT ================")
    print(f"{'Class':20s} {'N':>5s} {'Point%':>8s} {'mIoU':>7s} {'IoU@0.10':>9s} {'IoU@0.25':>9s}")
    print("-" * 64)
    per_class = []
    for cname in sorted(stats.keys()):
        d = stats[cname]
        n = len(d["point"])
        pt = float(np.mean(d["point"]))
        mi = float(np.mean(d["iou"]))
        r10 = float(np.mean(d["iou10"]))
        r25 = float(np.mean(d["iou25"]))
        print(f"{cname:20s} {n:5d} {pt*100:7.1f}% {mi:7.4f} {r10*100:8.1f}% {r25*100:8.1f}%")
        per_class.append({"class": cname, "n": n, "pointing_acc": round(pt, 4), "mean_iou": round(mi, 4), "iou_at_010": round(r10, 4), "iou_at_025": round(r25, 4)})

    overall = {
        "n": len(all_point),
        "pointing_acc": round(float(np.mean(all_point)), 4),
        "mean_iou": round(float(np.mean(all_iou)), 4),
        "iou_at_010": round(float(np.mean(all_iou10)), 4),
        "iou_at_025": round(float(np.mean(all_iou25)), 4),
    }
    print("-" * 64)
    print(f"{'OVERALL':20s} {overall['n']:5d} {overall['pointing_acc']*100:7.1f}% {overall['mean_iou']:7.4f} {overall['iou_at_010']*100:8.1f}% {overall['iou_at_025']*100:8.1f}%")

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"checkpoint": str(ckpt_path), "cam_thr": args.cam_thr, "overall": overall, "per_class": per_class}, f, indent=2)
    print(f"\nSaved JSON report -> {out_json}")


if __name__ == "__main__":
    main()
