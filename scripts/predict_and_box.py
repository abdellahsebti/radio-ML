r"""Run single-image Chest X-Ray inference and draw a red box around the abnormal region using Grad-CAM.

Usage (PowerShell, inside .venv-win):
    # Opens a Windows file picker to select any X-ray image
    python scripts/predict_and_box.py

    # Or pass an image path directly
    python scripts/predict_and_box.py --image "data\processed\test\hydatid_cyst\telegram_drhouri_msg_123.jpg"

    # Test a different checkpoint
    python scripts/predict_and_box.py --checkpoint models/best_model_telegram_only.pt

Notes:
    Grad-CAM bounding boxes highlight the regions that drove the model's prediction
    (weakly-supervised localization). This is a research/debugging tool, NOT a
    clinically validated lesion detector.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Allow running directly as `python scripts/predict_and_box.py`
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from src.dataset import get_inference_transform, get_transforms
from src.gradcam import GradCAM, overlay_heatmap
from src.model import ChestXRayModel


def pick_image_file() -> Path:
    """Open a native file picker dialog (with drag-and-drop terminal fallback)."""
    default_dir = ROOT / "data" / "processed" / "test"
    if not default_dir.exists():
        default_dir = ROOT / "data"
    if not default_dir.exists():
        default_dir = ROOT

    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.lift()
        root.focus_force()
        root.attributes("-topmost", True)
        selected = filedialog.askopenfilename(
            parent=root,
            title="Select a Chest X-Ray Image",
            initialdir=str(default_dir),
            filetypes=[
                ("Image files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp"),
                ("All files", "*.*"),
            ],
        )
        root.destroy()
        if not selected:
            raise SystemExit("No image selected.")
        return Path(selected)
    except SystemExit:
        raise
    except Exception as exc:
        print(f"File picker unavailable ({exc}). Paste or drag-and-drop the image path below:")
        raw = input("Image path: ").strip().strip('"').strip("'")
        if not raw:
            raise SystemExit("No image selected.")
        return Path(raw)


def heatmap_to_boxes(
    heatmap: np.ndarray,
    width: int,
    height: int,
    threshold: float = 0.5,
    min_area_frac: float = 0.015,
    max_boxes: int = 3,
) -> list[tuple[int, int, int, int]]:
    """Convert a normalized [0, 1] Grad-CAM heatmap into bounding boxes (x1, y1, x2, y2)."""
    hm_resized = cv2.resize(heatmap, (width, height), interpolation=cv2.INTER_CUBIC)
    mask = (hm_resized >= threshold).astype(np.uint8) * 255

    # Clean tiny noisy speckles
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = width * height * min_area_frac

    scored_boxes: list[tuple[float, tuple[int, int, int, int]]] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        region = hm_resized[y : y + h, x : x + w]
        score = float(region.mean() * area)
        scored_boxes.append((score, (x, y, x + w, y + h)))

    scored_boxes.sort(key=lambda item: item[0], reverse=True)
    return [box for _, box in scored_boxes[:max_boxes]]


def draw_red_boxes(
    pil_img: Image.Image,
    boxes: list[tuple[int, int, int, int]],
    label_text: str,
) -> Image.Image:
    """Draw thick red bounding boxes and a small label banner on the RGB image."""
    rgb = np.array(pil_img.convert("RGB")).copy()
    h, w = rgb.shape[:2]
    thickness = max(3, int(round(min(h, w) / 140)))
    font_scale = max(0.55, min(h, w) / 900)

    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(rgb, (x1, y1), (x2, y2), (220, 38, 38), thickness)
        (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        ty_top = max(0, y1 - th - 10)
        cv2.rectangle(rgb, (x1, ty_top), (min(w - 1, x1 + tw + 10), ty_top + th + 10), (220, 38, 38), -1)
        cv2.putText(
            rgb,
            label_text,
            (x1 + 5, ty_top + th + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return Image.fromarray(rgb)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict Chest X-Ray abnormality and draw red Grad-CAM box.")
    parser.add_argument("--image", type=str, default=None, help="Path to an X-ray image. Opens file picker if omitted.")
    parser.add_argument("--checkpoint", type=str, default="models/best_model.pt", help="Path to .pt checkpoint.")
    parser.add_argument("--threshold", type=float, default=0.55, help="Grad-CAM activation threshold in [0, 1].")
    parser.add_argument("--max-boxes", type=int, default=3, help="Maximum number of red boxes to draw.")
    parser.add_argument("--force-box", action="store_true", help="Draw box even if top prediction is 'normal'.")
    parser.add_argument("--out", type=str, default="outputs/predict_box_result.png", help="Output PNG path.")
    parser.add_argument("--no-open", action="store_true", help="Do not auto-open the output image.")
    args = parser.parse_args()

    img_path = Path(args.image) if args.image else pick_image_file()
    if not img_path.exists():
        raise SystemExit(f"Image not found: {img_path}")

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise SystemExit(f"Checkpoint not found: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    class_names: list[str] = ckpt["class_names"]
    img_size: int = int(ckpt.get("img_size", 224))
    is_multilabel: bool = ckpt.get("mode") == "multilabel"
    use_clahe: bool = bool(ckpt.get("clahe", False))
    border_crop: float = float(ckpt.get("border_crop", 0.0))
    tuned_thresholds = ckpt.get("thresholds")

    model = ChestXRayModel(
        num_classes=len(class_names),
        backbone=ckpt["backbone"],
        pretrained=False,
        dropout=ckpt.get("dropout", 0.3),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.eval()

    pil_img = Image.open(img_path).convert("RGB")
    orig_w, orig_h = pil_img.size
    if use_clahe or border_crop > 0:
        _, transform = get_transforms(
            img_size=img_size,
            horizontal_flip=False,
            use_clahe=use_clahe,
            border_crop=border_crop,
        )
    else:
        transform = get_inference_transform(img_size=img_size)
    tensor = transform(pil_img).unsqueeze(0).to(device)

    cam_engine = GradCAM(model, model.gradcam_layer)
    try:
        if is_multilabel:
            with torch.no_grad():
                logits_raw = model(tensor)[0]
                probs_raw = torch.sigmoid(logits_raw)
            probs_np = probs_raw.cpu().numpy()
            # Prefer highest-scoring non-normal class for Grad-CAM if flagged
            if tuned_thresholds is not None:
                thr_arr = np.array(tuned_thresholds, dtype=np.float32)
            else:
                thr_arr = np.full(len(class_names), 0.5, dtype=np.float32)
            flagged = [i for i in range(len(class_names)) if probs_np[i] >= thr_arr[i]]
            flagged_non_normal = [i for i in flagged if class_names[i].lower() != "normal"]
            if flagged_non_normal:
                target_idx = max(flagged_non_normal, key=lambda i: probs_np[i])
            elif flagged:
                target_idx = max(flagged, key=lambda i: probs_np[i])
            else:
                target_idx = int(np.argmax(probs_np))
            heatmap, pred_idx, _ = cam_engine.generate(tensor, class_idx=target_idx)
        else:
            heatmap, pred_idx, probs = cam_engine.generate(tensor)
            probs_np = probs.cpu().numpy()
            flagged = []
            thr_arr = None
    finally:
        cam_engine.remove_hooks()

    pred_label = class_names[pred_idx]
    pred_conf = float(probs_np[pred_idx]) * 100.0
    is_normal = pred_label.lower() == "normal"

    mode_str = "multi-label (sigmoid)" if is_multilabel else "single-label (softmax)"
    print(f"\nImage     : {img_path}")
    print(f"Checkpoint: {ckpt_path} ({ckpt['backbone']}, {len(class_names)} classes, {img_size}px, {mode_str})")
    print(f"Preproc   : clahe={use_clahe}, border_crop={border_crop}")
    print(f"Device    : {device}")
    print(f"\nTop Focus : {pred_label} ({pred_conf:.1f}%)")
    if is_multilabel and thr_arr is not None:
        if flagged:
            print("\nDetected Findings (prob >= tuned threshold):")
            for i in sorted(flagged, key=lambda k: probs_np[k], reverse=True):
                print(f"  * {class_names[i]:22s}: {probs_np[i] * 100:5.1f}%  (thr={thr_arr[i]*100:.0f}%)")
        else:
            print("\nDetected Findings: none crossed their tuned threshold.")
    print("\nTop-5 Probabilities:")
    top_k = min(5, len(class_names))
    for i in np.argsort(probs_np)[::-1][:top_k]:
        extra = f"  (thr={thr_arr[i]*100:.0f}%)" if (is_multilabel and thr_arr is not None) else ""
        print(f"  - {class_names[i]:22s}: {probs_np[i] * 100:5.1f}%{extra}")

    overlay_img = overlay_heatmap(pil_img, heatmap, alpha=0.4)

    if is_normal and not args.force_box:
        boxed_img = pil_img
        boxes: list[tuple[int, int, int, int]] = []
        box_title = f"Predicted: normal ({pred_conf:.1f}%) — No box drawn"
        print("\nTop prediction is 'normal', so no red box was drawn (use --force-box to show attention anyway).")
    else:
        boxes = heatmap_to_boxes(
            heatmap,
            orig_w,
            orig_h,
            threshold=args.threshold,
            max_boxes=args.max_boxes,
        )
        tag = f"{pred_label} {pred_conf:.0f}%"
        boxed_img = draw_red_boxes(pil_img, boxes, tag)
        box_title = f"Abnormal Region Box ({len(boxes)} box{'es' if len(boxes) != 1 else ''})"
        if not boxes:
            print(f"\nNo region exceeded threshold={args.threshold}. Try lowering with --threshold 0.4")
        else:
            print(f"\nDrew {len(boxes)} red box(es) (Grad-CAM threshold={args.threshold}):")
            for x1, y1, x2, y2 in boxes:
                print(f"  - ({x1}, {y1}) -> ({x2}, {y2})")

    # Build 3-panel comparison figure
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.2))
    axes[0].imshow(pil_img)
    axes[0].set_title(f"Original X-Ray\n{img_path.name}", fontsize=10, fontweight="bold")
    axes[1].imshow(overlay_img)
    axes[1].set_title(f"Heatmap\n{pred_label} ({pred_conf:.1f}%)", fontsize=10, fontweight="bold")
    axes[2].imshow(boxed_img)
    axes[2].set_title(box_title, fontsize=10, fontweight="bold")
    for ax in axes:
        ax.axis("off")

    fig.suptitle(
        "RESULT",
        fontsize=10.5,
        color="#475569",
        y=0.98,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved visual result to: {out_path}")

    if not args.no_open and os.name == "nt":
        os.startfile(out_path.resolve())


if __name__ == "__main__":
    main()
