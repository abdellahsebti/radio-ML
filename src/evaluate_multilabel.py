"""Evaluate a trained multi-label Chest X-Ray checkpoint (Option 2) on the held-out test split.

Reports:
  - Overall Macro/Micro ROC-AUC, Macro/Micro F1, Macro Precision, Macro Recall
  - Comparison of default 0.50 threshold vs. validation-tuned per-class thresholds
  - Per-class table (support, ROC-AUC, PR-AUC/AP, Precision, Recall, F1, threshold)
  - Per-source breakdown (if 'source' column is present in manifest)
  - Saves JSON report -> outputs/multilabel_test_report.json
  - Saves per-class ROC-AUC & F1 figure -> outputs/figures/fig_multilabel_per_class.png

Usage (PowerShell, inside .venv-win):
    python -m src.evaluate_multilabel
    python -m src.evaluate_multilabel --checkpoint models\\best_model_multilabel.pt
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.dataset import get_transforms
from src.model import ChestXRayModel


class MultiLabelEvalDataset(Dataset):
    def __init__(self, rows: list[tuple[str, list[int], str]], num_classes: int, transform=None) -> None:
        self.rows = rows
        self.num_classes = num_classes
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        img_path, label_indices, source = self.rows[idx]
        img = Image.open(img_path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        target = torch.zeros(self.num_classes, dtype=torch.float32)
        for li in label_indices:
            target[li] = 1.0
        return img, target, source


def load_test_rows(manifest_path: Path, class_names: list[str], split_name: str = "test"):
    cls_to_idx = {c: i for i, c in enumerate(class_names)}
    rows: list[tuple[str, list[int], str]] = []
    skipped = 0
    with open(manifest_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("split") != split_name:
                continue
            labels = [cls_to_idx[lbl] for lbl in row["labels"].split("|") if lbl in cls_to_idx]
            if not labels:
                skipped += 1
                continue
            p = Path(row["image_path"])
            if not p.exists():
                skipped += 1
                continue
            rows.append((row["image_path"], labels, row.get("source", "unknown")))
    return rows, skipped


def safe_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float | None:
    if y_true.ndim == 1:
        if len(np.unique(y_true)) < 2:
            return None
        return float(roc_auc_score(y_true, y_prob))
    aucs = []
    for j in range(y_true.shape[1]):
        if len(np.unique(y_true[:, j])) < 2:
            continue
        aucs.append(float(roc_auc_score(y_true[:, j], y_prob[:, j])))
    return float(np.mean(aucs)) if aucs else None


def safe_ap(y_true: np.ndarray, y_prob: np.ndarray) -> float | None:
    if y_true.sum() == 0:
        return None
    return float(average_precision_score(y_true, y_prob))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate multi-label Chest X-Ray checkpoint.")
    parser.add_argument("--checkpoint", type=str, default="models/best_model_multilabel.pt")
    parser.add_argument("--manifest", type=str, default="data/multilabel/multilabel_manifest.csv")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--out-json", type=str, default="outputs/multilabel_test_report.json")
    parser.add_argument("--out-fig", type=str, default="outputs/figures/fig_multilabel_per_class.png")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise SystemExit(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    class_names: list[str] = ckpt["class_names"]
    num_classes = len(class_names)
    img_size = int(ckpt.get("img_size", 320))
    use_clahe = bool(ckpt.get("clahe", False))
    border_crop = float(ckpt.get("border_crop", 0.0))
    backbone = ckpt.get("backbone", "densenet121")
    dropout = float(ckpt.get("dropout", 0.3))
    tuned_thr = np.array(ckpt.get("thresholds", [0.5] * num_classes), dtype=np.float32)

    print(
        f"Loaded {ckpt_path} | epoch={ckpt.get('epoch')} | backbone={backbone} | "
        f"img_size={img_size} | clahe={use_clahe} | border_crop={border_crop} | "
        f"classes={num_classes} | device={device}"
    )

    _, eval_tf = get_transforms(
        img_size=img_size,
        horizontal_flip=False,
        use_clahe=use_clahe,
        border_crop=border_crop,
    )
    rows, skipped = load_test_rows(Path(args.manifest), class_names, split_name=args.split)
    if not rows:
        raise SystemExit(f"No valid {args.split} rows found in {args.manifest}")
    print(f"Evaluating split='{args.split}' | samples={len(rows)} (skipped={skipped})")

    ds = MultiLabelEvalDataset(rows, num_classes, transform=eval_tf)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=torch.cuda.is_available())

    model = ChestXRayModel(num_classes=num_classes, backbone=backbone, pretrained=False, dropout=dropout).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.eval()

    all_probs = []
    all_targets = []
    all_sources: list[str] = []
    use_amp = device.type == "cuda"

    with torch.no_grad():
        for images, targets, sources in tqdm(loader, desc=f"Evaluating {args.split}"):
            images = images.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images)
            probs = torch.sigmoid(logits.float()).cpu().numpy()
            all_probs.append(probs)
            all_targets.append(targets.numpy())
            all_sources.extend(list(sources))

    y_prob = np.vstack(all_probs).astype(np.float64)
    y_true = np.vstack(all_targets).astype(np.float64)

    # Metrics with default 0.50 vs validation-tuned thresholds
    y_pred_05 = (y_prob >= 0.5).astype(np.float32)
    y_pred_tuned = (y_prob >= tuned_thr[None, :]).astype(np.float32)

    macro_auc = safe_auc(y_true, y_prob)
    micro_auc = float(roc_auc_score(y_true.ravel(), y_prob.ravel())) if np.isfinite(y_prob).all() else float("nan")
    macro_f1_05 = float(f1_score(y_true, y_pred_05, average="macro", zero_division=0))
    micro_f1_05 = float(f1_score(y_true, y_pred_05, average="micro", zero_division=0))
    macro_f1_tuned = float(f1_score(y_true, y_pred_tuned, average="macro", zero_division=0))
    micro_f1_tuned = float(f1_score(y_true, y_pred_tuned, average="micro", zero_division=0))
    macro_p_tuned = float(precision_score(y_true, y_pred_tuned, average="macro", zero_division=0))
    macro_r_tuned = float(recall_score(y_true, y_pred_tuned, average="macro", zero_division=0))

    print("\n================ OVERALL MULTI-LABEL METRICS ================")
    print(f"Split              : {args.split} (N = {len(y_true)})")
    print(f"Macro ROC-AUC      : {macro_auc:.4f}" if macro_auc is not None else "Macro ROC-AUC      : n/a")
    print(f"Micro ROC-AUC      : {micro_auc:.4f}")
    print(f"Default thr=0.50   : Macro-F1 = {macro_f1_05:.4f} | Micro-F1 = {micro_f1_05:.4f}")
    print(f"Tuned thresholds   : Macro-F1 = {macro_f1_tuned:.4f} | Micro-F1 = {micro_f1_tuned:.4f}")
    print(f"Tuned P / R (macro): Precision = {macro_p_tuned:.4f} | Recall = {macro_r_tuned:.4f}")

    print("\n================ PER-CLASS RESULTS (TUNED THR) ================")
    print(f"{'Class':24s} {'Supp':>6s} {'AUC':>7s} {'AP':>7s} {'Prec':>7s} {'Rec':>7s} {'F1':>7s} {'Thr':>6s}")
    print("-" * 78)
    per_class = []
    for j, cname in enumerate(class_names):
        yt = y_true[:, j]
        yp = y_prob[:, j]
        yd = y_pred_tuned[:, j]
        supp = int(yt.sum())
        auc = safe_auc(yt, yp)
        ap = safe_ap(yt, yp)
        prec = float(precision_score(yt, yd, zero_division=0))
        rec = float(recall_score(yt, yd, zero_division=0))
        f1 = float(f1_score(yt, yd, zero_division=0))
        thr = float(tuned_thr[j])
        auc_s = f"{auc:.4f}" if auc is not None else "   n/a"
        ap_s = f"{ap:.4f}" if ap is not None else "   n/a"
        print(f"{cname:24s} {supp:6d} {auc_s:>7s} {ap_s:>7s} {prec:7.4f} {rec:7.4f} {f1:7.4f} {thr:6.2f}")
        per_class.append({
            "class": cname,
            "support": supp,
            "roc_auc": round(auc, 4) if auc is not None else None,
            "pr_auc": round(ap, 4) if ap is not None else None,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "threshold": round(thr, 3),
        })

    # Per-source breakdown
    src_idx: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(all_sources):
        src_idx[s].append(i)
    per_source = {}
    if len(src_idx) > 1 or "unknown" not in src_idx:
        print("\n================ PER-SOURCE BREAKDOWN ================")
        for src_name, idxs in sorted(src_idx.items()):
            yt_s = y_true[idxs]
            yp_s = y_prob[idxs]
            yd_s = y_pred_tuned[idxs]
            s_auc = safe_auc(yt_s, yp_s)
            s_f1_micro = float(f1_score(yt_s, yd_s, average="micro", zero_division=0))
            s_f1_macro = float(f1_score(yt_s, yd_s, average="macro", zero_division=0))
            auc_s = f"{s_auc:.4f}" if s_auc is not None else "n/a"
            print(f"  {src_name:22s} | N={len(idxs):5d} | macro-AUC={auc_s} | micro-F1={s_f1_micro:.4f} | macro-F1={s_f1_macro:.4f}")
            per_source[src_name] = {
                "n": len(idxs),
                "macro_auc": round(s_auc, 4) if s_auc is not None else None,
                "micro_f1": round(s_f1_micro, 4),
                "macro_f1": round(s_f1_macro, 4),
            }

    # Save JSON report
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "checkpoint": str(ckpt_path),
        "epoch": ckpt.get("epoch"),
        "backbone": backbone,
        "img_size": img_size,
        "clahe": use_clahe,
        "border_crop": border_crop,
        "split": args.split,
        "n_samples": len(y_true),
        "overall": {
            "macro_auc": round(macro_auc, 4) if macro_auc is not None else None,
            "micro_auc": round(micro_auc, 4),
            "default_05_macro_f1": round(macro_f1_05, 4),
            "default_05_micro_f1": round(micro_f1_05, 4),
            "tuned_macro_f1": round(macro_f1_tuned, 4),
            "tuned_micro_f1": round(micro_f1_tuned, 4),
            "tuned_macro_precision": round(macro_p_tuned, 4),
            "tuned_macro_recall": round(macro_r_tuned, 4),
        },
        "per_class": per_class,
        "per_source": per_source,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved JSON report -> {out_json}")

    # Plot per-class ROC-AUC & F1 chart
    try:
        import matplotlib.pyplot as plt

        sorted_pc = sorted(per_class, key=lambda d: (d["roc_auc"] or 0.0))
        labels = [d["class"] for d in sorted_pc]
        aucs = [d["roc_auc"] or 0.0 for d in sorted_pc]
        f1s = [d["f1"] for d in sorted_pc]
        y_pos = np.arange(len(labels))

        fig, ax = plt.subplots(figsize=(9, max(5, len(labels) * 0.36)))
        ax.barh(y_pos + 0.18, aucs, height=0.35, color="#1f4e79", label="ROC-AUC")
        ax.barh(y_pos - 0.18, f1s, height=0.35, color="#7fa6c9", label="F1 (tuned thr)")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels)
        ax.set_xlim(0.0, 1.0)
        ax.set_xlabel("Score")
        ax.set_title(f"Multi-Label DenseNet121 ({img_size}x{img_size}) — Per-Class Test ROC-AUC & F1")
        ax.legend(loc="lower right")
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        fig.tight_layout()

        out_fig = Path(args.out_fig)
        out_fig.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_fig, dpi=180)
        plt.close(fig)
        print(f"Saved figure      -> {out_fig}")
    except Exception as e:
        print(f"(Skipped figure plot: {e})")


if __name__ == "__main__":
    main()
