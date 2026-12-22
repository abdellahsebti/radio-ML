"""Generate publication-grade IEEE-style figures (read-only; safe while training runs).

Reads:
  - outputs/training_history.json   (learning curves)
  - data/cleaned/class_summary.csv  (Telegram channel distribution)
  - data/merged/merged_manifest.csv (merged multi-source class & source breakdown)

Writes (into outputs/figures/ by default):
  - fig_learning_curves.png
  - fig_dataset_distribution.png
  - fig_telegram_distribution.png

Usage (PowerShell, safe to run in a second terminal while GPU trains):
    python scripts/plot_paper_figures.py
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Clean, print-friendly palette (colorblind-safe)
COLORS = {
    "train": "#1F4E79",
    "val": "#C0392B",
    "auc": "#2E7D32",
    "f1": "#D97706",
    "nih_full": "#2B6CB0",
    "kaggle_pneumonia": "#0F766E",
    "kaggle_tb": "#B45309",
    "telegram_drhouri": "#DC2626",
    "excluded": "#94A3B8",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def plot_learning_curves(history_path: Path, out_path: Path, title: str = "DenseNet121 Training Curves") -> None:
    if not history_path.exists():
        print(f"Skipping learning curves: {history_path} not found.")
        return

    with open(history_path, "r", encoding="utf-8") as f:
        history = json.load(f)

    epochs = [h["epoch"] for h in history]
    tr_loss = [h["train"]["loss"] for h in history]
    va_loss = [h["val"]["loss"] for h in history]
    tr_acc = [h["train"]["acc"] * 100 for h in history]
    va_acc = [h["val"]["acc"] * 100 for h in history]
    tr_f1 = [h["train"]["f1"] for h in history]
    va_f1 = [h["val"]["f1"] for h in history]
    va_auc = [h["val"]["auc"] for h in history]

    has_auc = any(v is not None for v in va_auc)
    if has_auc:
        best_idx = max(range(len(va_auc)), key=lambda i: va_auc[i] if va_auc[i] is not None else -1.0)
        best_label = f"Best ep {epochs[best_idx]}\nAUC={va_auc[best_idx]:.4f}"
    else:
        best_idx = max(range(len(va_f1)), key=lambda i: va_f1[i])
        best_label = f"Best ep {epochs[best_idx]}\nF1={va_f1[best_idx]:.4f}"
    best_ep = epochs[best_idx]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8))

    # (a) Loss
    ax = axes[0]
    ax.plot(epochs, tr_loss, marker="o", ms=3.5, lw=1.8, color=COLORS["train"], label="Train loss")
    ax.plot(epochs, va_loss, marker="s", ms=3.5, lw=1.8, color=COLORS["val"], label="Val loss")
    ax.axvline(best_ep, color="#475569", ls=":", lw=1.2, label=f"Saved ckpt (ep {best_ep})")
    ax.set_title("(a) Cross-Entropy Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend(frameon=False, fontsize=8.2)

    # (b) Accuracy
    ax = axes[1]
    ax.plot(epochs, tr_acc, marker="o", ms=3.5, lw=1.8, color=COLORS["train"], label="Train acc")
    ax.plot(epochs, va_acc, marker="s", ms=3.5, lw=1.8, color=COLORS["val"], label="Val acc")
    ax.axvline(best_ep, color="#475569", ls=":", lw=1.2)
    ax.set_title("(b) Top-1 Accuracy (%)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 102)
    ax.legend(frameon=False, fontsize=8.2)

    # (c) Macro-F1 & ROC-AUC
    ax = axes[2]
    ax.plot(epochs, tr_f1, marker="o", ms=3.5, lw=1.5, ls="--", color=COLORS["train"], alpha=0.8, label="Train Macro-F1")
    ax.plot(epochs, va_f1, marker="s", ms=3.5, lw=1.8, color=COLORS["f1"], label="Val Macro-F1")
    if has_auc:
        clean_auc = [v if v is not None else np.nan for v in va_auc]
        ax.plot(epochs, clean_auc, marker="^", ms=3.8, lw=1.9, color=COLORS["auc"], label="Val ROC-AUC (OvR)")
        ax.annotate(
            best_label,
            xy=(best_ep, va_auc[best_idx]),
            xytext=(max(1, best_ep - 6), max(0.25, va_auc[best_idx] - 0.16)),
            fontsize=8,
            arrowprops=dict(arrowstyle="->", color="#334155", lw=0.9),
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CBD5E1", lw=0.8),
        )
    ax.axvline(best_ep, color="#475569", ls=":", lw=1.2)
    ax.set_title("(c) Macro-F1 & ROC-AUC")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=8.0, loc="lower right")

    fig.suptitle(title, fontsize=11.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_telegram_distribution(summary_csv: Path, out_path: Path) -> None:
    if not summary_csv.exists():
        print(f"Skipping Telegram distribution: {summary_csv} not found.")
        return

    labels, counts = [], []
    with open(summary_csv, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            labels.append(row["canonical_label"])
            counts.append(int(row["count"]))

    # Sort ascending so largest appears at top of horizontal bar chart
    pairs = sorted(zip(counts, labels))
    counts = [p[0] for p in pairs]
    labels = [p[1] for p in pairs]
    bar_colors = [
        COLORS["excluded"] if lbl in {"unclassified", "mcq_only"} else COLORS["telegram_drhouri"]
        for lbl in labels
    ]

    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    bars = ax.barh(labels, counts, color=bar_colors, height=0.72, edgecolor="none")
    for bar, val in zip(bars, counts):
        ax.text(val + max(counts) * 0.015, bar.get_y() + bar.get_height() / 2, str(val), va="center", fontsize=8.2)

    ax.set_title("Cleaned Telegram Dataset Distribution (@radiographiethoraciquedrhouri)")
    ax.set_xlabel("Number of Images")
    ax.set_xlim(0, max(counts) * 1.13)
    ax.grid(axis="x", alpha=0.25, linestyle="--")
    ax.grid(axis="y", visible=False)

    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor=COLORS["telegram_drhouri"], label="Labeled pathology / normal"),
        Patch(facecolor=COLORS["excluded"], label="Excluded (unclassified / MCQ only)"),
    ]
    ax.legend(handles=legend_handles, frameon=False, loc="lower right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_merged_distribution(manifest_csv: Path, out_path: Path) -> None:
    if not manifest_csv.exists():
        print(f"Skipping merged distribution: {manifest_csv} not found.")
        return

    by_class_source: dict[str, Counter[str]] = defaultdict(Counter)
    totals: Counter[str] = Counter()
    with open(manifest_csv, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            lbl = row["label"]
            src = row["source"]
            by_class_source[lbl][src] += 1
            totals[lbl] += 1

    # Sort ascending by total so largest sits at top
    ordered_labels = [lbl for lbl, _ in sorted(totals.items(), key=lambda kv: kv[1])]
    sources = ["nih_full", "kaggle_pneumonia", "kaggle_tb", "telegram_drhouri"]

    fig, (ax_lin, ax_log) = plt.subplots(1, 2, figsize=(13.2, 6.2), sharey=True)

    for ax, use_log, title in [
        (ax_lin, False, "(a) Linear Scale — Extreme Class Imbalance"),
        (ax_log, True, "(b) Log Scale — Source Composition"),
    ]:
        left = np.zeros(len(ordered_labels))
        for src in sources:
            vals = np.array([by_class_source[lbl].get(src, 0) for lbl in ordered_labels], dtype=float)
            if vals.sum() == 0:
                continue
            ax.barh(
                ordered_labels,
                vals,
                left=left,
                color=COLORS.get(src, "#64748B"),
                label=src,
                height=0.72,
            )
            left += vals

        if use_log:
            ax.set_xscale("log")
            ax.set_xlim(0.8, max(totals.values()) * 2.5)
        else:
            ax.set_xlim(0, max(totals.values()) * 1.16)
            for i, lbl in enumerate(ordered_labels):
                t = totals[lbl]
                ax.text(t + max(totals.values()) * 0.012, i, f"{t:,}", va="center", fontsize=7.6)

        ax.set_title(title)
        ax.set_xlabel("Total Images (train + val + test)")
        ax.grid(axis="x", alpha=0.25, linestyle="--")
        ax.grid(axis="y", visible=False)

    ax_log.legend(frameon=False, loc="lower right", fontsize=8.4)
    fig.suptitle("Merged Multi-Source Chest X-Ray Dataset by Class & Source", fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate paper figures (read-only, safe during training).")
    parser.add_argument("--history", type=str, default="outputs/training_history.json")
    parser.add_argument("--title", type=str, default="DenseNet121 Training Curves", help="Title for learning curves figure.")
    parser.add_argument("--telegram-summary", type=str, default="data/cleaned/class_summary.csv")
    parser.add_argument("--merged-manifest", type=str, default="data/merged/merged_manifest.csv")
    parser.add_argument("--out-dir", type=str, default="outputs/figures")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_learning_curves(Path(args.history), out_dir / "fig_learning_curves.png", title=args.title)
    plot_telegram_distribution(Path(args.telegram_summary), out_dir / "fig_telegram_distribution.png")
    plot_merged_distribution(Path(args.merged_manifest), out_dir / "fig_dataset_distribution.png")


if __name__ == "__main__":
    main()
