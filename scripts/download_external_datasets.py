"""Download complementary public Chest X-Ray datasets into data/external/.

Supported sources:
  1. kaggle-pneumonia : paultimothymooney/chest-xray-pneumonia (Normal / Pneumonia)
  2. kaggle-tb        : tawsifurrahman/tuberculosis-tb-chest-xray-dataset (Normal / Tuberculosis)
  3. nih-sample       : Balanced streaming subset from Hugging Face (alkzar90/NIH-Chest-X-ray-dataset)

Nothing here modifies data/raw/ or data/cleaned/.

Usage examples (WSL):
    # Check what Kaggle CLI needs, then download Pneumonia + TB
    python scripts/download_external_datasets.py --dataset kaggle-pneumonia kaggle-tb

    # Stream a balanced subset from NIH ChestX-ray14 (no 40+ GB full download!)
    pip install datasets
    python scripts/download_external_datasets.py --dataset nih-sample --nih-per-class 300
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import zipfile
from collections import Counter
from pathlib import Path

from tqdm import tqdm

# Single-label NIH class mapping aligned with our project's canonical labels
NIH_LABEL_NAMES = [
    "atelectasis",          # 0
    "cardiomegaly",         # 1
    "pleural_effusion",     # 2 (Effusion)
    "infiltration",         # 3
    "tumor_mass",           # 4 (Mass)
    "nodule",               # 5
    "pneumonia",            # 6
    "pneumothorax",         # 7
    "consolidation",        # 8
    "edema",                # 9
    "emphysema",            # 10
    "fibrosis_interstitial",# 11 (Fibrosis)
    "pleural_thickening",   # 12
    "hernia_chilaiditi",    # 13 (Hernia)
    "normal",               # 14 (No Finding)
]

# Default classes to sample from NIH to fill gaps in our Telegram dataset
DEFAULT_NIH_TARGET_CLASSES = [
    "atelectasis",
    "cardiomegaly",
    "pleural_effusion",
    "tumor_mass",
    "pneumonia",
    "pneumothorax",
    "emphysema",
    "fibrosis_interstitial",
    "normal",
]


def run_kaggle_download(slug: str, dest_dir: Path) -> None:
    if shutil.which("kaggle") is None:
        raise SystemExit(
            "Kaggle CLI not found. Install it in WSL with:\n"
            "  pip install kaggle\n"
            "Then place your kaggle.json token at ~/.kaggle/kaggle.json (chmod 600 ~/.kaggle/kaggle.json)."
        )

    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nDownloading Kaggle dataset: {slug} -> {dest_dir}")
    subprocess.run(
        ["kaggle", "datasets", "download", "-d", slug, "-p", str(dest_dir)],
        check=True,
    )

    for zpath in dest_dir.glob("*.zip"):
        print(f"Extracting {zpath.name}...")
        with zipfile.ZipFile(zpath, "r") as zf:
            zf.extractall(dest_dir)
        zpath.unlink()
    print(f"Done: {dest_dir}")


def download_nih_sample(dest_dir: Path, per_class: int, target_classes: list[str], max_scan: int) -> None:
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        raise SystemExit("Install Hugging Face datasets first:\n  pip install datasets")

    dest_dir.mkdir(parents=True, exist_ok=True)
    for cls in target_classes:
        (dest_dir / cls).mkdir(parents=True, exist_ok=True)

    counts: Counter[str] = Counter()
    target_set = set(target_classes)
    print(f"\nStreaming NIH ChestX-ray14 (target: {per_class}/class for {len(target_classes)} classes)...")
    ds = load_dataset("alkzar90/NIH-Chest-X-ray-dataset", split="train", streaming=True)

    scanned = 0
    for item in tqdm(ds, total=max_scan, desc="Streaming NIH"):
        scanned += 1
        if scanned > max_scan:
            break
        if all(counts[c] >= per_class for c in target_classes):
            break

        labels = item.get("labels") or []
        # Keep only unambiguous single-label images (avoids multi-label confusion)
        if len(labels) != 1:
            continue
        idx = int(labels[0])
        if idx < 0 or idx >= len(NIH_LABEL_NAMES):
            continue
        cls_name = NIH_LABEL_NAMES[idx]
        if cls_name not in target_set or counts[cls_name] >= per_class:
            continue

        img = item["image"].convert("L")
        out_path = dest_dir / cls_name / f"nih_{counts[cls_name]:05d}.png"
        img.save(out_path)
        counts[cls_name] += 1

    print("\nNIH sampling complete:")
    for cls in target_classes:
        print(f"  - {cls:22s}: {counts[cls]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download public Chest X-Ray datasets into data/external/.")
    parser.add_argument(
        "--dataset",
        nargs="+",
        required=True,
        choices=["kaggle-pneumonia", "kaggle-tb", "nih-sample"],
        help="Which dataset(s) to fetch.",
    )
    parser.add_argument("--external-dir", type=str, default="data/external")
    parser.add_argument("--nih-per-class", type=int, default=300, help="Images per class when streaming NIH.")
    parser.add_argument("--nih-max-scan", type=int, default=40000, help="Max NIH rows to stream.")
    parser.add_argument(
        "--nih-classes",
        nargs="+",
        default=DEFAULT_NIH_TARGET_CLASSES,
        help="Canonical class names to sample from NIH.",
    )
    args = parser.parse_args()

    ext_root = Path(args.external_dir)
    for ds_name in args.dataset:
        if ds_name == "kaggle-pneumonia":
            run_kaggle_download("paultimothymooney/chest-xray-pneumonia", ext_root / "kaggle_pneumonia")
        elif ds_name == "kaggle-tb":
            run_kaggle_download("tawsifurrahman/tuberculosis-tb-chest-xray-dataset", ext_root / "kaggle_tb")
        elif ds_name == "nih-sample":
            download_nih_sample(
                ext_root / "nih_sample",
                per_class=args.nih_per_class,
                target_classes=args.nih_classes,
                max_scan=args.nih_max_scan,
            )


if __name__ == "__main__":
    main()
