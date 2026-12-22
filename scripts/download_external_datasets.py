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
    # timm/nih-chest-xray-14 uses native Parquet format (no deprecated .py dataset script)
    dataset_id = "timm/nih-chest-xray-14"
    print(f"\nStreaming {dataset_id} (target: {per_class}/class for {len(target_classes)} classes)...")
    ds = load_dataset(dataset_id, split="train", streaming=True)

    # Map label indices to canonical names dynamically if feature metadata is available
    index_to_canonical: dict[int, str] = {i: name for i, name in enumerate(NIH_LABEL_NAMES)}
    hf_features = getattr(ds, "features", None) or {}
    label_feat = hf_features.get("labels") or hf_features.get("label")
    raw_names = None
    if label_feat is not None:
        if hasattr(label_feat, "feature") and hasattr(label_feat.feature, "names"):
            raw_names = label_feat.feature.names
        elif hasattr(label_feat, "names"):
            raw_names = label_feat.names
    if raw_names:
        nih_alias = {
            "atelectasis": "atelectasis",
            "cardiomegaly": "cardiomegaly",
            "effusion": "pleural_effusion",
            "infiltration": "infiltration",
            "mass": "tumor_mass",
            "nodule": "nodule",
            "pneumonia": "pneumonia",
            "pneumothorax": "pneumothorax",
            "consolidation": "consolidation",
            "edema": "edema",
            "emphysema": "emphysema",
            "fibrosis": "fibrosis_interstitial",
            "pleural_thickening": "pleural_thickening",
            "hernia": "hernia_chilaiditi",
            "no finding": "normal",
        }
        index_to_canonical = {
            i: nih_alias.get(str(n).strip().lower(), str(n).strip().lower())
            for i, n in enumerate(raw_names)
        }

    scanned = 0
    for item in tqdm(ds, total=max_scan, desc="Streaming NIH"):
        scanned += 1
        if scanned > max_scan:
            break
        if all(counts[c] >= per_class for c in target_classes):
            break

        labels = item.get("labels")
        if labels is None:
            labels = item.get("label")
        if labels is None:
            continue
        if isinstance(labels, int):
            labels = [labels]
        # In timm/nih-chest-xray-14, empty list [] means "No Finding" (normal)
        if len(labels) == 0:
            cls_name = "normal"
        elif len(labels) == 1:
            idx = int(labels[0])
            cls_name = index_to_canonical.get(idx)
        else:
            # Skip multi-label images to avoid ambiguous single-label assignment
            continue
        if not cls_name or cls_name not in target_set or counts[cls_name] >= per_class:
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
