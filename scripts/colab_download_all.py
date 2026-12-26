"""One-shot Google Colab dataset downloader for Radio AI.

Downloads and extracts every public dataset used by Radio AI with VERIFIED
NIH ChestX-ray14 class indices (no label-swap bug):

  1. NIH ChestX-ray14 (timm/nih-chest-xray-14, 112,120 PNGs + verified metadata CSV)
  2. Kaggle Pneumonia (paultimothymooney/chest-xray-pneumonia)
  3. Kaggle TB        (tawsifurrahman/tuberculosis-tb-chest-xray-dataset)
  4. Montgomery TB    (raddar/tuberculosis-chest-xrays-montgomery)
  5. TBX11K           (usmanshams/tbx-11)

Note: Telegram data (`data/cleaned/`) and `BBox_List_2017.csv` are private/local —
upload them from your PC or mount Google Drive.

Usage in Google Colab:
    # Cell 1 (upload kaggle.json first or set KAGGLE_USERNAME / KAGGLE_KEY):
    !mkdir -p ~/.kaggle && cp kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json

    # Cell 2:
    !python colab_download_all.py --out-dir /content/radio_ai/data/external --delete-shards
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

# VERIFIED mapping matching timm/nih-chest-xray-14 README.md (0..13)
NIH_INDEX_TO_CANONICAL = {
    0: "atelectasis",
    1: "cardiomegaly",
    2: "consolidation",
    3: "edema",
    4: "pleural_effusion",
    5: "emphysema",
    6: "fibrosis_interstitial",
    7: "hernia_chilaiditi",
    8: "infiltration",
    9: "tumor_mass",
    10: "nodule",
    11: "pleural_thickening",
    12: "pneumonia",
    13: "pneumothorax",
}

KAGGLE_DATASETS = [
    ("paultimothymooney/chest-xray-pneumonia", "kaggle_pneumonia"),
    ("tawsifurrahman/tuberculosis-tb-chest-xray-dataset", "kaggle_tb"),
    ("raddar/tuberculosis-chest-xrays-montgomery", "shenzhen_montgomery"),
    ("usmanshams/tbx-11", "tbx11k"),
]


def ensure_packages() -> None:
    required = ["huggingface_hub", "pyarrow", "PIL", "tqdm", "kaggle"]
    missing = []
    for pkg in required:
        try:
            __import__(pkg)
        except ImportError:
            missing.append("pillow" if pkg == "PIL" else pkg)
    if missing:
        print(f"Installing missing packages: {', '.join(missing)}")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)


def has_kaggle_creds() -> bool:
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True
    return (Path.home() / ".kaggle" / "kaggle.json").is_file()


def download_and_extract_kaggle(ext_root: Path, keep_zips: bool = False) -> None:
    if not has_kaggle_creds():
        print(
            "\n[SKIP] Kaggle credentials not found.\n"
            "Upload kaggle.json to ~/.kaggle/kaggle.json (chmod 600) or set "
            "KAGGLE_USERNAME and KAGGLE_KEY, then re-run for Kaggle datasets."
        )
        return

    for slug, folder in KAGGLE_DATASETS:
        dest = ext_root / folder
        dest.mkdir(parents=True, exist_ok=True)
        print(f"\n=== Kaggle: {slug} -> {dest} ===")
        try:
            subprocess.run(
                ["kaggle", "datasets", "download", "-d", slug, "-p", str(dest)],
                check=True,
            )
            for zpath in sorted(dest.glob("*.zip")):
                print(f"  Extracting {zpath.name} ...")
                with zipfile.ZipFile(zpath, "r") as zf:
                    zf.extractall(dest)
                if not keep_zips:
                    zpath.unlink()
            print(f"  [OK] {folder}")
        except subprocess.CalledProcessError as e:
            print(f"  [WARN] Failed {slug}: {e}")


def download_and_extract_nih(ext_root: Path, delete_shards: bool = False) -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download
    from PIL import Image
    from tqdm import tqdm

    shards_dir = ext_root / "nih_shards"
    nih_dir = ext_root / "nih_full"
    shards_dir.mkdir(parents=True, exist_ok=True)
    nih_dir.mkdir(parents=True, exist_ok=True)

    print("\n=== Hugging Face: timm/nih-chest-xray-14 (42 Parquet shards, ~20 GB) ===")
    snapshot_download(
        repo_id="timm/nih-chest-xray-14",
        repo_type="dataset",
        local_dir=str(shards_dir),
        allow_patterns=["data/*.parquet", "README.md"],
    )

    parquet_files = sorted((shards_dir / "data").glob("*.parquet"))
    if not parquet_files:
        parquet_files = sorted(shards_dir.rglob("*.parquet"))
    if not parquet_files:
        raise RuntimeError(f"No Parquet shards found in {shards_dir}")

    meta_csv = nih_dir / "nih_metadata_verified.csv"
    fieldnames = [
        "id", "image_id", "image_path", "labels", "num_labels",
        "patient_id", "official_split", "fold", "follow_up",
        "patient_age", "patient_sex", "view_position", "has_bbox",
    ]

    total = 0
    with open(meta_csv, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for shard_path in tqdm(parquet_files, desc="Extracting NIH shards"):
            official_split = "test" if shard_path.name.startswith("test-") else "train"
            table = pq.read_table(shard_path)
            rows = table.to_pydict()
            n_rows = table.num_rows

            for i in range(n_rows):
                total += 1
                stem = f"nih_{total:06d}"

                raw_labels = rows["labels"][i] or []
                if isinstance(raw_labels, int):
                    raw_labels = [raw_labels]

                if len(raw_labels) == 0:
                    true_labels = ["normal"]
                    folder = "normal"
                elif len(raw_labels) == 1:
                    true_labels = [NIH_INDEX_TO_CANONICAL[int(raw_labels[0])]]
                    folder = true_labels[0]
                else:
                    true_labels = [NIH_INDEX_TO_CANONICAL[int(idx)] for idx in raw_labels]
                    folder = "multilabel"

                out_path = nih_dir / folder / f"{stem}.png"
                if not out_path.exists():
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    img_entry = rows["image"][i]
                    if isinstance(img_entry, dict) and img_entry.get("bytes"):
                        img = Image.open(io.BytesIO(img_entry["bytes"]))
                        img.save(out_path, format="PNG")
                    elif isinstance(img_entry, (bytes, bytearray)):
                        img = Image.open(io.BytesIO(img_entry))
                        img.save(out_path, format="PNG")

                bboxes_val = rows["bboxes"][i] if "bboxes" in rows else []
                writer.writerow({
                    "id": stem,
                    "image_id": rows["image_id"][i] if "image_id" in rows else "",
                    "image_path": out_path.as_posix(),
                    "labels": "|".join(true_labels),
                    "num_labels": len(true_labels),
                    "patient_id": rows["patient_id"][i] if "patient_id" in rows else "",
                    "official_split": official_split,
                    "fold": rows["fold"][i] if "fold" in rows else "",
                    "follow_up": rows["follow_up"][i] if "follow_up" in rows else "",
                    "patient_age": rows["patient_age"][i] if "patient_age" in rows else "",
                    "patient_sex": rows["patient_sex"][i] if "patient_sex" in rows else "",
                    "view_position": rows["view_position"][i] if "view_position" in rows else "",
                    "has_bbox": int(bool(bboxes_val)),
                })

    print(f"  [OK] Extracted {total:,} NIH PNGs -> {nih_dir}")
    print(f"  [OK] Verified metadata CSV   -> {meta_csv}")

    if delete_shards:
        shutil.rmtree(shards_dir, ignore_errors=True)
        print(f"  [OK] Deleted shards folder ({shards_dir}) to free ~20 GB.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download all public Radio AI datasets in Google Colab.")
    parser.add_argument("--out-dir", type=str, default="data/external")
    parser.add_argument("--skip-nih", action="store_true")
    parser.add_argument("--skip-kaggle", action="store_true")
    parser.add_argument("--delete-shards", action="store_true", help="Remove NIH Parquet shards after PNG extraction.")
    parser.add_argument("--keep-zips", action="store_true", help="Keep Kaggle zip files after extraction.")
    args = parser.parse_args()

    ensure_packages()
    ext_root = Path(args.out_dir)
    ext_root.mkdir(parents=True, exist_ok=True)

    if not args.skip_nih:
        download_and_extract_nih(ext_root, delete_shards=args.delete_shards)
    if not args.skip_kaggle:
        download_and_extract_kaggle(ext_root, keep_zips=args.keep_zips)

    print("\n================ DOWNLOAD COMPLETE ================")
    for p in sorted(ext_root.iterdir()):
        if p.is_dir():
            print(f"  - {p}")


if __name__ == "__main__":
    main()
