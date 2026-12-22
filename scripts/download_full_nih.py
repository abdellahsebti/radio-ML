"""Download and extract the full NIH ChestX-ray14 dataset (timm/nih-chest-xray-14).

Uses huggingface_hub.snapshot_download for fast, resumable Parquet shard downloads,
avoiding streaming timeouts and pyarrow shutdown crashes.

Fast extraction defaults:
  - Resizes grayscale X-rays to 512x512 and saves as JPEG (quality=92), ~10x faster
    and much smaller on disk than re-encoding 1024x1024 lossless PNGs.
  - Shows live per-shard and per-image counters so progress is always visible.
  - Use --format raw to write the embedded Parquet image bytes directly (zero re-encode).

Usage examples (WSL or PowerShell):
    # Step 1: Download all Parquet shards (resumable if interrupted)
    python scripts/download_full_nih.py --download-only

    # Step 2: Fast extract (default: 512x512 JPG) with optional per-class cap
    python scripts/download_full_nih.py --extract-only --max-per-class 2000

    # Optional: Raw bytes dump (zero re-encode, full original resolution)
    python scripts/download_full_nih.py --extract-only --format raw --max-per-class 2000
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

from tqdm import tqdm

REPO_ID = "timm/nih-chest-xray-14"

NIH_INDEX_TO_CANONICAL = {
    0: "atelectasis",
    1: "cardiomegaly",
    2: "pleural_effusion",
    3: "infiltration",
    4: "tumor_mass",
    5: "nodule",
    6: "pneumonia",
    7: "pneumothorax",
    8: "consolidation",
    9: "edema",
    10: "emphysema",
    11: "fibrosis_interstitial",
    12: "pleural_thickening",
    13: "hernia_chilaiditi",
    14: "normal",
}


def download_shards(cache_dir: Path) -> Path:
    try:
        from huggingface_hub import snapshot_download  # type: ignore
    except ImportError:
        raise SystemExit("Install huggingface_hub first:\n  pip install huggingface_hub pyarrow pillow")

    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading all Parquet shards from {REPO_ID} -> {cache_dir}")
    print("Note: This is resumable—re-run the same command if your connection drops.")
    local_dir = snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=str(cache_dir),
        allow_patterns=["data/*.parquet", "README.md"],
    )
    return Path(local_dir)


def detect_raw_ext(raw_bytes: bytes) -> str:
    if raw_bytes.startswith(b"\x89PNG"):
        return ".png"
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    return ".png"


def extract_shards(
    shards_dir: Path,
    out_dir: Path,
    include_multilabel: bool = False,
    max_per_class: int | None = None,
    img_format: str = "png",
    resize: int | None = None,
    jpeg_quality: int = 92,
) -> None:
    try:
        from io import BytesIO
        import pyarrow.parquet as pq  # type: ignore
        from PIL import Image
    except ImportError:
        raise SystemExit("Install dependencies first:\n  pip install pyarrow pillow")

    parquet_files = sorted((shards_dir / "data").glob("*.parquet"))
    if not parquet_files:
        parquet_files = sorted(shards_dir.rglob("*.parquet"))
    if not parquet_files:
        raise SystemExit(f"No .parquet shards found under {shards_dir}. Run without --extract-only first.")

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "nih_metadata.csv"
    counts: Counter[str] = Counter()
    total_saved = 0
    total_rows = 0
    multilabel_rows = 0

    all_single_classes = set(NIH_INDEX_TO_CANONICAL.values())
    print(
        f"\nFound {len(parquet_files)} Parquet shard(s). "
        f"Extracting to {out_dir} (format={img_format}, resize={resize}, max_per_class={max_per_class}) ..."
    )

    with open(manifest_path, "w", encoding="utf-8-sig", newline="") as mf:
        writer = csv.DictWriter(mf, fieldnames=["id", "image_path", "labels", "num_labels"])
        writer.writeheader()

        shard_bar = tqdm(parquet_files, desc="Shards", position=0)
        img_bar = tqdm(desc="Images saved", unit="img", position=1)

        for shard_idx, shard_path in enumerate(shard_bar, start=1):
            if max_per_class is not None and not include_multilabel:
                if all(counts[c] >= max_per_class for c in all_single_classes):
                    print("\nAll single-label classes reached --max-per-class. Stopping early.")
                    break

            shard_bar.set_postfix(shard=f"{shard_idx}/{len(parquet_files)}", file=shard_path.name)
            table = pq.read_table(shard_path)
            cols = set(table.column_names)
            img_col = "image" if "image" in cols else None
            lbl_col = "labels" if "labels" in cols else ("label" if "label" in cols else None)
            if img_col is None or lbl_col is None:
                raise SystemExit(f"Unexpected Parquet columns in {shard_path.name}: {sorted(cols)}")

            images_py = table[img_col].to_pylist()
            labels_py = table[lbl_col].to_pylist()

            for img_obj, raw_labels in zip(images_py, labels_py):
                total_rows += 1
                if raw_labels is None:
                    raw_labels = []
                if isinstance(raw_labels, int):
                    raw_labels = [raw_labels]

                if len(raw_labels) == 0:
                    canonical_labels = ["normal"]
                else:
                    canonical_labels = [NIH_INDEX_TO_CANONICAL.get(int(i), f"class_{i}") for i in raw_labels]

                if len(canonical_labels) > 1:
                    multilabel_rows += 1
                    if not include_multilabel:
                        continue
                    folder_name = "multilabel"
                else:
                    folder_name = canonical_labels[0]

                if max_per_class is not None and len(canonical_labels) == 1 and counts[folder_name] >= max_per_class:
                    continue

                if isinstance(img_obj, dict) and img_obj.get("bytes") is not None:
                    raw_bytes = img_obj["bytes"]
                elif isinstance(img_obj, (bytes, bytearray)):
                    raw_bytes = bytes(img_obj)
                else:
                    continue

                cls_dir = out_dir / folder_name
                cls_dir.mkdir(parents=True, exist_ok=True)
                stem = f"nih_{total_rows:06d}"

                # Check if either .jpg or .png was already extracted previously
                existing_jpg = cls_dir / f"{stem}.jpg"
                existing_png = cls_dir / f"{stem}.png"

                if existing_jpg.exists():
                    out_file = existing_jpg
                elif existing_png.exists():
                    out_file = existing_png
                elif img_format == "raw":
                    ext = detect_raw_ext(raw_bytes)
                    out_file = cls_dir / f"{stem}{ext}"
                    out_file.write_bytes(raw_bytes)
                else:
                    img = Image.open(BytesIO(raw_bytes)).convert("L")
                    if resize and resize > 0 and max(img.size) > resize:
                        img = img.resize((resize, resize), Image.Resampling.BILINEAR)
                    if img_format == "jpg":
                        out_file = existing_jpg
                        img.save(out_file, format="JPEG", quality=jpeg_quality)
                    else:
                        out_file = existing_png
                        img.save(out_file, format="PNG", compress_level=1)

                counts[folder_name] += 1
                total_saved += 1
                img_bar.update(1)
                if total_saved % 50 == 0:
                    img_bar.set_postfix(rows=total_rows, cls=folder_name, multi=multilabel_rows)

                writer.writerow({
                    "id": stem,
                    "image_path": out_file.as_posix(),
                    "labels": "|".join(canonical_labels),
                    "num_labels": len(canonical_labels),
                })

        img_bar.close()
        shard_bar.close()

    print("\n================ NIH EXTRACTION SUMMARY ================")
    print(f"Total rows scanned : {total_rows}")
    print(f"Multi-label rows   : {multilabel_rows}")
    print(f"Images saved       : {total_saved}")
    print(f"Metadata CSV       : {manifest_path}")
    print("\nCounts by folder:")
    for name, cnt in counts.most_common():
        print(f"  - {name:22s}: {cnt}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and extract full NIH ChestX-ray14 Parquet dataset.")
    parser.add_argument("--shards-dir", type=str, default="data/external/nih_shards")
    parser.add_argument("--output-dir", type=str, default="data/external/nih_full")
    parser.add_argument("--download-only", action="store_true", help="Only download Parquet shards.")
    parser.add_argument("--extract-only", action="store_true", help="Only extract already-downloaded shards.")
    parser.add_argument("--include-multilabel", action="store_true", help="Also extract multi-label rows into multilabel/.")
    parser.add_argument("--max-per-class", type=int, default=None, help="Optional cap per single-label class.")
    parser.add_argument("--format", choices=["jpg", "raw", "png"], default="png", help="Output format (default: png).")
    parser.add_argument("--resize", type=int, default=0, help="Max side length for jpg/png (default: 0, disabled).")
    parser.add_argument("--jpeg-quality", type=int, default=92, help="JPEG quality when --format jpg (default: 92).")
    args = parser.parse_args()

    shards_dir = Path(args.shards_dir)
    if not args.extract_only:
        download_shards(shards_dir)
    if not args.download_only:
        extract_shards(
            shards_dir=shards_dir,
            out_dir=Path(args.output_dir),
            include_multilabel=args.include_multilabel,
            max_per_class=args.max_per_class,
            img_format=args.format,
            resize=args.resize if args.resize > 0 else None,
            jpeg_quality=args.jpeg_quality,
        )


if __name__ == "__main__":
    main()
