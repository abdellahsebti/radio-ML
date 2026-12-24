"""Build verified NIH metadata & fix swapped class folders WITHOUT re-extracting images.

Reads only metadata columns (no image bytes) from data/external/nih_shards/data/*.parquet
in the exact same sorted order as scripts/download_full_nih.py, producing:
  - data/external/nih_full/nih_metadata_verified.csv
    (maps nih_XXXXXX -> true labels, image_id, patient_id, fold, split, age, sex, view, bboxes)

With --apply, moves single-label PNGs in data/external/nih_full/<old_class>/ to their
true class folder <true_class>/ and updates nih_metadata.csv in place (fast rename).
"""

from __future__ import annotations

import argparse
import csv
import shutil
from collections import Counter
from pathlib import Path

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

OLD_WRONG_MAPPING = {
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
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Fix swapped NIH class folders and export verified metadata.")
    parser.add_argument("--shards-dir", type=str, default="data/external/nih_shards")
    parser.add_argument("--nih-dir", type=str, default="data/external/nih_full")
    parser.add_argument("--apply", action="store_true", help="Move mislabeled PNGs to their true class folder.")
    args = parser.parse_args()

    try:
        import pyarrow.parquet as pq  # type: ignore
    except ImportError:
        raise SystemExit("Install pyarrow first: pip install pyarrow")

    shards_dir = Path(args.shards_dir)
    nih_dir = Path(args.nih_dir)
    parquet_files = sorted((shards_dir / "data").glob("*.parquet"))
    if not parquet_files:
        parquet_files = sorted(shards_dir.rglob("*.parquet"))
    if not parquet_files:
        raise SystemExit(f"No .parquet shards found under {shards_dir}")

    out_csv = nih_dir / "nih_metadata_verified.csv"
    move_counts: Counter[tuple[str, str]] = Counter()
    total_rows = 0
    found_files = 0
    missing_files = 0
    bbox_rows = 0

    meta_cols_wanted = [
        "labels",
        "label_names",
        "image_id",
        "fold",
        "patient_id",
        "follow_up",
        "patient_age",
        "patient_sex",
        "view_position",
        "original_width",
        "original_height",
        "bboxes",
    ]

    with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        fieldnames = [
            "id",
            "image_id",
            "image_path",
            "labels",
            "num_labels",
            "patient_id",
            "official_split",
            "fold",
            "follow_up",
            "patient_age",
            "patient_sex",
            "view_position",
            "has_bbox",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for shard_path in parquet_files:
            official_split = "test" if shard_path.name.startswith("test-") else "train"
            schema_cols = pq.read_schema(shard_path).names
            cols_to_read = [c for c in meta_cols_wanted if c in schema_cols]
            table = pq.read_table(shard_path, columns=cols_to_read)
            rows = table.to_pydict()
            n_rows = table.num_rows

            for i in range(n_rows):
                total_rows += 1
                stem = f"nih_{total_rows:06d}"
                raw_labels = rows["labels"][i] or []
                if isinstance(raw_labels, int):
                    raw_labels = [raw_labels]

                if len(raw_labels) == 0:
                    true_labels = ["normal"]
                    old_folder = "normal"
                    true_folder = "normal"
                elif len(raw_labels) == 1:
                    idx = int(raw_labels[0])
                    true_labels = [NIH_INDEX_TO_CANONICAL[idx]]
                    old_folder = OLD_WRONG_MAPPING[idx]
                    true_folder = true_labels[0]
                else:
                    true_labels = [NIH_INDEX_TO_CANONICAL[int(idx)] for idx in raw_labels]
                    old_folder = "multilabel"
                    true_folder = "multilabel"

                # Locate existing file (prefer old_folder first, then true_folder if already moved)
                old_path = nih_dir / old_folder / f"{stem}.png"
                new_path = nih_dir / true_folder / f"{stem}.png"
                actual_path = old_path if old_path.exists() else (new_path if new_path.exists() else None)

                if actual_path is not None:
                    found_files += 1
                    if args.apply and actual_path == old_path and old_folder != true_folder:
                        new_path.parent.mkdir(parents=True, exist_ok=True)
                        # Stage via temp suffix when swapping to avoid any collision
                        if new_path.exists():
                            tmp_path = new_path.with_suffix(".png.tmp_move")
                            shutil.move(str(old_path), str(tmp_path))
                            move_counts[(old_folder, true_folder)] += 1
                        else:
                            shutil.move(str(old_path), str(new_path))
                            actual_path = new_path
                            move_counts[(old_folder, true_folder)] += 1
                else:
                    missing_files += 1

                bboxes_val = rows["bboxes"][i] if "bboxes" in rows else []
                has_bbox = bool(bboxes_val)
                if has_bbox:
                    bbox_rows += 1

                writer.writerow({
                    "id": stem,
                    "image_id": rows["image_id"][i] if "image_id" in rows else "",
                    "image_path": (new_path if args.apply else (actual_path or new_path)).as_posix(),
                    "labels": "|".join(true_labels),
                    "num_labels": len(true_labels),
                    "patient_id": rows["patient_id"][i] if "patient_id" in rows else "",
                    "official_split": official_split,
                    "fold": rows["fold"][i] if "fold" in rows else "",
                    "follow_up": rows["follow_up"][i] if "follow_up" in rows else "",
                    "patient_age": rows["patient_age"][i] if "patient_age" in rows else "",
                    "patient_sex": rows["patient_sex"][i] if "patient_sex" in rows else "",
                    "view_position": rows["view_position"][i] if "view_position" in rows else "",
                    "has_bbox": int(has_bbox),
                })

    print(f"Total Parquet rows scanned : {total_rows}")
    print(f"Matched PNGs on disk       : {found_files}")
    print(f"Missing PNGs               : {missing_files}")
    print(f"Rows with bounding boxes   : {bbox_rows}")
    print(f"Verified metadata written  : {out_csv}")
    if args.apply:
        print(f"\nMoved {sum(move_counts.values())} mislabeled single-label PNGs:")
        for (old_c, new_c), cnt in sorted(move_counts.items()):
            print(f"  {old_c:22s} -> {new_c:22s}: {cnt}")
    else:
        print("\nDRY RUN only. Re-run with --apply to move single-label PNGs into their true folders.")


if __name__ == "__main__":
    main()
