"""Split class-organized Chest X-Ray image folders into stratified train/val/test sets.

Expected source structure:
    data/raw/
      NORMAL/
        img1.jpeg
        ...
      PNEUMONIA/
        img2.jpeg
        ...

If the raw directory already contains train/val/test subfolders (e.g., Kaggle chest_xray),
pass --copy-existing to copy them straight into data/processed/.
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTS


def copy_existing_splits(source: Path, dest: Path) -> None:
    for split in ("train", "val", "test"):
        split_src = source / split
        if not split_src.is_dir():
            continue
        split_dst = dest / split
        print(f"Copying split '{split}': {split_src} -> {split_dst}")
        shutil.copytree(split_src, split_dst, dirs_exist_ok=True)
    print("Done copying existing splits.")


def split_dataset(source: Path, dest: Path, val_ratio: float, test_ratio: float, seed: int) -> None:
    if val_ratio + test_ratio >= 1.0:
        raise ValueError("val_ratio + test_ratio must be < 1.0")

    class_dirs = sorted(d for d in source.iterdir() if d.is_dir() and d.name not in {"train", "val", "test"})
    if not class_dirs:
        raise SystemExit(
            f"No class folders found in {source}.\n"
            "Expected subfolders like data/raw/NORMAL and data/raw/PNEUMONIA."
        )

    rng = random.Random(seed)
    summary: dict[str, dict[str, int]] = {"train": {}, "val": {}, "test": {}}

    for class_dir in class_dirs:
        images = sorted(p for p in class_dir.rglob("*") if is_image(p))
        if not images:
            print(f"Warning: no images found in {class_dir}")
            continue

        rng.shuffle(images)
        n_total = len(images)
        n_test = int(round(n_total * test_ratio))
        n_val = int(round(n_total * val_ratio))

        splits = {
            "test": images[:n_test],
            "val": images[n_test : n_test + n_val],
            "train": images[n_test + n_val :],
        }

        for split_name, files in splits.items():
            out_dir = dest / split_name / class_dir.name
            out_dir.mkdir(parents=True, exist_ok=True)
            for src_file in files:
                target = out_dir / src_file.name
                if not target.exists():
                    shutil.copy2(src_file, target)
            summary[split_name][class_dir.name] = len(files)

    print("\nDataset split complete:")
    for split_name in ("train", "val", "test"):
        total = sum(summary[split_name].values())
        print(f"  {split_name:5s}: {total:6d} images | {summary[split_name]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare stratified train/val/test folders.")
    parser.add_argument("--source", type=str, default="data/raw")
    parser.add_argument("--dest", type=str, default="data/processed")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--copy-existing", action="store_true", help="Copy existing train/val/test subfolders.")
    args = parser.parse_args()

    source = Path(args.source)
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)

    if args.copy_existing or (source / "train").is_dir():
        copy_existing_splits(source, dest)
    else:
        split_dataset(source, dest, args.val_ratio, args.test_ratio, args.seed)


if __name__ == "__main__":
    main()
