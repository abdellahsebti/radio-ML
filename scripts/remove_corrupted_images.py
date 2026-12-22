"""Scan image folders and remove corrupted or truncated image files.

Usage (PowerShell):
    python scripts/remove_corrupted_images.py data/processed
    python scripts/remove_corrupted_images.py data/external/nih_full
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image
from tqdm import tqdm

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Find and optionally delete corrupted/truncated images.")
    parser.add_argument("directory", type=str, nargs="?", default="data/processed")
    parser.add_argument("--dry-run", action="store_true", help="Only list bad files without deleting.")
    args = parser.parse_args()

    root = Path(args.directory)
    if not root.exists():
        raise SystemExit(f"Directory not found: {root}")

    files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    bad: list[tuple[Path, str]] = []

    for p in tqdm(files, desc=f"Checking {root}"):
        try:
            with Image.open(p) as im:
                im.load()
        except Exception as exc:
            bad.append((p, str(exc)))
            if not args.dry_run:
                p.unlink()

    print(f"\nScanned {len(files)} images in {root}. Corrupted: {len(bad)}")
    for p, err in bad:
        action = "WOULD DELETE" if args.dry_run else "DELETED"
        print(f"  [{action}] {p} -> {err}")


if __name__ == "__main__":
    main()
