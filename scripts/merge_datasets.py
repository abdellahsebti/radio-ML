"""Merge cleaned Telegram X-rays with external public Chest X-ray datasets.

Creates a provenance-tagged manifest (data/merged/merged_manifest.csv) so every image
keeps its source label (telegram_drhouri, kaggle_pneumonia, kaggle_tb, nih_sample),
then builds stratified train/val/test ImageFolder splits ready for src.train.

Usage examples (WSL):
    # Merge Telegram cleaned set + whatever exists in data/external/
    python scripts/merge_datasets.py --min-class-count 20 --max-per-class 1000

    # Telegram-only split (for clean domain baseline / paper ablation!)
    python scripts/merge_datasets.py --telegram-only --output-dir data/processed_telegram --min-class-count 15
"""

from __future__ import annotations

import argparse
import csv
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from tqdm import tqdm

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
EXCLUDED_TELEGRAM_LABELS = {"unclassified", "mcq_only", ""}


def is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTS


def collect_telegram(clean_csv: Path) -> list[dict[str, str]]:
    if not clean_csv.exists():
        print(f"Note: Telegram cleaned CSV not found yet at {clean_csv} (skipping).")
        return []

    records: list[dict[str, str]] = []
    with open(clean_csv, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            label = (row.get("canonical_label") or "").strip().lower()
            img_path = Path(row.get("image_path") or "")
            if label in EXCLUDED_TELEGRAM_LABELS or not img_path.exists():
                continue
            records.append({
                "src_path": img_path.as_posix(),
                "label": label,
                "source": "telegram_drhouri",
                "id": f"tg_{row.get('msg_id', '')}",
            })
    print(f"Collected {len(records)} labeled sample(s) from Telegram ({clean_csv}).")
    return records


def collect_kaggle_pneumonia(root: Path) -> list[dict[str, str]]:
    if not root.exists():
        return []
    # Avoid duplicate nested __MACOSX / chest_xray copies
    records: list[dict[str, str]] = []
    seen_names: set[str] = set()
    for p in root.rglob("*"):
        if not is_image(p) or "__MACOSX" in p.parts:
            continue
        parent = p.parent.name.upper()
        if parent == "NORMAL":
            label = "normal"
        elif parent == "PNEUMONIA":
            label = "pneumonia"
        else:
            continue
        key = f"{label}/{p.name}"
        if key in seen_names:
            continue
        seen_names.add(key)
        records.append({
            "src_path": p.as_posix(),
            "label": label,
            "source": "kaggle_pneumonia",
            "id": f"kp_{p.stem}",
        })
    print(f"Collected {len(records)} sample(s) from Kaggle Pneumonia.")
    return records


def collect_kaggle_tb(root: Path) -> list[dict[str, str]]:
    if not root.exists():
        return []
    records: list[dict[str, str]] = []
    for p in root.rglob("*"):
        if not is_image(p) or "__MACOSX" in p.parts:
            continue
        parent = p.parent.name.lower()
        if "normal" in parent:
            label = "normal"
        elif "tuberculosis" in parent or parent == "tb":
            label = "tuberculosis"
        else:
            continue
        records.append({
            "src_path": p.as_posix(),
            "label": label,
            "source": "kaggle_tb",
            "id": f"tb_{p.stem}",
        })
    print(f"Collected {len(records)} sample(s) from Kaggle TB.")
    return records


def collect_nih_dir(root: Path, source_name: str = "nih_sample") -> list[dict[str, str]]:
    if not root.exists():
        return []
    records: list[dict[str, str]] = []
    for cls_dir in sorted(d for d in root.iterdir() if d.is_dir()):
        label = cls_dir.name.lower()
        if label == "multilabel":
            continue
        for p in sorted(cls_dir.iterdir()):
            if not is_image(p):
                continue
            records.append({
                "src_path": p.as_posix(),
                "label": label,
                "source": source_name,
                "id": f"nih_{p.stem}",
            })
    print(f"Collected {len(records)} sample(s) from {source_name} ({root}).")
    return records


def collect_shenzhen_montgomery(root: Path) -> list[dict[str, str]]:
    """Collect Shenzhen (CHNCXR_*) and Montgomery (MCUCXR_*) TB/normal images without duplicates."""
    if not root.exists():
        return []
    img_dir = root / "images" / "images"
    if not img_dir.is_dir():
        img_dir = root / "images"
    if not img_dir.is_dir():
        return []

    records: list[dict[str, str]] = []
    for p in sorted(img_dir.iterdir()):
        if not is_image(p):
            continue
        stem = p.stem
        if stem.startswith("CHNCXR_"):
            source = "shenzhen"
        elif stem.startswith("MCUCXR_"):
            source = "montgomery"
        else:
            continue
        # Filename suffix _0 = normal, _1 = tuberculosis
        if stem.endswith("_0"):
            label = "normal"
        elif stem.endswith("_1"):
            label = "tuberculosis"
        else:
            continue
        records.append({
            "src_path": p.as_posix(),
            "label": label,
            "source": source,
            "id": f"{source}_{stem}",
        })
    print(f"Collected {len(records)} sample(s) from Shenzhen + Montgomery ({img_dir}).")
    return records


def collect_tbx11k(root: Path) -> list[dict[str, str]]:
    """Collect TBX11K health (normal) and tb (tuberculosis) only; skips extra/ to avoid MC+Shenzhen duplicates."""
    if not root.exists():
        return []
    imgs_root = root / "TBX11K" / "imgs"
    if not imgs_root.is_dir():
        imgs_root = root / "imgs"
    if not imgs_root.is_dir():
        return []

    records: list[dict[str, str]] = []
    for folder, label in (("health", "normal"), ("tb", "tuberculosis")):
        sub = imgs_root / folder
        if not sub.is_dir():
            continue
        for p in sorted(sub.iterdir()):
            if not is_image(p):
                continue
            records.append({
                "src_path": p.as_posix(),
                "label": label,
                "source": "tbx11k",
                "id": f"tbx11k_{p.stem}",
            })
    print(f"Collected {len(records)} sample(s) from TBX11K ({imgs_root}, skipped extra/ to avoid duplicates).")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge Telegram + external CXR datasets into train/val/test.")
    parser.add_argument("--telegram-csv", type=str, default="data/cleaned/clean_dataset.csv")
    parser.add_argument("--external-dir", type=str, default="data/external")
    parser.add_argument("--output-dir", type=str, default="data/processed")
    parser.add_argument("--manifest-path", type=str, default="data/merged/merged_manifest.csv")
    parser.add_argument("--telegram-only", action="store_true")
    parser.add_argument("--min-class-count", type=int, default=20, help="Drop classes with fewer than N images.")
    parser.add_argument("--max-per-class", type=int, default=1000, help="Cap huge classes (keeps Telegram first!).")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clean-output", action="store_true", help="Remove existing output-dir before writing splits.")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    all_records = collect_telegram(Path(args.telegram_csv))
    if not args.telegram_only:
        ext_root = Path(args.external_dir)
        all_records.extend(collect_kaggle_pneumonia(ext_root / "kaggle_pneumonia"))
        all_records.extend(collect_kaggle_tb(ext_root / "kaggle_tb"))
        all_records.extend(collect_shenzhen_montgomery(ext_root / "shenzhen_montgomery"))
        all_records.extend(collect_tbx11k(ext_root / "tbx11k"))
        if (ext_root / "nih_full").is_dir():
            all_records.extend(collect_nih_dir(ext_root / "nih_full", source_name="nih_full"))
        else:
            all_records.extend(collect_nih_dir(ext_root / "nih_sample", source_name="nih_sample"))

    if not all_records:
        raise SystemExit("No labeled records found to merge.")

    # Group by class, keeping ALL Telegram samples first before capping external samples
    by_class: dict[str, list[dict[str, str]]] = defaultdict(list)
    for rec in all_records:
        by_class[rec["label"]].append(rec)

    selected: list[dict[str, str]] = []
    manifest_rows: list[dict[str, str]] = []
    source_counts: Counter[str] = Counter()
    class_counts: Counter[str] = Counter()

    out_dir = Path(args.output_dir)
    if args.clean_output and out_dir.exists():
        shutil.rmtree(out_dir)

    for label, items in sorted(by_class.items()):
        if len(items) < args.min_class_count:
            print(f"Skipping rare class '{label}' ({len(items)} < {args.min_class_count})")
            continue

        tg_items = [x for x in items if x["source"] == "telegram_drhouri"]
        ext_items = [x for x in items if x["source"] != "telegram_drhouri"]
        rng.shuffle(tg_items)
        rng.shuffle(ext_items)

        capped = (tg_items + ext_items)[: args.max_per_class] if args.max_per_class else (tg_items + ext_items)
        rng.shuffle(capped)

        n_total = len(capped)
        n_test = max(1, int(round(n_total * args.test_ratio)))
        n_val = max(1, int(round(n_total * args.val_ratio)))

        for i, rec in enumerate(capped):
            if i < n_test:
                split = "test"
            elif i < n_test + n_val:
                split = "val"
            else:
                split = "train"
            rec_out = dict(rec)
            rec_out["split"] = split
            selected.append(rec_out)
            source_counts[rec["source"]] += 1
            class_counts[label] += 1

    # Copy into ImageFolder layout
    for rec in tqdm(selected, desc=f"Writing splits -> {out_dir}"):
        src = Path(rec["src_path"])
        dest_dir = out_dir / rec["split"] / rec["label"]
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_name = f"{rec['source']}_{src.name}"
        dest = dest_dir / dest_name
        if not dest.exists():
            shutil.copy2(src, dest)
        row = dict(rec)
        row["dest_path"] = dest.as_posix()
        manifest_rows.append(row)

    manifest_path = Path(args.manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "split", "label", "source", "src_path", "dest_path"])
        writer.writeheader()
        writer.writerows(manifest_rows)

    print("\n================ MERGE SUMMARY ================")
    print(f"Total images written: {len(manifest_rows)}")
    print("By source:")
    for src, cnt in source_counts.most_common():
        print(f"  - {src:22s}: {cnt}")
    print("By class:")
    for cls, cnt in class_counts.most_common():
        print(f"  - {cls:22s}: {cnt}")
    print(f"Manifest saved to: {manifest_path}")
    print(f"Training folder  : {out_dir}")


if __name__ == "__main__":
    main()
