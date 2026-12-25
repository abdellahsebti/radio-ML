"""Build a multi-label Chest X-Ray manifest unlocking all 20,796 NIH multi-label images.

Reads:
  - data/external/nih_full/nih_metadata.csv (single-label + multi-label NIH rows)
  - data/cleaned/clean_dataset.csv          (Telegram Dr. Houri labeled cases)
  - data/external/kaggle_pneumonia/         (optional, deduplicated)
  - data/external/kaggle_tb/                (optional)

Writes:
  - data/multilabel/multilabel_manifest.csv (id, split, source, image_path, labels)
  - data/multilabel/classes.json            (sorted canonical class names)

Usage (PowerShell):
    python scripts/build_multilabel_manifest.py
    python scripts/build_multilabel_manifest.py --min-class-count 50 --max-normal 5000
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
EXCLUDED_TELEGRAM_LABELS = {"unclassified", "mcq_only", ""}


def is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTS


def parse_nih_labels(raw: str) -> list[str]:
    text = (raw or "").strip()
    if not text or text.lower() in {"no finding", "normal", "[]"}:
        return ["normal"]
    parts = [p.strip().lower() for p in text.replace(",", "|").replace(";", "|").split("|")]
    cleaned = [p for p in parts if p]
    return sorted(set(cleaned)) if cleaned else ["normal"]


def collect_nih_metadata(meta_csv: Path, max_normal: int, rng: random.Random) -> list[dict[str, object]]:
    if not meta_csv.exists():
        print(f"Note: NIH metadata CSV not found at {meta_csv} (skipping).")
        return []

    non_normal: list[dict[str, object]] = []
    normal_only: list[dict[str, object]] = []
    missing = 0

    with open(meta_csv, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            raw_path = (row.get("image_path") or "").strip()
            img_path = Path(raw_path)
            if not img_path.exists():
                missing += 1
                continue
            labels = parse_nih_labels(row.get("labels") or "")
            rec: dict[str, object] = {
                "id": f"nih_{row.get('id', img_path.stem)}",
                "source": "nih_full",
                "image_path": img_path.as_posix(),
                "labels": labels,
                "patient_id": (row.get("patient_id") or "").strip(),
                "official_split": (row.get("official_split") or "").strip().lower(),
            }
            if labels == ["normal"]:
                normal_only.append(rec)
            else:
                non_normal.append(rec)

    rng.shuffle(normal_only)
    kept_normal = normal_only[:max_normal] if max_normal > 0 else normal_only
    total_ml = sum(1 for r in non_normal if len(r["labels"]) > 1)  # type: ignore[arg-type]
    print(
        f"Collected NIH metadata: {len(non_normal)} pathology ({total_ml} multi-label) "
        f"+ {len(kept_normal)} normal (capped from {len(normal_only)}, missing files: {missing})."
    )
    return non_normal + kept_normal


def collect_telegram(clean_csv: Path) -> list[dict[str, object]]:
    if not clean_csv.exists():
        print(f"Note: Telegram cleaned CSV not found at {clean_csv} (skipping).")
        return []
    records: list[dict[str, object]] = []
    with open(clean_csv, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            label = (row.get("canonical_label") or "").strip().lower()
            img_path = Path(row.get("image_path") or "")
            if label in EXCLUDED_TELEGRAM_LABELS or not img_path.exists():
                continue
            records.append({
                "id": f"tg_{row.get('msg_id', img_path.stem)}",
                "source": "telegram_drhouri",
                "image_path": img_path.as_posix(),
                "labels": [label],
            })
    print(f"Collected {len(records)} Telegram sample(s).")
    return records


def collect_kaggle_pneumonia(root: Path, max_normal: int, rng: random.Random) -> list[dict[str, object]]:
    if not root.exists():
        return []
    pneu: list[dict[str, object]] = []
    norm: list[dict[str, object]] = []
    seen: set[str] = set()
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
        if key in seen:
            continue
        seen.add(key)
        rec: dict[str, object] = {
            "id": f"kp_{p.stem}",
            "source": "kaggle_pneumonia",
            "image_path": p.as_posix(),
            "labels": [label],
        }
        (norm if label == "normal" else pneu).append(rec)
    rng.shuffle(norm)
    kept_norm = norm[:max_normal] if max_normal > 0 else norm
    print(f"Collected Kaggle Pneumonia: {len(pneu)} pneumonia + {len(kept_norm)} normal.")
    return pneu + kept_norm


def collect_kaggle_tb(root: Path, max_normal: int, rng: random.Random) -> list[dict[str, object]]:
    if not root.exists():
        return []
    tb: list[dict[str, object]] = []
    norm: list[dict[str, object]] = []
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
        rec: dict[str, object] = {
            "id": f"tb_{p.stem}",
            "source": "kaggle_tb",
            "image_path": p.as_posix(),
            "labels": [label],
        }
        (norm if label == "normal" else tb).append(rec)
    rng.shuffle(norm)
    kept_norm = norm[:max_normal] if max_normal > 0 else norm
    print(f"Collected Kaggle TB: {len(tb)} tb + {len(kept_norm)} normal.")
    return tb + kept_norm


def main() -> None:
    parser = argparse.ArgumentParser(description="Build multi-label manifest (including NIH multi-label rows).")
    parser.add_argument("--nih-meta", type=str, default="data/external/nih_full/nih_metadata_verified.csv")
    parser.add_argument("--telegram-csv", type=str, default="data/cleaned/clean_dataset.csv")
    parser.add_argument("--external-dir", type=str, default="data/external")
    parser.add_argument("--out-dir", type=str, default="data/multilabel")
    parser.add_argument("--min-class-count", type=int, default=50)
    parser.add_argument("--max-normal", type=int, default=20000, help="Max normal-only NIH images (0 = no cap). Keeps more healthy lungs.")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    ext_root = Path(args.external_dir)

    records: list[dict[str, object]] = []
    records.extend(collect_telegram(Path(args.telegram_csv)))
    records.extend(collect_nih_metadata(Path(args.nih_meta), args.max_normal, rng))
    records.extend(collect_kaggle_pneumonia(ext_root / "kaggle_pneumonia", min(args.max_normal, 1500) if args.max_normal > 0 else 0, rng))
    records.extend(collect_kaggle_tb(ext_root / "kaggle_tb", min(args.max_normal, 1500) if args.max_normal > 0 else 0, rng))

    if not records:
        raise SystemExit("No records collected. Verify data/external/nih_full/nih_metadata_verified.csv exists.")

    raw_label_counts: Counter[str] = Counter()
    for r in records:
        for lbl in r["labels"]:  # type: ignore[union-attr]
            raw_label_counts[lbl] += 1

    valid_classes = sorted(lbl for lbl, cnt in raw_label_counts.items() if cnt >= args.min_class_count)
    dropped = {lbl: cnt for lbl, cnt in raw_label_counts.items() if cnt < args.min_class_count}
    if dropped:
        print(f"Dropping rare labels (< {args.min_class_count}): {dropped}")

    valid_set = set(valid_classes)
    filtered: list[dict[str, object]] = []
    for r in records:
        kept_labels = [lbl for lbl in r["labels"] if lbl in valid_set]  # type: ignore[union-attr]
        if not kept_labels:
            continue
        r["labels"] = kept_labels
        filtered.append(r)

    # Patient-grouped splitting for NIH (zero patient leakage across train/val/test)
    nih_train_pids = sorted({
        str(r.get("patient_id", ""))
        for r in filtered
        if r.get("source") == "nih_full" and r.get("official_split") != "test" and r.get("patient_id")
    })
    rng.shuffle(nih_train_pids)
    n_nih_val_pids = int(round(len(nih_train_pids) * args.val_ratio))
    nih_val_pid_set = set(nih_train_pids[:n_nih_val_pids])

    non_nih = [r for r in filtered if r.get("source") != "nih_full"]
    rng.shuffle(non_nih)
    n_nn = len(non_nih)
    n_nn_test = int(round(n_nn * args.test_ratio))
    n_nn_val = int(round(n_nn * args.val_ratio))
    non_nih_split_map: dict[int, str] = {}
    for i, r in enumerate(non_nih):
        non_nih_split_map[id(r)] = "test" if i < n_nn_test else ("val" if i < n_nn_test + n_nn_val else "train")

    assigned: list[tuple[str, dict[str, object]]] = []
    for r in filtered:
        if r.get("source") == "nih_full":
            if r.get("official_split") == "test":
                split = "test"
            elif str(r.get("patient_id", "")) in nih_val_pid_set:
                split = "val"
            else:
                split = "train"
        else:
            split = non_nih_split_map[id(r)]
        assigned.append((split, r))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "multilabel_manifest.csv"
    classes_path = out_dir / "classes.json"

    split_counts: Counter[str] = Counter()
    class_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    multi_label_count = 0

    with open(manifest_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "split", "source", "image_path", "labels"])
        writer.writeheader()
        for split, r in assigned:
            labels: list[str] = r["labels"]  # type: ignore[assignment]
            if len(labels) > 1:
                multi_label_count += 1
            split_counts[split] += 1
            source_counts[str(r["source"])] += 1
            for lbl in labels:
                class_counts[lbl] += 1
            writer.writerow({
                "id": r["id"],
                "split": split,
                "source": r["source"],
                "image_path": r["image_path"],
                "labels": "|".join(labels),
            })

    with open(classes_path, "w", encoding="utf-8") as f:
        json.dump(valid_classes, f, indent=2)

    print("\n================ MULTI-LABEL MANIFEST SUMMARY ================")
    print(f"Total rows written   : {len(filtered)} ({multi_label_count} multi-label rows)")
    print(f"Classes ({len(valid_classes)})        : {valid_classes}")
    print(f"Splits               : {dict(split_counts)}")
    print(f"By source            : {dict(source_counts.most_common())}")
    print("Positive counts per class:")
    for lbl in valid_classes:
        print(f"  - {lbl:22s}: {class_counts[lbl]}")
    print(f"Saved manifest -> {manifest_path}")
    print(f"Saved classes  -> {classes_path}")


if __name__ == "__main__":
    main()
