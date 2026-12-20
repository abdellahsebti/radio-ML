"""Clean and classify scraped Telegram radiology posts into usable Chest X-Ray samples.

Three-stage filter:
  1. Remove posts without comments (num_comments == 0).
  2. Reject non-radiograph images via fast computer-vision checks (HSV color saturation,
     dynamic range, aspect ratio) + optional OCR text-density check (EasyOCR or Tesseract).
  3. Extract structured French/English diagnosis text from channel-author comments and
     assign canonical preliminary class labels for review and training.

By default this script is NON-DESTRUCTIVE: it copies kept images to data/cleaned/images/
and logs every rejected item with its exact reason in data/cleaned/rejected_report.csv.
Pass --delete-rejected only after inspecting the report if you want to remove raw files.

Usage examples (WSL):
    # Fast run (comments + visual X-ray filter + label extraction)
    python scripts/clean_and_classify.py

    # Full run WITH OCR check (requires pytesseract + tesseract-ocr OR easyocr)
    python scripts/clean_and_classify.py --use-ocr --ocr-engine tesseract

    # Quick smoke test on first 200 rows
    python scripts/clean_and_classify.py --limit 200
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Diagnosis extraction & canonical pathology mapping (French + English)
# ---------------------------------------------------------------------------

DIAG_FR_RE = re.compile(
    r"(?:diagnostic(?:\s+(?:radiologique|etiologique|final|principal))?|conclusion)\s*[:\-]\s*([^\n🟡✅🔴☑️🟪🟥]+)",
    re.IGNORECASE,
)
DIAG_EN_RE = re.compile(
    r"(?:diagnosis|conclusion)\s*[:\-]\s*([^\n🟡✅🔴☑️🟪🟥]+)",
    re.IGNORECASE,
)

RADIO_CUES = (
    "radiographie", "rx", "thoracique", "chest x-ray", "chest xray", "cxr",
    "hemithorax", "hémithorax", "poumon", "pulmonaire", "pleural", "plèvre",
    "mediastin", "médiastin", "coupole", "opacite", "opacité", "hyperclarte",
    "hyperclarté", "trame vasculaire", "silhouette", "scissure", "lobe",
)

# Order matters: more specific conditions BEFORE broader terms
CANONICAL_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("hydropneumothorax", ("hydropneumothorax", "pyopneumothorax", "hemopneumothorax", "hémopneumothorax")),
    ("pneumothorax", ("pneumothorax", "decollement pleural", "décollement pleural")),
    ("hydatid_cyst", ("kyste hydatique", "hydatid cyst", "grelot", "echinococc", "échinococc")),
    ("tuberculosis", ("tuberculose", "tuberculosis", "miliaire", "caverne tuberculeuse", "sequelles fibro-calcifiees")),
    ("emphysema", ("emphyseme", "emphysème", "emphysema", "bpco", "copd", "distension thoracique")),
    ("abscess", ("abces pulmonaire", "abcès pulmonaire", "lung abscess", "image cavitaire avec niveau")),
    ("atelectasis", ("atelectasie", "atélectasie", "atelectasis", "golden sign", "signe de golden")),
    ("pleural_effusion", ("epanchement pleural", "épanchement pleural", "pleural effusion", "pleuresie", "pleurésie", "hydrothorax")),
    ("cardiomegaly", ("cardiomegalie", "cardiomégalie", "cardiomegaly", "pericardite", "péricardite")),
    ("dextrocardia", ("dextrocardie", "dextrocardia", "situs inversus")),
    ("hernia_chilaiditi", ("chilaiditi", "hernie diaphragmatique", "diaphragmatic hernia")),
    ("scoliosis_deformity", ("scoliose", "scoliosis", "deformation rachidienne", "cyphoscoliose")),
    ("tumor_mass", ("tumeur", "tumor", "cancer", "carcinome", "carcinoma", "neoplasie", "néoplasie", "metastase", "métastase", "lacher de ballons", "masse pulmonaire", "masse mediastinale", "pancoast")),
    ("pneumonia", ("pneumonie", "pneumonia", "pneumopathie", "foyer parenchymateux", "condensation alveolaire", "consolidation", "oap", "oedeme aigu")),
    ("fibrosis_interstitial", ("fibrose", "fibrosis", "syndrome interstitiel", "interstitial", "rayon de miel")),
    ("fracture_trauma", ("fracture", "volet costal", "emphyseme sous cutane", "emphysème sous cutané", "traumatisme")),
    ("normal", ("normale", "normal chest", "sans anomalie", "pas d'anomalie")),
]


def strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def normalize_text(text: str) -> str:
    return strip_accents(text).lower().strip()


def has_radio_cues(text: str) -> bool:
    norm = normalize_text(text)
    return any(strip_accents(cue).lower() in norm for cue in RADIO_CUES)


def extract_diagnosis_fields(author_text: str, all_comments_text: str) -> tuple[str, str, str]:
    """Return (diagnosis_fr, diagnosis_en, canonical_label)."""
    source = author_text.strip() if author_text.strip() else ""
    diag_fr = ""
    diag_en = ""

    if source:
        m_fr = DIAG_FR_RE.search(source)
        if m_fr:
            diag_fr = re.sub(r"\s+", " ", m_fr.group(1)).strip(" :.-#")
        m_en = DIAG_EN_RE.search(source)
        if m_en:
            diag_en = re.sub(r"\s+", " ", m_en.group(1)).strip(" :.-#")

    # Classify primarily from extracted diagnosis, else full author text, else comments
    search_pool = " | ".join(filter(None, [diag_fr, diag_en, source]))
    if not search_pool:
        search_pool = all_comments_text.strip()

    norm_pool = normalize_text(search_pool)
    canonical = "unclassified"
    for label, keywords in CANONICAL_RULES:
        if any(strip_accents(kw).lower() in norm_pool for kw in keywords):
            canonical = label
            break

    # Treat tiny MCQ-only guesses (e.g. "A | C") as unclassified
    if not source and len(all_comments_text.strip()) <= 8:
        canonical = "mcq_only"

    return diag_fr, diag_en, canonical


# ---------------------------------------------------------------------------
# Visual X-ray heuristic detector
# ---------------------------------------------------------------------------

def analyze_image_visual(img_path: Path) -> dict[str, Any]:
    data = np.fromfile(str(img_path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        return {"valid": False, "reason": "corrupted_image"}

    h, w = img.shape[:2]
    aspect = max(w, h) / max(min(w, h), 1)
    if aspect > 2.6:
        return {"valid": False, "reason": f"extreme_aspect_ratio({aspect:.2f})", "width": w, "height": h}

    # HSV saturation check (real X-rays are near-grayscale)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float32)
    mean_sat = float(sat.mean())
    high_sat_ratio = float((sat > 40).mean())

    # Dynamic range / contrast on grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    p5, p95 = np.percentile(gray, [5, 95])
    dyn_range = float(p95 - p5)
    std_gray = float(gray.std())

    # Simple X-ray-ness score in [0, 1]
    sat_score = max(0.0, min(1.0, 1.0 - mean_sat / 40.0))
    contrast_score = max(0.0, min(1.0, dyn_range / 150.0))
    xray_score = round(0.7 * sat_score + 0.3 * contrast_score, 3)

    return {
        "valid": True,
        "width": w,
        "height": h,
        "aspect": round(aspect, 3),
        "mean_sat": round(mean_sat, 2),
        "high_sat_ratio": round(high_sat_ratio, 4),
        "dyn_range": round(dyn_range, 1),
        "std_gray": round(std_gray, 1),
        "xray_score": xray_score,
    }


# ---------------------------------------------------------------------------
# Optional OCR text-density detector (pytesseract or easyocr)
# ---------------------------------------------------------------------------

class OCRChecker:
    def __init__(self, engine: str = "auto") -> None:
        self.engine = None
        self.reader = None

        if engine in ("auto", "tesseract"):
            try:
                import pytesseract  # type: ignore
                _ = pytesseract.get_tesseract_version()
                self._pytesseract = pytesseract
                self.engine = "tesseract"
                print("OCR enabled: Tesseract")
                return
            except Exception:
                if engine == "tesseract":
                    raise SystemExit(
                        "Tesseract not available. Install in WSL with:\n"
                        "  sudo apt install -y tesseract-ocr tesseract-ocr-fra\n"
                        "  pip install pytesseract"
                    )

        if engine in ("auto", "easyocr"):
            try:
                import easyocr  # type: ignore
                self.reader = easyocr.Reader(["fr", "en"], gpu=True)
                self.engine = "easyocr"
                print("OCR enabled: EasyOCR (fr/en)")
                return
            except Exception:
                if engine == "easyocr":
                    raise SystemExit("EasyOCR not available. Install with: pip install easyocr")

        print("OCR skipped: neither Tesseract nor EasyOCR is installed (running visual + text filters only).")

    def count_words(self, img_path: Path) -> tuple[int, str]:
        if self.engine is None:
            return 0, ""

        data = np.fromfile(str(img_path), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            return 0, ""

        # Downscale huge images for faster OCR
        h, w = img.shape[:2]
        max_dim = 1024
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            img = cv2.resize(img, (int(w * scale), int(h * scale)))

        if self.engine == "tesseract":
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            text = self._pytesseract.image_to_string(gray, config="--oem 3 --psm 6")
        else:
            results = self.reader.readtext(img, detail=0)
            text = " ".join(results)

        # Count meaningful words (>= 2 letters) so tiny "L", "R", "1", "2" markers don't trigger rejection
        words = [w for w in re.findall(r"[A-Za-zÀ-ÿ]{2,}", text)]
        snippet = re.sub(r"\s+", " ", text).strip()[:160]
        return len(words), snippet


# ---------------------------------------------------------------------------
# Main cleaning routine
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Clean & classify Telegram radiology dataset.")
    parser.add_argument("--input-csv", type=str, default="data/raw/dataset.csv")
    parser.add_argument("--output-dir", type=str, default="data/cleaned")
    parser.add_argument("--limit", type=int, default=None, help="Only process first N rows (for testing).")
    parser.add_argument("--max-sat", type=float, default=22.0, help="Max mean HSV saturation for grayscale X-ray.")
    parser.add_argument("--max-high-sat-ratio", type=float, default=0.06, help="Max fraction of saturated pixels (S>40).")
    parser.add_argument("--min-dyn-range", type=float, default=55.0, help="Min grayscale P95-P5 contrast.")
    parser.add_argument("--use-ocr", action="store_true", help="Enable OCR text-density rejection.")
    parser.add_argument("--ocr-engine", choices=["auto", "tesseract", "easyocr"], default="auto")
    parser.add_argument("--ocr-max-words", type=int, default=20, help="Reject images with >= this many OCR words.")
    parser.add_argument("--require-radio-cues", action="store_true", help="Also reject if text has zero radiology keywords.")
    parser.add_argument("--delete-rejected", action="store_true", help="DANGER: Delete rejected raw images from disk.")
    args = parser.parse_args()

    input_csv = Path(args.input_csv)
    if not input_csv.exists():
        raise SystemExit(f"Input CSV not found: {input_csv}")

    out_dir = Path(args.output_dir)
    kept_img_dir = out_dir / "images"
    kept_img_dir.mkdir(parents=True, exist_ok=True)

    ocr = OCRChecker(args.ocr_engine) if args.use_ocr else None

    with open(input_csv, "r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if args.limit:
        rows = rows[: args.limit]

    kept_records: list[dict[str, Any]] = []
    rejected_records: list[dict[str, Any]] = []
    reason_counts: Counter[str] = Counter()
    label_counts: Counter[str] = Counter()

    for row in tqdm(rows, desc="Cleaning & classifying"):
        msg_id = row.get("msg_id", "")
        raw_img_rel = row.get("image_path") or ""
        img_path = Path(raw_img_rel)
        num_comments = int(row.get("num_comments") or 0)
        caption = (row.get("caption") or "").strip()
        author_text = (row.get("author_diagnosis_text") or "").strip()
        all_comments_text = (row.get("all_comments_text") or "").strip()

        reject_reason = None
        visual: dict[str, Any] = {}
        ocr_words = 0
        ocr_snippet = ""

        # Stage 1: Remove posts with NO comments
        if num_comments <= 0 or not (author_text or all_comments_text):
            reject_reason = "no_comments"
        elif not img_path.exists():
            reject_reason = "missing_image"
        else:
            # Stage 2a: Visual X-ray checks
            visual = analyze_image_visual(img_path)
            if not visual.get("valid"):
                reject_reason = visual.get("reason", "invalid_image")
            elif visual["mean_sat"] > args.max_sat or visual["high_sat_ratio"] > args.max_high_sat_ratio:
                reject_reason = "non_radio_color"
            elif visual["dyn_range"] < args.min_dyn_range:
                reject_reason = "low_contrast_slide"
            elif args.require_radio_cues and not has_radio_cues(" ".join([caption, author_text, all_comments_text])):
                reject_reason = "no_radio_keywords"

            # Stage 2b: Optional OCR text-density filter
            if reject_reason is None and ocr is not None and ocr.engine is not None:
                ocr_words, ocr_snippet = ocr.count_words(img_path)
                if ocr_words >= args.ocr_max_words:
                    reject_reason = "too_much_ocr_text"

        if reject_reason is not None:
            reason_counts[reject_reason] += 1
            rejected_records.append({
                "msg_id": msg_id,
                "image_path": raw_img_rel,
                "reason": reject_reason,
                "num_comments": num_comments,
                "mean_sat": visual.get("mean_sat", ""),
                "high_sat_ratio": visual.get("high_sat_ratio", ""),
                "ocr_words": ocr_words,
                "ocr_snippet": ocr_snippet,
                "author_preview": author_text[:120],
            })
            if args.delete_rejected and img_path.exists():
                img_path.unlink()
            continue

        # Stage 3: Extract diagnosis and assign canonical class
        diag_fr, diag_en, canonical_label = extract_diagnosis_fields(author_text, all_comments_text)
        label_counts[canonical_label] += 1

        dest_img = kept_img_dir / img_path.name
        if not dest_img.exists():
            shutil.copy2(img_path, dest_img)

        kept_records.append({
            "msg_id": msg_id,
            "date": row.get("date", ""),
            "image_path": dest_img.as_posix(),
            "canonical_label": canonical_label,
            "has_author_diagnosis": bool(author_text),
            "diagnosis_fr": diag_fr,
            "diagnosis_en": diag_en,
            "num_comments": num_comments,
            "xray_score": visual.get("xray_score", ""),
            "mean_sat": visual.get("mean_sat", ""),
            "ocr_words": ocr_words,
            "caption": caption,
            "author_diagnosis_text": author_text,
            "all_comments_text": all_comments_text,
        })

    # Write outputs
    clean_csv = out_dir / "clean_dataset.csv"
    clean_jsonl = out_dir / "clean_dataset.jsonl"
    rejected_csv = out_dir / "rejected_report.csv"
    summary_csv = out_dir / "class_summary.csv"

    if kept_records:
        with open(clean_csv, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(kept_records[0].keys()))
            writer.writeheader()
            writer.writerows(kept_records)

        with open(clean_jsonl, "w", encoding="utf-8") as f:
            for rec in kept_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if rejected_records:
        with open(rejected_csv, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rejected_records[0].keys()))
            writer.writeheader()
            writer.writerows(rejected_records)

    with open(summary_csv, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["canonical_label", "count"])
        for label, count in label_counts.most_common():
            writer.writerow([label, count])

    # Print summary
    print("\n================ CLEANING SUMMARY ================")
    print(f"Total rows scanned : {len(rows)}")
    print(f"Kept Chest X-rays  : {len(kept_records)}")
    print(f"Rejected           : {len(rejected_records)}")
    print("\nRejection breakdown:")
    for reason, count in reason_counts.most_common():
        print(f"  - {reason:22s}: {count}")

    print("\nPreliminary class distribution (kept):")
    for label, count in label_counts.most_common():
        print(f"  - {label:22s}: {count}")

    print(f"\nOutputs saved to: {out_dir}/")
    print(f"  - {clean_csv}")
    print(f"  - {rejected_csv}")
    print(f"  - {summary_csv}")
    if not args.delete_rejected:
        print("\nNote: Original files in data/raw/images/ were NOT deleted (safe mode).")
        print("Inspect rejected_report.csv first, then re-run with --delete-rejected if you want to purge raw files.")


if __name__ == "__main__":
    main()
