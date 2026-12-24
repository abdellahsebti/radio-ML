# Radio AI — Project Progress Log

**Last updated:** 2026-12-23  
**Workspace:** `C:\Users\Abdellah sebti\Desktop\radio ai`  
**Hardware:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM, CUDA 13.3 driver; PyTorch CUDA `cu126` in `.venv-win`)  
**Current status:** **Option 2 Multi-Label `DenseNet121` (`320×320`, fixed NIH labels) COMPLETED & EVALUATED** on **`9,660` held-out test images** (`models/best_model_multilabel.pt`, `28.51 MB`, Epoch 11): **`Macro ROC-AUC = 0.8706`**, **`Tuned Macro-F1 = 0.4922`**, **`Micro-F1 = 0.5116`**, **`Macro Recall = 0.5601`** (`nih_full` `N=8,499`: **`0.8170`** macro-AUC; `telegram_drhouri` `N=110`: `0.7353`; `kaggle_pneumonia`: `0.9902`; `kaggle_tb`: `0.9960`). Critical NIH label-swap bug fixed (`25,655` PNGs moved, `112,120 / 112,120` matched, `0` missing, `880` bbox rows). Next: Grad-CAM bbox quantitative eval (`BBox_List_2017.csv`), optional `Shenzhen+Montgomery`/`TBX11K` re-merge, and final B&W IEEE PDF rebuild.

---

## 1. Completed Milestones

- **Project scaffold & serving stack:** Created modular PyTorch pipeline (`src/dataset.py`, `src/model.py`, `src/gradcam.py`, `src/train.py`, `src/evaluate.py`), FastAPI service (`api/main.py` with `/health`, `/predict`, optional base64 Grad-CAM overlays), and declarative config (`config/config.yaml`).
- **Telegram ingestion (`@radiographiethoraciquedrhouri`):** Scraped **5,002** raw images alongside captions and comment threads (`data/raw/dataset.csv`, ~2.6 MB; `data/raw/dataset.jsonl`, ~3.1 MB), preserving `is_channel_author` attribution for Dr. Houri's bilingual French/English diagnoses.
- **Cleaning & preliminary classification (`scripts/clean_and_classify.py`):** Filtered out 0-comment posts and non-radiograph quiz/infographic cards using HSV color saturation, contrast checks, and optional OCR text-density filtering (`tesseract`), retaining **1,012** cleaned chest X-rays (`data/cleaned/images/`, `clean_dataset.csv`, `rejected_report.csv`, `class_summary.csv`).
- **Telegram-only baseline (`data/processed_telegram/`, 11 classes):**
  - Split: **459** train / **99** val / **99** test (**657** images).
  - Model: `DenseNet121` (ImageNet pretrained, inverse-frequency weighted `CrossEntropyLoss`, `AdamW`, cosine LR).
  - Saved backup checkpoint: `models/best_model_telegram_only.pt` (28.46 MB, epoch 14).
  - Best validation metrics: Epoch 14 `val auc = 0.8207`, `val loss = 1.8554`, `val acc = 48.48%`, `val f1 = 0.4215` (peak `val acc = 52.53%`, `val f1 = 0.4638` at epoch 19; train hit `91.29%` acc / `0.3530` loss — textbook small-data overfitting).
  - Held-out test metrics (**99 images**):
    - **Accuracy:** `58.59%`
    - **Macro-F1:** `0.5061` | **Weighted-F1:** `0.5733`
    - **Macro OvR ROC-AUC:** **`0.8744`**
    - Strongest classes: `emphysema` (`F1 = 0.8750`, n=9), `atelectasis` (`0.8571`, n=8), `hernia_chilaiditi` (`0.7692`, n=6), `hydatid_cyst` (`0.6500`, n=19), `pleural_effusion` (`0.6250`, n=14), `pneumothorax` (`0.6250`, n=7), `tuberculosis` (`0.5926`, n=14).
    - Weakest classes (data-starved): `normal` (`0.0000`, n=2), `pneumonia` (`0.0000`, n=6), `tumor_mass` (`0.2400`, n=11), `cardiomegaly` (`0.3333`, n=3).
- **External dataset expansion:**
  - **NIH ChestX-ray14 (`timm/nih-chest-xray-14`):** Downloaded all **42 / 42 Parquet shards (20.15 GB)** via `scripts/download_full_nih.py` (`huggingface_hub.snapshot_download`) and extracted all **112,120** PNG images (`91,324` single-label + `20,796` in `data/external/nih_full/multilabel/`). Fixed empty label list `[]` → `normal`.
  - **Kaggle Pneumonia (`paultimothymooney/chest-xray-pneumonia`):** Downloaded into `data/external/kaggle_pneumonia/` (**5,856** unique images after deduplicating nested `chest_xray/` copies in `merge_datasets.py`).
  - **Kaggle TB (`tawsifurrahman/tuberculosis-tb-chest-xray-dataset`):** Downloaded into `data/external/kaggle_tb/` (**4,200** images: Normal + Tuberculosis).
- **Unbalanced 21-class multi-source run (`data/processed/`, completed):**
  - Model: `DenseNet121` (`dropout=0.3`, `img_size=224`), raw inverse-frequency weights (pre-patch), 20 epochs.
  - Checkpoint audit (`best_model-report.txt`): `27.2 MB`, `728` tensors, **`7,096,014` parameters**, **ISSUES (0)** — safe imports only (`OrderedDict`, `_rebuild_tensor_v2`, `FloatStorage`, `LongStorage`). Harmless alias: `gradcam_layer.weight` (`[32, 128, 3, 3]`, `36,864` params) saved alongside `denseblock4.denselayer16.conv2.weight`.
  - Final saved checkpoint (**Epoch 20**): `val loss = 1.7210`, `val acc = 41.01%`, `val f1 = 0.2808`, `val auc = None` *(improved over Epoch 14 peek: `val loss = 1.7295`, `val f1 = 0.2770`, `val acc = 41.85%`)*.
  - `src/evaluate.py` bug fix: `data/processed/test/` contains `scoliosis_deformity` (1 sample, absent from `train/`), which shifted alphabetical indices for `tuberculosis` and `tumor_mass`. Patched `src/evaluate.py` to align test folders to `ckpt["class_names"]` by name, skip test-only classes with a warning, and scale confusion matrix layout for 21 classes.
  - Confusion matrix findings (`outputs/confusion_matrix.png`):
    - **Extreme `normal` bleed:** `3,943` correct out of `~9,819` (~40% recall); aggressive unsmoothed weights pushed thousands of `normal` X-rays into NIH pathologies (`consolidation`: 1,194, `atelectasis`: 947, `emphysema`: 748, `fibrosis_interstitial`: 603, `cardiomegaly`: 506, `tumor_mass`: 387, `hernia_chilaiditi`: 361, `edema`: 341).
    - **Source-confounding signal:** Strong recall on Kaggle/Telegram-dominated classes — `tuberculosis` (`113/119`, ~95%), `pneumonia` (`643/756`, ~85%), `hydatid_cyst` (`14/19`, ~74%; errors confined to Telegram-heavy `tuberculosis`: 3, `fracture_trauma`: 1, `tumor_mass`: 1) — compared to heavy within-NIH overlap (`consolidation`: 345 correct vs. 337 `normal`, 131 `atelectasis`; `pleural_effusion`: 34 correct vs. 43 `consolidation`).
    - **Zero-recall tail classes:** `abscess` (0/1), `dextrocardia` (0/1), `fracture_trauma` (0/2); `hydropneumothorax` (1/2).
- **Option 1 — Balanced 17-class run (`data/processed/`, completed):**
  - Split: capped at `3,000`/class, dropped `< 50`-sample tail classes (`4,306` held-out test images; `450` per capped class).
  - Model: `DenseNet121` (`models/best_model_balanced_17cls.pt`, `28.51 MB`), smoothed inverse-sqrt class weights `[0.5, 5.0]`, early stopping triggered at Epoch 19 (`train acc = 75.17%`, `train loss = 0.7036`).
  - Best validation checkpoint (**Epoch 13**): `val loss = 1.8983`, `val acc = 44.59%`, `val f1 = 0.4376`, `val auc = None` (`+0.1568` val Macro-F1 over unbalanced 21-class `0.2808`).
  - Held-out test metrics (**4,306 images, 17 classes**):
    - **Accuracy:** `44.47%` | **Weighted-F1:** `0.4429` | **Macro-F1:** **`0.4435`** (`P = 0.4291`, `R = 0.4788`)
    - **Macro OvR ROC-AUC:** **`0.8640`**
    - Strongest classes: `pneumonia` (`F1 = 0.9150`, n=450), `tuberculosis` (`0.9127`, n=119), `pneumothorax` (`0.6275`, n=23), `hydatid_cyst` (`0.5556`, n=19), `tumor_mass` (`0.5271`, n=450), `cardiomegaly` (`0.5242`, n=167), `edema` (`0.5007`, n=321).
    - Weakest (overlapping NIH) classes: `pleural_thickening` (`0.0921`, n=48), `pleural_effusion` (`0.1937`, n=211), `consolidation` (`0.2234`, n=450), `fibrosis_interstitial` (`0.2356`, n=170), `emphysema` (`0.3039`, n=415), `normal` (`0.3250`, n=450).
  - Confusion matrix & 4 Grad-CAM samples saved to `outputs/confusion_matrix.png` and `outputs/gradcam_samples/`.
- **Utility, inference & upgrade scripts:**
  - Created `scripts/remove_corrupted_images.py` to remove truncated PNGs (`OSError: image file is truncated`).
  - Created `scripts/predict_and_box.py` (single-image inference with native Windows file picker defaulting to `data/processed/test/`, Grad-CAM heatmap overlay, red bounding box localization, Top-5 probabilities, and auto-open 3-panel PNG output).
  - **Option 2 built (multi-label pipeline):** Created `scripts/build_multilabel_manifest.py` (unlocks all `20,796` NIH multi-label rows alongside Telegram, Kaggle TB, and Kaggle Pneumonia) and `src/train_multilabel.py` (`BCEWithLogitsLoss`, smoothed `pos_weight` `[1.0, 5.0]`, higher resolution `--img-size 320`, frozen-backbone warmup, differential LR, CLAHE, border crop, validation threshold tuning).
  - **Option 3 built & checkpoint selection upgraded:** Extended `src/dataset.py` with opt-in `ApplyCLAHE` and `BorderCrop` transforms; extended `src/train.py` with opt-in `--loss focal`, `--focal-gamma`, `--label-smoothing`, `--freeze-epochs`, `--backbone-lr-mult`, `--clahe`, `--border-crop`, `--img-size`, `--save-prefix`, per-epoch JSON history flushing, and Macro-F1 + Per-class Recall checkpoint selection (`recall_macro`, `min_recall`, `per_class_recall`, and `--select-metric f1_recall|f1|recall|auc`, defaulting to `0.5 * macro_f1 + 0.5 * macro_recall`).
  - Added `--init-from <ckpt.pt>` and `--lr <rate>` to `src/train.py`.
  - Updated `src/dataset.py` with smoothed inverse-sqrt class weights clamped to `[0.5, 5.0]` (ready for Option 1).
  - Updated `scripts/plot_paper_figures.py` with configurable `--title` flag (fixed hardcoded `"Telegram-Only Baseline"` label).
  - Generated 3 paper figures in `outputs/figures/` (`fig_learning_curves.png`, `fig_telegram_distribution.png`, `fig_dataset_distribution.png`).
  - Created IEEE-style research paper draft (`docs/paper_draft.md`) and blueprint (`docs/paper_blueprint.md`).

---

## 2. Current Datasets on Disk

| Dataset / Split | Path | Images | Notes |
| :--- | :--- | :---: | :--- |
| Raw Telegram | `data/raw/images/` | 5,002 | Posts + comments from `@radiographiethoraciquedrhouri` |
| Cleaned Telegram | `data/cleaned/images/` | 1,012 | Filtered for comments + X-ray appearance |
| Telegram-only splits | `data/processed_telegram/` | 657 | 459 train / 99 val / 99 test (11 classes) |
| NIH sample (legacy) | `data/external/nih_sample/` | 2,504 | Skipped automatically when `nih_full/` exists |
| NIH full (extracted) | `data/external/nih_full/` | 112,120 | 91,324 single-label + 20,796 `multilabel/`; includes `Data_Entry_2017.csv` (7.86 MB) & `BBox_List_2017.csv` (92 KB) |
| Kaggle Pneumonia | `data/external/kaggle_pneumonia/` | 5,856 unique | 17,568 files on disk incl. nested copies |
| Kaggle TB | `data/external/kaggle_tb/` | 4,200 | Normal + Tuberculosis |
| Shenzhen + Montgomery | `data/external/shenzhen_montgomery/` | ~800 | Extracted (`585 MB` MC zip + Shenzhen); wired into `merge_datasets.py` |
| TBX11K | `data/external/tbx11k/TBX11K/` | 11,200 | Extracted (`3.08 GB` zip); `health`/`tb` wired, `extra/` skipped to avoid MC+Shenzhen duplicates |
| SIIM-ACR Pneumothorax | `data/external/siim_pneumothorax/` | 0 (pending) | Blocked by Kaggle `403` — accept competition rules first |

### Unbalanced 21-Class Merge (`data/processed/`) — Completed
Train / Val counts (note: `scoliosis_deformity` had 1 image in `test/` only, skipped during aligned evaluation):
- `normal`: 45,821 / 9,819 *(65,459 total across manifest)*
- `consolidation`: 6,683 / 1,432 *(9,547 total)*
- `pneumonia`: 3,530 / 756 *(5,042 total)*
- `atelectasis`: 2,985 / 640 *(4,265 total)*
- `tumor_mass`: 2,821 / 605 *(4,031 total)*
- `emphysema`: 1,935 / 415 *(2,765 total)*
- `hernia_chilaiditi`: 1,561 / 335 *(2,231 total)*
- `edema`: 1,497 / 321 *(2,139 total)*
- `pleural_effusion`: 984 / 211 *(1,406 total)*
- `fibrosis_interstitial`: 795 / 170 *(1,135 total)*
- `cardiomegaly`: 777 / 167 *(1,111 total)*
- `nodule`: 624 / 134 *(892 total)*
- `tuberculosis`: 554 / 119 *(792 total)*
- `infiltration`: 440 / 94 *(628 total)*
- `pleural_thickening`: 226 / 48 *(322 total)*
- `pneumothorax`: 108 / 23 *(154 total)*
- `hydatid_cyst`: 89 / 19 *(127 total)*
- `hydropneumothorax`: 8 / 2 *(12 total — tiny)*
- `fracture_trauma`: 6 / 2 *(10 total — tiny)*
- `abscess`: 2 / 1 *(4 total — tiny)*
- `dextrocardia`: 1 / 1 *(3 total — tiny)*

*Learning curve diagnosis:* Train loss fell `2.25 → ~0.96`, while val loss stalled at `1.72–1.90` and val Macro-F1 flatlined at `~0.28` from Epoch 8 onward.

---

## 3. Planned Next Steps

### A. Archive Unbalanced 21-Class Run
- [ ] Back up checkpoint (`Copy-Item models\best_model.pt models\best_model_unbalanced_21cls.pt`) and history (`Copy-Item outputs\training_history.json outputs\training_history_unbalanced_21cls.json`).
- [ ] Record exact text `Test Classification Report` (precision / Macro-F1 / Weighted-F1 / ROC-AUC) from `python -m src.evaluate` into `progress.md` and `docs/paper_draft.md`.
- [ ] Re-run `python scripts/plot_paper_figures.py --history outputs\training_history_unbalanced_21cls.json --title "DenseNet121 Training Curves — Unbalanced 21-Class Run"` so the exported figure carries the right title.

### B. Learning Method Upgrades
- [x] **NIH label-swap bug fix (`scripts/fix_nih_labels_and_export_meta.py`):** Corrected 12/14 swapped NIH class indices in `scripts/download_full_nih.py` against Parquet `README.md`, scanned `112,120 / 112,120` rows (`0` missing, `880` bbox rows), moved **25,655** mislabeled single-label PNGs into their true folders (`infiltration`: 9,547, `pleural_effusion`: 3,955, `nodule`: 2,705, `pneumothorax`: 2,194, `tumor_mass`: 2,139, `consolidation`: 1,310, `pleural_thickening`: 1,126, `emphysema`: 892, `fibrosis_interstitial`: 727, `edema`: 628, `pneumonia`: 322, `hernia_chilaiditi`: 110), exported `nih_metadata_verified.csv`, and repointed `scripts/build_multilabel_manifest.py` to read it.
- [~] **Balanced 17-class comparison run (Option 1 — superseded by NIH fix):** `models/best_model_balanced_17cls.pt` (`ROC-AUC = 0.8640`, `Macro-F1 = 0.4435`) was trained prior to the NIH label-swap correction.
- [~] **Loss, warmup & shortcut controls (Option 3 — stopped/superseded by NIH fix):** `opt3_17cls` stopped at Ep. 16/20 (peak Ep. 14: `val acc=43.22%`, `val f1=0.4041`, `val rec=0.4464`, `score=0.4253`) once the NIH label swap was caught.
- [x] **Multi-label pipeline (`BCEWithLogitsLoss`, Option 2 — COMPLETED & EVALUATED, fixed NIH labels):** `models/best_model_multilabel.pt` (`28.51 MB`, Epoch 11, `320×320`, CLAHE + `0.04` border crop + 2-epoch frozen warmup). Full 15-epoch run completed cleanly (`outputs/multilabel_history.json`: best `val ROC-AUC = 0.8728` at Ep. 11; final Ep. 15 `val f1 = 0.5013`, `val loss = 0.3642`, `val auc = 0.8724`, `train f1 = 0.5652`). **Held-out test (`N = 9,660`, `outputs/multilabel_test_report.json`):** **`Macro ROC-AUC = 0.8706`**, default `0.50` `Macro-F1 = 0.4739` / `Micro-F1 = 0.4993`, **tuned** **`Macro-F1 = 0.4922`** / **`Micro-F1 = 0.5116`** (`Macro P = 0.4593`, `Macro R = 0.5601`). Per-source `macro-AUC`: `nih_full` (`N=8,499`) **`0.8170`**, `telegram_drhouri` (`N=110`) **`0.7353`**, `kaggle_pneumonia` (`N=798`) `0.9902` (`micro-F1 = 0.9732`), `kaggle_tb` (`N=253`) `0.9960` (`micro-F1 = 0.6924`). Top per-class AUCs: `tuberculosis` `0.9990` (`F1=0.9067`), `hydatid_cyst` `0.9959` (`n=20`), `hernia_chilaiditi` `0.9524`, `emphysema` `0.9307`, `pneumonia` `0.9176` (`F1=0.8260`), `cardiomegaly` `0.9077`, `pneumothorax` `0.8970` (`F1=0.5444`), `edema` `0.8826`, `pleural_effusion` `0.8715` (`F1=0.6283`). Figure saved: `outputs/figures/fig_multilabel_per_class.png`.
- [ ] **Higher resolution & two-stage fine-tuning:** Fine-tune at `320×320` or `384×384` (for small nodules, pneumothorax lines, and cavitation) with differential learning rates (`backbone` lower LR, `head` higher LR) after a short frozen-backbone warmup.
- [ ] **Shortcut-resistant preprocessing:** Evaluate CLAHE contrast normalization, light border cropping, and disabling `RandomHorizontalFlip` if laterality-sensitive classes are included.

### C. Research Paper & Study Rigor
- [ ] **Controlled ablation table (Table III):** Compare (1) Telegram-only baseline, (2) unbalanced 21-class run, (3) balanced 17-class run, and (4) backbone ablation (`DenseNet121` vs. `ResNet50` vs. `EfficientNet-B0`, plus optional `Xception` via `timm`) on the exact same held-out test split.
- [ ] **Patient-level splitting & demographics (`Data_Entry_2017.csv`):** Group NIH splits by `Patient ID` (`GroupShuffleSplit`) to prevent follow-up leakage across `train/val/test`, and report age, sex, and `PA`/`AP` view distribution plus subgroup ROC-AUC.
- [ ] **Per-source test breakdown:** Use `data/merged/merged_manifest.csv` to report metrics separately for `telegram_drhouri`, `nih_full`, `kaggle_tb`, `kaggle_pneumonia`, `shenzhen`, `montgomery`, and `tbx11k` test subsets.
- [x] **Quantitative Grad-CAM localization audit (`scripts/eval_gradcam_bbox.py`, `BBox_List_2017.csv`, `N = 984` boxes):** Overall **Pointing-game Acc = `38.4%`**, **mIoU = `0.1658`**, **IoU@0.10 = `48.3%`**, **IoU@0.25 = `28.8%`** (`cam_thr = 0.5`). Per-class: `cardiomegaly` (`n=146`): `89.7%` / `0.4092` / `93.8%` / `84.9%`; `tumor_mass` (`n=85`): `42.4%` / `0.1595` / `47.1%` / `25.9%`; `pleural_effusion` (`n=153`): `37.9%` / `0.1791` / `56.9%` / `33.3%`; `atelectasis` (`n=180`): `28.9%` / `0.1147` / `45.6%` / `14.4%`; `pneumonia` (`n=120`): `25.8%` / `0.0795` / `24.2%` / `15.0%`; `infiltration` (`n=123`): `25.2%` / `0.1344` / `45.5%` / `17.9%`; `pneumothorax` (`n=98`): `24.5%` / `0.1360` / `41.8%` / `20.4%`; `nodule` (`n=79`): `19.0%` / `0.0302` / `3.8%` / `0.0%`. Fixed `.png` extension mismatch between `Image Index` and `nih_metadata_verified.csv` `image_id`.
- [ ] **Leakage & visual Grad-CAM audit:** Run perceptual hashing (`pHash`/`dHash`) to detect duplicate/follow-up images across splits and visually audit overlays on `hydatid_cyst` (Telegram-only), `tuberculosis` (Kaggle TB), `pneumonia` (Kaggle Pneumonia), and 2–3 failure cases.
- [ ] **Calibration & Split Conformal Prediction:** Measure ECE and Brier score (with temperature scaling) and implement conformal prediction sets returning calibrated differential-diagnosis shortlists (e.g., 90%–95% coverage) via the FastAPI endpoint.
- [ ] **Statistical confidence & figures:** Add 95% bootstrap confidence intervals for Macro-F1 / ROC-AUC and populate remaining `[TBD]` fields in `docs/paper_draft.md`.
