# Comment-Grounded Thoracic Radiography Diagnosis: A Reproducible PyTorch Pipeline with Weak-Label Ingestion from Telegram, Grad-CAM Explainability, and FastAPI Serving

**[Author Name(s)]**  
[Department / Laboratory]  
[Institution Name]  
[Setif], Algeria  
`[abdellah.sebtii@gmail.com]`

---

> **Manuscript Status:** Draft v0.5 (Option 2 Multi-Label `320×320` Complete & Evaluated on `9,660` Test Images).  
> **Key verified results:** After fixing the 12/14 swapped NIH class indices in `scripts/download_full_nih.py` (`25,655` single-label PNGs relocated, `112,120 / 112,120` matched, `0` missing), **Option 2** (`models/best_model_multilabel.pt`, Epoch 11, `320×320`, `BCEWithLogitsLoss`, CLAHE, border crop) achieved **`Macro ROC-AUC = 0.8706`**, **`Tuned Macro-F1 = 0.4922`** (`0.4739` at `0.50` thr), **`Micro-F1 = 0.5116`**, and **`Macro Recall = 0.5601`** on **`9,660`** held-out test images (`nih_full` `N=8,499`: `0.8170` macro-AUC; `telegram_drhouri` `N=110`: `0.7353`; `kaggle_pneumonia` `N=798`: `0.9902`; `kaggle_tb` `N=253`: `0.9960`). Earlier unbalanced 21-class, Option 1, and Option 3 runs remain marked superseded. No experimental metric in this draft is fabricated.

---

## Abstract

Automated interpretation of chest radiographs (CXRs) requires not only accurate convolutional or vision-transformer backbones, but also reproducible data ingestion, transparent label provenance, interpretable predictions, and deployable inference interfaces. Public benchmark datasets such as ChestX-ray14 and CheXpert provide large-scale coverage but rarely reflect the case curation, French-language radiological terminology, and teaching-oriented presentation encountered in regional clinical education channels. We present **Radio AI**, an end-to-end, reproducible PyTorch pipeline for thoracic radiography classification constructed around a structured ingestion workflow for the French-language Telegram channel `@radiographiethoraciquedrhouri`, where each post contains a radiograph image and the corresponding diagnosis is discussed in the linked comment thread. The system separates three concerns: (1) resumable, provenance-preserving ingestion of images and discussion threads into structured JSONL/CSV corpora (`is_channel_author` attribution); (2) modular transfer-learning training (`DenseNet121` default, with interchangeable `ResNet50` and `EfficientNet-B0` backbones), automatic inverse-frequency class weighting, mixed-precision optimization (AMP), and cosine learning-rate decay; and (3) explainable inference via self-contained Grad-CAM activation overlays served through a CORS-enabled FastAPI REST service (`/health`, `/predict`). `[TBD: Insert final dataset size N, number of classes K, holdout Macro-F1 / ROC-AUC, and CPU/GPU inference latency once training completes.]` We explicitly separate pipeline-invariant design properties from dataset- and hardware-bound empirical results, document threats to validity stemming from comment-derived weak labels and single-channel curation bias, and state clear boundaries against direct clinical deployment.

**Index Terms—** Chest X-ray; thoracic radiography; deep learning; PyTorch; DenseNet121; Grad-CAM; explainable AI (XAI); weak supervision; Telegram dataset ingestion; FastAPI.

---

## I. Introduction

Chest radiography remains the most widely performed diagnostic imaging examination worldwide for screening and triaging cardiopulmonary conditions—including pneumonia, pleural effusion, pneumothorax, cardiomegaly, and tuberculosis. Its low cost, rapid acquisition, and broad availability make it especially critical in resource-constrained clinical settings. At the same time, interpretation variability across readers and high reporting volumes have motivated extensive research into computer-aided diagnosis (CAD) pipelines built on deep convolutional neural networks (CNNs) [1]–[3].

Much of the applied medical-imaging literature treats data acquisition and deployment as afterthoughts: a model is trained inside a monolithic notebook on a pre-packaged benchmark archive (often already split by an unknown upstream policy), with little documentation of label provenance, error handling, or serving contracts. In real-world educational and regional research settings—particularly in French-speaking clinical communities—high-value, curated thoracic teaching cases are frequently shared not as structured CSV archives, but as social-channel posts whose radiographs live in the main message body and whose ground-truth diagnoses emerge inside the attached comment threads.

**Why a pipeline-first design rather than a notebook-only prototype.** Changing a backbone, adjusting class taxonomy, or updating a preprocessing transform in a monolithic notebook risks silently invalidating splits, metrics, and serving assumptions. By decoupling ingestion (`scripts/download_from_telegram.py`), stratified splitting (`scripts/prepare_dataset.py`), model definition (`src/model.py`), explainability (`src/gradcam.py`), training/evaluation (`src/train.py`, `src/evaluate.py`), and HTTP serving (`api/main.py`) through a single declarative YAML configuration (`config/config.yaml`), the label contract and API schema remain stable even when models or datasets change.

**Contributions.** The first contribution is central; the remaining contributions support reproducibility, interpretability, and validity:

1. **A provenance-preserving Telegram ingestion pipeline** tailored to discussion-grounded medical channels (`@radiographiethoraciquedrhouri`), capturing each radiograph alongside its complete reply thread, timestamps, album identifiers (`grouped_id`), and author-flag metadata (`is_channel_author`) in resumable JSONL and flat CSV formats.
2. **A modular PyTorch training and evaluation framework** supporting interchangeable pretrained backbones (`DenseNet121`, `ResNet50`, `EfficientNet-B0`), medical-safe image augmentations, inverse-frequency class weighting, automatic mixed precision (AMP), early stopping on validation ROC-AUC/Macro-F1, and reproducible checkpoint serialization carrying class taxonomy and input dimensions.
3. **Self-contained Grad-CAM explainability** implemented directly in PyTorch without brittle third-party wrapper dependencies, producing spatial activation overlays aligned with the original radiograph aspect ratio for both offline test auditing and online API responses.
4. **A deployable FastAPI inference service** exposing `GET /health` and `POST /predict` (with optional base64 PNG Grad-CAM output and explicit research-only disclaimer metadata), ready for integration into a web frontend.
5. **A validity-aware evaluation and reporting protocol** separating pipeline-invariant properties (schema, determinism, artifact sizes) from dataset-bound and hardware-bound measurements (accuracy, ROC-AUC, calibration, latency), alongside explicit limitations regarding comment-derived labels and patient-level leakage.

*Notation and units:* $N$ denotes the total number of retained radiograph posts; $K$ denotes the number of target diagnostic classes. File sizes use decimal KB/MB ($10^3$/$10^6$ B) and binary MiB ($2^{20}$ B). Images are normalized using ImageNet channel statistics after 3-channel grayscale replication.

---

## II. Background and Related Work

### A. Deep Learning Benchmarks for Thoracic Radiography
Large public datasets have defined modern CXR classification research. Wang et al. introduced **ChestX-ray14** (over 100,000 frontal radiographs mined via NLP from radiology reports) [2], while Irvin et al. released **CheXpert** with uncertainty labels designed to handle ambiguous clinical phrasing [3]. Rajpurkar et al. demonstrated with **CheXNet** that a 121-layer DenseNet (`DenseNet121`) trained on CXR data could achieve strong performance across multiple pathologies, establishing DenseNet as a canonical medical-imaging baseline [1]. These benchmarks are invaluable for pretraining and comparative evaluation, yet their automated English report-mining pipelines differ structurally from regional, French-language, expert-curated educational channels.

### B. Convolutional Backbones for Medical Imaging
- **DenseNet121** [4] connects every layer within a dense block to every subsequent layer via feature concatenation, promoting gradient flow and feature reuse—particularly beneficial when training data are limited or moderately sized.
- **ResNet50** [5] uses residual skip connections to mitigate vanishing gradients and serves as a strong, well-understood reference baseline.
- **EfficientNet-B0** [6] scales depth, width, and resolution uniformly through compound scaling, offering substantially lower parameter counts and faster inference when targeting lightweight or CPU-bound deployments.

### C. Post-Hoc Visual Explainability (Grad-CAM)
Clinical trust and debugging require understanding *where* a model looks before trusting *what* it predicts. **Gradient-weighted Class Activation Mapping (Grad-CAM)** [7] computes the gradient of a target class logit with respect to the feature maps of the final convolutional layer, weights each feature map by its spatially pooled gradient, and applies a ReLU activation to highlight regions positively contributing to the prediction. In CXR classification, Grad-CAM serves both as a qualitative communication aid and as a **shortcut-detection audit** (revealing whether a model attends to lung parenchyma/mediastinal contours versus embedded text markers, borders, or portable-device artifacts).

### D. Weak Supervision and Social-Channel Data Provenance
When diagnoses appear inside free-text comment threads rather than standardized DICOM SR tags, naive scraping introduces noise (speculative student guesses, spelling variants, abbreviations, or multi-pathology remarks in French). Preserving raw thread structure and sender attribution—specifically separating channel-author replies from community comments—is essential before applying deterministic normalization, manual verification, or weak-supervision modeling.

---

## III. System Design and Data Pipeline

Fig. 1 *(to be generated)* will illustrate the complete Radio AI architecture and component provenance, distinguishing modules authored in this project from adapted upstream libraries.

<!-- TODO: Figure 1 — Architecture diagram (Telegram -> Ingestion -> Labeling -> Split -> PyTorch Train/Eval -> Grad-CAM -> FastAPI) -->

### A. Telegram Ingestion & Provenance Preservation
Unlike standard archive-based datasets, `@radiographiethoraciquedrhouri` stores each radiograph as a post attachment (photo or image document) with diagnostic discussion in the linked reply thread. `scripts/download_from_telegram.py` implements an asynchronous Telethon client that:

1. **Authenticates locally** via user-supplied `TELEGRAM_API_ID` and `TELEGRAM_API_HASH` stored in an untracked `.env` file; local `*.session` artifacts are excluded from version control via `.gitignore`.
2. **Filters image posts** matching `MessageMediaPhoto` or `MessageMediaDocument` with image MIME types/extensions (`.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.tif`, `.tiff`).
3. **Downloads media safely** to `data/raw/images/msg_<id>.<ext>`, catching `FloodWaitError` exceptions with automatic backoff (`e.seconds + 2` s).
4. **Extracts comment threads** using `iter_messages(entity, reply_to=msg.id, reverse=True)`, gracefully skipping posts without linked discussions (`MsgIdInvalidError`). Each comment records `comment_id`, ISO-8601 `date`, `sender_id`, `is_channel_author`, and raw `text`.
5. **Persists resumable dual outputs:** `data/raw/dataset.jsonl` (lossless line-delimited record per post) and `data/raw/dataset.csv` (UTF-8 BOM flat table containing `caption`, `num_comments`, `author_diagnosis_text`, and `all_comments_text` for rapid spreadsheet review). Already-recorded `msg_id` entries are skipped on subsequent runs.

### B. Label Extraction & Dataset Splitting
`[TBD: Describe exact rule-based / manual curation protocol once Dr. Houri's comment patterns are inspected.]`

Once posts are mapped to target classes under `data/raw/<CLASS_NAME>/`, `scripts/prepare_dataset.py` performs deterministic stratified splitting (default seed `42`) into `data/processed/{train,val,test}/<CLASS_NAME>/` using configurable ratios (`val_ratio = 0.15`, `test_ratio = 0.15`, `train = 0.70`). If an upstream directory already contains `train/`, `val/`, and `test/` splits, `--copy-existing` preserves them without re-shuffling.

### C. Preprocessing & Augmentation
`src/dataset.py` applies consistent, modality-aware transforms:
- **Training:** `Grayscale(num_output_channels=3)` $\rightarrow$ `Resize(224, 224)` $\rightarrow$ optional `RandomHorizontalFlip(p=0.5)` *(configurable to `false` when anatomical laterality such as dextrocardia or sided pneumothorax matters)* $\rightarrow$ `RandomAffine(degrees=10, translate=(0.04, 0.04), scale=(0.95, 1.05))` $\rightarrow$ `ColorJitter(brightness=0.1, contrast=0.1)` $\rightarrow$ `ToTensor()` $\rightarrow$ ImageNet normalization.
- **Validation, Test & Inference:** `Grayscale(num_output_channels=3)` $\rightarrow$ `Resize(224, 224)` $\rightarrow$ `ToTensor()` $\rightarrow$ ImageNet normalization.

### D. Training, Checkpoint Contract & Grad-CAM
`src/model.py` wraps `torchvision` pretrained backbones behind a unified `ChestXRayModel` interface, replacing the final classification layer with `Dropout(p=0.3) -> Linear(in_features, K)` and binding the exact convolutional target layer (`gradcam_layer`) for Grad-CAM:
- `densenet121`: `net.features.denseblock4.denselayer16.conv2`
- `resnet50`: `net.layer4[-1].conv3`
- `efficientnet_b0`: `net.features[-1][0]`

`src/train.py` optimizes class-weighted Cross-Entropy or opt-in Focal Loss (`--loss focal`, `--focal-gamma 2.0`, optional `--label-smoothing 0.05`) with AdamW [8] (`lr = 1e-4`, `weight_decay = 1e-4`), `CosineAnnealingLR`, optional CUDA AMP mixed precision, optional two-stage frozen-backbone warmup (`--freeze-epochs`) with differential backbone learning rate (`--backbone-lr-mult`), and opt-in shortcut-resistant preprocessing (`--clahe`, `--border-crop`). Every epoch computes and logs `macro_f1`, `recall_macro`, `min_recall`, and the full `per_class_recall` vector. Early stopping (`patience = 6`) and checkpoint selection are controlled by `--select-metric` (default `f1_recall = 0.5 * Macro-F1 + 0.5 * Macro-Recall`, with `f1`, `recall`, and `auc` alternatives) to balance precision and sensitivity across rare and overlapping pathologies. The best checkpoint (`models/best_model*.pt`) bundles `model_state_dict`, `backbone`, `dropout`, `img_size`, `class_names`, `epoch`, `val_metrics`, `select_metric`, `loss`, `clahe`, and `border_crop`, preventing label-index drift between training and serving.

<!-- TODO: Add formal math equations block here once training begins:
     (1) Weighted Cross-Entropy Loss
     (2) Inverse-Frequency Class Weight formula
     (3) Softmax + Cosine Annealing LR schedule
     (4) Grad-CAM spatial weighting equation L^c_{Grad-CAM} = ReLU(sum_k alpha_k^c A^k)
     (5) Macro-F1 and One-vs-Rest ROC-AUC definitions
-->

### E. Inference API & Security Hygiene
`api/main.py` exposes two endpoints via FastAPI:
- `GET /health`: returns service status, checkpoint path, loaded backbone, class taxonomy, and active compute device (`cpu` or `cuda`).
- `POST /predict`: accepts multipart image upload `file` and optional query flag `include_gradcam` (default `true`). Invalid or corrupted payloads return HTTP `400`; missing checkpoints return HTTP `503`. Responses include `prediction`, `confidence`, per-class `probabilities`, optional `gradcam_png_base64`, and a mandatory non-clinical disclaimer string.

*Security & privacy posture:* Credentials (`.env`), Telegram sessions (`*.session`), raw downloaded datasets (`data/`), and model binaries (`models/*.pt`) are excluded from git tracking. `api/main.py` currently enables permissive CORS (`*`) for local development; production deployment requires origin restriction, authentication, rate limiting, and HTTPS termination.

```text
Algorithm 1  Radio AI: End-to-End Ingestion and Explainable Inference
Require: Telegram channel C, configuration file cfg, query radiograph I
Phase 1: Ingestion (offline, resumable)
  1: for each message m in C do
  2:     if IS_IMAGE(m) and m.id not in seen_ids then
  3:         download media(m) -> data/raw/images/msg_<m.id>.<ext>
  4:         R <- FETCH_COMMENTS(C, reply_to=m.id, reverse=True)
  5:         append (m.id, m.date, m.grouped_id, caption, R) -> dataset.jsonl
  6:     end if
  7: end for
  8: export flat table dataset.csv (with author_diagnosis_text)
Phase 2: Explainable Inference (online, FastAPI POST /predict)
  9: load checkpoint (weights, backbone, img_size, class_names)
 10: x <- NORMALIZE(RESIZE(GRAY3(I), img_size))
 11: Y <- MODEL_FORWARD(x)                    // logits in R^K
 12: p <- SOFTMAX(Y);  c_hat <- argmax(p)
 13: if include_gradcam then
 14:     g <- BACKPROP_GRADIENT(Y[c_hat], A_target)
 15:     w <- GLOBAL_AVG_POOL(g)
 16:     H <- NORMALIZE_01(UPSAMPLE(ReLU(sum_k w_k * A_k)))
 17:     O <- BLEND(I, COLORMAP_JET(H), alpha=0.4)
 18: end if
 19: return (class_names[c_hat], p, BASE64_PNG(O), disclaimer)
```

---

## IV. AI Tasks, Dataset, Models and Design Choices

### A. Task Formulation
The current prototype frames thoracic diagnosis as **single-label multi-class image classification**: given one chest radiograph $I$, assign one label $\hat{c} \in \{1, \dots, K\}$ and produce calibrated probability scores $p \in [0, 1]^K$ alongside a spatial Grad-CAM heatmap. *(Extension note: if comment inspection reveals substantial co-occurring pathologies per image, the output head can be switched to multi-label `BCEWithLogitsLoss` with per-class sigmoid thresholds without modifying the API or Grad-CAM hook structure.)*

### B. Dataset Profile
- **Primary source (`@radiographiethoraciquedrhouri`):** `https://t.me/radiographiethoraciquedrhouri` — **5,002** raw images scraped with bilingual French/English comment threads; **1,012** retained after 0-comment and non-radiograph filtering (`299` `unclassified` and `17` `mcq_only` excluded from training).
- **Telegram-only baseline split (`data/processed_telegram/`, 11 classes):** **657** images (**459** train / **99** val / **99** test).
- **External expansion:**
  - **NIH ChestX-ray14 (`timm/nih-chest-xray-14`):** **112,120** PNG images extracted from 42 Parquet shards (20.15 GB): **91,324** single-label + **20,796** reserved in `multilabel/`. Supplemented with official Kaggle metadata `Data_Entry_2017.csv` (`Patient ID`, `Follow-up #`, age, sex, `PA`/`AP` view) and `BBox_List_2017.csv` (ground-truth disease bounding boxes).
  - **Kaggle Pneumonia (`paultimothymooney/chest-xray-pneumonia`):** **5,856** unique images (`1,583` Normal, `4,273` Pneumonia).
  - **Kaggle TB (`tawsifurrahman/tuberculosis-tb-chest-xray-dataset`):** **4,200** images (`3,500` Normal, `700` Tuberculosis).
  - **Shenzhen + Montgomery (extracted, awaiting merge):** Downloaded via Kaggle (`raddar/tuberculosis-chest-xrays-montgomery`, `585 MB` zip + Shenzhen); wired into `scripts/merge_datasets.py` (`CHNCXR_*` / `MCUCXR_*`).
  - **TBX11K (extracted, awaiting merge):** `usmanshams/tbx-11` (`3.08 GB` zip, `11,200` 512×512 PNGs); wired to read `imgs/health/` and `imgs/tb/` only (skipping `extra/` duplicates of Shenzhen/Montgomery).
  - **SIIM-ACR Pneumothorax (pending):** Not yet downloaded (`403 Forbidden` until competition rules are accepted).
- **Unbalanced merged corpus (`data/processed/`, 21 trained classes):** Total class imbalance spans **65,459** `normal` down to **1** `scoliosis_deformity` (test-only, skipped during name-aligned evaluation), **3** `dextrocardia`, and **4** `abscess`. `hydatid_cyst` (**127** images) is unique to `@radiographiethoraciquedrhouri`.

### C. Design Choices
Table I summarizes the core architectural decisions and their rationale.

**TABLE I. Design choices and rationale.**

| Decision | Choice | Reason / Property |
| :--- | :--- | :--- |
| Data source | Telegram post + reply thread (`dataset.jsonl` / `.csv`) | Preserves full comment context and `is_channel_author` provenance before labeling |
| Ingestion library | Telethon (async MTProto client) | Supports resumable scans, `reply_to` comment threads, and `FloodWaitError` backoff |
| ML framework | PyTorch + `torchvision` | Clean hook access for Grad-CAM, native AMP, and direct control over checkpoint metadata |
| Default backbone | `DenseNet121` (ImageNet pretrained) | Strong feature reuse on medical imaging; canonical baseline in CXR literature [1] |
| Alternative backbones | `ResNet50`, `EfficientNet-B0` | Enables controlled accuracy-vs-latency ablation from the same `config.yaml` |
| Imbalance handling | Inverse-frequency weighted `CrossEntropyLoss` | Prevents dominant diagnostic classes from drowning rare pathologies |
| Explainability | Native PyTorch Grad-CAM hook module | Zero external wrapper fragility; consistent offline (`evaluate.py`) and online (`api/main.py`) outputs |
| Serving stack | FastAPI + Uvicorn | Async multipart uploads, automatic OpenAPI docs (`/docs`), trivial frontend integration |
| Config management | Declarative `config/config.yaml` | Separates hyperparameters and paths from Python source code |

---

## V. Evaluation Protocol

### A. Methodology
To avoid conflating pipeline validation with clinical performance, evaluation is split into four separate measurements:

1. **Quantitative classification metrics (held-out test split):** Macro-F1, weighted-F1, per-class precision/recall/F1, overall accuracy, and ROC-AUC (binary or one-vs-rest macro). Computed strictly on `data/processed/test/`, which is never seen during training or early-stopping model selection.
2. **Error structure:** Confusion matrix exported as PNG (`outputs/confusion_matrix.png`) to expose clinically relevant confusions (e.g., pleural effusion vs. consolidation).
3. **Qualitative spatial auditing (Grad-CAM):** Random and failure-case overlays saved to `outputs/gradcam_samples/` to verify whether activations localize to plausible thoracic structures rather than borders, labels, or tubes.
4. **System and serving benchmarks:** Checkpoint size (MB), parameter count (M), cold/warm single-image latency (ms) with and without Grad-CAM, and peak memory footprint measured on documented CPU/GPU hardware.

### B. Deployed Artifacts and Experimental Tables

**TABLE II. Pipeline artifacts and role.**

| Artifact | Role / Location | Measured Size |
| :--- | :--- | :--- |
| `scripts/download_from_telegram.py` | Async Telegram image + comment scraper | `[TBD]` |
| `scripts/prepare_dataset.py` | Stratified `train/val/test` splitter | `[TBD]` |
| `src/model.py` / `src/dataset.py` | Backbones, transforms, class weights | `[TBD]` |
| `src/gradcam.py` | Native PyTorch Grad-CAM engine | `[TBD]` |
| `src/train.py` / `src/evaluate.py` | Training, metrics, confusion matrix | `[TBD]` |
| `api/main.py` | FastAPI `/health` and `/predict` server | `[TBD]` |
| `models/best_model_telegram_only.pt` | Telegram-only 11-class baseline checkpoint (`DenseNet121`, ep. 14) | `28.46 MB` |
| `models/best_model_unbalanced_21cls.pt` | Unbalanced 21-class checkpoint (`DenseNet121`, ep. 20, `7,096,014` params) | `27.2 MB` |
| `models/best_model_balanced_17cls.pt` | Balanced 17-class checkpoint (`DenseNet121`, Option 1) | `28.51 MB` |

**TABLE III. Experiment comparison on held-out test / validation splits (in progress).**

| Metric | `DenseNet121` (Telegram-only, 11 cls) | `DenseNet121` (Opt. 1*, 17 cls) | `DenseNet121` (Opt. 3*, 17 cls) | `DenseNet121` (Opt. 2 Multi-Label, `320×320`) |
| :--- | :---: | :---: | :---: | :---: |
| Parameters (M) | ~7.10 | ~7.10 | ~7.10 | ~7.10 |
| Checkpoint Size (MB) | `28.46` | `28.51` | `[stopped]` | **`28.51`** |
| Val Loss | `1.8554` (ep. 14) | `1.8983` (ep. 13) | `1.0070` (ep. 14) | **`0.3652`** (ep. 11) |
| Val Macro-F1 | `0.4215` (ep. 14) | `0.4376` (ep. 13) | `0.4041` (ep. 14) | **`0.4910`** (ep. 11) |
| Val ROC-AUC | `0.8207` (ep. 14) | `n/a` | `n/a` | **`0.8728`** (ep. 11) |
| Test Accuracy (%) | `58.59` | `44.47` | `[stopped]` | `[multi-label]` |
| Test Macro-F1 | `0.5061` | `0.4435` | `[stopped]` | **`0.4922`** (tuned) / `0.4739` (`0.50`) |
| Test Micro-F1 | — | — | `[stopped]` | **`0.5116`** (tuned) / `0.4993` (`0.50`) |
| Test Macro Recall | `0.5138` | `0.4788` | `[stopped]` | **`0.5601`** (tuned) |
| Test ROC-AUC (macro OvR) | `0.8744` | `0.8640` | `[stopped]` | **`0.8706`** |
| Holdout Test Samples ($N_{\text{test}}$) | `99` | `4,306` | `4,306` | **`9,660`** |

*\*Superseded runs trained prior to discovering and fixing the 12/14 swapped NIH class indices in `scripts/download_full_nih.py` (`25,655` single-label PNGs relocated). Retained strictly for audit history.*

**TABLE IV. Option 2 multi-label per-source held-out test breakdown ($N_{\text{test}} = 9{,}660$).**

| Source Subset | Test $N$ | Macro ROC-AUC | Micro-F1 | Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| `nih_full` | `8,499` | **`0.8170`** | `0.4858` | Core multi-label benchmark (14 overlapping adult pathologies) |
| `telegram_drhouri` | `110` | **`0.7353`** | `0.3842` | Real-world domain shift (compressed/annotated teaching cases) |
| `kaggle_pneumonia` | `798` | `0.9902` | `0.9732` | Source-homogeneous pediatric archive (shortcut audit target) |
| `kaggle_tb` | `253` | `0.9960` | `0.6924` | Source-homogeneous TB archive (shortcut audit target) |

**TABLE V. Quantitative Grad-CAM localization against NIH ground-truth bounding boxes (`BBox_List_2017.csv`, $N = 984$, `cam_thr = 0.5`).**

| Class | $N$ | Pointing% | mIoU | IoU@0.10 | IoU@0.25 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `atelectasis` | `180` | `28.9%` | `0.1147` | `45.6%` | `14.4%` |
| `cardiomegaly` | `146` | **`89.7%`** | **`0.4092`** | **`93.8%`** | **`84.9%`** |
| `infiltration` | `123` | `25.2%` | `0.1344` | `45.5%` | `17.9%` |
| `nodule` | `79` | `19.0%` | `0.0302` | `3.8%` | `0.0%` |
| `pleural_effusion` | `153` | `37.9%` | `0.1791` | `56.9%` | `33.3%` |
| `pneumonia` | `120` | `25.8%` | `0.0795` | `24.2%` | `15.0%` |
| `pneumothorax` | `98` | `24.5%` | `0.1360` | `41.8%` | `20.4%` |
| `tumor_mass` | `85` | `42.4%` | `0.1595` | `47.1%` | `25.9%` |
| **Overall** | **`984`** | **`38.4%`** | **`0.1658`** | **`48.3%`** | **`28.8%`** |

*Key diagnostic from unbalanced 21-class confusion matrix (`outputs/confusion_matrix.png`):* Aggressive unsmoothed inverse-frequency class weights degraded `normal` recall to `~40%` (`3,943` correct), pushing thousands of normal radiographs into NIH pathologies (`consolidation`: 1,194, `atelectasis`: 947, `emphysema`: 748, `fibrosis_interstitial`: 603). Simultaneously, recall was disproportionately high on source-isolated classes (`tuberculosis`: `113/119`, `pneumonia`: `643/756`, `hydatid_cyst`: `14/19`), indicating likely dataset-source confounding.

<!-- Figure 2 — Training & Validation curves generated in outputs/figures/fig_learning_curves.png -->
<!-- Figure 3 — Test Confusion Matrix generated in outputs/confusion_matrix.png -->
<!-- Figure 4 — Telegram & Merged Dataset Distributions generated in outputs/figures/fig_telegram_distribution.png and fig_dataset_distribution.png -->
<!-- TODO: Figure 5 — Qualitative Grad-CAM shortcut audit overlays (hydatid_cyst, tuberculosis, pneumonia, failure cases) -->

---

## VI. Validity, Limitations, Ethics and Future Work

### A. Validity Boundaries
**Expected to transfer across environments:** The ingestion schema (`dataset.jsonl`/`dataset.csv`), stratified split policy, checkpoint contract, and qualitative Grad-CAM hook behavior are invariant to compute hardware.  
**Environment- and dataset-bound:** Classification accuracy, ROC-AUC, and confusion patterns apply **only** to the curated distribution of `@radiographiethoraciquedrhouri` and must not be extrapolated to uncurated hospital PACS streams without external validation. Runtime latency numbers depend heavily on CPU/GPU architecture and batching.

### B. Limitations
1. **Comment-derived weak labels:** Diagnoses extracted from Telegram reply threads may contain ambiguous phrasing, abbreviations, French synonyms, or unconfirmed hypotheses. Even prioritizing `is_channel_author` replies does not guarantee biopsy- or CT-confirmed ground truth.
2. **Single-channel curation & spectrum bias:** Educational channels over-represent classic or dramatic presentations while under-representing normal variants, borderline cases, and low-quality portable exams.
3. **Lack of DICOM metadata & patient-level deduplication:** Compressed JPEGs strip acquisition parameters (projection PA/AP, windowing, patient ID). Follow-up images of the same patient could inadvertently cross splits unless detected via perceptual hashing or manual grouping.
4. **Embedded visual shortcuts & multi-source confounding:** Teaching-case images sometimes contain arrows, annotations, or watermarks, and merging heterogeneous public archives introduces scanner/compression signatures. In the unbalanced 21-class confusion matrix, `hydatid_cyst` (100% Telegram), `tuberculosis` (predominantly Kaggle TB), and `pneumonia` (predominantly Kaggle Pneumonia) achieved markedly higher recall than overlapping within-NIH findings, underscoring the need for Grad-CAM shortcut auditing and per-source domain-shift evaluation.
5. **Single-label assumption:** The initial classifier assigns one class per image, whereas real radiographs frequently show co-occurring findings (e.g., cardiomegaly + pleural effusion). The **20,796** multi-label NIH images are held in reserve for a planned `BCEWithLogitsLoss` extension.
6. **Non-clinical status:** This system is an academic and educational prototype, **not** an approved medical device. Predictions must never replace interpretation by a qualified radiologist or physician.

### C. Roadmap
1. **Label curation & audit:** Build a deterministic French medical keyword normalizer plus manual spot-check spreadsheet over `dataset.csv`, measuring inter-annotator agreement on a random subset.
2. **Deduplication & patient-level leakage control:** Run perceptual hashing (`pHash`) across `data/raw/images/` and apply `Patient ID` group splitting using the downloaded `Data_Entry_2017.csv` so follow-up radiographs never cross splits; report age, sex, and `PA`/`AP` view subgroups.
3. **Quantitative Grad-CAM localization audit:** Benchmark predicted Grad-CAM bounding boxes against NIH ground-truth annotations in `BBox_List_2017.csv` (pointing-game accuracy and IoU) alongside qualitative shortcut auditing.
4. **Multi-label extension & calibration:** Support `BCEWithLogitsLoss`, temperature scaling for probability calibration (ECE / Brier score), and per-class threshold tuning.
5. **External validation & backbone ablation:** Evaluate against an independent public benchmark (e.g., subset of ChestX-ray14 [2] or CheXpert [3]) and compare `DenseNet121`, `ResNet50`, `EfficientNet-B0`, and optional `Xception` on the same held-out split.
6. **ONNX export & quantization:** Export `best_model.pt` to ONNX with static INT8 quantization for lightweight deployment and measure accuracy-vs-latency trade-offs.

---

## VII. Conclusion

Radio AI demonstrates how a thoracic radiography diagnosis prototype can be engineered as a reproducible, auditable software pipeline rather than an isolated notebook. By separating provenance-preserving Telegram ingestion, configurable PyTorch training, self-contained Grad-CAM explainability, and FastAPI serving, the project establishes a clean foundation for iterating from raw French-language teaching cases to quantitatively evaluated models. `[TBD: Summarize key empirical findings once training and evaluation complete.]`

---

## Disclosure

AI assistance was used to scaffold initial code modules, documentation structure, and this manuscript draft. All downloaded data, label mappings, experimental runs, metrics, and final claims must be empirically verified by the author(s), who retain full responsibility for the content and ethical compliance of the work. Pretrained weights, libraries, and third-party channel materials remain subject to their respective licenses and terms.

---

## References

[1] P. Rajpurkar et al., "CheXNet: Radiologist-level pneumonia detection on chest X-rays with deep learning," *arXiv:1711.05225*, 2017.  
[2] X. Wang, Y. Peng, L. Lu, Z. Lu, M. Bagheri, and R. M. Summers, "ChestX-ray8: Hospital-scale chest X-ray database and benchmarks on weakly-supervised classification and localization of common thorax diseases," in *Proc. IEEE CVPR*, 2017, pp. 2097–2106.  
[3] J. Irvin et al., "CheXpert: A large chest radiograph dataset with uncertainty labels and expert comparison," in *Proc. AAAI*, vol. 33, no. 1, 2019, pp. 590–597.  
[4] G. Huang, Z. Liu, L. van der Maaten, and K. Q. Weinberger, "Densely connected convolutional networks," in *Proc. IEEE CVPR*, 2017, pp. 4700–4708.  
[5] K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in *Proc. IEEE CVPR*, 2016, pp. 770–778.  
[6] M. Tan and Q. V. Le, "EfficientNet: Rethinking model scaling for convolutional neural networks," in *Proc. ICML*, 2019, pp. 6105–6114.  
[7] R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, "Grad-CAM: Visual explanations from deep networks via gradient-based localization," in *Proc. IEEE ICCV*, 2017, pp. 618–626.  
[8] I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," in *Proc. ICLR*, 2019.  
[9] A. Paszke et al., "PyTorch: An imperative style, high-performance deep learning library," in *Proc. NeurIPS*, 2019, pp. 8024–8035.  
[10] B. Jacob et al., "Quantization and training of neural networks for efficient integer-arithmetic-only inference," in *Proc. IEEE CVPR*, 2018, pp. 2704–2713.  
