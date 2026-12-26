# Radio AI — Google Colab Pipeline

Self-contained scripts for downloading all public datasets, building the patient-grouped multi-label manifest, and fine-tuning `DenseNet121` in Google Colab with automatic Google Drive checkpoint backups.

## Files
- `colab_download_all.py` — Downloads all 5 public datasets (`timm/nih-chest-xray-14`, Kaggle Pneumonia, Kaggle TB, Montgomery TB, TBX11K). Writes raw PNG bytes directly from the Parquet shards (no slow PIL re-encoding) using the verified `NIH_INDEX_TO_CANONICAL` mapping and outputs `nih_metadata_verified.csv`.
- `build_multilabel_manifest.py` — Patient-grouped NIH splitting (`official_split` + `patient_id`, zero leakage) with `--max-normal 20000`.
- `train_multilabel_colab.py` — Colab-optimized trainer with:
  - Name-based classifier mapping for `--init-from` (loads matching class rows even when class counts differ, e.g., 17-class → 15-class)
  - CUDA speedups (`cudnn.benchmark`, high matmul precision, FP16 AMP)
  - Persistent, prefetched DataLoaders (`drop_last=True` on train)
  - Live Google Drive backup via `--backup-dir` (`history.json`, `last_epoch_ckpt.pt`, best checkpoint, and optional `--keep-all-epochs`)

## Quick Start in Google Colab

### 1. Clone repo & mount Google Drive
```python
!git clone <your-repo-url> /content/radio_ai
%cd /content/radio_ai

from google.colab import drive
drive.mount('/content/drive')
```

### 2. Set Kaggle credentials & download datasets
Upload `kaggle.json` to Colab (or set `KAGGLE_USERNAME` / `KAGGLE_KEY`), then run:
```bash
!mkdir -p ~/.kaggle && cp kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
!python colab/colab_download_all.py --out-dir data/external --delete-shards
```

### 3. Build the patient-grouped manifest
```bash
!python colab/build_multilabel_manifest.py \
  --nih-meta data/external/nih_full/nih_metadata_verified.csv \
  --out-dir data/multilabel_v3
```

### 4. Train with live Google Drive backup
```bash
!python -m colab.train_multilabel_colab \
  --manifest data/multilabel_v3/multilabel_manifest.csv \
  --classes data/multilabel_v3/classes.json \
  --init-from /content/drive/MyDrive/dataset/best_model_multilabel_v2.pt \
  --save-path models/best_model_multilabel_v3.pt \
  --history-path outputs/multilabel_v3_history.json \
  --backup-dir /content/drive/MyDrive/dataset \
  --keep-all-epochs \
  --img-size 320 \
  --batch-size 128 \
  --lr 3e-4 \
  --num-workers 2 \
  --epochs 20 \
  --freeze-epochs 2 \
  --max-pos-weight 3.0 \
  --clahe \
  --border-crop 0.05
```

## Recommended Settings by Colab GPU
| GPU | `--batch-size` | `--lr` | `--num-workers` |
|---|---:|---:|---:|
| **T4 (15.6 GB)** | `64`–`128` | `2e-4`–`3e-4` | `2` |
| **L4 (24 GB)** | `128` | `3e-4` | `4`–`8` |
| **A100 (40/80 GB)** | `256` | `4e-4` | `8`–`12` |

## Resuming After a Disconnect
Pass `--init-from /content/drive/MyDrive/dataset/last_epoch_ckpt.pt` (or `best_model_multilabel_v3.pt`) with `--freeze-epochs 0`.
