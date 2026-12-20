# Radio AI — Chest X-Ray Diagnosis

PyTorch pipeline for Chest X-Ray classification with **Grad-CAM** explainability, a **FastAPI** inference API, and a **Telethon** script for downloading datasets from Telegram channels.

## Project Structure

```text
radio ai/
├── api/
│   └── main.py                 # FastAPI inference server (/health, /predict)
├── config/
│   └── config.yaml             # Model, data, training, and API settings
├── data/
│   ├── raw/                    # Downloaded archives / raw images
│   └── processed/              # Stratified train / val / test ImageFolder splits
├── models/                     # Saved model checkpoints (best_model.pt)
├── scripts/
│   ├── download_from_telegram.py  # Download dataset files/archives from Telegram
│   └── prepare_dataset.py         # Extract/split class folders into train/val/test
├── src/
│   ├── dataset.py              # DataLoaders, augmentations, class weights
│   ├── model.py                # DenseNet121 / ResNet50 / EfficientNet-B0 wrapper
│   ├── gradcam.py              # Grad-CAM heatmap generation
│   ├── train.py                # Training loop with AMP, class weights & early stopping
│   └── evaluate.py             # Test metrics, ROC-AUC, confusion matrix & Grad-CAM samples
├── .env.example
├── .gitignore
└── requirements.txt
```

## 1. Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 2. Download Dataset from Telegram

1. Go to https://my.telegram.org -> **API development tools** and create an app to get your `TELEGRAM_API_ID` and `TELEGRAM_API_HASH`.
2. Copy `.env.example` to `.env` and fill in your credentials and channel (`@channel_name`, numeric ID, or invite link).
3. Run the downloader (you'll be prompted for your phone number and Telegram login code only once; the session is saved locally as `*.session` and ignored by git):

```powershell
# Preview matching files first (no download)
python scripts/download_from_telegram.py --list-only

# Download dataset archives (.zip, .tar, .tar.gz) and auto-extract into data/raw
python scripts/download_from_telegram.py --extract

# Or download specific extensions and limit message scan
python scripts/download_from_telegram.py --ext .zip .jpg .png --limit 100
```

> Tip: If the channel only shares external links (Google Drive, Kaggle, etc.) instead of direct file attachments, `--list-only` will print them out so you can grab them directly.

## 3. Prepare Dataset Splits

Organize images in class folders (e.g., `data/raw/NORMAL/`, `data/raw/PNEUMONIA/`), then run:

```powershell
python scripts/prepare_dataset.py --source data/raw --dest data/processed
```

This creates stratified `train/`, `val/`, and `test/` splits inside `data/processed/`.

## 4. Train & Evaluate

```powershell
python -m src.train
python -m src.evaluate
```

Best weights are saved to `models/best_model.pt`, training curves to `outputs/training_history.json`, and test outputs (confusion matrix + Grad-CAM examples) to `outputs/`.

## 5. Run the FastAPI Server

```powershell
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

- Health check: `GET http://localhost:8000/health`
- Swagger docs: `http://localhost:8000/docs`
- Inference: `POST http://localhost:8000/predict` (multipart file upload `file`, optional query param `include_gradcam=true`)

## Medical Disclaimer

This project is intended strictly for research and educational decision-support prototyping, not for clinical diagnosis or treatment decisions.
