"""FastAPI inference server for Chest X-Ray diagnosis with Grad-CAM overlays.

Run:
    uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

import torch
import yaml
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

from src.dataset import get_inference_transform
from src.gradcam import GradCAM, image_to_base64_png, overlay_heatmap
from src.model import ChestXRayModel

CONFIG_PATH = Path("config/config.yaml")

app = FastAPI(
    title="Radio AI — Chest X-Ray Diagnosis API",
    description="PyTorch Chest X-Ray classification service with optional Grad-CAM explainability.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_STATE: dict[str, Any] = {
    "model": None,
    "gradcam": None,
    "transform": None,
    "class_names": [],
    "backbone": None,
    "device": torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    "checkpoint_path": None,
}


def load_model_state() -> None:
    if not CONFIG_PATH.exists():
        return
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    ckpt_path = Path(cfg["api"]["checkpoint_path"])
    _STATE["checkpoint_path"] = str(ckpt_path)
    if not ckpt_path.exists():
        return

    device = _STATE["device"]
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    class_names = ckpt["class_names"]
    img_size = ckpt.get("img_size", cfg["data"]["img_size"])

    model = ChestXRayModel(
        num_classes=len(class_names),
        backbone=ckpt["backbone"],
        pretrained=False,
        dropout=ckpt.get("dropout", 0.3),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    _STATE["model"] = model
    _STATE["gradcam"] = GradCAM(model, model.gradcam_layer)
    _STATE["transform"] = get_inference_transform(img_size=img_size)
    _STATE["class_names"] = class_names
    _STATE["backbone"] = ckpt["backbone"]


@app.on_event("startup")
def on_startup() -> None:
    load_model_state()


@app.on_event("shutdown")
def on_shutdown() -> None:
    if _STATE["gradcam"] is not None:
        _STATE["gradcam"].remove_hooks()


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": _STATE["model"] is not None,
        "checkpoint_path": _STATE["checkpoint_path"],
        "backbone": _STATE["backbone"],
        "classes": _STATE["class_names"],
        "device": str(_STATE["device"]),
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    include_gradcam: bool = Query(default=True, description="Include base64 PNG Grad-CAM overlay."),
) -> dict[str, Any]:
    if _STATE["model"] is None:
        raise HTTPException(
            status_code=503,
            detail=f"Model checkpoint not found at '{_STATE['checkpoint_path']}'. Train the model first.",
        )

    raw_bytes = await file.read()
    try:
        pil_img = Image.open(BytesIO(raw_bytes)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.")

    device = _STATE["device"]
    input_tensor = _STATE["transform"](pil_img).unsqueeze(0).to(device)

    class_names = _STATE["class_names"]
    gradcam_b64: str | None = None

    if include_gradcam:
        heatmap, pred_idx, probs = _STATE["gradcam"].generate(input_tensor)
        overlay = overlay_heatmap(pil_img, heatmap)
        gradcam_b64 = image_to_base64_png(overlay)
    else:
        with torch.no_grad():
            logits = _STATE["model"](input_tensor)
            probs = torch.softmax(logits, dim=1)[0]
            pred_idx = int(torch.argmax(probs).item())

    probabilities = {
        class_names[i]: round(float(probs[i].item()), 6) for i in range(len(class_names))
    }

    return {
        "prediction": class_names[pred_idx],
        "confidence": probabilities[class_names[pred_idx]],
        "probabilities": probabilities,
        "gradcam_png_base64": gradcam_b64,
        "disclaimer": (
            "Research and educational decision-support output only. "
            "Not a clinical diagnosis; consult a qualified radiologist or physician."
        ),
    }
