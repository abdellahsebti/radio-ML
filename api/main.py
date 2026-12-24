"""FastAPI inference server for Chest X-Ray diagnosis with Grad-CAM overlays.

Supports both Option 2 multi-label checkpoints (BCEWithLogitsLoss + tuned per-class
thresholds + CLAHE/border crop) and legacy single-label softmax checkpoints.

Run:
    uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

from src.dataset import get_inference_transform, get_transforms
from src.gradcam import GradCAM, image_to_base64_png, overlay_heatmap
from src.model import ChestXRayModel

CONFIG_PATH = Path("config/config.yaml")
DEFAULT_MULTILABEL_CKPT = Path("models/best_model_multilabel.pt")

app = FastAPI(
    title="Radio AI — Chest X-Ray Diagnosis API",
    description="PyTorch multi-label Chest X-Ray classification service with Grad-CAM explainability.",
    version="0.2.0",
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
    "mode": None,
    "img_size": None,
    "clahe": False,
    "border_crop": 0.0,
    "thresholds": None,
    "device": torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    "checkpoint_path": None,
}


def load_model_state() -> None:
    cfg_ckpt = None
    default_img_size = 224
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        cfg_ckpt = Path(cfg["api"]["checkpoint_path"])
        default_img_size = int(cfg["data"]["img_size"])

    # Prefer Option 2 multi-label checkpoint when present
    if DEFAULT_MULTILABEL_CKPT.exists():
        ckpt_path = DEFAULT_MULTILABEL_CKPT
    elif cfg_ckpt is not None:
        ckpt_path = cfg_ckpt
    else:
        return

    _STATE["checkpoint_path"] = str(ckpt_path)
    if not ckpt_path.exists():
        return

    device = _STATE["device"]
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    class_names: list[str] = ckpt["class_names"]
    img_size = int(ckpt.get("img_size", default_img_size))
    is_multilabel = ckpt.get("mode") == "multilabel"
    use_clahe = bool(ckpt.get("clahe", False))
    border_crop = float(ckpt.get("border_crop", 0.0))
    thresholds = ckpt.get("thresholds")

    model = ChestXRayModel(
        num_classes=len(class_names),
        backbone=ckpt["backbone"],
        pretrained=False,
        dropout=ckpt.get("dropout", 0.3),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.eval()

    if use_clahe or border_crop > 0.0:
        _, transform = get_transforms(
            img_size=img_size,
            horizontal_flip=False,
            use_clahe=use_clahe,
            border_crop=border_crop,
        )
    else:
        transform = get_inference_transform(img_size=img_size)

    _STATE.update(
        {
            "model": model,
            "gradcam": GradCAM(model, model.gradcam_layer),
            "transform": transform,
            "class_names": class_names,
            "backbone": ckpt["backbone"],
            "mode": "multilabel" if is_multilabel else "singlelabel",
            "img_size": img_size,
            "clahe": use_clahe,
            "border_crop": border_crop,
            "thresholds": np.array(thresholds, dtype=np.float32) if thresholds is not None else None,
        }
    )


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
        "mode": _STATE["mode"],
        "backbone": _STATE["backbone"],
        "img_size": _STATE["img_size"],
        "clahe": _STATE["clahe"],
        "border_crop": _STATE["border_crop"],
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
    class_names: list[str] = _STATE["class_names"]
    is_multilabel = _STATE["mode"] == "multilabel"
    thr_arr: np.ndarray | None = _STATE["thresholds"]
    gradcam_b64: str | None = None

    if is_multilabel:
        with torch.no_grad():
            logits = _STATE["model"](input_tensor)[0]
            probs_np = torch.sigmoid(logits.float()).cpu().numpy()

        effective_thr = thr_arr if thr_arr is not None else np.full(len(class_names), 0.5, dtype=np.float32)
        flagged = [i for i in range(len(class_names)) if probs_np[i] >= effective_thr[i]]
        flagged_non_normal = [i for i in flagged if class_names[i].lower() != "normal"]
        if flagged_non_normal:
            pred_idx = max(flagged_non_normal, key=lambda i: probs_np[i])
        elif flagged:
            pred_idx = max(flagged, key=lambda i: probs_np[i])
        else:
            pred_idx = int(np.argmax(probs_np))

        if include_gradcam:
            heatmap, _, _ = _STATE["gradcam"].generate(input_tensor, class_idx=pred_idx)
            overlay = overlay_heatmap(pil_img, heatmap)
            gradcam_b64 = image_to_base64_png(overlay)

        detected_findings = [
            {
                "class": class_names[i],
                "probability": round(float(probs_np[i]), 4),
                "threshold": round(float(effective_thr[i]), 3),
            }
            for i in sorted(flagged, key=lambda k: probs_np[k], reverse=True)
        ]
        probabilities = {class_names[i]: round(float(probs_np[i]), 6) for i in range(len(class_names))}
        top_5 = [
            {"class": class_names[i], "probability": round(float(probs_np[i]), 4)}
            for i in np.argsort(probs_np)[::-1][: min(5, len(class_names))]
        ]
    else:
        if include_gradcam:
            heatmap, pred_idx, probs = _STATE["gradcam"].generate(input_tensor)
            overlay = overlay_heatmap(pil_img, heatmap)
            gradcam_b64 = image_to_base64_png(overlay)
        else:
            with torch.no_grad():
                logits = _STATE["model"](input_tensor)
                probs = torch.softmax(logits.float(), dim=1)[0]
                pred_idx = int(torch.argmax(probs).item())
        probs_np = probs.cpu().numpy()
        probabilities = {class_names[i]: round(float(probs_np[i]), 6) for i in range(len(class_names))}
        detected_findings = [
            {"class": class_names[pred_idx], "probability": round(float(probs_np[pred_idx]), 4), "threshold": None}
        ]
        top_5 = [
            {"class": class_names[i], "probability": round(float(probs_np[i]), 4)}
            for i in np.argsort(probs_np)[::-1][: min(5, len(class_names))]
        ]

    return {
        "mode": _STATE["mode"],
        "prediction": class_names[pred_idx],
        "confidence": probabilities[class_names[pred_idx]],
        "detected_findings": detected_findings,
        "top_5": top_5,
        "probabilities": probabilities,
        "gradcam_png_base64": gradcam_b64,
        "disclaimer": (
            "Research and educational decision-support output only. "
            "Not a clinical diagnosis; consult a qualified radiologist or physician."
        ),
    }
