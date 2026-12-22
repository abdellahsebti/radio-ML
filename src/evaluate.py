"""Evaluate trained Chest X-Ray checkpoint on the test split and save Grad-CAM samples.

Usage:
    python -m src.evaluate
    python -m src.evaluate --checkpoint models/best_model.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix, roc_auc_score
from torch.utils.data import DataLoader
from torchvision import datasets

from src.dataset import get_inference_transform
from src.gradcam import GradCAM, overlay_heatmap
from src.model import ChestXRayModel


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Chest X-Ray model on test split.")
    parser.add_argument("--config", type=str, default="config/config.yaml")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--num-gradcam", type=int, default=4, help="Number of sample Grad-CAM overlays to save.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(args.checkpoint or cfg["api"]["checkpoint_path"])
    outputs_dir = Path(cfg["training"]["outputs_dir"])
    outputs_dir.mkdir(parents=True, exist_ok=True)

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

    test_dir = Path(cfg["data"]["processed_dir"]) / "test"
    transform = get_inference_transform(img_size=img_size)
    test_ds = datasets.ImageFolder(test_dir, transform=transform)

    # Align test folders to checkpoint class_names by name (handles extra/missing
    # rare classes such as scoliosis_deformity that only exist in the test split
    # and prevents alphabetical index shifts for classes after them).
    ckpt_class_to_idx = {name: i for i, name in enumerate(class_names)}
    skipped_classes: dict[str, int] = {}
    aligned_samples: list[tuple[str, int]] = []
    for img_path, folder_idx in test_ds.samples:
        folder_name = test_ds.classes[folder_idx]
        if folder_name not in ckpt_class_to_idx:
            skipped_classes[folder_name] = skipped_classes.get(folder_name, 0) + 1
            continue
        aligned_samples.append((img_path, ckpt_class_to_idx[folder_name]))

    if skipped_classes:
        skipped_str = ", ".join(f"{k} ({v})" for k, v in sorted(skipped_classes.items()))
        print(f"Warning: skipping test class(es) absent from checkpoint: {skipped_str}")

    test_ds.samples = aligned_samples
    test_ds.targets = [label for _, label in aligned_samples]
    test_ds.classes = list(class_names)
    test_ds.class_to_idx = ckpt_class_to_idx

    test_loader = DataLoader(test_ds, batch_size=cfg["data"]["batch_size"], shuffle=False, num_workers=cfg["data"]["num_workers"])

    all_targets: list[int] = []
    all_preds: list[int] = []
    all_probs: list[np.ndarray] = []

    with torch.no_grad():
        for images, targets in test_loader:
            images = images.to(device)
            probs = torch.softmax(model(images), dim=1).cpu().numpy()
            all_probs.extend(probs)
            all_preds.extend(probs.argmax(axis=1).tolist())
            all_targets.extend(targets.numpy().tolist())

    probs_arr = np.asarray(all_probs)
    label_indices = list(range(len(class_names)))
    print("\nTest Classification Report:")
    print(classification_report(all_targets, all_preds, labels=label_indices, target_names=class_names, digits=4, zero_division=0))

    try:
        if len(class_names) == 2:
            auc = roc_auc_score(all_targets, probs_arr[:, 1])
        else:
            auc = roc_auc_score(all_targets, probs_arr, multi_class="ovr", average="macro", labels=label_indices)
        print(f"ROC-AUC: {auc:.4f}")
    except ValueError as e:
        print(f"ROC-AUC: n/a ({e})")

    cm = confusion_matrix(all_targets, all_preds, labels=label_indices)
    fig_size = max(6, len(class_names) * 0.55)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, cmap="Blues", colorbar=False, xticks_rotation=90 if len(class_names) > 8 else 0)
    ax.set_title("Test Confusion Matrix")
    cm_path = outputs_dir / "confusion_matrix.png"
    fig.tight_layout()
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)
    print(f"Saved confusion matrix to {cm_path}")

    # Save sample Grad-CAM overlays
    gradcam_dir = outputs_dir / "gradcam_samples"
    gradcam_dir.mkdir(parents=True, exist_ok=True)
    cam_engine = GradCAM(model, model.gradcam_layer)
    try:
        for idx in range(min(args.num_gradcam, len(test_ds.samples))):
            img_path, true_label = test_ds.samples[idx]
            pil_img = Image.open(img_path).convert("RGB")
            tensor = transform(pil_img).unsqueeze(0).to(device)
            heatmap, pred_idx, probs = cam_engine.generate(tensor)
            overlay = overlay_heatmap(pil_img, heatmap)
            out_file = gradcam_dir / f"sample_{idx}_true-{class_names[true_label]}_pred-{class_names[pred_idx]}.png"
            overlay.save(out_file)
        print(f"Saved {min(args.num_gradcam, len(test_ds.samples))} Grad-CAM sample(s) to {gradcam_dir}")
    finally:
        cam_engine.remove_hooks()


if __name__ == "__main__":
    main()
