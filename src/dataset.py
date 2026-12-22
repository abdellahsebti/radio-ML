"""PyTorch Dataset/DataLoader helpers for Chest X-Ray classification."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class BorderCrop:
    """Trim a fixed fraction from each border to reduce scanner/text-marker shortcuts."""

    def __init__(self, frac: float = 0.04) -> None:
        self.frac = max(0.0, min(0.2, float(frac)))

    def __call__(self, img: Image.Image) -> Image.Image:
        if self.frac <= 0.0:
            return img
        w, h = img.size
        dx = int(round(w * self.frac))
        dy = int(round(h * self.frac))
        if w - 2 * dx < 16 or h - 2 * dy < 16:
            return img
        return img.crop((dx, dy, w - dx, h - dy))


class ApplyCLAHE:
    """Apply CLAHE contrast normalization to harmonize radiographs across data sources."""

    def __init__(self, clip_limit: float = 2.0, tile_grid_size: int = 8) -> None:
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size

    def __call__(self, img: Image.Image) -> Image.Image:
        gray = np.array(img.convert("L"))
        clahe = cv2.createCLAHE(
            clipLimit=self.clip_limit,
            tileGridSize=(self.tile_grid_size, self.tile_grid_size),
        )
        eq = clahe.apply(gray)
        return Image.fromarray(eq).convert("RGB")


def _base_preprocess(img_size: int, use_clahe: bool = False, border_crop: float = 0.0) -> list:
    ops: list = []
    if border_crop > 0.0:
        ops.append(BorderCrop(frac=border_crop))
    if use_clahe:
        ops.append(ApplyCLAHE())
    ops.append(transforms.Grayscale(num_output_channels=3))
    ops.append(transforms.Resize((img_size, img_size)))
    return ops


def get_transforms(
    img_size: int = 224,
    horizontal_flip: bool = True,
    use_clahe: bool = False,
    border_crop: float = 0.0,
) -> Tuple[transforms.Compose, transforms.Compose]:
    train_ops = _base_preprocess(img_size=img_size, use_clahe=use_clahe, border_crop=border_crop)
    if horizontal_flip:
        train_ops.append(transforms.RandomHorizontalFlip(p=0.5))
    train_ops.extend([
        transforms.RandomAffine(degrees=10, translate=(0.04, 0.04), scale=(0.95, 1.05)),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    eval_ops = transforms.Compose([
        *_base_preprocess(img_size=img_size, use_clahe=use_clahe, border_crop=border_crop),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return transforms.Compose(train_ops), eval_ops


def get_inference_transform(
    img_size: int = 224,
    use_clahe: bool = False,
    border_crop: float = 0.0,
) -> transforms.Compose:
    return transforms.Compose([
        *_base_preprocess(img_size=img_size, use_clahe=use_clahe, border_crop=border_crop),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def compute_class_weights(dataset: datasets.ImageFolder, device: torch.device) -> torch.Tensor:
    """Compute smoothed inverse-sqrt class weights clamped to [0.5, 5.0] to prevent gradient spikes."""
    counts = Counter(dataset.targets)
    num_classes = len(dataset.classes)
    total = sum(counts.values())
    raw = [((total / (num_classes * max(counts.get(i, 1), 1))) ** 0.5) for i in range(num_classes)]
    mean_w = sum(raw) / max(len(raw), 1)
    weights = [max(0.5, min(5.0, w / max(mean_w, 1e-8))) for w in raw]
    return torch.tensor(weights, dtype=torch.float32, device=device)


def build_dataloaders(
    processed_dir: str | Path,
    img_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 4,
    horizontal_flip: bool = True,
    use_clahe: bool = False,
    border_crop: float = 0.0,
):
    root = Path(processed_dir)
    train_dir = root / "train"
    val_dir = root / "val"
    test_dir = root / "test"

    if not train_dir.is_dir():
        raise FileNotFoundError(f"Training directory not found: {train_dir}")

    train_tf, eval_tf = get_transforms(
        img_size=img_size,
        horizontal_flip=horizontal_flip,
        use_clahe=use_clahe,
        border_crop=border_crop,
    )

    train_ds = datasets.ImageFolder(train_dir, transform=train_tf)
    val_ds = datasets.ImageFolder(val_dir, transform=eval_tf) if val_dir.is_dir() else None
    test_ds = datasets.ImageFolder(test_dir, transform=eval_tf) if test_dir.is_dir() else None

    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin) if val_ds else None
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin) if test_ds else None

    return train_ds, train_loader, val_loader, test_loader
