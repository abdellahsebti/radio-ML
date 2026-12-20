"""PyTorch Dataset/DataLoader helpers for Chest X-Ray classification."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Tuple

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms(img_size: int = 224, horizontal_flip: bool = True) -> Tuple[transforms.Compose, transforms.Compose]:
    train_ops = [
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((img_size, img_size)),
    ]
    if horizontal_flip:
        train_ops.append(transforms.RandomHorizontalFlip(p=0.5))
    train_ops.extend([
        transforms.RandomAffine(degrees=10, translate=(0.04, 0.04), scale=(0.95, 1.05)),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    eval_ops = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return transforms.Compose(train_ops), eval_ops


def get_inference_transform(img_size: int = 224) -> transforms.Compose:
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def compute_class_weights(dataset: datasets.ImageFolder, device: torch.device) -> torch.Tensor:
    counts = Counter(dataset.targets)
    num_classes = len(dataset.classes)
    total = sum(counts.values())
    weights = [total / (num_classes * max(counts.get(i, 1), 1)) for i in range(num_classes)]
    return torch.tensor(weights, dtype=torch.float32, device=device)


def build_dataloaders(
    processed_dir: str | Path,
    img_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 4,
    horizontal_flip: bool = True,
):
    root = Path(processed_dir)
    train_dir = root / "train"
    val_dir = root / "val"
    test_dir = root / "test"

    if not train_dir.is_dir():
        raise FileNotFoundError(f"Training directory not found: {train_dir}")

    train_tf, eval_tf = get_transforms(img_size=img_size, horizontal_flip=horizontal_flip)

    train_ds = datasets.ImageFolder(train_dir, transform=train_tf)
    val_ds = datasets.ImageFolder(val_dir, transform=eval_tf) if val_dir.is_dir() else None
    test_ds = datasets.ImageFolder(test_dir, transform=eval_tf) if test_dir.is_dir() else None

    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin) if val_ds else None
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin) if test_ds else None

    return train_ds, train_loader, val_loader, test_loader
