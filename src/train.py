"""Training script for Chest X-Ray classification.

Usage:
    python -m src.train
    python -m src.train --config config/config.yaml
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import f1_score, roc_auc_score
from tqdm import tqdm

from src.dataset import build_dataloaders, compute_class_weights
from src.model import ChestXRayModel


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    use_amp: bool = False,
):
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    all_targets: list[int] = []
    all_preds: list[int] = []
    all_probs: list[np.ndarray] = []

    pbar = tqdm(loader, leave=False, desc="train" if is_train else "val")
    for images, targets in pbar:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            with torch.amp.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
                logits = model(images)
                loss = criterion(logits, targets)

            if is_train:
                if scaler is not None and use_amp and device.type == "cuda":
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

        probs = torch.softmax(logits.detach(), dim=1).cpu().numpy()
        preds = probs.argmax(axis=1)

        total_loss += loss.item() * images.size(0)
        all_targets.extend(targets.cpu().numpy().tolist())
        all_preds.extend(preds.tolist())
        all_probs.extend(probs)
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    n = max(len(all_targets), 1)
    avg_loss = total_loss / n
    acc = float(np.mean(np.array(all_preds) == np.array(all_targets)))
    f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))

    probs_arr = np.asarray(all_probs)
    auc = None
    try:
        if probs_arr.shape[1] == 2:
            auc = float(roc_auc_score(all_targets, probs_arr[:, 1]))
        else:
            auc = float(roc_auc_score(all_targets, probs_arr, multi_class="ovr", average="macro"))
    except ValueError:
        auc = None

    return {"loss": avg_loss, "acc": acc, "f1": f1, "auc": auc}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Chest X-Ray classification model.")
    parser.add_argument("--config", type=str, default="config/config.yaml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]

    set_seed(data_cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_ds, train_loader, val_loader, _ = build_dataloaders(
        processed_dir=data_cfg["processed_dir"],
        img_size=data_cfg["img_size"],
        batch_size=data_cfg["batch_size"],
        num_workers=data_cfg["num_workers"],
        horizontal_flip=data_cfg.get("horizontal_flip", True),
    )

    class_names = train_ds.classes
    num_classes = len(class_names)
    print(f"Detected {num_classes} classes: {class_names} | train samples: {len(train_ds)}")

    model = ChestXRayModel(
        num_classes=num_classes,
        backbone=model_cfg["backbone"],
        pretrained=model_cfg.get("pretrained", True),
        dropout=model_cfg.get("dropout", 0.3),
    ).to(device)

    class_weights = None
    if train_cfg.get("use_class_weights", True):
        class_weights = compute_class_weights(train_ds, device)
        print(f"Class weights: {[round(w, 3) for w in class_weights.tolist()]}")

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg["lr"],
        weight_decay=train_cfg.get("weight_decay", 1e-4),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=train_cfg["epochs"])
    use_amp = bool(train_cfg.get("use_amp", True) and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    save_dir = Path(train_cfg["save_dir"])
    outputs_dir = Path(train_cfg["outputs_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    best_score = -1.0
    epochs_no_improve = 0
    patience = train_cfg.get("early_stopping_patience", 6)
    history: list[dict] = []

    for epoch in range(1, train_cfg["epochs"] + 1):
        train_metrics = run_epoch(model, train_loader, criterion, device, optimizer, scaler, use_amp)
        val_metrics = (
            run_epoch(model, val_loader, criterion, device, None, None, use_amp)
            if val_loader is not None
            else train_metrics
        )
        scheduler.step()

        record = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], "train": train_metrics, "val": val_metrics}
        history.append(record)

        score = val_metrics["auc"] if val_metrics["auc"] is not None else val_metrics["f1"]
        auc_str = f"{val_metrics['auc']:.4f}" if val_metrics["auc"] is not None else "n/a"
        print(
            f"Epoch {epoch:02d}/{train_cfg['epochs']} | "
            f"train loss={train_metrics['loss']:.4f} acc={train_metrics['acc']:.4f} | "
            f"val loss={val_metrics['loss']:.4f} acc={val_metrics['acc']:.4f} "
            f"f1={val_metrics['f1']:.4f} auc={auc_str}"
        )

        if score > best_score:
            best_score = score
            epochs_no_improve = 0
            ckpt_path = save_dir / "best_model.pt"
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "backbone": model_cfg["backbone"],
                    "dropout": model_cfg.get("dropout", 0.3),
                    "img_size": data_cfg["img_size"],
                    "class_names": class_names,
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                },
                ckpt_path,
            )
            print(f"  -> Saved new best checkpoint to {ckpt_path}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping triggered after {epoch} epochs.")
                break

    history_path = outputs_dir / "training_history.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"Training history saved to {history_path}")


if __name__ == "__main__":
    main()
