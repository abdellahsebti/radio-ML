"""Training script for Chest X-Ray classification.

Default flags run Option 1 (standard weighted CrossEntropy with smoothed inverse-sqrt weights).
Optional Option 3 flags enable two-stage frozen-backbone warmup, differential learning rate,
Focal Loss, label smoothing, CLAHE, and border cropping.

Usage:
    # Option 1 (balanced 17-class baseline)
    python -m src.train

    # Option 3 (two-stage fine-tuning + Focal Loss + CLAHE + border crop)
    python -m src.train --loss focal --focal-gamma 2.0 --label-smoothing 0.05 --freeze-epochs 2 --backbone-lr-mult 0.2 --clahe --border-crop 0.04
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from sklearn.metrics import f1_score, recall_score, roc_auc_score
from tqdm import tqdm

from src.dataset import build_dataloaders, compute_class_weights
from src.model import ChestXRayModel


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class FocalLoss(nn.Module):
    """Multi-class Focal Loss with optional class weights and label smoothing."""

    def __init__(
        self,
        weight: torch.Tensor | None = None,
        gamma: float = 2.0,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.weight = weight
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(
            logits,
            targets,
            weight=self.weight,
            label_smoothing=self.label_smoothing,
            reduction="none",
        )
        pt = torch.exp(-F.cross_entropy(logits, targets, reduction="none"))
        loss = ((1.0 - pt) ** self.gamma) * ce
        return loss.mean()


def _get_head_params(model: ChestXRayModel) -> list[nn.Parameter]:
    net = model.net
    if hasattr(net, "classifier"):
        return list(net.classifier.parameters())
    if hasattr(net, "fc"):
        return list(net.fc.parameters())
    return list(model.parameters())[-2:]


def set_backbone_trainable(model: ChestXRayModel, trainable: bool) -> None:
    head_ids = {id(p) for p in _get_head_params(model)}
    for p in model.parameters():
        if id(p) not in head_ids:
            p.requires_grad = trainable


def build_optimizer(model: ChestXRayModel, lr: float, backbone_lr_mult: float, weight_decay: float):
    head_params = _get_head_params(model)
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids and p.requires_grad]
    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": lr * backbone_lr_mult})
    param_groups.append({"params": [p for p in head_params if p.requires_grad], "lr": lr})
    return torch.optim.AdamW(param_groups, weight_decay=weight_decay)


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
    all_labels = list(range(probs_arr.shape[1])) if probs_arr.ndim == 2 else None
    per_class_recall_arr = recall_score(
        all_targets, all_preds, labels=all_labels, average=None, zero_division=0
    )
    recall_macro = float(np.mean(per_class_recall_arr)) if len(per_class_recall_arr) else 0.0
    min_recall = float(np.min(per_class_recall_arr)) if len(per_class_recall_arr) else 0.0
    per_class_recall = [round(float(r), 4) for r in per_class_recall_arr]

    auc = None
    try:
        if probs_arr.shape[1] == 2:
            auc = float(roc_auc_score(all_targets, probs_arr[:, 1]))
        else:
            auc = float(roc_auc_score(all_targets, probs_arr, multi_class="ovr", average="macro"))
    except ValueError:
        auc = None

    return {
        "loss": avg_loss,
        "acc": acc,
        "f1": f1,
        "recall_macro": recall_macro,
        "min_recall": min_recall,
        "per_class_recall": per_class_recall,
        "auc": auc,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Chest X-Ray classification model.")
    parser.add_argument("--config", type=str, default="config/config.yaml")
    parser.add_argument("--init-from", type=str, default=None, help="Optional checkpoint (.pt) to initialize weights from.")
    parser.add_argument("--lr", type=float, default=None, help="Optional learning rate override.")
    parser.add_argument("--img-size", type=int, default=None, help="Optional image size override (e.g., 320).")
    # Option 3 opt-in flags (all default off so Option 1 stays clean)
    parser.add_argument("--loss", type=str, default="ce", choices=["ce", "focal"], help="Loss function.")
    parser.add_argument("--focal-gamma", type=float, default=2.0, help="Gamma for Focal Loss.")
    parser.add_argument("--label-smoothing", type=float, default=0.0, help="Label smoothing factor (e.g., 0.05).")
    parser.add_argument("--freeze-epochs", type=int, default=0, help="Freeze backbone for first N epochs (head warmup).")
    parser.add_argument("--backbone-lr-mult", type=float, default=1.0, help="Backbone LR multiplier relative to --lr.")
    parser.add_argument("--clahe", action="store_true", help="Apply CLAHE contrast normalization.")
    parser.add_argument("--border-crop", type=float, default=0.0, help="Trim outer fraction on each border (e.g., 0.04).")
    parser.add_argument("--save-prefix", type=str, default="", help="Optional prefix/suffix for checkpoint & history files.")
    parser.add_argument(
        "--select-metric",
        type=str,
        default="f1_recall",
        choices=["f1_recall", "f1", "recall", "auc"],
        help="Metric used for checkpoint saving and early stopping (f1_recall = 0.5*macro_f1 + 0.5*macro_recall).",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]
    if args.lr is not None:
        train_cfg["lr"] = args.lr
    if args.img_size is not None:
        data_cfg["img_size"] = args.img_size

    set_seed(data_cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_ds, train_loader, val_loader, _ = build_dataloaders(
        processed_dir=data_cfg["processed_dir"],
        img_size=data_cfg["img_size"],
        batch_size=data_cfg["batch_size"],
        num_workers=data_cfg["num_workers"],
        horizontal_flip=data_cfg.get("horizontal_flip", True),
        use_clahe=args.clahe,
        border_crop=args.border_crop,
    )

    class_names = train_ds.classes
    num_classes = len(class_names)
    print(
        f"Detected {num_classes} classes: {class_names} | train samples: {len(train_ds)} | "
        f"loss={args.loss} | img_size={data_cfg['img_size']} | clahe={args.clahe} | border_crop={args.border_crop}"
    )

    model = ChestXRayModel(
        num_classes=num_classes,
        backbone=model_cfg["backbone"],
        pretrained=model_cfg.get("pretrained", True) if not args.init_from else False,
        dropout=model_cfg.get("dropout", 0.3),
    ).to(device)

    if args.init_from:
        ckpt_path = Path(args.init_from)
        if not ckpt_path.exists():
            raise SystemExit(f"Checkpoint not found: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        src_state = ckpt["model_state_dict"]
        dst_state = model.state_dict()
        src_classes = ckpt.get("class_names", [])

        if src_classes == class_names:
            model.load_state_dict(src_state, strict=True)
            print(f"Loaded FULL checkpoint (backbone + head) from {ckpt_path} ({len(class_names)} matching classes).")
        else:
            filtered = {
                k: v for k, v in src_state.items()
                if k in dst_state and dst_state[k].shape == v.shape
            }
            missing, _ = model.load_state_dict(filtered, strict=False)
            print(
                f"Loaded BACKBONE weights from {ckpt_path} "
                f"({len(filtered)}/{len(dst_state)} tensors matched; head reinitialized "
                f"{len(src_classes)} -> {num_classes} classes)."
            )
            if missing:
                print(f"  Reinitialized layers: {missing}")

    class_weights = None
    if train_cfg.get("use_class_weights", True):
        class_weights = compute_class_weights(train_ds, device)
        print(f"Class weights: {[round(w, 3) for w in class_weights.tolist()]}")

    if args.loss == "focal":
        criterion: nn.Module = FocalLoss(
            weight=class_weights,
            gamma=args.focal_gamma,
            label_smoothing=args.label_smoothing,
        )
    else:
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)

    if args.freeze_epochs > 0:
        set_backbone_trainable(model, False)
        print(f"Stage 1: backbone FROZEN for epochs 1..{args.freeze_epochs} (head warmup).")

    optimizer = build_optimizer(model, train_cfg["lr"], args.backbone_lr_mult, train_cfg.get("weight_decay", 1e-4))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=train_cfg["epochs"])
    use_amp = bool(train_cfg.get("use_amp", True) and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    save_dir = Path(train_cfg["save_dir"])
    outputs_dir = Path(train_cfg["outputs_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    suffix = f"_{args.save_prefix.strip()}" if args.save_prefix.strip() else ""
    ckpt_out_path = save_dir / f"best_model{suffix}.pt"
    history_path = outputs_dir / f"training_history{suffix}.json"

    best_score = -1.0
    epochs_no_improve = 0
    patience = train_cfg.get("early_stopping_patience", 6)
    history: list[dict] = []

    for epoch in range(1, train_cfg["epochs"] + 1):
        if args.freeze_epochs > 0 and epoch == args.freeze_epochs + 1:
            set_backbone_trainable(model, True)
            optimizer = build_optimizer(model, train_cfg["lr"], args.backbone_lr_mult, train_cfg.get("weight_decay", 1e-4))
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, train_cfg["epochs"] - args.freeze_epochs)
            )
            print(f"Stage 2: backbone UNFROZEN (backbone_lr={train_cfg['lr'] * args.backbone_lr_mult:.2e}, head_lr={train_cfg['lr']:.2e}).")

        train_metrics = run_epoch(model, train_loader, criterion, device, optimizer, scaler, use_amp)
        val_metrics = (
            run_epoch(model, val_loader, criterion, device, None, None, use_amp)
            if val_loader is not None
            else train_metrics
        )
        scheduler.step()

        record = {"epoch": epoch, "lr": optimizer.param_groups[-1]["lr"], "train": train_metrics, "val": val_metrics}
        history.append(record)
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        if args.select_metric == "f1_recall":
            score = 0.5 * val_metrics["f1"] + 0.5 * val_metrics["recall_macro"]
        elif args.select_metric == "f1":
            score = val_metrics["f1"]
        elif args.select_metric == "recall":
            score = val_metrics["recall_macro"]
        else:
            score = val_metrics["auc"] if val_metrics["auc"] is not None else val_metrics["f1"]

        auc_str = f"{val_metrics['auc']:.4f}" if val_metrics["auc"] is not None else "n/a"
        print(
            f"Epoch {epoch:02d}/{train_cfg['epochs']} | "
            f"train loss={train_metrics['loss']:.4f} acc={train_metrics['acc']:.4f} | "
            f"val loss={val_metrics['loss']:.4f} acc={val_metrics['acc']:.4f} "
            f"f1={val_metrics['f1']:.4f} rec={val_metrics['recall_macro']:.4f} "
            f"min_rec={val_metrics['min_recall']:.4f} score({args.select_metric})={score:.4f} auc={auc_str}"
        )

        if score > best_score:
            best_score = score
            epochs_no_improve = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "backbone": model_cfg["backbone"],
                    "dropout": model_cfg.get("dropout", 0.3),
                    "img_size": data_cfg["img_size"],
                    "class_names": class_names,
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                    "select_metric": args.select_metric,
                    "loss": args.loss,
                    "clahe": args.clahe,
                    "border_crop": args.border_crop,
                },
                ckpt_out_path,
            )
            print(f"  -> Saved new best checkpoint to {ckpt_out_path} ({args.select_metric}={score:.4f})")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping triggered after {epoch} epochs.")
                break

    print(f"Training history saved to {history_path}")


if __name__ == "__main__":
    main()
