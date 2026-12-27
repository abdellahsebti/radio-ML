"""Colab-optimized Multi-label Chest X-Ray trainer (BCEWithLogitsLoss).

Includes all Google Colab upgrades built directly in:
  - Name-based classifier head mapping for --init-from (safely fine-tunes from a
    checkpoint with a different class count by copying matching class rows)
  - CUDA speedups (cudnn.benchmark, high float32 matmul precision, FP16 AMP)
  - Persistent, prefetched DataLoaders (drop_last=True on train)
  - Live Google Drive auto-backup (--backup-dir) saving history.json,
    last_epoch_ckpt.pt, best checkpoint, and optional per-epoch checkpoints

Usage (from repo root in Google Colab):
    python -m colab.train_multilabel_colab \
      --manifest data/multilabel_v3/multilabel_manifest.csv \
      --classes data/multilabel_v3/classes.json \
      --init-from models/best_model_multilabel_v2.pt \
      --save-path models/best_model_multilabel_v3.pt \
      --history-path outputs/multilabel_v3_history.json \
      --backup-dir /content/drive/MyDrive/dataset \
      --img-size 320 --batch-size 128 --lr 3e-4 --num-workers 2 \
      --epochs 20 --freeze-epochs 2 --max-pos-weight 3.0 \
      --clahe --border-crop 0.05
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.dataset import get_transforms
from src.model import ChestXRayModel


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class MultiLabelCXRDataset(Dataset):
    def __init__(self, rows: list[tuple[str, list[int]]], num_classes: int, transform=None) -> None:
        self.rows = rows
        self.num_classes = num_classes
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        img_path, label_indices = self.rows[idx]
        img = Image.open(img_path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        target = torch.zeros(self.num_classes, dtype=torch.float32)
        for li in label_indices:
            target[li] = 1.0
        return img, target


def load_manifest(manifest_path: Path, classes_path: Path):
    with open(classes_path, "r", encoding="utf-8") as f:
        class_names: list[str] = json.load(f)
    cls_to_idx = {c: i for i, c in enumerate(class_names)}

    splits: dict[str, list[tuple[str, list[int]]]] = {"train": [], "val": [], "test": []}
    with open(manifest_path, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            split = row["split"]
            if split not in splits:
                continue
            labels = [cls_to_idx[lbl] for lbl in row["labels"].split("|") if lbl in cls_to_idx]
            if not labels:
                continue
            splits[split].append((row["image_path"], labels))
    return class_names, splits


def compute_pos_weight(
    train_rows: list[tuple[str, list[int]]],
    num_classes: int,
    device: torch.device,
    max_pos_weight: float = 3.0,
) -> torch.Tensor:
    """Smoothed inverse-sqrt positive class weight clamped to [1.0, max_pos_weight]."""
    pos = np.zeros(num_classes, dtype=np.float64)
    n = max(len(train_rows), 1)
    for _, label_indices in train_rows:
        for li in label_indices:
            pos[li] += 1.0
    neg = np.maximum(n - pos, 1.0)
    pos = np.maximum(pos, 1.0)
    raw = np.sqrt(neg / pos)
    clamped = np.clip(raw, 1.0, max_pos_weight)
    return torch.tensor(clamped, dtype=torch.float32, device=device)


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


def load_checkpoint_with_class_mapping(
    model: ChestXRayModel,
    init_path: Path,
    class_names: list[str],
    device: torch.device,
) -> None:
    """Loads matching backbone weights and maps classifier rows by class name."""
    init_ckpt = torch.load(init_path, map_location=device, weights_only=False)
    src_sd = init_ckpt["model_state_dict"]
    dst_sd = model.state_dict()
    src_classes = init_ckpt.get("class_names", [])
    src_map = {c: i for i, c in enumerate(src_classes)}

    mapped_sd: dict[str, torch.Tensor] = {}
    head_mapped = 0
    for k, v in src_sd.items():
        if k in dst_sd and dst_sd[k].shape == v.shape:
            mapped_sd[k] = v
        elif (
            k.endswith(".weight")
            and v.ndim == 2
            and k in dst_sd
            and v.shape[1] == dst_sd[k].shape[1]
            and src_classes
        ):
            new_w = dst_sd[k].clone()
            for j, cname in enumerate(class_names):
                if cname in src_map:
                    new_w[j] = v[src_map[cname]]
                    head_mapped += 1
            mapped_sd[k] = new_w
        elif k.endswith(".bias") and v.ndim == 1 and k in dst_sd and src_classes:
            new_b = dst_sd[k].clone()
            for j, cname in enumerate(class_names):
                if cname in src_map:
                    new_b[j] = v[src_map[cname]]
            mapped_sd[k] = new_b

    missing, unexpected = model.load_state_dict(mapped_sd, strict=False)
    print(f"Mapped {head_mapped}/{len(class_names)} matching classifier class weights from checkpoint.")
    print(
        f"Initialized weights from {init_path} (ep. {init_ckpt.get('epoch')}) | "
        f"missing={len(missing)} unexpected={len(unexpected)}"
    )


def find_best_thresholds(targets: np.ndarray, probs: np.ndarray) -> np.ndarray:
    thresholds = np.full(targets.shape[1], 0.5, dtype=np.float32)
    grid = np.linspace(0.2, 0.8, 13)
    for c in range(targets.shape[1]):
        y = targets[:, c]
        if y.sum() == 0 or y.sum() == len(y):
            continue
        best_f1 = -1.0
        best_t = 0.5
        for t in grid:
            score = f1_score(y, (probs[:, c] >= t).astype(int), zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_t = float(t)
        thresholds[c] = best_t
    return thresholds


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    use_amp: bool = False,
):
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    n_samples = 0
    all_targets: list[np.ndarray] = []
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

        probs = torch.sigmoid(logits.detach()).cpu().numpy()
        total_loss += loss.item() * images.size(0)
        n_samples += images.size(0)
        all_targets.append(targets.cpu().numpy())
        all_probs.append(probs)
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    y_true = np.concatenate(all_targets, axis=0)
    y_prob = np.concatenate(all_probs, axis=0)
    avg_loss = total_loss / max(n_samples, 1)

    preds_05 = (y_prob >= 0.5).astype(int)
    f1_macro = float(f1_score(y_true, preds_05, average="macro", zero_division=0))

    aucs = []
    for c in range(y_true.shape[1]):
        if y_true[:, c].sum() > 0 and y_true[:, c].sum() < len(y_true):
            aucs.append(roc_auc_score(y_true[:, c], y_prob[:, c]))
    auc_macro = float(np.mean(aucs)) if aucs else None

    return {"loss": avg_loss, "f1": f1_macro, "auc": auc_macro}, y_true, y_prob


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab-optimized multi-label Chest X-Ray trainer.")
    parser.add_argument("--manifest", type=str, default="data/multilabel_v3/multilabel_manifest.csv")
    parser.add_argument("--classes", type=str, default="data/multilabel_v3/classes.json")
    parser.add_argument("--backbone", type=str, default="densenet121", choices=["densenet121", "resnet50", "efficientnet_b0"])
    parser.add_argument("--img-size", type=int, default=320)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--backbone-lr-mult", type=float, default=0.3)
    parser.add_argument("--freeze-epochs", type=int, default=2)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--clahe", action="store_true")
    parser.add_argument("--border-crop", type=float, default=0.05)
    parser.add_argument("--max-pos-weight", type=float, default=3.0)
    parser.add_argument("--no-hflip", action="store_true")
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--init-from", type=str, default=None)
    parser.add_argument("--save-path", type=str, default="models/best_model_multilabel_v3.pt")
    parser.add_argument("--history-path", type=str, default="outputs/multilabel_v3_history.json")
    parser.add_argument("--backup-dir", type=str, default=None, help="Google Drive folder for live per-epoch backups.")
    parser.add_argument("--keep-all-epochs", action="store_true", help="Also save epoch_XX_<name>.pt every epoch to --backup-dir.")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    print(f"Using device: {device}")

    class_names, splits = load_manifest(Path(args.manifest), Path(args.classes))
    num_classes = len(class_names)
    print(
        f"Multi-label classes ({num_classes}): {class_names}\n"
        f"Rows -> train={len(splits['train'])} | val={len(splits['val'])} | test={len(splits['test'])}"
    )

    train_tf, eval_tf = get_transforms(
        img_size=args.img_size,
        horizontal_flip=not args.no_hflip,
        use_clahe=args.clahe,
        border_crop=args.border_crop,
    )
    train_ds = MultiLabelCXRDataset(splits["train"], num_classes, transform=train_tf)
    val_ds = MultiLabelCXRDataset(splits["val"], num_classes, transform=eval_tf)

    pin = torch.cuda.is_available()
    pw = args.num_workers > 0
    pf = 4 if pw else None
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin,
        persistent_workers=pw,
        prefetch_factor=pf,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin,
        persistent_workers=pw,
        prefetch_factor=pf,
    )

    model = ChestXRayModel(
        num_classes=num_classes,
        backbone=args.backbone,
        pretrained=args.init_from is None,
        dropout=args.dropout,
    ).to(device)

    if args.init_from:
        init_path = Path(args.init_from)
        if not init_path.exists():
            raise SystemExit(f"--init-from checkpoint not found: {init_path}")
        load_checkpoint_with_class_mapping(model, init_path, class_names, device)

    pos_weight = compute_pos_weight(splits["train"], num_classes, device, max_pos_weight=args.max_pos_weight)
    print(f"pos_weight (max={args.max_pos_weight}): {[round(w, 2) for w in pos_weight.tolist()]}")
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    if args.freeze_epochs > 0:
        set_backbone_trainable(model, False)
        print(f"Stage 1: backbone FROZEN for epochs 1..{args.freeze_epochs} (head warmup).")
    optimizer = build_optimizer(model, args.lr, args.backbone_lr_mult, args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    history_path = Path(args.history_path)
    history_path.parent.mkdir(parents=True, exist_ok=True)

    backup_dir = Path(args.backup_dir) if args.backup_dir else None
    if backup_dir is not None:
        backup_dir.mkdir(parents=True, exist_ok=True)
        print(f"Auto-backup enabled -> {backup_dir}")

    best_score = -1.0
    no_improve = 0
    history: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        if args.freeze_epochs > 0 and epoch == args.freeze_epochs + 1:
            set_backbone_trainable(model, True)
            optimizer = build_optimizer(model, args.lr, args.backbone_lr_mult, args.weight_decay)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, args.epochs - args.freeze_epochs)
            )
            print(
                f"Stage 2: backbone UNFROZEN "
                f"(backbone_lr={args.lr * args.backbone_lr_mult:.2e}, head_lr={args.lr:.2e})."
            )

        train_metrics, _, _ = run_epoch(model, train_loader, criterion, device, optimizer, scaler, use_amp)
        val_metrics, y_true_val, y_prob_val = run_epoch(model, val_loader, criterion, device, None, None, use_amp)
        scheduler.step()

        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        if backup_dir is not None:
            hist_dst = backup_dir / history_path.name
            if history_path.resolve() != hist_dst.resolve():
                shutil.copy2(history_path, hist_dst)
            print(f"  -> Backed up train history to {hist_dst}")
            last_ckpt = {
                "mode": "multilabel",
                "model_state_dict": model.state_dict(),
                "backbone": args.backbone,
                "dropout": args.dropout,
                "img_size": args.img_size,
                "class_names": class_names,
                "epoch": epoch,
                "val_metrics": val_metrics,
                "clahe": args.clahe,
                "border_crop": args.border_crop,
            }
            torch.save(last_ckpt, backup_dir / "last_epoch_ckpt.pt")
            if args.keep_all_epochs:
                torch.save(last_ckpt, backup_dir / f"epoch_{epoch:02d}_{save_path.name}")
                print(f"  -> Saved Drive checkpoint: epoch_{epoch:02d}_{save_path.name}")

        score = val_metrics["auc"] if val_metrics["auc"] is not None else val_metrics["f1"]
        auc_str = f"{val_metrics['auc']:.4f}" if val_metrics["auc"] is not None else "n/a"
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train loss={train_metrics['loss']:.4f} f1={train_metrics['f1']:.4f} | "
            f"val loss={val_metrics['loss']:.4f} f1={val_metrics['f1']:.4f} auc={auc_str}"
        )

        if score > best_score:
            best_score = score
            no_improve = 0
            best_thresholds = find_best_thresholds(y_true_val, y_prob_val)
            torch.save(
                {
                    "mode": "multilabel",
                    "model_state_dict": model.state_dict(),
                    "backbone": args.backbone,
                    "dropout": args.dropout,
                    "img_size": args.img_size,
                    "class_names": class_names,
                    "thresholds": best_thresholds.tolist(),
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                    "clahe": args.clahe,
                    "border_crop": args.border_crop,
                },
                save_path,
            )
            print(f"  -> Saved new best multi-label checkpoint to {save_path}")
            if backup_dir is not None:
                shutil.copy2(save_path, backup_dir / save_path.name)
                print(f"  -> Backed up BEST checkpoint to {backup_dir / save_path.name}")
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"Early stopping triggered after {epoch} epochs.")
                break

    print(f"Multi-label training history saved to {history_path}")


if __name__ == "__main__":
    main()
