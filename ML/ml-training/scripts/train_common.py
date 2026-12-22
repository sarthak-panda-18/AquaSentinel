"""Shared PyTorch training utilities for AquaSentinel ML 2.0."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from preprocessing import decode_image_with_exif, resize_with_letterbox


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)


def build_backbone(arch: str, num_classes: int, pretrained: bool = True):
    import torch.nn as nn
    from torchvision import models

    if arch == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model
    if arch == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_large(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model
    if arch == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model
    raise ValueError(f"Unsupported architecture: {arch}")


def load_split_rows(
    split_csv: Path,
    label_col: str,
    allowed_classes: List[str],
    repo_root: Path,
) -> Dict[str, List[Tuple[Path, int]]]:
    class_to_idx = {c: i for i, c in enumerate(allowed_classes)}
    splits: Dict[str, List[Tuple[Path, int]]] = {"train": [], "val": [], "test": []}
    if not split_csv.exists():
        return splits
    with open(split_csv, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            label = (row.get(label_col) or "").strip()
            split = (row.get("split") or "").strip().lower()
            if label not in class_to_idx or split not in splits:
                continue
            p = Path(row["image_path"])
            if not p.is_absolute():
                p = repo_root / p
            if p.is_file():
                splits[split].append((p, class_to_idx[label]))
    return splits


def make_datasets_and_loaders(
    splits: Dict[str, List[Tuple[Path, int]]],
    num_classes: int,
    train_cfg: dict,
):
    import torch
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms

    img_size = train_cfg["image_size"]
    pad_rgb = tuple(train_cfg["pad_color_rgb"])
    mean = train_cfg["normalization_mean"]
    std = train_cfg["normalization_std"]
    aug_cfg = train_cfg["augmentation"]

    train_tf = transforms.Compose(
        [
            transforms.RandomHorizontalFlip() if aug_cfg.get("random_horizontal_flip", True) else transforms.Lambda(lambda x: x),
            transforms.ColorJitter(
                brightness=aug_cfg.get("color_jitter_brightness", 0.2),
                contrast=aug_cfg.get("color_jitter_contrast", 0.2),
                saturation=aug_cfg.get("color_jitter_saturation", 0.15),
            ),
            transforms.RandomRotation(aug_cfg.get("random_rotation_degrees", 10)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    class AquaDataset(Dataset):
        def __init__(self, items: List[Tuple[Path, int]], tf):
            self.items = items
            self.tf = tf

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int):
            path, label = self.items[idx]
            with open(path, "rb") as f:
                img = decode_image_with_exif(f.read())
            img = resize_with_letterbox(img, target_size=img_size, pad_color_rgb=pad_rgb)
            return self.tf(img), label

    loaders = {}
    for split_name, items in splits.items():
        if not items:
            continue
        tf = train_tf if split_name == "train" else eval_tf
        loaders[split_name] = DataLoader(
            AquaDataset(items, tf),
            batch_size=train_cfg["batch_size"],
            shuffle=(split_name == "train"),
            num_workers=0,
        )

    counts = np.zeros(num_classes, dtype=np.float32)
    for _, lbl in splits["train"]:
        counts[lbl] += 1.0
    raw_w = np.where(counts > 0, np.sqrt(counts.sum() / np.maximum(counts, 1.0)), 1.0)
    weights = raw_w / np.mean(raw_w)
    class_weights = torch.tensor(weights, dtype=torch.float32)
    return loaders, class_weights


def train_model(
    arch: str,
    classes: List[str],
    splits: Dict[str, List[Tuple[Path, int]]],
    train_cfg: dict,
    out_dir: Path,
    task_name: str,
) -> Optional[Path]:
    import torch
    import torch.nn as nn

    if len(splits["train"]) < len(classes) or len(splits["val"]) == 0:
        print(
            f"[SKIP] Insufficient data to train {task_name} ({arch}): "
            f"train={len(splits['train'])}, val={len(splits['val'])}, classes={len(classes)}"
        )
        return None

    set_seed(train_cfg["seed"])
    device = torch.device("cpu")
    loaders, class_weights = make_datasets_and_loaders(splits, len(classes), train_cfg)

    model = build_backbone(arch, num_classes=len(classes), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device),
        label_smoothing=float(train_cfg.get("label_smoothing", 0.0)),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=min(float(train_cfg["learning_rate"]), 1.5e-4),
        weight_decay=max(float(train_cfg["weight_decay"]), 5e-4),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(train_cfg["epochs"]))

    best_val_loss = float("inf")
    patience = int(train_cfg.get("early_stopping_patience", 5))
    no_improve = 0
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{task_name}_{arch}_best.pt"
    history = []

    for epoch in range(1, int(train_cfg["epochs"]) + 1):
        model.train()
        train_loss = 0.0
        for x, y in loaders["train"]:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.item()) * len(y)
        train_loss /= max(1, len(splits["train"]))

        model.eval()
        val_loss = 0.0
        correct = 0
        with torch.no_grad():
            for x, y in loaders["val"]:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                val_loss += float(criterion(logits, y).item()) * len(y)
                correct += int((logits.argmax(dim=1) == y).sum().item())
        val_loss /= max(1, len(splits["val"]))
        val_acc = correct / max(1, len(splits["val"]))
        scheduler.step()
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_acc": val_acc})
        print(f"[{task_name}/{arch}] epoch={epoch} train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            no_improve = 0
            torch.save(
                {
                    "arch": arch,
                    "task": task_name,
                    "classes": classes,
                    "state_dict": model.state_dict(),
                    "best_val_loss": best_val_loss,
                },
                ckpt_path,
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"[{task_name}/{arch}] Early stopping at epoch {epoch}")
                break

    with open(out_dir / f"{task_name}_{arch}_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    return ckpt_path
