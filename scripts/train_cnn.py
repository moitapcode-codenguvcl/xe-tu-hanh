#!/usr/bin/env python3
"""Train a compact 3-conv-layer PyTorch CPU CNN for 5-class obstacle classification."""

import argparse
import csv
import json
import os
import random
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image as PILImage
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import yaml


class ObstacleCNN(nn.Module):
    """Compact 3-layer CNN (Conv2d + BatchNorm2d + ReLU + Pool) + FC for 5 obstacle classes.

    Computes 1st and 2nd horizontal spatial derivatives (dx, d2x) inside forward() so the
    3 convolutional layers can distinguish the smooth curved horizontal shading gradient of
    cylinders from the flat faces and sharp vertical corner edges of boxes, regardless of color.
    """

    def __init__(self, num_classes: int = 5) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Conv Block 1: (9, H, W) -> (48, H/2, W/2)
            nn.Conv2d(9, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Conv Block 2: (48, H/2, W/2) -> (96, H/4, W/4)
            nn.Conv2d(48, 96, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Conv Block 3: (96, H/4, W/4) -> (160, 4, 4)
            nn.Conv2d(96, 160, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(160),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.20),
            nn.Linear(160 * 4 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dx = torch.zeros_like(x)
        dx[:, :, :, 1:] = (x[:, :, :, 1:] - x[:, :, :, :-1]) * 12.0
        d2x = torch.zeros_like(x)
        d2x[:, :, :, 1:-1] = (x[:, :, :, 2:] - 2.0 * x[:, :, :, 1:-1] + x[:, :, :, :-2]) * 20.0
        feat_in = torch.cat([x, torch.clamp(dx, -2.0, 2.0), torch.clamp(d2x, -2.0, 2.0)], dim=1)
        return self.classifier(self.features(feat_in))


class ObstacleImageDataset(Dataset):
    """Dataset loading resized RGB images from CSV label manifest with CPU augmentations."""

    def __init__(
        self,
        dataset_dir: str,
        csv_filename: str,
        image_size: int = 64,
        augment: bool = False,
    ) -> None:
        self.dataset_dir = dataset_dir
        self.image_size = image_size
        self.augment = augment
        self.samples: List[Tuple[np.ndarray, int, str]] = []

        csv_path = os.path.join(dataset_dir, csv_filename)
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                img_path = os.path.join(dataset_dir, row["filepath"])
                with PILImage.open(img_path) as pil_img:
                    rgb = np.array(pil_img.convert("RGB").resize((image_size, image_size)), dtype=np.float32) / 255.0
                self.samples.append((rgb, int(row["class_idx"]), row["filepath"]))

    def __len__(self) -> int:
        return len(self.samples)

    def _apply_augmentation(self, img: np.ndarray, cls_idx: int) -> np.ndarray:
        h, w, _ = img.shape

        # 1. Random horizontal flip (NO vertical flip)
        if random.random() < 0.5:
            img = img[:, ::-1, :].copy()

        # 2. Slight translation / random crop (pad by 3 pixels using edge values, crop HxW)
        if random.random() < 0.70:
            pad = 3
            padded = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
            y0 = random.randint(0, 2 * pad)
            x0 = random.randint(0, 2 * pad)
            img = padded[y0 : y0 + h, x0 : x0 + w, :]

        # 3. Hue rotation, saturation jitter, and grayscale conversion so CNN cannot rely on color
        lum = img.mean(axis=2, keepdims=True)
        chroma = img - lum
        if random.random() < 0.30:
            # Grayscale or near-grayscale (saturation 0.0 .. 0.15)
            sat = random.uniform(0.0, 0.15)
            img = lum + sat * chroma
        else:
            theta = random.uniform(-3.14159265, 3.14159265) if random.random() < 0.70 else 0.0
            sat = random.uniform(0.35, 1.35)
            u1 = np.array([1.0, -1.0, 0.0], dtype=np.float32) * 0.70710678
            u2 = np.array([1.0, 1.0, -2.0], dtype=np.float32) * 0.40824829
            c1 = np.sum(chroma * u1, axis=2, keepdims=True)
            c2 = np.sum(chroma * u2, axis=2, keepdims=True)
            ct, st = float(np.cos(theta)), float(np.sin(theta))
            c1_rot = sat * (c1 * ct - c2 * st)
            c2_rot = sat * (c1 * st + c2 * ct)
            img = lum + c1_rot * u1 + c2_rot * u2

        # 4. Brightness & contrast jitter + mild per-channel color jitter
        brightness = random.uniform(-0.10, 0.10)
        contrast = random.uniform(0.85, 1.15)
        mean_val = img.mean(axis=(0, 1), keepdims=True)
        img = (img - mean_val) * contrast + mean_val + brightness

        if random.random() < 0.30:
            ch_scales = np.array([random.uniform(0.85, 1.15) for _ in range(3)], dtype=np.float32)
            img = img * ch_scales.reshape(1, 1, 3)

        # 5. Mild Gaussian noise (std=0.002 so smooth cylinder shading gradient is preserved)
        if random.random() < 0.4:
            noise = np.random.normal(0.0, 0.002, size=img.shape).astype(np.float32)
            img = img + noise

        return np.clip(img, 0.0, 1.0)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img, cls_idx, _ = self.samples[idx]
        arr = img.copy()
        if self.augment:
            arr = self._apply_augmentation(arr, cls_idx)
        tensor = torch.from_numpy(arr.transpose(2, 0, 1)).float()
        tensor = (tensor - 0.5) / 0.5
        return tensor, cls_idx


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    num_classes: int,
) -> Tuple[float, float, np.ndarray]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    conf_mat = np.zeros((num_classes, num_classes), dtype=np.int64)

    with torch.no_grad():
        for x, y in loader:
            logits = model(x)
            loss = criterion(logits, y)
            preds = logits.argmax(dim=1)
            total_loss += float(loss.item()) * x.size(0)
            total_correct += int((preds == y).sum().item())
            total_samples += int(x.size(0))
            for t_lbl, p_lbl in zip(y.numpy(), preds.numpy()):
                conf_mat[int(t_lbl), int(p_lbl)] += 1

    avg_loss = total_loss / max(1, total_samples)
    acc = total_correct / max(1, total_samples)
    return avg_loss, acc, conf_mat


def format_confusion_matrix_table(conf_mat: np.ndarray, classes: List[str]) -> str:
    col_w = max(10, max(len(c) for c in classes) + 2)
    header = f"{'True \\ Pred':<{col_w}} | " + " | ".join(f"{c:>{col_w}}" for c in classes) + " | Recall"
    sep = "-" * len(header)
    lines = [header, sep]
    for i, cls_name in enumerate(classes):
        row_sum = int(conf_mat[i].sum())
        rec = (100.0 * conf_mat[i, i] / row_sum) if row_sum > 0 else 0.0
        row_str = f"{cls_name:<{col_w}} | " + " | ".join(f"{int(conf_mat[i, j]):>{col_w}d}" for j in range(len(classes)))
        row_str += f" | {rec:5.1f}%"
        lines.append(row_str)
    return "\n".join(lines)


def main() -> None:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    pkg_root = os.path.abspath(os.path.join(script_dir, ".."))

    parser = argparse.ArgumentParser(description="Train 3-layer CNN for obstacle classification")
    parser.add_argument(
        "--config",
        type=str,
        default=os.path.join(pkg_root, "config", "cnn_params.yaml"),
        help="Path to cnn_params.yaml",
    )
    parser.add_argument(
        "--dataset-dir",
        type=str,
        default=os.path.join(pkg_root, "dataset"),
        help="Path to dataset directory",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg_all = yaml.safe_load(f)

    raw_ds = cfg_all["dataset_and_training"]
    ds_cfg = raw_ds.get("ros__parameters", raw_ds)
    tr_cfg = ds_cfg.get("training", ds_cfg)
    node_cfg = cfg_all["classify_obstacle"]["ros__parameters"]

    img_size = int(ds_cfg["image_size"])
    classes: List[str] = list(ds_cfg["classes"])
    num_classes = len(classes)

    seed = int(tr_cfg["random_seed"])
    batch_size = int(tr_cfg["batch_size"])
    epochs = int(tr_cfg["epochs"])
    lr = float(tr_cfg["learning_rate"])
    weight_decay = float(tr_cfg["weight_decay"])

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 2)))

    train_ds = ObstacleImageDataset(args.dataset_dir, "train_labels.csv", image_size=img_size, augment=True)
    train_eval_ds = ObstacleImageDataset(args.dataset_dir, "train_labels.csv", image_size=img_size, augment=False)
    val_ds = ObstacleImageDataset(args.dataset_dir, "val_labels.csv", image_size=img_size, augment=False)
    test_ds = ObstacleImageDataset(args.dataset_dir, "test_labels.csv", image_size=img_size, augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    train_eval_loader = DataLoader(train_eval_ds, batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = ObstacleCNN(num_classes=num_classes)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=5e-5)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"=== Training ObstacleCNN on CPU (seed={seed}, params={num_params:,}, image_size={img_size}x{img_size}) ===")
    print(f"Dataset sizes: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")

    t_start = time.perf_counter()
    best_val_acc = -1.0
    best_state = None
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
        scheduler.step()

        val_loss, val_acc, _ = evaluate_model(model, val_loader, num_classes)
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch

        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            _, tr_acc, _ = evaluate_model(model, train_eval_loader, num_classes)
            print(
                f"  Epoch {epoch:02d}/{epochs:02d} | train_acc={tr_acc*100:6.2f}% | "
                f"val_acc={val_acc*100:6.2f}% (val_loss={val_loss:.4f})"
            )

    train_time_sec = time.perf_counter() - t_start

    if best_state is not None:
        model.load_state_dict(best_state)

    tr_loss, tr_acc, tr_cm = evaluate_model(model, train_eval_loader, num_classes)
    val_loss, val_acc, val_cm = evaluate_model(model, val_loader, num_classes)
    test_loss, test_acc, test_cm = evaluate_model(model, test_loader, num_classes)

    model_rel_path = node_cfg["model_rel_path"]
    meta_rel_path = node_cfg["meta_rel_path"]
    model_out_path = os.path.join(pkg_root, model_rel_path)
    meta_out_path = os.path.join(pkg_root, meta_rel_path)
    os.makedirs(os.path.dirname(model_out_path), exist_ok=True)

    checkpoint = {
        "state_dict": model.state_dict(),
        "classes": classes,
        "image_size": img_size,
        "normalization": {"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
    }
    torch.save(checkpoint, model_out_path)
    model_size_bytes = os.path.getsize(model_out_path)

    confused_pairs = []
    for i in range(num_classes):
        for j in range(num_classes):
            if i != j and test_cm[i, j] > 0:
                confused_pairs.append(
                    {
                        "true_class": classes[i],
                        "pred_class": classes[j],
                        "count": int(test_cm[i, j]),
                    }
                )
    confused_pairs.sort(key=lambda d: d["count"], reverse=True)

    meta_info: Dict[str, Any] = {
        "classes": classes,
        "image_size": img_size,
        "num_parameters": num_params,
        "model_size_bytes": model_size_bytes,
        "model_size_kb": round(model_size_bytes / 1024.0, 2),
        "best_epoch": best_epoch,
        "train_time_sec": round(train_time_sec, 2),
        "train_accuracy": round(tr_acc * 100.0, 2),
        "val_accuracy": round(val_acc * 100.0, 2),
        "test_accuracy": round(test_acc * 100.0, 2),
        "test_confusion_matrix": test_cm.tolist(),
        "confused_pairs_on_test": confused_pairs,
    }
    with open(meta_out_path, "w", encoding="utf-8") as mf:
        json.dump(meta_info, mf, indent=2)

    print("\n============================================================")
    print("TRAINING SUMMARY")
    print("============================================================")
    print(f"Best Epoch       : {best_epoch}/{epochs}")
    print(f"Training Time    : {train_time_sec:.2f} s")
    print(f"Model File       : {model_out_path} ({model_size_bytes / 1024.0:.1f} KB)")
    print(f"Train Accuracy   : {tr_acc * 100.0:.2f}% ({int(tr_cm.trace())}/{int(tr_cm.sum())})")
    print(f"Val Accuracy     : {val_acc * 100.0:.2f}% ({int(val_cm.trace())}/{int(val_cm.sum())})")
    print(f"Test Accuracy    : {test_acc * 100.0:.2f}% ({int(test_cm.trace())}/{int(test_cm.sum())})")
    print("\n--- TEST SET CONFUSION MATRIX ---")
    print(format_confusion_matrix_table(test_cm, classes))
    if confused_pairs:
        print("\nTop Confused Pairs (True -> Pred):")
        for cp in confused_pairs[:5]:
            print(f"  {cp['true_class']} -> {cp['pred_class']}: {cp['count']} samples")
    else:
        print("\nTop Confused Pairs: 0 errors on test set!")


if __name__ == "__main__":
    main()
