#!/usr/bin/env python3
"""Evaluate ObstacleCNN on a holdout/test set (RGB, plus optional grayscale & hue-rotation diagnostics)."""

import argparse
import csv
import json
import math
import os
import sys
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import torch  # noqa: E402

from xe_tu_hanh.classify_obstacle import ObstacleCNN  # noqa: E402


def transform_rgb_array(arr: np.ndarray, mode: str) -> np.ndarray:
    """Apply grayscale or hue rotation to an RGB float32 array in [0, 1]."""
    if mode == 'rgb':
        return arr
    lum = arr.mean(axis=2, keepdims=True)
    if mode == 'grayscale':
        return np.repeat(lum, 3, axis=2)
    if mode.startswith('hue_'):
        deg = float(mode.split('_')[1])
        theta = math.radians(deg)
        chroma = arr - lum
        u1 = np.array([1.0, -1.0, 0.0], dtype=np.float32) * 0.70710678
        u2 = np.array([1.0, 1.0, -2.0], dtype=np.float32) * 0.40824829
        c1 = np.sum(chroma * u1, axis=2, keepdims=True)
        c2 = np.sum(chroma * u2, axis=2, keepdims=True)
        ct, st = math.cos(theta), math.sin(theta)
        c1_rot = c1 * ct - c2 * st
        c2_rot = c1 * st + c2 * ct
        return np.clip(lum + c1_rot * u1 + c2_rot * u2, 0.0, 1.0)
    raise ValueError(f'Unknown transform mode: {mode}')


def eval_split(
    model: ObstacleCNN,
    rows: List[Dict[str, str]],
    dataset_dir: str,
    classes: List[str],
    size: int,
    mode: str = 'rgb',
) -> Tuple[float, np.ndarray, List[float]]:
    n = len(classes)
    conf = np.zeros((n, n), dtype=np.int64)
    for row in rows:
        img = Image.open(os.path.join(dataset_dir, row['filepath'])).convert('RGB').resize((size, size))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = transform_rgb_array(arr, mode)
        t = (torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0) - 0.5) / 0.5
        with torch.no_grad():
            pred = int(model(t).argmax(1).item())
        conf[int(row['class_idx']), pred] += 1
    acc = 100.0 * float(np.trace(conf)) / max(1, int(conf.sum()))
    recalls = [
        round(100.0 * float(conf[i, i]) / max(1, int(conf[i].sum())), 2)
        for i in range(n)
    ]
    return round(acc, 2), conf, recalls


def print_table(title: str, acc: float, conf: np.ndarray, classes: List[str]) -> None:
    print(f'=== {title}: N={int(conf.sum())}  accuracy={acc:.2f}%  ({int(np.trace(conf))}/{int(conf.sum())}) ===')
    print('True \\ Pred | ' + ' | '.join(f'{c:>8}' for c in classes) + ' | Recall')
    for i, c in enumerate(classes):
        rec = 100.0 * conf[i, i] / max(1, conf[i].sum())
        print(f'{c:>11} | ' + ' | '.join(f'{int(v):>8d}' for v in conf[i]) + f' | {rec:5.1f}%')


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(here, '..'))
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset-dir', default=os.path.join(root, 'dataset_holdout2024'))
    ap.add_argument('--model', default=os.path.join(root, 'models', 'cnn', 'obstacle_cnn.pt'))
    ap.add_argument('--color-diag', action='store_true', help='Also evaluate on grayscale and hue-rotated images')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    ckpt = torch.load(args.model, map_location='cpu', weights_only=False)
    classes = list(ckpt.get('classes')) if isinstance(ckpt, dict) and 'classes' in ckpt else \
        ['none', 'box', 'cylinder', 'person', 'vehicle']
    size = int(ckpt.get('image_size', 64)) if isinstance(ckpt, dict) else 64
    model = ObstacleCNN(num_classes=len(classes))
    model.load_state_dict(ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt)
    model.eval()

    with open(os.path.join(args.dataset_dir, 'test_labels.csv'), encoding='utf-8') as f:
        rows = list(csv.DictReader(f))

    acc_rgb, conf_rgb, recalls_rgb = eval_split(model, rows, args.dataset_dir, classes, size, 'rgb')
    print_table('RGB (Original)', acc_rgb, conf_rgb, classes)

    result_obj = {
        'accuracy': acc_rgb,
        'per_class_recall_pct': dict(zip(classes, recalls_rgb)),
        'min_class_recall_pct': min(recalls_rgb),
        'confusion': conf_rgb.tolist(),
        'classes': classes,
    }

    if args.color_diag:
        acc_gray, conf_gray, recalls_gray = eval_split(model, rows, args.dataset_dir, classes, size, 'grayscale')
        print_table('GRAYSCALE', acc_gray, conf_gray, classes)

        hue_accs = {}
        hue_confs = {}
        for deg in (90, 180, 270):
            ah, ch, _ = eval_split(model, rows, args.dataset_dir, classes, size, f'hue_{deg}')
            hue_accs[f'hue_{deg}deg'] = ah
            hue_confs[f'hue_{deg}deg'] = ch.tolist()
            print(f'HUE ROTATED +{deg} deg: accuracy={ah:.2f}% ({int(np.trace(ch))}/{int(ch.sum())})')
        mean_hue_acc = round(float(np.mean(list(hue_accs.values()))), 2)
        print_table('HUE ROTATED +180 deg', hue_accs['hue_180deg'], np.array(hue_confs['hue_180deg']), classes)
        print(f'Mean Hue-Rotated Accuracy (+90/+180/+270 deg): {mean_hue_acc:.2f}%')

        result_obj['grayscale_accuracy'] = acc_gray
        result_obj['grayscale_per_class_recall_pct'] = dict(zip(classes, recalls_gray))
        result_obj['grayscale_confusion'] = conf_gray.tolist()
        result_obj['hue_rotated_accuracies'] = hue_accs
        result_obj['hue_rotated_mean_accuracy'] = mean_hue_acc
        result_obj['hue_180_confusion'] = hue_confs['hue_180deg']

    out = args.out or os.path.join(args.dataset_dir, 'holdout_eval.json')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(result_obj, f, indent=2)
    print('saved', out)


if __name__ == '__main__':
    main()
