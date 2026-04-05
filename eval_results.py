#!/usr/bin/env python3
"""
Evaluate results from run_pttea.py (test-time adaptation).
Reads .mat files from the specified results directory containing 'pred' and 'label'.
"""

import os
import argparse
import numpy as np
from scipy.io import loadmat
from scipy.ndimage import binary_erosion, generate_binary_structure, distance_transform_edt
from tqdm import tqdm

def compute_dice(pred, target, num_classes=4):
    scores = []
    for c in range(num_classes):
        p, t = (pred == c), (target == c)
        inter = np.logical_and(p, t).sum()
        denom = p.sum() + t.sum()
        scores.append(1.0 if denom == 0 and inter == 0 else (0.0 if denom == 0 else 2.0 * inter / denom))
    return np.array(scores)

def compute_iou(pred, target, num_classes=4):
    scores = []
    for c in range(num_classes):
        p, t = (pred == c), (target == c)
        inter = np.logical_and(p, t).sum()
        union = np.logical_or(p, t).sum()
        scores.append(1.0 if union == 0 and inter == 0 else (0.0 if union == 0 else inter / union))
    return np.array(scores)

def compute_asd(pred, target, num_classes=4):
    struct = generate_binary_structure(2, 1)
    scores = []
    for c in range(num_classes):
        p = (pred == c).astype(bool)
        t = (target == c).astype(bool)
        if (not p.any()) or (not t.any()):
            scores.append(np.nan)
            continue
        p_bnd = np.logical_xor(p, binary_erosion(p, structure=struct))
        t_bnd = np.logical_xor(t, binary_erosion(t, structure=struct))
        if (not p_bnd.any()) or (not t_bnd.any()):
            scores.append(np.nan)
            continue
        dt_p = distance_transform_edt(~p_bnd)
        dt_t = distance_transform_edt(~t_bnd)
        sum_pred_to_target = dt_t[p_bnd].sum()
        sum_target_to_pred = dt_p[t_bnd].sum()
        n_total = p_bnd.sum() + t_bnd.sum()
        scores.append((sum_pred_to_target + sum_target_to_pred) / n_total)
    return np.array(scores)

CLASS_NAMES = ['Background', 'Label 1', 'Label 2', 'Label 3']

def main():
    parser = argparse.ArgumentParser(description='Evaluate saved .mat results')
    parser.add_argument('result_dir', type=str, help='Directory containing .mat result files')
    parser.add_argument('--num_classes', type=int, default=4, help='Number of classes')
    args = parser.parse_args()

    if not os.path.exists(args.result_dir):
        print(f"Error: Directory {args.result_dir} does not exist.")
        return

    files = [f for f in os.listdir(args.result_dir) if f.endswith('.mat')]
    if not files:
        print(f"No .mat files found in {args.result_dir}")
        return

    print(f"Evaluating {len(files)} files from {args.result_dir}...")

    all_dice, all_iou, all_asd = [], [], []

    for fname in tqdm(files):
        path = os.path.join(args.result_dir, fname)
        try:
            mat = loadmat(path)
        except Exception as e:
            print(f"Error loading {fname}: {e}")
            continue

        if 'pred' not in mat or 'label' not in mat:
            print(f"Skipping {fname}: missing 'pred' or 'label'")
            continue

        pred = mat['pred']
        label = mat['label']

        # Ensure shapes match
        if pred.shape != label.shape:
             # Basic check, maybe resizing is needed if run_pttea did something odd,
             # but usually they match.
             print(f"Shape mismatch in {fname}: {pred.shape} vs {label.shape}")
             continue

        all_dice.append(compute_dice(pred, label, args.num_classes))
        all_iou.append(compute_iou(pred, label, args.num_classes))
        all_asd.append(compute_asd(pred, label, args.num_classes))

    if not all_dice:
        print("No valid results to evaluate.")
        return

    mean_dice = np.mean(all_dice, axis=0)
    mean_iou = np.mean(all_iou, axis=0)
    mean_asd = np.nanmean(all_asd, axis=0)

    print(f"\n{'=' * 60}")
    print(f"  EVALUATION RESULTS: {args.result_dir}")
    print(f"{'=' * 60}")
    print(f"  Total samples: {len(all_dice)}")
    print(f"\n  Overall (excl. background):")
    print(f"    Mean Dice : {np.mean(mean_dice[1:]):.4f}")
    print(f"    Mean IoU  : {np.mean(mean_iou[1:]):.4f}")
    print(f"    Mean ASD  : {np.nanmean(mean_asd[1:]):.4f} px")
    print(f"\n  {'Class':<25s} {'Dice':>8s} {'IoU':>8s} {'ASD(px)':>8s}")
    print(f"  {'-' * 51}")
    
    # Adjust class names if needed
    current_class_names = CLASS_NAMES[:args.num_classes]
    if len(current_class_names) < args.num_classes:
        current_class_names += [f'Class {i}' for i in range(len(current_class_names), args.num_classes)]

    for i in range(args.num_classes):
        name = current_class_names[i] if i < len(current_class_names) else f"Class {i}"
        print(f"  {name:<25s} {mean_dice[i]:8.4f} {mean_iou[i]:8.4f} {mean_asd[i]:8.4f}")
    print(f"{'=' * 60}\n")

if __name__ == '__main__':
    main()
