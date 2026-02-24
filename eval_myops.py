#!/usr/bin/env python3

import os
import sys
import argparse
import numpy as np
import torch
from tqdm import tqdm
from scipy.ndimage import binary_erosion, generate_binary_structure, distance_transform_edt
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.segmentation import Unet3DSeg
from dataset import MRI_2D_Dataset


CLASS_NAMES = ['Background', 'Endo/LV', 'Myocardium']


def compute_dice(pred, target, num_classes=3):
    scores = []
    for class_id in range(num_classes):
        pred_mask = (pred == class_id)
        target_mask = (target == class_id)
        inter = np.logical_and(pred_mask, target_mask).sum()
        denom = pred_mask.sum() + target_mask.sum()
        if denom == 0:
            scores.append(1.0)
        else:
            scores.append(2.0 * inter / denom)
    return np.array(scores)


def compute_iou(pred, target, num_classes=3):
    scores = []
    for class_id in range(num_classes):
        pred_mask = (pred == class_id)
        target_mask = (target == class_id)
        inter = np.logical_and(pred_mask, target_mask).sum()
        union = np.logical_or(pred_mask, target_mask).sum()
        if union == 0:
            scores.append(1.0)
        else:
            scores.append(inter / union)
    return np.array(scores)


def compute_asd(pred, target, num_classes=3):
    struct = generate_binary_structure(2, 1)
    scores = []
    for class_id in range(num_classes):
        pred_mask = (pred == class_id).astype(bool)
        target_mask = (target == class_id).astype(bool)

        if (not pred_mask.any()) or (not target_mask.any()):
            scores.append(np.nan)
            continue

        pred_bnd = np.logical_xor(pred_mask, binary_erosion(pred_mask, structure=struct))
        target_bnd = np.logical_xor(target_mask, binary_erosion(target_mask, structure=struct))

        if (not pred_bnd.any()) or (not target_bnd.any()):
            scores.append(np.nan)
            continue

        dt_pred = distance_transform_edt(~pred_bnd)
        dt_target = distance_transform_edt(~target_bnd)

        sum_pred_to_target = dt_target[pred_bnd].sum()
        sum_target_to_pred = dt_pred[target_bnd].sum()
        n_total = pred_bnd.sum() + target_bnd.sum()
        scores.append((sum_pred_to_target + sum_target_to_pred) / n_total)

    return np.array(scores)


def eval_myops(model, data_path, device, crop_size=256, num_classes=3):
    print(f"Loading MyoPS from: {os.path.abspath(data_path)}")
    print(f"Using crop_size={crop_size}")

    dataset = MRI_2D_Dataset(data_path, if_test=True, crop_size=crop_size)
    if len(dataset) == 0:
        raise RuntimeError(f"No files found in {data_path}")

    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    all_dice, all_iou, all_asd = [], [], []

    model.eval()
    with torch.no_grad():
        for batch in tqdm(loader, desc='MyoPS'):
            if len(batch) == 3:
                image, label, _ = batch
            else:
                image, label = batch

            image = image.float().to(device)
            gt = label.squeeze().cpu().numpy()

            pred = model(image).argmax(dim=1).cpu().numpy()[0]

            all_dice.append(compute_dice(pred, gt, num_classes))
            all_iou.append(compute_iou(pred, gt, num_classes))
            all_asd.append(compute_asd(pred, gt, num_classes))

    return np.array(all_dice), np.array(all_iou), np.array(all_asd)


def print_metrics(all_dice, all_iou, all_asd):
    mean_dice = np.mean(all_dice, axis=0)
    mean_iou = np.mean(all_iou, axis=0)
    mean_asd = np.nanmean(all_asd, axis=0)

    print(f"\n{'=' * 60}")
    print('  MYOPS EVALUATION RESULTS')
    print(f"{'=' * 60}")
    print(f"  Total slices evaluated: {len(all_dice)}")
    print('\n  Overall (excl. background):')
    print(f"    Mean Dice : {np.mean(mean_dice[1:]):.4f}")
    print(f"    Mean IoU  : {np.mean(mean_iou[1:]):.4f}")
    print(f"    Mean ASD  : {np.nanmean(mean_asd[1:]):.4f} px")
    print(f"\n  {'Class':<25s} {'Dice':>8s} {'IoU':>8s} {'ASD(px)':>8s}")
    print(f"  {'-' * 51}")
    for class_id, name in enumerate(CLASS_NAMES):
        print(f"  {name:<25s} {mean_dice[class_id]:8.4f} {mean_iou[class_id]:8.4f} {mean_asd[class_id]:8.4f}")
    print(f"{'=' * 60}\n")


def main():
    parser = argparse.ArgumentParser(description='MyoPS-only evaluation script')
    parser.add_argument('--data_path', type=str, default='MyoPS_Processed/test')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/unet_acdc_seg.pt')
    parser.add_argument('--num_classes', type=int, default=3)
    parser.add_argument('--crop_size', type=int, default=256)
    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'])
    args = parser.parse_args()

    device = torch.device(args.device if args.device == 'cuda' and torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    print(f'Loading model from: {args.checkpoint}')
    model = Unet3DSeg.load(args.checkpoint, device)
    model.eval()

    all_dice, all_iou, all_asd = eval_myops(
        model=model,
        data_path=args.data_path,
        device=device,
        crop_size=args.crop_size,
        num_classes=args.num_classes,
    )

    print_metrics(all_dice, all_iou, all_asd)


if __name__ == '__main__':
    main()
