#!/usr/bin/env python3
"""
Visualize TTA predictions at specific iterations for a single ACDC slice.

Usage:
  python visualize_tta_iterations.py \
    --mat_dir ../../Dataset/ACDC/test \
    --idx 3 \
    --checkpoint checkpoints/unet_acdc_seg.pt \
    --energy_checkpoint checkpoints/unet_acdc_energy.pt \
    --out tta_iterations.png
"""

import os
import sys
import copy
import argparse
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy.io import loadmat

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.segmentation import Unet3DSeg
from models.template_models import TemplateModel
from dataset import im_normalize, crop_to_centroid
from registration_utils import register_and_warp_2d
from eval_tta import configure_model_for_tent

# 3-class label colormap
LABEL_CMAP = mcolors.ListedColormap(['black', '#2196F3', '#4CAF50'])
LABEL_NORM = mcolors.BoundaryNorm([0, 0.5, 1.5, 2.5], LABEL_CMAP.N)


def build_label(mat):
    lbl = np.zeros_like(mat['im'], dtype=int)
    if 'myo_seg' in mat:
        lbl[mat['myo_seg'] > 0.5] = 2
    if 'endo_seg' in mat:
        lbl[mat['endo_seg'] > 0.5] = 1
    return lbl


def run_tta_with_snapshots(model_seg_base, energy_model, image_tensor,
                           prev_img_np, prev_label_np,
                           snapshot_iters, num_iterations=10, lr=0.01, device='cuda'):
    """
    Run TTA and capture predictions + energy maps at specified iterations.
    Returns:
        snapshots: dict {iter_num: pred_label (H, W)}
        energy_maps: dict {iter_num: energy_map (H, W) float in [0,1]}
        target_pseudo: warped pseudolabel tensor or None
    """
    model_seg = copy.deepcopy(model_seg_base)
    model_seg = configure_model_for_tent(model_seg)
    model_seg.to(device)

    optimizer = torch.optim.Adam([p for p in model_seg.parameters() if p.requires_grad], lr=lr)
    criterion_energy = nn.BCEWithLogitsLoss()
    criterion_ce = nn.CrossEntropyLoss()
    softmax_fn = nn.Softmax(dim=1)
    sigmoid_fn = nn.Sigmoid()

    target_energy = None
    target_pseudo = None

    if prev_img_np is not None and prev_label_np is not None:
        curr_img_np = image_tensor[0, 0].detach().cpu().numpy()
        warped_np = register_and_warp_2d(curr_img_np, prev_img_np, prev_label_np)
        if warped_np is not None:
            target_pseudo = torch.from_numpy(warped_np).long().to(device).unsqueeze(0)

    H, W = image_tensor.shape[2], image_tensor.shape[3]

    def _capture(model_seg_):
        """Capture prediction and energy map."""
        model_seg_.eval()
        with torch.no_grad():
            probs = softmax_fn(model_seg_(image_tensor))
            pred = probs.argmax(dim=1).cpu().numpy()[0]
            e_out = sigmoid_fn(energy_model(probs))  # (1, 1, H', W')
            # Upsample energy to full resolution
            e_up = nn.functional.interpolate(e_out, size=(H, W), mode='bilinear', align_corners=False)
            e_np = e_up[0, 0].cpu().numpy()  # (H, W), values in [0, 1]
        return pred, e_np

    def _re_enter_adapt(model_seg_):
        model_seg_.train()
        model_seg_.requires_grad_(False)
        for m in model_seg_.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.requires_grad_(True)

    snapshots = {}
    energy_maps = {}

    # Capture iteration 0 (before any adaptation)
    if 0 in snapshot_iters:
        pred, e_np = _capture(model_seg)
        snapshots[0] = pred
        energy_maps[0] = e_np
        _re_enter_adapt(model_seg)

    for i in range(1, num_iterations + 1):
        optimizer.zero_grad()

        y_preds = model_seg(image_tensor)
        y_probs = softmax_fn(y_preds)

        energy_out = energy_model(y_probs)
        if target_energy is None:
            target_energy = torch.zeros_like(energy_out).float().to(device)

        loss = -criterion_energy(energy_out, target_energy)

        if target_pseudo is not None:
            loss += criterion_ce(y_preds, target_pseudo)

        loss.backward()
        optimizer.step()

        if i in snapshot_iters:
            pred, e_np = _capture(model_seg)
            snapshots[i] = pred
            energy_maps[i] = e_np
            _re_enter_adapt(model_seg)

    return snapshots, energy_maps, target_pseudo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mat_dir', type=str, required=True)
    parser.add_argument('--idx', type=int, default=3,
                        help='Index of the current slice (previous = idx-1)')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/unet_acdc_seg.pt')
    parser.add_argument('--energy_checkpoint', type=str, default='checkpoints/unet_acdc_energy.pt')
    parser.add_argument('--num_classes', type=int, default=3)
    parser.add_argument('--crop_size', type=int, default=256)
    parser.add_argument('--num_iterations', type=int, default=10)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--iters', type=str, default='0,5,10',
                        help='Comma-separated iteration numbers to snapshot')
    parser.add_argument('--out', type=str, default='tta_iterations.png')
    args = parser.parse_args()

    snapshot_iters = sorted([int(x) for x in args.iters.split(',')])
    device = torch.device(args.device)

    # Load data
    mat_files = sorted([f for f in os.listdir(args.mat_dir) if f.endswith('.mat')])
    idx = max(args.idx, 1)

    prev_mat = loadmat(os.path.join(args.mat_dir, mat_files[idx - 1]))
    curr_mat = loadmat(os.path.join(args.mat_dir, mat_files[idx]))

    prev_img = im_normalize(prev_mat['im'].astype(float))
    prev_label = build_label(prev_mat)
    curr_img = im_normalize(curr_mat['im'].astype(float))
    curr_gt = build_label(curr_mat)

    prev_img_c, prev_lbl_c = crop_to_centroid(prev_img, prev_label, crop_size=args.crop_size)
    curr_img_c, curr_gt_c = crop_to_centroid(curr_img, curr_gt, crop_size=args.crop_size)

    print(f"Previous: {mat_files[idx - 1]}")
    print(f"Current:  {mat_files[idx]}")

    # Load models
    model_seg = Unet3DSeg.load(args.checkpoint, device)

    model_energy = TemplateModel(model_type='energy', num_classes=args.num_classes, device=device)
    model_energy.load(args.energy_checkpoint, device)
    model_energy.to(device)
    model_energy.eval()

    # Run TTA on current slice using previous slice as context
    x = torch.from_numpy(curr_img_c[np.newaxis, np.newaxis]).float().to(device)

    # Use previous slice's GT label as prev_label (simulating a perfect previous prediction)
    snapshots, energy_maps, target_pseudo = run_tta_with_snapshots(
        model_seg, model_energy, x,
        prev_img_np=prev_img_c, prev_label_np=prev_lbl_c.astype(np.uint8),
        snapshot_iters=snapshot_iters,
        num_iterations=args.num_iterations, lr=args.lr, device=device
    )

    # Build pseudolabel for display
    pseudo_np = None
    if target_pseudo is not None:
        pseudo_np = target_pseudo.cpu().numpy()[0]

    # Plot
    n_snaps = len(snapshot_iters)
    n_cols = n_snaps + 2  # + GT + pseudolabel
    fig, axes = plt.subplots(3, n_cols, figsize=(4 * n_cols, 12))

    # Row 0: image overlays
    # Row 1: standalone labels
    # Row 2: energy maps

    # Column 0: Ground truth
    axes[0, 0].imshow(curr_img_c, cmap='gray')
    axes[0, 0].imshow(curr_gt_c, cmap=LABEL_CMAP, norm=LABEL_NORM, alpha=0.45)
    axes[0, 0].set_title('Ground Truth')
    axes[0, 0].axis('off')
    axes[1, 0].imshow(curr_gt_c, cmap=LABEL_CMAP, norm=LABEL_NORM)
    axes[1, 0].set_title('GT label')
    axes[1, 0].axis('off')
    axes[2, 0].axis('off')  # No energy map for GT column

    # Column 1: Pseudolabel (warped from previous)
    if pseudo_np is not None:
        axes[0, 1].imshow(curr_img_c, cmap='gray')
        axes[0, 1].imshow(pseudo_np, cmap=LABEL_CMAP, norm=LABEL_NORM, alpha=0.45)
        axes[0, 1].set_title('Pseudolabel (warped)')
        axes[1, 1].imshow(pseudo_np, cmap=LABEL_CMAP, norm=LABEL_NORM)
        axes[1, 1].set_title('Pseudolabel')
    else:
        axes[0, 1].imshow(curr_img_c, cmap='gray')
        axes[0, 1].set_title('No pseudolabel')
        axes[1, 1].axis('off')
    axes[0, 1].axis('off')
    axes[1, 1].axis('off')
    axes[2, 1].axis('off')  # No energy map for pseudolabel column

    # Columns 2+: TTA snapshots
    for j, it in enumerate(snapshot_iters):
        col = j + 2
        pred = snapshots[it]
        axes[0, col].imshow(curr_img_c, cmap='gray')
        axes[0, col].imshow(pred, cmap=LABEL_CMAP, norm=LABEL_NORM, alpha=0.45)
        axes[0, col].set_title(f'Iter {it}')
        axes[0, col].axis('off')

        axes[1, col].imshow(pred, cmap=LABEL_CMAP, norm=LABEL_NORM)
        # Compute dice vs GT for display
        dice_vals = []
        for c in range(1, args.num_classes):
            p, t = (pred == c), (curr_gt_c == c)
            inter = np.logical_and(p, t).sum()
            denom = p.sum() + t.sum()
            dice_vals.append(2.0 * inter / denom if denom > 0 else 1.0)
        mean_dice = np.mean(dice_vals)
        axes[1, col].set_title(f'Iter {it} (Dice: {mean_dice:.3f})')
        axes[1, col].axis('off')

        # Energy map
        if it in energy_maps:
            e_map = energy_maps[it]
            im_e = axes[2, col].imshow(e_map, cmap='plasma', vmin=0.0, vmax=1.0)
            axes[2, col].set_title(f'Energy (iter {it})')
            fig.colorbar(im_e, ax=axes[2, col], fraction=0.046, pad=0.04)
            axes[2, col].set_xticks([])
            axes[2, col].set_yticks([])
        else:
            axes[2, col].axis('off')

    plt.suptitle(f'TTA Progression: {mat_files[idx]}', fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig(args.out, dpi=200, bbox_inches='tight')
    print(f"Saved to {args.out}")
    plt.close()


if __name__ == '__main__':
    main()
