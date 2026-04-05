#!/usr/bin/env python3
"""
Visualize the Demons displacement field between two consecutive slices.

Usage:
  python visualize_displacement.py --mat_dir PATH_TO_MAT_DIR [--idx 0] [--out displacement_field.png]

Produces a 4-panel figure:
  1. Fixed image (current slice)
  2. Moving image (previous slice)
  3. Displacement magnitude heatmap
  4. Quiver plot of displacement vectors overlaid on fixed image
"""

import os
import argparse
import numpy as np
import SimpleITK as sitk
import matplotlib.pyplot as plt
from scipy.io import loadmat

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import im_normalize


def compute_displacement_field(fixed_img_np, moving_img_np):
    """Run Demons registration and return the displacement field as a numpy array."""
    fixed = sitk.GetImageFromArray(fixed_img_np.astype(np.float32))
    moving = sitk.GetImageFromArray(moving_img_np.astype(np.float32))

    matcher = sitk.HistogramMatchingImageFilter()
    matcher.SetNumberOfHistogramLevels(1024)
    matcher.SetNumberOfMatchPoints(7)
    matcher.ThresholdAtMeanIntensityOn()
    moving = matcher.Execute(moving, fixed)

    demons = sitk.FastSymmetricForcesDemonsRegistrationFilter()
    demons.SetNumberOfIterations(20)
    demons.SetStandardDeviations(1.0)

    disp_sitk = demons.Execute(fixed, moving)

    # Shape: (H, W, 2) — displacement vectors (dy, dx) per pixel
    disp_np = sitk.GetArrayFromImage(disp_sitk)
    return disp_np


def visualize(fixed, moving, disp, out_path, step=8):
    """
    4-panel figure:
      top-left:  fixed image
      top-right: moving image
      bot-left:  displacement magnitude
      bot-right: quiver on fixed image
    """
    H, W = fixed.shape
    magnitude = np.sqrt(disp[..., 0] ** 2 + disp[..., 1] ** 2)

    fig, axes = plt.subplots(2, 2, figsize=(12, 12))

    axes[0, 0].imshow(fixed, cmap='gray')
    axes[0, 0].set_title('Fixed (current slice)')
    axes[0, 0].axis('off')

    axes[0, 1].imshow(moving, cmap='gray')
    axes[0, 1].set_title('Moving (previous slice)')
    axes[0, 1].axis('off')

    im = axes[1, 0].imshow(magnitude, cmap='viridis')
    axes[1, 0].set_title('Displacement magnitude')
    axes[1, 0].axis('off')
    fig.colorbar(im, ax=axes[1, 0], fraction=0.046, pad=0.04, label='pixels')

    # Quiver plot (subsample for readability)
    axes[1, 1].imshow(fixed, cmap='gray', alpha=0.6)
    Y, X = np.mgrid[0:H:step, 0:W:step]
    U = disp[::step, ::step, 1]  # dx
    V = disp[::step, ::step, 0]  # dy
    axes[1, 1].quiver(X, Y, U, V, magnitude[::step, ::step],
                       cmap='cividis', scale=None, angles='xy',
                       width=0.002)
    axes[1, 1].set_title('Displacement vectors')
    axes[1, 1].set_xlim(0, W)
    axes[1, 1].set_ylim(H, 0)
    axes[1, 1].axis('off')

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    print(f"Saved to {out_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mat_dir', type=str, required=True,
                        help='Directory with .mat slices (sorted alphabetically)')
    parser.add_argument('--idx', type=int, default=0,
                        help='Index of the SECOND slice (previous = idx-1, current = idx). '
                             'Defaults to 0, which uses slices 0 and 1.')
    parser.add_argument('--out', type=str, default='displacement_field.png',
                        help='Output image path')
    parser.add_argument('--step', type=int, default=8,
                        help='Quiver subsampling step (lower = denser arrows)')
    args = parser.parse_args()

    mat_files = sorted([f for f in os.listdir(args.mat_dir) if f.endswith('.mat')])
    assert len(mat_files) >= 2, f"Need at least 2 .mat files, found {len(mat_files)}"

    idx = max(args.idx, 1)  # need a previous slice
    prev_mat = loadmat(os.path.join(args.mat_dir, mat_files[idx - 1]))
    curr_mat = loadmat(os.path.join(args.mat_dir, mat_files[idx]))

    prev_img = im_normalize(prev_mat['im'].astype(float))
    curr_img = im_normalize(curr_mat['im'].astype(float))

    print(f"Previous: {mat_files[idx - 1]}  →  Current: {mat_files[idx]}")
    print(f"Shape: {curr_img.shape}")

    disp = compute_displacement_field(curr_img, prev_img)
    visualize(curr_img, prev_img, disp, args.out, step=args.step)


if __name__ == '__main__':
    main()
