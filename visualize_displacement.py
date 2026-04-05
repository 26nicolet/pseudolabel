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
import matplotlib.colors as mcolors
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
    return disp_np, sitk.DisplacementFieldTransform(disp_sitk), fixed


def warp_label(label_np, transform, reference):
    """Warp a 2D label map using a displacement field transform."""
    lbl = sitk.GetImageFromArray(label_np.astype(np.float32))
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(reference)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    resampler.SetTransform(transform)
    warped = resampler.Execute(lbl)
    return sitk.GetArrayFromImage(warped)


def build_label(mat):
    """Build a 3-class label from a mat file's endo_seg / myo_seg keys."""
    lbl = np.zeros_like(mat['im'], dtype=int)
    if 'myo_seg' in mat:
        lbl[mat['myo_seg'] > 0.5] = 2
    if 'endo_seg' in mat:
        lbl[mat['endo_seg'] > 0.5] = 1
    return lbl


# Discrete colormap for 3-class label overlay
LABEL_CMAP = mcolors.ListedColormap(['black', '#2196F3', '#4CAF50'])  # BG, Endo, Myo
LABEL_NORM = mcolors.BoundaryNorm([0, 0.5, 1.5, 2.5], LABEL_CMAP.N)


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


def visualize_labels(fixed, moving, prev_label, warped_label, curr_label, out_path):
    """
    6-panel figure showing label warp effect:
      Row 1: previous image + label overlay,  current image + current GT overlay
      Row 2: previous label (standalone),      warped label (standalone),     current GT label
      + difference between warped and current GT
    """
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))

    # Row 1: images with label overlays
    axes[0, 0].imshow(moving, cmap='gray')
    axes[0, 0].imshow(prev_label, cmap=LABEL_CMAP, norm=LABEL_NORM, alpha=0.45)
    axes[0, 0].set_title('Previous slice + label')
    axes[0, 0].axis('off')

    axes[0, 1].imshow(fixed, cmap='gray')
    axes[0, 1].imshow(warped_label, cmap=LABEL_CMAP, norm=LABEL_NORM, alpha=0.45)
    axes[0, 1].set_title('Current slice + warped label')
    axes[0, 1].axis('off')

    axes[0, 2].imshow(fixed, cmap='gray')
    axes[0, 2].imshow(curr_label, cmap=LABEL_CMAP, norm=LABEL_NORM, alpha=0.45)
    axes[0, 2].set_title('Current slice + GT label')
    axes[0, 2].axis('off')

    # Row 2: standalone labels
    axes[1, 0].imshow(prev_label, cmap=LABEL_CMAP, norm=LABEL_NORM)
    axes[1, 0].set_title('Previous label')
    axes[1, 0].axis('off')

    axes[1, 1].imshow(warped_label, cmap=LABEL_CMAP, norm=LABEL_NORM)
    axes[1, 1].set_title('Warped label (pseudolabel)')
    axes[1, 1].axis('off')

    # Difference: highlight where warped != GT
    diff = (warped_label != curr_label).astype(float)
    axes[1, 2].imshow(fixed, cmap='gray', alpha=0.4)
    axes[1, 2].imshow(diff, cmap='Reds', alpha=0.6, vmin=0, vmax=1)
    mismatch_pct = 100.0 * diff.sum() / diff.size
    axes[1, 2].set_title(f'Warped vs GT mismatch ({mismatch_pct:.1f}%)')
    axes[1, 2].axis('off')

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

    disp, transform, ref_sitk = compute_displacement_field(curr_img, prev_img)
    visualize(curr_img, prev_img, disp, args.out, step=args.step)

    # Label warp visualization
    prev_label = build_label(prev_mat)
    curr_label = build_label(curr_mat)
    warped_label = warp_label(prev_label, transform, ref_sitk)

    label_out = os.path.splitext(args.out)[0] + '_labels.png'
    visualize_labels(curr_img, prev_img, prev_label, warped_label, curr_label, label_out)


if __name__ == '__main__':
    main()
