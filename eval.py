#!/usr/bin/env python3
"""
Unified evaluation script for segmentation model across multiple datasets:
  - MnM:     NIfTI 4D, labels 0=BG, 1=LV, 2=MYO, 3=RV
             (only train set has ground truth; test set is inference-only)
  - LVQuant: .mat files, train split has endo/epi ground truth masks;
             test split is inference-only (no labels, saves predictions)

Model convention (3 classes): 0=Background, 1=Endo/LV, 2=Myocardium

Usage:
  python eval.py --dataset MnM
  python eval.py --dataset LVQuant        # uses train split (has labels)
  python eval.py --dataset LVQuant --split test  # inference-only (no labels)
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from scipy.io import loadmat, savemat
from scipy.ndimage import zoom, center_of_mass, binary_erosion, generate_binary_structure, distance_transform_edt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.segmentation import Unet3DSeg
from dataset import im_normalize, MRI_2D_Dataset
from torch.utils.data import DataLoader

# ──────────────────────────────────────────────────────────────────────
# Metrics
# ──────────────────────────────────────────────────────────────────────

def compute_dice(pred, target, num_classes=3):
    """Per-class Dice score."""
    scores = []
    for c in range(num_classes):
        p, t = (pred == c), (target == c)
        inter = np.logical_and(p, t).sum()
        denom = p.sum() + t.sum()
        scores.append(1.0 if denom == 0 and inter == 0 else (0.0 if denom == 0 else 2.0 * inter / denom))
    return np.array(scores)


def compute_iou(pred, target, num_classes=3):
    """Per-class IoU."""
    scores = []
    for c in range(num_classes):
        p, t = (pred == c), (target == c)
        inter = np.logical_and(p, t).sum()
        union = np.logical_or(p, t).sum()
        scores.append(1.0 if union == 0 and inter == 0 else (0.0 if union == 0 else inter / union))
    return np.array(scores)

def compute_asd(pred, target, num_classes=3):
    """
    Per-class Average Surface Distance (in pixels).
    ASD = (sum of min-dists from ∂Ŝ→∂S + sum of min-dists from ∂S→∂Ŝ) / (|∂Ŝ| + |∂S|)
    """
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
        dt_p = distance_transform_edt(~p_bnd)   # dist to nearest pred boundary pixel
        dt_t = distance_transform_edt(~t_bnd)   # dist to nearest target boundary pixel
        sum_pred_to_target = dt_t[p_bnd].sum()   # sum of min-dists from ∂Ŝ to ∂S
        sum_target_to_pred = dt_p[t_bnd].sum()   # sum of min-dists from ∂S to ∂Ŝ
        n_total = p_bnd.sum() + t_bnd.sum()      # |∂Ŝ| + |∂S|
        scores.append((sum_pred_to_target + sum_target_to_pred) / n_total)
    return np.array(scores)


# ──────────────────────────────────────────────────────────────────────
# Preprocessing helpers
# ──────────────────────────────────────────────────────────────────────

def resample_slice(image, orig_spacing, target_spacing=1.0, label=None):
    """Resample 2D slice to isotropic target spacing."""
    sx, sy = orig_spacing[0] / target_spacing, orig_spacing[1] / target_spacing
    img_r = zoom(image, (sx, sy), order=3)
    if label is not None:
        lbl_r = zoom(label.astype(float), (sx, sy), order=0).astype(int)
        return img_r, lbl_r
    return img_r


def center_crop(image, crop_size=256, label=None, center=None):
    """Center-crop around a given (cy, cx) or image center. Pads if needed."""
    if center is not None:
        cy, cx = center
    else:
        cy, cx = image.shape[0] // 2, image.shape[1] // 2

    half = crop_size // 2
    sy, ey = cy - half, cy + half
    sx, ex = cx - half, cx + half

    # Clamp to image bounds
    if sy < 0:    sy, ey = 0, crop_size
    if sx < 0:    sx, ex = 0, crop_size
    if ey > image.shape[0]: ey = image.shape[0]; sy = max(0, ey - crop_size)
    if ex > image.shape[1]: ex = image.shape[1]; sx = max(0, ex - crop_size)

    img_c = image[sy:ey, sx:ex]
    lbl_c = label[sy:ey, sx:ex] if label is not None else None

    # Pad if still too small
    if img_c.shape[0] < crop_size or img_c.shape[1] < crop_size:
        ph = max(0, crop_size - img_c.shape[0])
        pw = max(0, crop_size - img_c.shape[1])
        img_c = np.pad(img_c, ((0, ph), (0, pw)), mode='constant')
        if lbl_c is not None:
            lbl_c = np.pad(lbl_c, ((0, ph), (0, pw)), mode='constant')

    if label is not None:
        return img_c, lbl_c
    return img_c


def find_crop_center(label_2d, class_id=2):
    """Find centroid of a given class in a 2D label map."""
    if np.any(label_2d == class_id):
        cy, cx = center_of_mass(label_2d == class_id)
        return int(cy), int(cx)
    return label_2d.shape[0] // 2, label_2d.shape[1] // 2


# ──────────────────────────────────────────────────────────────────────
# Label remapping
# ──────────────────────────────────────────────────────────────────────

def remap_acdc(label):
    """ACDC: 0=BG,1=RV,2=Myo,3=LV → Model: 0=BG,1=LV,2=Myo. RV→BG."""
    out = np.zeros_like(label)
    out[label == 3] = 1   # LV → 1
    out[label == 2] = 2   # Myo → 2
    return out


def remap_mnm(label):
    """MnM: 0=BG,1=LV,2=MYO,3=RV → Model: 0=BG,1=LV,2=Myo. RV→BG."""
    out = label.copy()
    out[label == 3] = 0   # RV → BG
    return out

# ──────────────────────────────────────────────────────────────────────
# Per-dataset evaluation
# ──────────────────────────────────────────────────────────────────────

def eval_acdc(model, data_path, device, crop_size=256, num_classes=3):
    """
    Evaluate on ACDC.
    Supports either:
            0) Preprocessed .mat files with keys im/endo_seg/myo_seg
      1) Preprocessed .h5 files with keys image/label
      2) Raw patient folders (training/testing) with frameXX and frameXX_gt NIfTI files
    """
    import h5py
    import nibabel as nib

    all_dice, all_iou, all_asd = [], [], []

    mat_files = sorted([f for f in os.listdir(data_path) if f.endswith('.mat')])
    if len(mat_files) > 0:
        print(f"  Found {len(mat_files)} mat files")
        with torch.no_grad():
            for fname in tqdm(mat_files, desc='ACDC'):
                mat = loadmat(os.path.join(data_path, fname))
                if 'im' not in mat or 'endo_seg' not in mat or 'myo_seg' not in mat:
                    continue

                img_s = im_normalize(mat['im'].astype(float))
                gt_s = np.zeros_like(mat['myo_seg'], dtype=int)
                gt_s[mat['myo_seg'] > 0.5] = 2
                gt_s[mat['endo_seg'] > 0.5] = 1

                if np.any(gt_s == 2):
                    crop_center = find_crop_center(gt_s, class_id=2)
                else:
                    crop_center = (gt_s.shape[0] // 2, gt_s.shape[1] // 2)

                img_c, gt_c = center_crop(img_s, crop_size, label=gt_s, center=crop_center)

                x = torch.from_numpy(img_c[np.newaxis, np.newaxis]).float().to(device)
                pred = model(x).argmax(dim=1).cpu().numpy()[0]

                all_dice.append(compute_dice(pred, gt_c, num_classes))
                all_iou.append(compute_iou(pred, gt_c, num_classes))
                all_asd.append(compute_asd(pred, gt_c, num_classes))

        return np.array(all_dice), np.array(all_iou), np.array(all_asd)

    h5_files = sorted([f for f in os.listdir(data_path) if f.endswith('.h5')])
    if len(h5_files) > 0:
        print(f"  Found {len(h5_files)} h5 files")
        with torch.no_grad():
            for fname in tqdm(h5_files, desc='ACDC'):
                with h5py.File(os.path.join(data_path, fname), 'r') as f:
                    image = f['image'][:]
                    label = f['label'][:]

                if image.ndim == 2:
                    image = image[np.newaxis]
                    label = label[np.newaxis]

                for s in range(image.shape[0]):
                    img_s = im_normalize(image[s])
                    lbl_s = remap_acdc(label[s].astype(int))
                    center = find_crop_center(lbl_s, class_id=2)
                    img_c, lbl_c = center_crop(img_s, crop_size, label=lbl_s, center=center)

                    x = torch.from_numpy(img_c[np.newaxis, np.newaxis]).float().to(device)
                    pred = model(x).argmax(dim=1).cpu().numpy()[0]

                    all_dice.append(compute_dice(pred, lbl_c, num_classes))
                    all_iou.append(compute_iou(pred, lbl_c, num_classes))
                    all_asd.append(compute_asd(pred, lbl_c, num_classes))

        return np.array(all_dice), np.array(all_iou), np.array(all_asd)

    patient_dirs = sorted([
        p for p in os.listdir(data_path)
        if os.path.isdir(os.path.join(data_path, p)) and p.startswith('patient')
    ])
    assert len(patient_dirs) > 0, f"No .h5 files or patient folders found in {data_path}"
    print(f"  Found {len(patient_dirs)} patient folders")

    def _parse_info_cfg(path):
        info = {}
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if ':' not in line:
                    continue
                k, v = line.split(':', 1)
                info[k.strip()] = v.strip()
        return info

    with torch.no_grad():
        for patient in tqdm(patient_dirs, desc='ACDC'):
            pdir = os.path.join(data_path, patient)
            info_path = os.path.join(pdir, 'Info.cfg')
            if not os.path.exists(info_path):
                continue

            info = _parse_info_cfg(info_path)
            if 'ED' not in info or 'ES' not in info:
                continue

            ed_frame = int(info['ED'])
            es_frame = int(info['ES'])

            ed_img_path = os.path.join(pdir, f'{patient}_frame{ed_frame:02d}.nii.gz')
            es_img_path = os.path.join(pdir, f'{patient}_frame{es_frame:02d}.nii.gz')
            ed_gt_path = os.path.join(pdir, f'{patient}_frame{ed_frame:02d}_gt.nii.gz')
            es_gt_path = os.path.join(pdir, f'{patient}_frame{es_frame:02d}_gt.nii.gz')

            if not all(os.path.exists(p) for p in [ed_img_path, es_img_path, ed_gt_path, es_gt_path]):
                continue

            ed_img_nii = nib.load(ed_img_path)
            es_img_nii = nib.load(es_img_path)
            ed_gt_nii = nib.load(ed_gt_path)
            es_gt_nii = nib.load(es_gt_path)

            ed_img = ed_img_nii.get_fdata()
            es_img = es_img_nii.get_fdata()
            ed_gt = ed_gt_nii.get_fdata().astype(int)
            es_gt = es_gt_nii.get_fdata().astype(int)
            pixdim = np.array(ed_img_nii.header.get_zooms()[:2], dtype=float)

            for s in range(ed_img.shape[2]):
                ed_img_r, ed_gt_r = resample_slice(ed_img[:, :, s], pixdim, label=ed_gt[:, :, s])
                es_img_r, es_gt_r = resample_slice(es_img[:, :, s], pixdim, label=es_gt[:, :, s])

                ed_gt_r = remap_acdc(ed_gt_r)
                es_gt_r = remap_acdc(es_gt_r)

                if np.any(ed_gt_r == 2):
                    crop_center = find_crop_center(ed_gt_r, class_id=2)
                else:
                    crop_center = (ed_gt_r.shape[0] // 2, ed_gt_r.shape[1] // 2)

                for img_r, gt_r in [(ed_img_r, ed_gt_r), (es_img_r, es_gt_r)]:
                    if np.sum(gt_r > 0) == 0:
                        continue

                    img_r = im_normalize(img_r)
                    img_c, gt_c = center_crop(img_r, crop_size, label=gt_r, center=crop_center)

                    x = torch.from_numpy(img_c[np.newaxis, np.newaxis]).float().to(device)
                    pred = model(x).argmax(dim=1).cpu().numpy()[0]

                    all_dice.append(compute_dice(pred, gt_c, num_classes))
                    all_iou.append(compute_iou(pred, gt_c, num_classes))
                    all_asd.append(compute_asd(pred, gt_c, num_classes))

    return np.array(all_dice), np.array(all_iou), np.array(all_asd)


def eval_mnm(model, data_path, device, crop_size=256, num_classes=3):
    """Evaluate on M&M NIfTI data. Processes ED/ES frames slice-by-slice."""
    import nibabel as nib

    patients = sorted([p for p in os.listdir(data_path)
                       if os.path.isdir(os.path.join(data_path, p))])
    assert len(patients) > 0, f"No patient folders in {data_path}"
    print(f"  Found {len(patients)} patients")

    all_dice, all_iou, all_asd = [], [], []

    with torch.no_grad():
        for patient in tqdm(patients, desc='MnM'):
            pdir = os.path.join(data_path, patient)
            img_path = os.path.join(pdir, f'{patient}_sa.nii.gz')
            gt_path = os.path.join(pdir, f'{patient}_sa_gt.nii.gz')
            if not os.path.exists(gt_path):
                continue

            img_nii = nib.load(img_path)
            gt_nii = nib.load(gt_path)
            img_vol = img_nii.get_fdata()
            gt_vol = gt_nii.get_fdata().astype(int)
            pixdim = img_nii.header['pixdim'][1:3]

            # Find labeled frames
            labeled_frames = [t for t in range(gt_vol.shape[3])
                              if len(np.unique(gt_vol[:, :, :, t])) > 1]
            if not labeled_frames:
                continue

            # ED frame (largest LV) for crop centering
            lv_vols = {t: (gt_vol[:, :, :, t] == 1).sum() for t in labeled_frames}
            ed_frame = max(lv_vols, key=lv_vols.get)
            ed_gt = gt_vol[:, :, :, ed_frame]
            myo_per_slice = [(ed_gt[:, :, s] == 2).sum() for s in range(ed_gt.shape[2])]
            ref_slice = int(np.argmax(myo_per_slice))

            # Get crop center from resampled ED reference
            ref_lbl = ed_gt[:, :, ref_slice]
            _, ref_lbl_r = resample_slice(ref_lbl.astype(float), pixdim, label=ref_lbl)
            crop_center = find_crop_center(ref_lbl_r, class_id=2)

            for t in labeled_frames:
                for s in range(img_vol.shape[2]):
                    img_s = img_vol[:, :, s, t]
                    gt_s = gt_vol[:, :, s, t]

                    img_r, gt_r = resample_slice(img_s, pixdim, label=gt_s)
                    img_r = im_normalize(img_r)
                    gt_r = remap_mnm(gt_r)

                    img_c, gt_c = center_crop(img_r, crop_size, label=gt_r, center=crop_center)

                    x = torch.from_numpy(img_c[np.newaxis, np.newaxis]).float().to(device)
                    pred = model(x).argmax(dim=1).cpu().numpy()[0]

                    all_dice.append(compute_dice(pred, gt_c, num_classes))
                    all_iou.append(compute_iou(pred, gt_c, num_classes))
                    all_asd.append(compute_asd(pred, gt_c, num_classes))

    return np.array(all_dice), np.array(all_iou), np.array(all_asd)


def remap_lvquant(endo, epi):
    """LVQuant: endo (filled LV mask) + epi (filled LV+Myo mask) → Model: 0=BG,1=LV,2=Myo."""
    label = np.zeros_like(endo, dtype=int)
    label[epi > 0.5] = 2    # Myocardium (epi region)
    label[endo > 0.5] = 1   # LV blood pool (endo overrides myo inside)
    return label


def eval_lvquant(model, data_path, device, crop_size=256, num_classes=3):
    """
    LVQuant: .mat files.
    Train split has ground truth (endo/epi masks), image shape (H, W, 20).
    Test split is inference-only (no GT), image shape (20, H, W).
    """
    files = sorted([f for f in os.listdir(data_path) if f.endswith('.mat')])
    assert len(files) > 0, f"No .mat files found in {data_path}"

    # Detect ground truth by checking the first file for 'endo' key
    sample = loadmat(os.path.join(data_path, files[0]))
    has_gt = 'endo' in sample and 'epi' in sample

    if has_gt:
        print(f"  Found {len(files)} .mat files WITH ground truth (endo/epi)")
        return _eval_lvquant_with_gt(model, data_path, files, device, crop_size, num_classes)
    else:
        print(f"  Found {len(files)} .mat files (inference-only, no GT labels)")
        return _infer_lvquant(model, data_path, files, device, crop_size, num_classes)


def _eval_lvquant_with_gt(model, data_path, files, device, crop_size, num_classes):
    """LVQuant with ground truth (train split). Images are (H, W, 20)."""
    all_dice, all_iou, all_asd = [], [], []

    with torch.no_grad():
        for fname in tqdm(files, desc='LVQuant (eval)'):
            mat = loadmat(os.path.join(data_path, fname))
            img_vol = mat['image']        # (H, W, 20)
            endo_vol = mat['endo']        # (H, W, 20)
            epi_vol = mat['epi']          # (H, W, 20)
            pix_sp_val = mat['pix_spacing'].flatten()[0]  # scalar spacing
            pix_sp = np.array([pix_sp_val, pix_sp_val])   # isotropic

            n_frames = img_vol.shape[2]

            # Build label volume and find reference frame for crop center
            # Use frame with most myocardium for centering
            myo_counts = []
            for t in range(n_frames):
                lbl_t = remap_lvquant(endo_vol[:, :, t], epi_vol[:, :, t])
                myo_counts.append((lbl_t == 2).sum())
            ref_frame = int(np.argmax(myo_counts))

            ref_lbl = remap_lvquant(endo_vol[:, :, ref_frame], epi_vol[:, :, ref_frame])
            _, ref_lbl_r = resample_slice(ref_lbl.astype(float), pix_sp, label=ref_lbl)
            crop_center = find_crop_center(ref_lbl_r, class_id=2)

            for t in range(n_frames):
                img_s = img_vol[:, :, t].astype(float)
                lbl_s = remap_lvquant(endo_vol[:, :, t], epi_vol[:, :, t])

                img_r, lbl_r = resample_slice(img_s, pix_sp, label=lbl_s)
                img_r = im_normalize(img_r)

                img_c, lbl_c = center_crop(img_r, crop_size, label=lbl_r, center=crop_center)

                x = torch.from_numpy(img_c[np.newaxis, np.newaxis]).float().to(device)
                pred = model(x).argmax(dim=1).cpu().numpy()[0]

                all_dice.append(compute_dice(pred, lbl_c, num_classes))
                all_iou.append(compute_iou(pred, lbl_c, num_classes))
                all_asd.append(compute_asd(pred, lbl_c, num_classes))

    return np.array(all_dice), np.array(all_iou), np.array(all_asd)


def _infer_lvquant(model, data_path, files, device, crop_size, num_classes):
    """LVQuant inference-only (test split, no labels). Images are (20, H, W)."""
    predictions = {}

    with torch.no_grad():
        for fname in tqdm(files, desc='LVQuant (infer)'):
            mat = loadmat(os.path.join(data_path, fname))
            img_vol = mat['image']           # (20, 512, 512)
            pix_sp_val = mat['pix_spacing'].flatten()[0]
            pix_sp = np.array([pix_sp_val, pix_sp_val])

            case_preds = []
            for s in range(img_vol.shape[0]):
                img_s = img_vol[s].astype(float)
                img_r = resample_slice(img_s, pix_sp)
                img_r = im_normalize(img_r)

                # Use image center (no labels)
                img_c = center_crop(img_r, crop_size)

                x = torch.from_numpy(img_c[np.newaxis, np.newaxis]).float().to(device)
                pred = model(x).argmax(dim=1).cpu().numpy()[0]
                case_preds.append(pred)

            predictions[fname] = np.stack(case_preds, axis=0)  # (20, H, W)

    return predictions


# ──────────────────────────────────────────────────────────────────────
# Report metrics
# ──────────────────────────────────────────────────────────────────────

CLASS_NAMES = ['Background', 'Endo/LV', 'Myocardium']


def print_metrics(dataset_name, all_dice, all_iou, all_asd):
    """Print a nicely formatted table of per-class and overall metrics."""
    if len(all_dice) == 0:
        print(f"\n{'=' * 60}")
        print(f"  {dataset_name} EVALUATION RESULTS")
        print(f"{'=' * 60}")
        print("  Total slices evaluated: 0")
        print("  No labeled slices found; metrics not computed.")
        print(f"{'=' * 60}\n")
        return None, None, None

    mean_dice = np.mean(all_dice, axis=0)
    mean_iou = np.mean(all_iou, axis=0)
    mean_asd = np.nanmean(all_asd, axis=0)

    print(f"\n{'=' * 60}")
    print(f"  {dataset_name} EVALUATION RESULTS")
    print(f"{'=' * 60}")
    print(f"  Total slices evaluated: {len(all_dice)}")
    print(f"\n  Overall (excl. background):")
    print(f"    Mean Dice : {np.mean(mean_dice[1:]):.4f}")
    print(f"    Mean IoU  : {np.mean(mean_iou[1:]):.4f}")
    print(f"    Mean ASD  : {np.nanmean(mean_asd[1:]):.4f} px")
    print(f"\n  {'Class':<25s} {'Dice':>8s} {'IoU':>8s} {'ASD(px)':>8s}")
    print(f"  {'-'*51}")
    for i, name in enumerate(CLASS_NAMES):
        print(f"  {name:<25s} {mean_dice[i]:8.4f} {mean_iou[i]:8.4f} {mean_asd[i]:8.4f}")
    print(f"{'=' * 60}\n")

    return mean_dice, mean_iou, mean_asd


def save_metrics(output_dir, dataset_name, all_dice, all_iou, all_asd):
    """Save metrics as .npz."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f'eval_results_{dataset_name.lower()}.npz')
    np.savez(path,
             all_dice=all_dice, all_iou=all_iou, all_asd=all_asd,
             mean_dice=np.mean(all_dice, axis=0),
             mean_iou=np.mean(all_iou, axis=0),
             mean_asd=np.nanmean(all_asd, axis=0))
    print(f"  Metrics saved to: {path}")


def save_predictions(output_dir, dataset_name, predictions):
    """Save inference-only predictions as .mat files."""
    pred_dir = os.path.join(output_dir, f'predictions_{dataset_name.lower()}')
    os.makedirs(pred_dir, exist_ok=True)
    for key, pred in predictions.items():
        savemat(os.path.join(pred_dir, key if key.endswith('.mat') else f'{key}.mat'),
                {'pred': pred.astype(np.uint8)})
    print(f"  Predictions saved to: {pred_dir} ({len(predictions)} files)")


# Default relative data paths
DATASET_DEFAULTS = {
    'ACDC':    '../../Dataset/ACDC/testing',
    'MnM':     '../../Dataset/MnM/Testing',
    'LVQuant': '../../Dataset/LVQuant/train',
}

def main():
    parser = argparse.ArgumentParser(description='Unified segmentation evaluation')
    parser.add_argument('--dataset', required=True,
                        choices=['ACDC', 'MnM', 'LVQuant'],
                        help='Dataset to evaluate on')
    parser.add_argument('--data_path', type=str, default=None,
                        help='Override default data path')
    parser.add_argument('--split', type=str, default=None, choices=['train', 'test'],
                        help='Data split')
    parser.add_argument('--checkpoint', type=str,
                        default='checkpoints/unet_acdc_seg.pt',
                        help='Path to model checkpoint')
    parser.add_argument('--output_dir', type=str, default='results',
                        help='Directory to save results')
    parser.add_argument('--num_classes', type=int, default=3)
    parser.add_argument('--crop_size', type=int, default=256)
    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'])
    args = parser.parse_args()

    if args.data_path is None:
        args.data_path = DATASET_DEFAULTS[args.dataset]
        if args.dataset == 'ACDC' and args.split:
            args.data_path = f'../../Dataset/ACDC/{"training" if args.split == "train" else "testing"}'
        # Handle split override for LVQuant
        if args.dataset == 'LVQuant' and args.split:
            args.data_path = f'../../Dataset/LVQuant/{args.split}'
    print(f"Data path: {os.path.abspath(args.data_path)}")

    device = torch.device(args.device if args.device == 'cuda' and torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Load model
    print(f"Loading model from: {args.checkpoint}")
    model = Unet3DSeg.load(args.checkpoint, device)
    model.eval()
    print(f"Model config: {model.config}")

    print(f"\nEvaluating on {args.dataset}...")

    if args.dataset == 'ACDC':
        dice, iou, asd = eval_acdc(model, args.data_path, device, args.crop_size, args.num_classes)
        print_metrics('ACDC', dice, iou, asd)
        save_metrics(args.output_dir, 'ACDC', dice, iou, asd)

    elif args.dataset == 'MnM':
        dice, iou, asd = eval_mnm(model, args.data_path, device, args.crop_size, args.num_classes)
        print_metrics('MnM', dice, iou, asd)
        save_metrics(args.output_dir, 'MnM', dice, iou, asd)

    elif args.dataset == 'LVQuant':
        result = eval_lvquant(model, args.data_path, device, args.crop_size, args.num_classes)
        if isinstance(result, tuple):
            # Has GT → metrics returned
            dice, iou, asd = result
            print_metrics('LVQuant', dice, iou, asd)
            save_metrics(args.output_dir, 'LVQuant', dice, iou, asd)
        else:
            # Inference-only → predictions dict returned
            save_predictions(args.output_dir, 'LVQuant', result)

    print("Done.")


if __name__ == '__main__':
    main()
