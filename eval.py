#!/usr/bin/env python3
"""
Unified evaluation script for segmentation model across multiple datasets:
  - ACDC:    h5 files, labels 0=BG, 1=RV, 2=Myo, 3=LV
  - MnM:     NIfTI 4D, labels 0=BG, 1=LV, 2=MYO, 3=RV
  - MyoPS:   NIfTI 3D (C0/bSSFP), labels 0=BG, 200=LV, 500=RV, 600=Myo, 1220=scar, 2221=edema
             (only train set has ground truth; test set is inference-only)
  - LVQuant: .mat files, train split has endo/epi ground truth masks;
             test split is inference-only (no labels, saves predictions)

Model convention (3 classes): 0=Background, 1=Endo/LV, 2=Myocardium

Usage:
  python eval.py --dataset ACDC
  python eval.py --dataset MnM
  python eval.py --dataset MyoPS          # uses train split (has labels)
  python eval.py --dataset MyoPS --split test  # inference-only (no labels)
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
            # DEBUG: suspected empty mask issue
            if c == 2: 
                print(f"[DEBUG] Class {c} empty mask. Pred sum: {p.sum()}, Target sum: {t.sum()}")
            scores.append(np.nan)
            continue
        p_bnd = np.logical_xor(p, binary_erosion(p, structure=struct))
        t_bnd = np.logical_xor(t, binary_erosion(t, structure=struct))
        if (not p_bnd.any()) or (not t_bnd.any()):
            # DEBUG: suspected empty boundary issue
            if c == 2:
                print(f"[DEBUG] Class {c} empty boundary. Pred sum: {p.sum()}, Target sum: {t.sum()}")
                print(f"        Pred bnd: {p_bnd.sum()}, Target bnd: {t_bnd.sum()}")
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


def remap_myops(label):
    """MyoPS: 0=BG,200=LV,500=RV,600=Myo,1220=scar,2221=edema → Model: 0=BG,1=LV,2=Myo."""
    out = np.zeros_like(label)
    out[label == 200] = 1                       # LV blood pool → 1
    out[(label == 600) | (label == 1220) | (label == 2221)] = 2  # Myo + scar + edema → 2
    # RV(500) stays 0 = BG
    return out


# ──────────────────────────────────────────────────────────────────────
# Per-dataset evaluation
# ──────────────────────────────────────────────────────────────────────

def eval_acdc(model, data_path, device, crop_size=256, num_classes=3):
    """Evaluate on ACDC h5 test data (3D volumes processed slice-by-slice)."""
    import h5py

    files = sorted([f for f in os.listdir(data_path) if f.endswith('.h5')])
    assert len(files) > 0, f"No .h5 files found in {data_path}"
    print(f"  Found {len(files)} h5 files")

    all_dice, all_iou, all_asd = [], [], []

    with torch.no_grad():
        for fname in tqdm(files, desc='ACDC'):
            with h5py.File(os.path.join(data_path, fname), 'r') as f:
                image = f['image'][:]
                label = f['label'][:]

            # Handle 3D volumes
            if image.ndim == 2:
                image = image[np.newaxis]
                label = label[np.newaxis]

            for s in range(image.shape[0]):
                img_s = im_normalize(image[s])
                lbl_s = remap_acdc(label[s].astype(int))

                # Find crop center from myocardium
                center = find_crop_center(lbl_s, class_id=2)

                img_c, lbl_c = center_crop(img_s, crop_size, label=lbl_s, center=center)

                # Forward
                x = torch.from_numpy(img_c[np.newaxis, np.newaxis]).float().to(device)
                pred = model(x).argmax(dim=1).cpu().numpy()[0]

                all_dice.append(compute_dice(pred, lbl_c, num_classes))
                all_iou.append(compute_iou(pred, lbl_c, num_classes))
                all_asd.append(compute_asd(pred, lbl_c, num_classes))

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


def eval_myops(model, data_path, device, crop_size=256, num_classes=3):
    """
    Evaluate on MyoPS dataset using the preprocessed MRI_2D_Dataset format (.mat files).
    Assumes data is preprocessed into 2D slices with labels (im, endo_seg, myo_seg).
    """
    print(f"  Loading MyoPS data from {data_path} using MRI_2D_Dataset (crop={crop_size})")

    # Use if_test=True to get filenames, though we mainly need metrics here
    dataset = MRI_2D_Dataset(data_path, if_test=True, crop_size=crop_size)
    
    if len(dataset) == 0:
        print("  Warning: No files found in dataset path.")
        return np.array([]), np.array([]), np.array([])

    loader = DataLoader(dataset, batch_size=1, shuffle=False)
        
    all_dice, all_iou, all_asd = [], [], []
    
    model.eval()
    with torch.no_grad():
        for batch in tqdm(loader, desc='MyoPS (MRI_2D)'):
            # unpack
            if len(batch) == 3:
                img, label, fname = batch
            else:
                img, label = batch
                
            img = img.float().to(device)
            # MRI_2D_Dataset returns label as (1, H, W) -> DataLoader (B, 1, H, W)
            # Squeeze to get (H, W) for metric calculation (batch_size=1)
            label_np = label.squeeze().numpy() 
            
            # Predict
            output = model(img)
            pred = output.argmax(dim=1).cpu().numpy()[0] # (H, W)
            
            # Label
            gt = label_np
            
            all_dice.append(compute_dice(pred, gt, num_classes))
            all_iou.append(compute_iou(pred, gt, num_classes))
            all_asd.append(compute_asd(pred, gt, num_classes))
            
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
    'ACDC':    '../../Dataset/ACDC/test',
    'MnM':     '../../Dataset/MnM/Testing',
    'MyoPS':   '/home/accts/nt428/THESIS/Code/pttea_seg/MyoPS_Processed/adaptation_test_set',   # processed .mat files
    'LVQuant': '../../Dataset/LVQuant/train',
}

def main():
    parser = argparse.ArgumentParser(description='Unified segmentation evaluation')
    parser.add_argument('--dataset', required=True,
                        choices=['ACDC', 'MnM', 'MyoPS', 'LVQuant'],
                        help='Dataset to evaluate on')
    parser.add_argument('--data_path', type=str, default=None,
                        help='Override default data path')
    parser.add_argument('--split', type=str, default=None, choices=['train', 'test'],
                        help='Data split (only needed for MyoPS: train=eval, test=infer)')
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
        # Handle split override for MyoPS and LVQuant
        if args.dataset == 'MyoPS' and args.split:
            args.data_path = f'../../Dataset/MyoPS/{args.split}'
        elif args.dataset == 'LVQuant' and args.split:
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

    elif args.dataset == 'MyoPS':
        result = eval_myops(model, args.data_path, device, args.crop_size, args.num_classes)
        if isinstance(result, tuple):
            # Has GT → metrics returned
            dice, iou, asd = result
            print_metrics('MyoPS', dice, iou, asd)
            save_metrics(args.output_dir, 'MyoPS', dice, iou, asd)
        else:
            # Inference-only → predictions dict returned
            save_predictions(args.output_dir, 'MyoPS', result)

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
