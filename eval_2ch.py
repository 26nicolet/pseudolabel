#!/usr/bin/env python3
"""
Evaluate 2-channel segmentation checkpoints (image + pseudolabel channel).

Supports ACDC test data in either:
  1) Processed .mat slice format (im, endo_seg, myo_seg)
  2) Raw patient-folder format (Info.cfg + frameXX NIfTI files)

Modes:
  - zero: second channel is always zeros
  - prev: second channel is previous prediction (normalized to [0, 1]) within each case
"""

import os
import re
import argparse
import numpy as np
import torch
from tqdm import tqdm
from scipy.io import loadmat
from scipy.ndimage import zoom, center_of_mass, binary_erosion, generate_binary_structure, distance_transform_edt

from models.segmentation import Unet3DSeg
from dataset import im_normalize


def compute_dice(pred, target, num_classes=3):
    scores = []
    for c in range(num_classes):
        p, t = (pred == c), (target == c)
        inter = np.logical_and(p, t).sum()
        denom = p.sum() + t.sum()
        scores.append(1.0 if denom == 0 and inter == 0 else (0.0 if denom == 0 else 2.0 * inter / denom))
    return np.array(scores)


def compute_iou(pred, target, num_classes=3):
    scores = []
    for c in range(num_classes):
        p, t = (pred == c), (target == c)
        inter = np.logical_and(p, t).sum()
        union = np.logical_or(p, t).sum()
        scores.append(1.0 if union == 0 and inter == 0 else (0.0 if union == 0 else inter / union))
    return np.array(scores)


def compute_asd(pred, target, num_classes=3):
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


def center_crop(image, crop_size=256, label=None, center=None):
    if center is not None:
        cy, cx = center
    else:
        cy, cx = image.shape[0] // 2, image.shape[1] // 2

    half = crop_size // 2
    sy, ey = cy - half, cy + half
    sx, ex = cx - half, cx + half

    if sy < 0:
        sy, ey = 0, crop_size
    if sx < 0:
        sx, ex = 0, crop_size
    if ey > image.shape[0]:
        ey = image.shape[0]
        sy = max(0, ey - crop_size)
    if ex > image.shape[1]:
        ex = image.shape[1]
        sx = max(0, ex - crop_size)

    img_c = image[sy:ey, sx:ex]
    lbl_c = label[sy:ey, sx:ex] if label is not None else None

    if img_c.shape[0] < crop_size or img_c.shape[1] < crop_size:
        ph = max(0, crop_size - img_c.shape[0])
        pw = max(0, crop_size - img_c.shape[1])
        img_c = np.pad(img_c, ((0, ph), (0, pw)), mode='constant')
        if lbl_c is not None:
            lbl_c = np.pad(lbl_c, ((0, ph), (0, pw)), mode='constant')

    if label is not None:
        return img_c, lbl_c
    return img_c


def remap_acdc(label):
    out = np.zeros_like(label)
    out[label == 3] = 1
    out[label == 2] = 2
    return out


def remap_mnm(label):
    out = label.copy()
    out[label == 3] = 0
    return out


def remap_lvquant(endo, epi):
    label = np.zeros_like(endo, dtype=int)
    label[epi > 0.5] = 2
    label[endo > 0.5] = 1
    return label


def parse_info_cfg(path):
    info = {}
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if ':' not in line:
                continue
            k, v = line.split(':', 1)
            info[k.strip()] = v.strip()
    return info


def make_2ch_input(img_2d, prev_label_channel, mode):
    h, w = img_2d.shape
    second = np.zeros((h, w), dtype=np.float32)
    if mode == 'prev' and prev_label_channel is not None:
        second = prev_label_channel.astype(np.float32)

    stacked = np.stack([img_2d.astype(np.float32), second], axis=0)
    return torch.from_numpy(stacked).unsqueeze(0)


def run_model_2ch(model, img_2d, prev_label_channel, mode, device, num_classes=3):
    x = make_2ch_input(img_2d, prev_label_channel, mode).to(device)
    with torch.no_grad():
        logits = model(x)
        pred = logits.argmax(dim=1).cpu().numpy()[0]
    next_prev = (pred.astype(np.float32) / max(num_classes - 1, 1))
    return pred, next_prev


def mat_sort_key(fname):
    stem = os.path.splitext(os.path.basename(fname))[0]
    m = re.match(r'(.+?)_frame_(ED|ES)_slice_(\d+)$', stem)
    if m:
        case = m.group(1)
        frame = 0 if m.group(2) == 'ED' else 1
        slc = int(m.group(3))
        return (case, frame, slc, stem)
    m2 = re.match(r'(.+?)_slice_(\d+)$', stem)
    if m2:
        return (m2.group(1), 0, int(m2.group(2)), stem)
    return (stem, 0, 0, stem)


def case_id_from_mat(fname):
    stem = os.path.splitext(os.path.basename(fname))[0]
    if '_frame_' in stem:
        return stem.split('_frame_')[0]
    if '_slice_' in stem:
        return stem.split('_slice_')[0]
    return stem


def eval_acdc_mat_2ch(model, data_path, device, crop_size=256, num_classes=3, mode='prev'):
    files = sorted([f for f in os.listdir(data_path) if f.endswith('.mat')], key=mat_sort_key)
    assert len(files) > 0, f'No .mat files found in {data_path}'
    print(f'  Found {len(files)} mat files')

    all_dice, all_iou, all_asd = [], [], []
    prev_label = None
    current_case = None

    for fname in tqdm(files, desc='ACDC-2CH (.mat)'):
        mat = loadmat(os.path.join(data_path, fname))
        if 'im' not in mat or 'endo_seg' not in mat or 'myo_seg' not in mat:
            continue

        case_id = case_id_from_mat(fname)
        if case_id != current_case:
            prev_label = None
            current_case = case_id

        img = im_normalize(mat['im'].astype(float))
        gt = np.zeros_like(mat['myo_seg'], dtype=int)
        gt[mat['myo_seg'] > 0.5] = 2
        gt[mat['endo_seg'] > 0.5] = 1

        center = tuple(np.round(center_of_mass(gt == 2)).astype(int)) if np.any(gt == 2) else None
        img_c, gt_c = center_crop(img, crop_size, label=gt, center=center)

        pred, prev_label = run_model_2ch(model, img_c, prev_label, mode, device, num_classes)

        all_dice.append(compute_dice(pred, gt_c, num_classes))
        all_iou.append(compute_iou(pred, gt_c, num_classes))
        all_asd.append(compute_asd(pred, gt_c, num_classes))

    return np.array(all_dice), np.array(all_iou), np.array(all_asd)


def eval_acdc_raw_2ch(model, data_path, device, crop_size=256, num_classes=3, mode='prev'):
    import nibabel as nib

    patient_dirs = sorted([
        p for p in os.listdir(data_path)
        if os.path.isdir(os.path.join(data_path, p)) and p.startswith('patient')
    ])
    assert len(patient_dirs) > 0, f'No patient folders found in {data_path}'
    print(f'  Found {len(patient_dirs)} patient folders')

    all_dice, all_iou, all_asd = [], [], []

    for patient in tqdm(patient_dirs, desc='ACDC-2CH (raw)'):
        pdir = os.path.join(data_path, patient)
        info_path = os.path.join(pdir, 'Info.cfg')
        if not os.path.exists(info_path):
            continue

        info = parse_info_cfg(info_path)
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

        prev_label = None

        for s in range(ed_img.shape[2]):
            for img_s, gt_s in [(ed_img[:, :, s], ed_gt[:, :, s]), (es_img[:, :, s], es_gt[:, :, s])]:
                sx, sy = pixdim[0], pixdim[1]
                img_r = zoom(img_s, (sx, sy), order=3)
                gt_r = zoom(gt_s.astype(float), (sx, sy), order=0).astype(int)

                gt_r = remap_acdc(gt_r)
                if np.sum(gt_r > 0) == 0:
                    continue

                center = tuple(np.round(center_of_mass(gt_r == 2)).astype(int)) if np.any(gt_r == 2) else None
                img_c, gt_c = center_crop(im_normalize(img_r), crop_size, label=gt_r, center=center)

                pred, prev_label = run_model_2ch(model, img_c, prev_label, mode, device, num_classes)

                all_dice.append(compute_dice(pred, gt_c, num_classes))
                all_iou.append(compute_iou(pred, gt_c, num_classes))
                all_asd.append(compute_asd(pred, gt_c, num_classes))

    return np.array(all_dice), np.array(all_iou), np.array(all_asd)


def eval_myops_mat_2ch(model, data_path, device, crop_size=256, num_classes=3, mode='prev'):
    files = sorted([f for f in os.listdir(data_path) if f.endswith('.mat')], key=mat_sort_key)
    assert len(files) > 0, f'No .mat files found in {data_path}'
    print(f'  Found {len(files)} mat files')

    all_dice, all_iou, all_asd = [], [], []
    prev_label = None
    current_case = None

    for fname in tqdm(files, desc='MyoPS-2CH (.mat)'):
        mat = loadmat(os.path.join(data_path, fname))
        if 'im' not in mat or 'endo_seg' not in mat or 'myo_seg' not in mat:
            continue

        case_id = case_id_from_mat(fname)
        if case_id != current_case:
            prev_label = None
            current_case = case_id

        img = im_normalize(mat['im'].astype(float))
        gt = np.zeros_like(mat['myo_seg'], dtype=int)
        gt[mat['myo_seg'] > 0.5] = 2
        gt[mat['endo_seg'] > 0.5] = 1

        center = tuple(np.round(center_of_mass(gt == 2)).astype(int)) if np.any(gt == 2) else None
        img_c, gt_c = center_crop(img, crop_size, label=gt, center=center)

        pred, prev_label = run_model_2ch(model, img_c, prev_label, mode, device, num_classes)

        all_dice.append(compute_dice(pred, gt_c, num_classes))
        all_iou.append(compute_iou(pred, gt_c, num_classes))
        all_asd.append(compute_asd(pred, gt_c, num_classes))

    return np.array(all_dice), np.array(all_iou), np.array(all_asd)


def eval_mnm_raw_2ch(model, data_path, device, crop_size=256, num_classes=3, mode='prev'):
    import nibabel as nib

    patients = sorted([p for p in os.listdir(data_path) if os.path.isdir(os.path.join(data_path, p))])
    assert len(patients) > 0, f'No patient folders found in {data_path}'
    print(f'  Found {len(patients)} patients')

    all_dice, all_iou, all_asd = [], [], []

    for patient in tqdm(patients, desc='MnM-2CH (raw)'):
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

        labeled_frames = [t for t in range(gt_vol.shape[3]) if len(np.unique(gt_vol[:, :, :, t])) > 1]
        if not labeled_frames:
            continue

        lv_vols = {t: (gt_vol[:, :, :, t] == 1).sum() for t in labeled_frames}
        ed_frame = max(lv_vols, key=lv_vols.get)
        ed_gt = gt_vol[:, :, :, ed_frame]
        myo_per_slice = [(ed_gt[:, :, s] == 2).sum() for s in range(ed_gt.shape[2])]
        ref_slice = int(np.argmax(myo_per_slice))

        ref_lbl = ed_gt[:, :, ref_slice]
        _, ref_lbl_r = zoom(ref_lbl.astype(float), pixdim, order=3), zoom(ref_lbl.astype(float), pixdim, order=0).astype(int)
        crop_center = tuple(np.round(center_of_mass(ref_lbl_r == 2)).astype(int)) if np.any(ref_lbl_r == 2) else None

        prev_label = None
        for t in labeled_frames:
            for s in range(img_vol.shape[2]):
                img_s = img_vol[:, :, s, t]
                gt_s = gt_vol[:, :, s, t]

                img_r = zoom(img_s, pixdim, order=3)
                gt_r = zoom(gt_s.astype(float), pixdim, order=0).astype(int)
                gt_r = remap_mnm(gt_r)

                img_c, gt_c = center_crop(im_normalize(img_r), crop_size, label=gt_r, center=crop_center)
                pred, prev_label = run_model_2ch(model, img_c, prev_label, mode, device, num_classes)

                all_dice.append(compute_dice(pred, gt_c, num_classes))
                all_iou.append(compute_iou(pred, gt_c, num_classes))
                all_asd.append(compute_asd(pred, gt_c, num_classes))

    return np.array(all_dice), np.array(all_iou), np.array(all_asd)


def eval_lvquant_2ch(model, data_path, device, crop_size=256, num_classes=3, mode='prev'):
    files = sorted([f for f in os.listdir(data_path) if f.endswith('.mat')])
    assert len(files) > 0, f'No .mat files found in {data_path}'

    sample = loadmat(os.path.join(data_path, files[0]))
    has_gt = 'endo' in sample and 'epi' in sample
    if not has_gt:
        raise ValueError('LVQuant path appears inference-only (no endo/epi). Use LVQuant/train for metric evaluation.')

    print(f'  Found {len(files)} .mat files with ground truth')
    all_dice, all_iou, all_asd = [], [], []

    for fname in tqdm(files, desc='LVQuant-2CH'):
        mat = loadmat(os.path.join(data_path, fname))
        img_vol = mat['image']
        endo_vol = mat['endo']
        epi_vol = mat['epi']
        pix_sp_val = mat['pix_spacing'].flatten()[0]
        pix_sp = np.array([pix_sp_val, pix_sp_val], dtype=float)

        n_frames = img_vol.shape[2]

        myo_counts = []
        for t in range(n_frames):
            lbl_t = remap_lvquant(endo_vol[:, :, t], epi_vol[:, :, t])
            myo_counts.append((lbl_t == 2).sum())
        ref_frame = int(np.argmax(myo_counts))

        ref_lbl = remap_lvquant(endo_vol[:, :, ref_frame], epi_vol[:, :, ref_frame])
        ref_lbl_r = zoom(ref_lbl.astype(float), pix_sp, order=0).astype(int)
        crop_center = tuple(np.round(center_of_mass(ref_lbl_r == 2)).astype(int)) if np.any(ref_lbl_r == 2) else None

        prev_label = None
        for t in range(n_frames):
            img_s = img_vol[:, :, t].astype(float)
            lbl_s = remap_lvquant(endo_vol[:, :, t], epi_vol[:, :, t])

            img_r = zoom(img_s, pix_sp, order=3)
            lbl_r = zoom(lbl_s.astype(float), pix_sp, order=0).astype(int)
            img_c, lbl_c = center_crop(im_normalize(img_r), crop_size, label=lbl_r, center=crop_center)

            pred, prev_label = run_model_2ch(model, img_c, prev_label, mode, device, num_classes)
            all_dice.append(compute_dice(pred, lbl_c, num_classes))
            all_iou.append(compute_iou(pred, lbl_c, num_classes))
            all_asd.append(compute_asd(pred, lbl_c, num_classes))

    return np.array(all_dice), np.array(all_iou), np.array(all_asd)


CLASS_NAMES = ['Background', 'Endo/LV', 'Myocardium']


def print_metrics(dataset_name, all_dice, all_iou, all_asd):
    if len(all_dice) == 0:
        print('No evaluated samples; cannot compute metrics.')
        return None

    mean_dice = np.mean(all_dice, axis=0)
    mean_iou = np.mean(all_iou, axis=0)
    mean_asd = np.nanmean(all_asd, axis=0)

    print(f"\n{'=' * 60}")
    print(f"  {dataset_name} 2-CHANNEL EVALUATION RESULTS")
    print(f"{'=' * 60}")
    print(f"  Total slices evaluated: {len(all_dice)}")
    print(f"\n  Overall (excl. background):")
    print(f"    Mean Dice : {np.mean(mean_dice[1:]):.4f}")
    print(f"    Mean IoU  : {np.mean(mean_iou[1:]):.4f}")
    print(f"    Mean ASD  : {np.nanmean(mean_asd[1:]):.4f} px")
    print(f"\n  {'Class':<25s} {'Dice':>8s} {'IoU':>8s} {'ASD(px)':>8s}")
    print(f"  {'-' * 51}")
    for i, name in enumerate(CLASS_NAMES):
        print(f"  {name:<25s} {mean_dice[i]:8.4f} {mean_iou[i]:8.4f} {mean_asd[i]:8.4f}")
    print(f"{'=' * 60}\n")

    return {
        'num_samples': len(all_dice),
        'mean_dice': mean_dice,
        'mean_iou': mean_iou,
        'mean_asd': mean_asd,
        'fg_dice': float(np.mean(mean_dice[1:])),
        'fg_iou': float(np.mean(mean_iou[1:])),
        'fg_asd': float(np.nanmean(mean_asd[1:])),
    }


def save_metrics(output_dir, suffix, all_dice, all_iou, all_asd):
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f'eval_results_2ch_{suffix}.txt')

    if len(all_dice) == 0:
        with open(path, 'w', encoding='utf-8') as f:
            f.write('No evaluated samples; cannot compute metrics.\n')
        print(f'Metrics saved to: {path}')
        return

    mean_dice = np.mean(all_dice, axis=0)
    mean_iou = np.mean(all_iou, axis=0)
    mean_asd = np.nanmean(all_asd, axis=0)

    with open(path, 'w', encoding='utf-8') as f:
        f.write('============================================================\n')
        f.write('2-CHANNEL EVALUATION RESULTS\n')
        f.write('============================================================\n')
        f.write(f'Total slices evaluated: {len(all_dice)}\n\n')
        f.write('Overall (excl. background):\n')
        f.write(f'  Mean Dice : {np.mean(mean_dice[1:]):.4f}\n')
        f.write(f'  Mean IoU  : {np.mean(mean_iou[1:]):.4f}\n')
        f.write(f'  Mean ASD  : {np.nanmean(mean_asd[1:]):.4f} px\n\n')
        f.write(f"{'Class':<25s} {'Dice':>8s} {'IoU':>8s} {'ASD(px)':>8s}\n")
        f.write(f"{'-' * 51}\n")
        for i, name in enumerate(CLASS_NAMES):
            f.write(f"{name:<25s} {mean_dice[i]:8.4f} {mean_iou[i]:8.4f} {mean_asd[i]:8.4f}\n")

    print(f'Metrics saved to: {path}')


def main():
    parser = argparse.ArgumentParser(description='2-channel segmentation evaluation')
    parser.add_argument('--dataset', type=str, default='ACDC', choices=['ACDC', 'MnM', 'LVQuant', 'MyoPS'])
    parser.add_argument('--data_path', type=str, default=None,
                        help='Override dataset path')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to 2-channel segmentation checkpoint')
    parser.add_argument('--mode', type=str, default='prev', choices=['prev', 'zero'],
                        help='Second-channel mode: previous prediction or zero channel')
    parser.add_argument('--crop_size', type=int, default=256)
    parser.add_argument('--num_classes', type=int, default=3)
    parser.add_argument('--output_dir', type=str, default='results')
    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'])
    args = parser.parse_args()

    dataset_defaults = {
        'ACDC': '../../Dataset/ACDC/test',
        'MnM': '../../Dataset/MnM/Testing',
        'LVQuant': '../../Dataset/LVQuant/train',
        'MyoPS': '../../Code/pttea_seg/MyoPS_Processed/test',
    }

    if args.data_path is None:
        args.data_path = dataset_defaults[args.dataset]

    data_path = os.path.abspath(args.data_path)
    if not os.path.exists(data_path):
        raise FileNotFoundError(f'Data path does not exist: {data_path}')

    device = torch.device(args.device if args.device == 'cuda' and torch.cuda.is_available() else 'cpu')
    print(f'Data path: {data_path}')
    print(f'Device: {device}')
    print(f'Loading model from: {args.checkpoint}')

    model = Unet3DSeg.load(args.checkpoint, device)
    model.eval()

    src_feats = model.config.get('src_feats', None) if hasattr(model, 'config') else None
    if src_feats is not None and src_feats != 2:
        raise ValueError(f'Checkpoint src_feats={src_feats}; this evaluator expects a 2-channel model.')

    if args.dataset == 'ACDC':
        has_mat = any(f.endswith('.mat') for f in os.listdir(data_path))
        if has_mat:
            dice, iou, asd = eval_acdc_mat_2ch(model, data_path, device, args.crop_size, args.num_classes, args.mode)
            suffix = f'acdc_mat_{args.mode}'
        else:
            dice, iou, asd = eval_acdc_raw_2ch(model, data_path, device, args.crop_size, args.num_classes, args.mode)
            suffix = f'acdc_raw_{args.mode}'

    elif args.dataset == 'MyoPS':
        dice, iou, asd = eval_myops_mat_2ch(model, data_path, device, args.crop_size, args.num_classes, args.mode)
        suffix = f'myops_{args.mode}'

    elif args.dataset == 'MnM':
        dice, iou, asd = eval_mnm_raw_2ch(model, data_path, device, args.crop_size, args.num_classes, args.mode)
        suffix = f'mnm_{args.mode}'

    elif args.dataset == 'LVQuant':
        dice, iou, asd = eval_lvquant_2ch(model, data_path, device, args.crop_size, args.num_classes, args.mode)
        suffix = f'lvquant_{args.mode}'

    print_metrics(args.dataset, dice, iou, asd)
    save_metrics(args.output_dir, suffix, dice, iou, asd)


if __name__ == '__main__':
    main()
