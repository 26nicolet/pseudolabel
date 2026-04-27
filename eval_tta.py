#!/usr/bin/env python3
"""
Evaluation with Test-Time Adaptation (Pseudolabel method).
Based on eval.py structure but includes the adaptation loop from run_pttea.py.
"""

import os
import sys
import argparse
import copy
import re
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
from scipy.io import loadmat, savemat
from scipy.ndimage import zoom, center_of_mass, binary_erosion, generate_binary_structure, distance_transform_edt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.segmentation import Unet3DSeg
from models.template_models import TemplateModel
from dataset import im_normalize, MRI_2D_Dataset, crop_to_centroid

# Registration backend is selected at runtime via --registration flag.
# Default import is Demons; overridden in main() if 'affine' is chosen.
from torch.utils.tensorboard import SummaryWriter

from registration_utils import register_and_warp_2d as _register_demons
from registration_utils_affine import register_and_warp_2d as _register_affine

# Module-level reference that adapt_and_predict will call.
register_and_warp_2d = _register_demons

# ──────────────────────────────────────────────────────────────────────
# Adaptation Logic (from run_pttea.py)
# ──────────────────────────────────────────────────────────────────────

def configure_model_for_tent(model):
    """Configure model for adaptation (BN updates only)."""
    model.train()
    model.requires_grad_(False)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.requires_grad_(True)
            m.track_running_stats = False
            m.running_mean = None
            m.running_var = None
    return model

def adapt_and_predict(model_seg_base, energy_model, image_tensor, 
                      prev_img_np=None, prev_label_np=None,
                      prev_confidence_np=None,
                      pseudolabel_strategy='hard',
                      num_iterations=10, lr=0.01, device='cuda',
                      writer=None, global_step=None,
                      model_state=None,
                      min_delta=1e-4, patience=3, max_iterations=None):
    """
    Run TTA on a SINGLE image tensor (1, C, H, W).

    Args:
        prev_confidence_np: (H, W) float array of per-pixel max softmax
            probability from the prediction that produced prev_label_np.
            Used when pseudolabel_strategy='confidence'.
        pseudolabel_strategy:
            'hard'       — original: unweighted CE on warped pseudolabel.
            'confidence' — weight CE per-pixel by prev prediction confidence.
            'entropy'    — no pseudolabel; minimize prediction entropy instead
                           (self-supervised, immune to registration cascade).
        model_state: dict with 'model' and 'optimizer' to accumulate adaptation
            across slices within a case.  When None a fresh deep-copy is made
            (first slice of a new case).

    Returns: pred_label (H, W), pred_prob (1, C, H, W), confidence_map (H, W),
             iter_losses (list[float]), model_state (dict)
    """
    # Reuse or create model + optimizer
    if model_state is not None:
        model_seg = model_state['model']
        optimizer = model_state['optimizer']
        model_seg.train()  # ensure train mode for BN
    else:
        model_seg = copy.deepcopy(model_seg_base)
        model_seg = configure_model_for_tent(model_seg)
        model_seg.to(device)
        optimizer = torch.optim.Adam(
            [p for p in model_seg.parameters() if p.requires_grad], lr=lr)

    criterion_energy = nn.BCEWithLogitsLoss()
    softmax_fn = nn.Softmax(dim=1)
    
    target_energy = None

    # Prepare warped pseudolabel (skip entirely for entropy strategy)
    target_pseudo = None
    pixel_weights = None
    if pseudolabel_strategy != 'entropy' and prev_img_np is not None and prev_label_np is not None:
        curr_img_np = image_tensor[0, 0].detach().cpu().numpy()
        warped_np = register_and_warp_2d(curr_img_np, prev_img_np, prev_label_np)
        if warped_np is not None:
            target_pseudo = torch.from_numpy(warped_np).long().to(device).unsqueeze(0)

            if pseudolabel_strategy == 'confidence' and prev_confidence_np is not None:
                warped_conf = register_and_warp_2d(curr_img_np, prev_img_np,
                                                   prev_confidence_np.astype(np.float32))
                if warped_conf is not None:
                    pixel_weights = torch.from_numpy(
                        np.clip(warped_conf, 0.0, 1.0)
                    ).float().to(device).unsqueeze(0)  # (1, H, W)

    # Choose CE loss variant
    if pixel_weights is not None:
        criterion_ce = nn.CrossEntropyLoss(reduction='none')
    else:
        criterion_ce = nn.CrossEntropyLoss()

    iter_losses = []  # track per-iteration pseudolabel CE loss
    best_loss = float('inf')
    steps_since_improve = 0
    actual_iters = 0
    if max_iterations is None:
        max_iterations = num_iterations

    for i in range(max_iterations):
        optimizer.zero_grad()
        y_preds = model_seg(image_tensor)
        y_probs = softmax_fn(y_preds)
        # Energy score
        energy_out = energy_model(y_probs)
        if target_energy is None:
            target_energy = torch.zeros_like(energy_out).float().to(device)
        loss_energy = - criterion_energy(energy_out, target_energy)
        loss = loss_energy
        loss_pl_val = None
        if pseudolabel_strategy == 'entropy':
            log_probs = torch.log(y_probs + 1e-8)
            entropy = -(y_probs * log_probs).sum(dim=1)  # (B, H, W)
            loss_pl_val = entropy.mean().item()
            loss += entropy.mean()
        elif target_pseudo is not None:
            if pixel_weights is not None:
                loss_pl_map = criterion_ce(y_preds, target_pseudo)  # (1, H, W)
                loss_pl = (loss_pl_map * pixel_weights).mean()
            else:
                loss_pl = criterion_ce(y_preds, target_pseudo)
            loss_pl_val = loss_pl.item()
            loss += loss_pl
        iter_losses.append(loss_pl_val if loss_pl_val is not None else 0.0)
        # Log to TensorBoard
        if writer is not None and global_step is not None:
            writer.add_scalar('pseudolabel_ce_loss/per_step',
                              iter_losses[-1],
                              global_step * max_iterations + i)
            writer.add_scalar(f'pseudolabel_ce_loss/iter_{i}',
                              iter_losses[-1],
                              global_step)
            writer.add_scalar('energy_loss/per_step',
                              loss_energy.item(),
                              global_step * max_iterations + i)
            writer.add_scalar('total_loss/per_step',
                              loss.item(),
                              global_step * max_iterations + i)
        loss.backward()
        optimizer.step()
        actual_iters += 1
        # Early stopping logic (only if pseudolabel loss is available)
        curr_loss = loss_pl_val if loss_pl_val is not None else loss.item()
        if curr_loss + min_delta < best_loss:
            best_loss = curr_loss
            steps_since_improve = 0
        else:
            steps_since_improve += 1
        if steps_since_improve >= patience:
            break
    # Final prediction
    model_seg.eval()
    with torch.no_grad():
        final_preds = model_seg(image_tensor)
        final_probs = softmax_fn(final_preds)
        final_cls = final_probs.argmax(dim=1).cpu().numpy()[0]
        confidence_map = final_probs.max(dim=1)[0].cpu().numpy()[0]  # (H, W)
    
    # Return model state so the next slice can continue adapting
    out_state = {'model': model_seg, 'optimizer': optimizer}
        
    return final_cls, final_probs, confidence_map, iter_losses, out_state, actual_iters

# ──────────────────────────────────────────────────────────────────────
# Metrics (Copied from eval.py)
# ──────────────────────────────────────────────────────────────────────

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

# ──────────────────────────────────────────────────────────────────────
# Helper Utils (from eval.py)
# ──────────────────────────────────────────────────────────────────────

def resample_slice(image, orig_spacing, target_spacing=1.0, label=None):
    sx, sy = orig_spacing[0] / target_spacing, orig_spacing[1] / target_spacing
    img_r = zoom(image, (sx, sy), order=3)
    if label is not None:
        lbl_r = zoom(label.astype(float), (sx, sy), order=0).astype(int)
        return img_r, lbl_r
    return img_r

def remap_mnm(label):
    out = label.copy()
    out[label == 3] = 0
    return out

def remap_acdc(label):
    out = np.zeros_like(label)
    out[label == 3] = 1
    out[label == 2] = 2
    return out

def remap_lvquant(endo, epi):
    label = np.zeros_like(endo, dtype=int)
    label[epi > 0.5] = 2
    label[endo > 0.5] = 1
    return label

def center_crop(image, crop_size=256, label=None, center=None):
    """Center-crop around a given (cy, cx) or image center. Pads if needed."""
    if center is not None:
        cy, cx = center
    else:
        cy, cx = image.shape[0] // 2, image.shape[1] // 2

    half = crop_size // 2
    sy, ey = cy - half, cy + half
    sx, ex = cx - half, cx + half

    if sy < 0:    sy, ey = 0, crop_size
    if sx < 0:    sx, ex = 0, crop_size
    if ey > image.shape[0]: ey = image.shape[0]; sy = max(0, ey - crop_size)
    if ex > image.shape[1]: ex = image.shape[1]; sx = max(0, ex - crop_size)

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

def find_crop_center(label_2d, class_id=2):
    """Find centroid of a given class in a 2D label map."""
    if np.any(label_2d == class_id):
        cy, cx = center_of_mass(label_2d == class_id)
        return int(cy), int(cx)
    return label_2d.shape[0] // 2, label_2d.shape[1] // 2

# ──────────────────────────────────────────────────────────────────────
# Main Evaluation Loops (Modified for TTA)
# ──────────────────────────────────────────────────────────────────────

def eval_acdc_tta(model_seg, model_energy, data_path, device, args, writer=None):
    import h5py
    import nibabel as nib

    all_dice, all_iou, all_asd = [], [], []
    all_iter_losses = []  # list of per-iteration loss arrays
    slice_idx = 0
    
    # 1. Handling MAT files (Processed ACDC)
    mat_files = sorted([f for f in os.listdir(data_path) if f.endswith('.mat')])
    if len(mat_files) > 0:
        print(f"  Found {len(mat_files)} mat files (ACDC)")
        # TTA should respect patient order, but MAT files usually "patientXXX_frameYY_sliceZZ".
        # Sorting maintains sequence: slice 0 -> slice N.
        # This allows 2D TTA to rely on "previous slice" correlation.
        
        prev_img = None
        prev_label = None
        prev_confidence = None
        current_case = None

        for fname in tqdm(mat_files, desc='ACDC TTA'):
            # Detect case change — handle both naming conventions:
            #   "patientXX_frameYY_sliceZZ.mat" and "patientXX_ED.mat" / "patientXX_ES.mat"
            m = re.match(r'(patient\d+)', fname)
            case_id = m.group(1) if m else fname.split('.')[0]
            if case_id != current_case:
                prev_img = None
                prev_label = None
                prev_confidence = None
                current_case = case_id
            
            mat = loadmat(os.path.join(data_path, fname))
            if 'im' not in mat: continue
            
            img_s = im_normalize(mat['im'].astype(float))
            gt_s = np.zeros_like(mat['myo_seg'], dtype=int)
            gt_s[mat['myo_seg'] > 0.5] = 2
            gt_s[mat['endo_seg'] > 0.5] = 1

            img_c, gt_c = crop_to_centroid(img_s, gt_s, crop_size=args.crop_size)
            
            x = torch.from_numpy(img_c[np.newaxis, np.newaxis]).float().to(device)
            
            # TTA Step
            pred, _, conf, i_losses, _ = adapt_and_predict(
                model_seg, model_energy, x, 
                prev_img_np=prev_img, prev_label_np=prev_label,
                prev_confidence_np=prev_confidence,
                pseudolabel_strategy=args.pseudolabel_strategy,
                num_iterations=args.num_iterations, lr=args.lr, device=device,
                writer=writer, global_step=slice_idx
            )
            all_iter_losses.append(i_losses)
            slice_idx += 1
            
            # Update history
            prev_img = img_c
            prev_label = pred.astype(np.uint8)
            prev_confidence = conf
            
            all_dice.append(compute_dice(pred, gt_c, args.num_classes))
            all_iou.append(compute_iou(pred, gt_c, args.num_classes))
            all_asd.append(compute_asd(pred, gt_c, args.num_classes))

        return np.array(all_dice), np.array(all_iou), np.array(all_asd), all_iter_losses
    
    # 2. Handling Raw Patient Folders (Original ACDC)
    patient_dirs = sorted([p for p in os.listdir(data_path) if p.startswith('patient')])
    if len(patient_dirs) > 0:
        print(f"  Found {len(patient_dirs)} patient folders (ACDC Raw)")
        
        def _parse_info(p):
            info = {}
            with open(p, 'r') as f:
                for l in f: 
                    if ':' in l: k,v = l.split(':',1); info[k.strip()]=v.strip()
            return info

        for patient in tqdm(patient_dirs, desc='ACDC TTA'):
            pdir = os.path.join(data_path, patient)
            info = _parse_info(os.path.join(pdir, 'Info.cfg'))
            
            # Process ED and ES frames independently
            frames = [int(info['ED']), int(info['ES'])]
            
            for fr in frames:
                img_path = os.path.join(pdir, f'{patient}_frame{fr:02d}.nii.gz')
                gt_path = os.path.join(pdir, f'{patient}_frame{fr:02d}_gt.nii.gz')
                
                img_nii = nib.load(img_path)
                gt_nii = nib.load(gt_path)
                img_vol = img_nii.get_fdata()
                gt_vol = gt_nii.get_fdata().astype(int)
                pixdim = img_nii.header.get_zooms()[:2]
                
                # Reset TTA for new frame (volume)
                prev_img = None
                prev_label = None
                prev_confidence = None
                
                for s in range(img_vol.shape[2]):
                    img_s = img_vol[:,:,s]
                    gt_s = gt_vol[:,:,s]
                    
                    if np.sum(gt_s) == 0: continue # Skip empty slices in evaluation usually?
                    # Note: run_pttea loops over PRE-PROCESSED slices which usually filter empties or include them. 
                    # eval.py usually skips empty GT slices to avoid NaN dice on background only slices?
                    # eval.py logic: "if np.sum(gt_r > 0) == 0: continue"
                    
                    img_r, gt_r = resample_slice(img_s, pixdim, label=gt_s)
                    img_r = im_normalize(img_r)
                    gt_r = remap_acdc(gt_r)
                    
                    # NOTE: ACDC Raw logic in eval.py uses 'find_crop_center' or 'crop_to_centroid'
                    # But for TTA to be consistent spatially, cropping should be consistent?
                    # dataset.py uses 'crop_to_centroid'.
                    img_c, gt_c = crop_to_centroid(img_r, gt_r, crop_size=args.crop_size)
                    
                    x = torch.from_numpy(img_c[np.newaxis, np.newaxis]).float().to(device)
                    
                    pred, _, conf, i_losses, _ = adapt_and_predict(
                        model_seg, model_energy, x,
                        prev_img_np=prev_img, prev_label_np=prev_label,
                        prev_confidence_np=prev_confidence,
                        pseudolabel_strategy=args.pseudolabel_strategy,
                        num_iterations=args.num_iterations, lr=args.lr, device=device,
                        writer=writer, global_step=slice_idx
                    )
                    all_iter_losses.append(i_losses)
                    slice_idx += 1
                    
                    prev_img = img_c
                    prev_label = pred.astype(np.uint8)
                    prev_confidence = conf
                    
                    all_dice.append(compute_dice(pred, gt_c, args.num_classes))
                    all_iou.append(compute_iou(pred, gt_c, args.num_classes))
                    all_asd.append(compute_asd(pred, gt_c, args.num_classes))
                    
        return np.array(all_dice), np.array(all_iou), np.array(all_asd), all_iter_losses
        
    return np.array(all_dice), np.array(all_iou), np.array(all_asd), all_iter_losses


def eval_mnm_tta(model_seg, model_energy, data_path, device, args, writer=None):
    import nibabel as nib
    patients = sorted([p for p in os.listdir(data_path) if os.path.isdir(os.path.join(data_path, p))])
    print(f"  Found {len(patients)} patients (MnM)")
    
    all_dice, all_iou, all_asd = [], [], []
    all_iter_losses = []
    slice_idx = 0

    for patient in tqdm(patients, desc='MnM TTA'):
        pdir = os.path.join(data_path, patient)
        img_nii = nib.load(os.path.join(pdir, f'{patient}_sa.nii.gz'))
        gt_nii = nib.load(os.path.join(pdir, f'{patient}_sa_gt.nii.gz'))
        img_vol = img_nii.get_fdata()
        gt_vol = gt_nii.get_fdata().astype(int)
        pixdim = img_nii.header['pixdim'][1:3]
        
        # Find labeled frames
        labeled_frames = [t for t in range(gt_vol.shape[3]) if len(np.unique(gt_vol[:, :, :, t])) > 1]
        
        # We adapt on each 3D frame (volumetric stack) independently
        for t in labeled_frames:
            prev_img = None
            prev_label = None
            prev_confidence = None
            
            for s in range(img_vol.shape[2]):
                img_s = img_vol[:, :, s, t]
                gt_s = gt_vol[:, :, s, t]
                
                # Resize and crop
                img_r, gt_r = resample_slice(img_s, pixdim, label=gt_s)
                img_r = im_normalize(img_r)
                gt_r = remap_mnm(gt_r)
                
                img_c, gt_c = crop_to_centroid(img_r, gt_r, crop_size=args.crop_size)
                
                x = torch.from_numpy(img_c[np.newaxis, np.newaxis]).float().to(device)
                
                pred, _, conf, i_losses, _ = adapt_and_predict(
                    model_seg, model_energy, x, 
                    prev_img_np=prev_img, prev_label_np=prev_label,
                    prev_confidence_np=prev_confidence,
                    pseudolabel_strategy=args.pseudolabel_strategy,
                    num_iterations=args.num_iterations, lr=args.lr, device=device,
                    writer=writer, global_step=slice_idx
                )
                all_iter_losses.append(i_losses)
                slice_idx += 1
                
                prev_img = img_c
                prev_label = pred.astype(np.uint8)
                prev_confidence = conf
                
                all_dice.append(compute_dice(pred, gt_c, args.num_classes))
                all_iou.append(compute_iou(pred, gt_c, args.num_classes))
                all_asd.append(compute_asd(pred, gt_c, args.num_classes))

    return np.array(all_dice), np.array(all_iou), np.array(all_asd), all_iter_losses

def eval_myops_tta(model_seg, model_energy, data_path, device, args, writer=None):
    # MyoPS Processed (mat files presumed for compatibility)
    # The previous eval_pttea failed on MyoPS path, but eval_myops.py handled it?
    # No, user said pttea failed on MnM.
    # eval_myops.py uses MRI_2D_Dataset which loads .mat
    # So we assume the directory has .mat files
    
    mat_files = sorted([f for f in os.listdir(data_path) if f.endswith('.mat')])
    print(f"  Found {len(mat_files)} mat files (MyoPS)")
    
    all_dice, all_iou, all_asd = [], [], []
    all_iter_losses = []
    slice_idx = 0
    
    prev_img = None
    prev_label = None
    prev_confidence = None
    current_case = None

    for fname in tqdm(mat_files, desc='MyoPS TTA'):
        # Parse case ID (CaseXXX_slice_YY.mat)
        case_id = fname.split('_slice')[0]
        if case_id != current_case:
            prev_img = None
            prev_label = None
            prev_confidence = None
            current_case = case_id
            
        mat = loadmat(os.path.join(data_path, fname))
        
        img_s = im_normalize(mat['im'].astype(float))
        
        # Construct GT
        gt_s = np.zeros_like(img_s, dtype=int)
        if 'myo_seg' in mat: gt_s[mat['myo_seg'] > 0.5] = 2
        if 'endo_seg' in mat: gt_s[mat['endo_seg'] > 0.5] = 1
        
        img_c, gt_c = crop_to_centroid(img_s, gt_s, crop_size=args.crop_size)
        
        x = torch.from_numpy(img_c[np.newaxis, np.newaxis]).float().to(device)
        
        pred, _, conf, i_losses, _ = adapt_and_predict(
            model_seg, model_energy, x, 
            prev_img_np=prev_img, prev_label_np=prev_label,
            prev_confidence_np=prev_confidence,
            pseudolabel_strategy=args.pseudolabel_strategy,
            num_iterations=args.num_iterations, lr=args.lr, device=device,
            writer=writer, global_step=slice_idx
        )
        all_iter_losses.append(i_losses)
        slice_idx += 1
        
        prev_img = img_c
        prev_label = pred.astype(np.uint8)
        prev_confidence = conf
        
        all_dice.append(compute_dice(pred, gt_c, args.num_classes))
        all_iou.append(compute_iou(pred, gt_c, args.num_classes))
        all_asd.append(compute_asd(pred, gt_c, args.num_classes))

    return np.array(all_dice), np.array(all_iou), np.array(all_asd), all_iter_losses

def eval_lvquant_tta(model_seg, model_energy, data_path, device, args, writer=None):
    mat_files = sorted([f for f in os.listdir(data_path) if f.endswith('.mat')])
    assert len(mat_files) > 0, f"No .mat files found in {data_path}"

    # Detect ground truth by checking the first file for 'endo' key
    sample = loadmat(os.path.join(data_path, mat_files[0]))
    has_gt = 'endo' in sample and 'epi' in sample

    if has_gt:
        print(f"  Found {len(mat_files)} mat files WITH ground truth (LVQuant train)")
        return _eval_lvquant_tta_with_gt(model_seg, model_energy, data_path, mat_files, device, args, writer=writer)
    else:
        print(f"  Found {len(mat_files)} mat files (inference-only, no GT labels)")
        return _infer_lvquant_tta(model_seg, model_energy, data_path, mat_files, device, args, writer=writer)


def _eval_lvquant_tta_with_gt(model_seg, model_energy, data_path, mat_files, device, args, writer=None):
    """LVQuant TTA with ground truth (train split). Images are (H, W, 20)."""
    all_dice, all_iou, all_asd = [], [], []
    all_iter_losses = []
    slice_idx = 0

    for fname in tqdm(mat_files, desc='LVQuant TTA (eval)'):
        mat = loadmat(os.path.join(data_path, fname))
        img_vol = mat['image']        # (H, W, 20)
        endo_vol = mat['endo']        # (H, W, 20)
        epi_vol = mat['epi']          # (H, W, 20)
        pix_sp = np.array([mat['pix_spacing'].flatten()[0]] * 2)

        n_frames = img_vol.shape[2]

        # Find reference frame (most myocardium) for crop center
        myo_counts = []
        for t in range(n_frames):
            lbl_t = remap_lvquant(endo_vol[:, :, t], epi_vol[:, :, t])
            myo_counts.append((lbl_t == 2).sum())
        ref_frame = int(np.argmax(myo_counts))

        ref_lbl = remap_lvquant(endo_vol[:, :, ref_frame], epi_vol[:, :, ref_frame])
        _, ref_lbl_r = resample_slice(ref_lbl.astype(float), pix_sp, label=ref_lbl)
        crop_center = find_crop_center(ref_lbl_r, class_id=2)

        prev_img = None
        prev_label = None
        prev_confidence = None

        for t in range(n_frames):
            img_s = img_vol[:, :, t].astype(float)
            lbl_s = remap_lvquant(endo_vol[:, :, t], epi_vol[:, :, t])

            img_r, lbl_r = resample_slice(img_s, pix_sp, label=lbl_s)
            img_r = im_normalize(img_r)

            img_c, lbl_c = center_crop(img_r, args.crop_size, label=lbl_r, center=crop_center)

            x = torch.from_numpy(img_c[np.newaxis, np.newaxis]).float().to(device)

            pred, _, conf, i_losses, _ = adapt_and_predict(
                model_seg, model_energy, x,
                prev_img_np=prev_img, prev_label_np=prev_label,
                prev_confidence_np=prev_confidence,
                pseudolabel_strategy=args.pseudolabel_strategy,
                num_iterations=args.num_iterations, lr=args.lr, device=device,
                writer=writer, global_step=slice_idx
            )
            all_iter_losses.append(i_losses)
            slice_idx += 1

            prev_img = img_c
            prev_label = pred.astype(np.uint8)
            prev_confidence = conf

            all_dice.append(compute_dice(pred, lbl_c, args.num_classes))
            all_iou.append(compute_iou(pred, lbl_c, args.num_classes))
            all_asd.append(compute_asd(pred, lbl_c, args.num_classes))

    return np.array(all_dice), np.array(all_iou), np.array(all_asd), all_iter_losses


def _infer_lvquant_tta(model_seg, model_energy, data_path, mat_files, device, args, writer=None):
    """LVQuant TTA inference-only (test split, no labels). Images are (20, H, W)."""
    predictions = {}
    all_iter_losses = []
    slice_idx = 0

    for fname in tqdm(mat_files, desc='LVQuant TTA (infer)'):
        mat = loadmat(os.path.join(data_path, fname))
        img_vol = mat['image']           # (20, H, W)
        pix_sp = np.array([mat['pix_spacing'].flatten()[0]] * 2)

        case_preds = []
        prev_img = None
        prev_label = None
        prev_confidence = None

        for s in range(img_vol.shape[0]):
            img_s = img_vol[s].astype(float)
            img_r = resample_slice(img_s, pix_sp)
            img_r = im_normalize(img_r)

            img_c = center_crop(img_r, args.crop_size)

            x = torch.from_numpy(img_c[np.newaxis, np.newaxis]).float().to(device)

            pred, _, conf, i_losses, _ = adapt_and_predict(
                model_seg, model_energy, x,
                prev_img_np=prev_img, prev_label_np=prev_label,
                prev_confidence_np=prev_confidence,
                pseudolabel_strategy=args.pseudolabel_strategy,
                num_iterations=args.num_iterations, lr=args.lr, device=device,
                writer=writer, global_step=slice_idx
            )
            all_iter_losses.append(i_losses)
            slice_idx += 1

            prev_img = img_c
            prev_label = pred.astype(np.uint8)
            prev_confidence = conf
            case_preds.append(pred)

        predictions[fname] = np.stack(case_preds, axis=0)

    print(f"  Inference complete for {len(predictions)} patients (no metrics, no GT)")
    # Return empty arrays so print_metrics gracefully handles it
    return np.array([]), np.array([]), np.array([]), all_iter_losses

# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────
CLASS_NAMES = ['Background', 'Endo/LV', 'Myocardium']

def print_metrics(dataset_name, all_dice, all_iou, all_asd):
    if len(all_dice) == 0: return
    mean_dice = np.mean(all_dice, axis=0)
    mean_iou = np.mean(all_iou, axis=0)
    mean_asd = np.nanmean(all_asd, axis=0)
    print(f"\n{dataset_name} EVALUATION RESULTS")
    print(f"  Overall: Dice={np.mean(mean_dice[1:]):.4f}")
    for i, name in enumerate(CLASS_NAMES):
        print(f"  {name:<15s} Dice={mean_dice[i]:.4f} IoU={mean_iou[i]:.4f} ASD={mean_asd[i]:.4f}")

DATASET_DEFAULTS = {
    'ACDC':    '../../Dataset/ACDC/testing',
    'MnM':     '../../Dataset/MnM/Testing',
    'LVQuant': '../../Dataset/LVQuant/train',
    'MyoPS':   '../../Code/pttea_seg/MyoPS_Processed/test'
}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True, choices=['ACDC', 'MnM', 'LVQuant', 'MyoPS'])
    parser.add_argument('--data_path', type=str, default=None)
    parser.add_argument('--checkpoint', type=str, default='checkpoints/unet_acdc_seg.pt')
    parser.add_argument('--energy_checkpoint', type=str, default='checkpoints/unet_acdc_energy.pt')
    parser.add_argument('--num_classes', type=int, default=3)
    parser.add_argument('--crop_size', type=int, default=256)
    parser.add_argument('--device', type=str, default='cuda')
    
    # TTA params
    parser.add_argument('--num_iterations', type=int, default=10)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--registration', type=str, default='demons',
                        choices=['demons', 'affine'],
                        help='Registration method for pseudolabel warping (default: demons)')
    parser.add_argument('--pseudolabel_strategy', type=str, default='hard',
                        choices=['hard', 'confidence', 'entropy'],
                        help='Pseudolabel loss: hard (original), confidence (weighted), entropy (self-supervised, no registration)')
    
    args = parser.parse_args()
    
    if args.data_path is None:
        args.data_path = DATASET_DEFAULTS[args.dataset]
        
    device = torch.device(args.device)
    
    # Select registration backend
    global register_and_warp_2d
    if args.registration == 'affine':
        register_and_warp_2d = _register_affine
    else:
        register_and_warp_2d = _register_demons

    print(f"Evaluating {args.dataset} with Pseudolabel TTA")
    print(f"Registration: {args.registration}")
    print(f"Pseudolabel strategy: {args.pseudolabel_strategy}")
    print(f"Seg Model: {args.checkpoint}")
    print(f"Energy Model: {args.energy_checkpoint}")
    
    # TensorBoard writer
    from datetime import datetime
    log_dir = os.path.join('runs', f'tta_{args.dataset}_{args.pseudolabel_strategy}_{datetime.now().strftime("%Y%m%d_%H%M%S")}')
    writer = SummaryWriter(log_dir=log_dir)
    print(f"TensorBoard log dir: {log_dir}")
    
    # Load Models
    # 1. Segmentation
    model_seg = Unet3DSeg.load(args.checkpoint, device)
    
    # 2. Energy
    # Typically Energy model needs "patch_size" from config. 
    # Wrapper TemplateModel handles this.
    model_energy = TemplateModel(model_type='energy', num_classes=args.num_classes, device=device)
    model_energy.load(args.energy_checkpoint, device)
    model_energy.to(device)
    model_energy.eval()
    
    if args.dataset == 'ACDC':
        dice, iou, asd, iter_losses = eval_acdc_tta(model_seg, model_energy, args.data_path, device, args, writer=writer)
    elif args.dataset == 'MnM':
        dice, iou, asd, iter_losses = eval_mnm_tta(model_seg, model_energy, args.data_path, device, args, writer=writer)
    elif args.dataset == 'LVQuant':
        dice, iou, asd, iter_losses = eval_lvquant_tta(model_seg, model_energy, args.data_path, device, args, writer=writer)
    elif args.dataset == 'MyoPS':
        dice, iou, asd, iter_losses = eval_myops_tta(model_seg, model_energy, args.data_path, device, args, writer=writer)
    
    # Write aggregate sensitivity curve: mean CE loss at each iteration index
    if len(iter_losses) > 0:
        iter_losses_arr = np.array(iter_losses)  # (num_slices, num_iterations)
        mean_per_iter = np.mean(iter_losses_arr, axis=0)
        for i, val in enumerate(mean_per_iter):
            writer.add_scalar('sensitivity/mean_pseudolabel_ce_loss', val, i)
        print("\nSensitivity (mean pseudolabel CE loss per iteration):")
        for i, val in enumerate(mean_per_iter):
            print(f"  Iter {i}: {val:.6f}")
    
    writer.close()
        
    print_metrics(args.dataset, dice, iou, asd)

if __name__ == '__main__':
    main()
