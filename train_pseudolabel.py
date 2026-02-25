#!/usr/bin/env python3
"""
Retrain segmentation model with pseudolabel conditioning (2-channel input).

This script retrains Unet3DSeg to accept both an image and a previous-frame label
as input, enabling the pseudolabeling mechanism for test-time adaptation.

Usage:
  python train_pseudolabel.py \
    --dataset ACDC \
    --model-dir checkpoints_pseudolabel \
    --numclasses 3 \
    --batch-size 8 \
    --epochs 150 \
    --lr 1e-4 \
    --gpu 0
"""

import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import glob
from torch.utils.data import DataLoader, Dataset
from scipy.io import loadmat
import h5py
from tqdm import tqdm

from models.segmentation import Unet3DSeg
from models.template_models import TemplateModel
from dataset import im_normalize, MRI_2D_Dataset
from scheduler import WarmUpCosineDecayScheduler
from augmentation import SpatialAugmentation

from monai.transforms import Compose, RandFlipd, RandAffined, ToDeviced, Rand3DElasticd

parser = argparse.ArgumentParser(description='Retrain segmentation model with pseudolabel conditioning')

parser.add_argument('--dataset', required=True, help='Name of the dataset (ACDC, MnM, MyoPS, etc.)')
parser.add_argument('--model-dir', required=True, help='Output directory for model checkpoints')
parser.add_argument('--numclasses', type=int, required=True, help='Number of segmentation classes')
parser.add_argument('--batch-size', type=int, default=8, help='Batch size')
parser.add_argument('--epochs', type=int, default=150, help='Number of epochs')
parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
parser.add_argument('--gpu', default='0', help='GPU ID(s)')
parser.add_argument('--checkpoint', type=str, default=None,
                    help='Optional pretrained 1-channel model to warm-start from')
parser.add_argument('--seed', type=int, default=42, help='Random seed')

args = parser.parse_args()

assert args.dataset in ['ACDC_small', 'ACDC', 'MnM', 'LVQuant', 'MyoPS', 'CAMUS',
                        'gmsc_site1', 'gmsc_site2', 'gmsc_site3', 'gmsc_site4', 'chn', 'mcu', 'jsrt']

# Set random seed
np.random.seed(args.seed)
torch.manual_seed(args.seed)

os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# ──────────────────────────────────────────────────────────────────────
# Dataset Wrapper: Adds Previous-Frame Context
# ──────────────────────────────────────────────────────────────────────

class PseudolabelDatasetWrapper(Dataset):
    """
    Wraps MRI_2D_Dataset to add previous-frame pseudolabel as second input channel.
    Frames are processed in order within each case to build temporal context.
    Optionally applies spatial augmentation (flipping, translation, rotation) at p=0.5.
    """
    def __init__(self, base_dataset, num_classes=3, augment=False, device='cpu'):
        self.base_dataset = base_dataset
        self.num_classes = num_classes
        self.augment = augment
        self.device = device
        self._organize_by_case()
        self.prev_pred = None
        self.current_case = None
        
        # Initialize augmentation pipeline for training
        if self.augment:
            self.augmentor = Compose([
                ToDeviced(keys=['image', 'label'], device=device),
                RandFlipd(keys=['image', 'label'], spatial_axis=[1], prob=0.5),  # Horizontal flip
                RandAffined(
                    keys=['image', 'label'],
                    rotate_range=[10, 10],  # ±10 degrees rotation
                    translate_range=[10, 10],  # ±10 pixels translation
                    scale_range=[0.1, 0.1],  # ±10% scale
                    mode=['bilinear', 'nearest'],
                    padding_mode='zeros',
                    prob=0.5,
                    device=device
                )
            ])
        else:
            self.augmentor = None

    def _organize_by_case(self):
        """Group file indices by case ID to maintain frame order."""
        import re
        self.case_frames = {}
        for idx, fname in enumerate(self.base_dataset.file_names):
            stem = os.path.splitext(fname)[0].replace('.nii', '')
            if '_slice_' in stem:
                case_id = stem.split('_slice_')[0]
            elif '_frame' in stem:
                case_id = stem.split('_frame')[0]
            else:
                m = re.match(r'(.+?)_(\d+)$', stem)
                case_id = m.group(1) if m else stem
            
            if case_id not in self.case_frames:
                self.case_frames[case_id] = []
            self.case_frames[case_id].append(idx)

        # Flatten to ordered list
        self.ordered_indices = []
        for case_id in sorted(self.case_frames.keys()):
            self.ordered_indices.extend(sorted(self.case_frames[case_id]))

    def __len__(self):
        return len(self.ordered_indices)

    def __getitem__(self, idx):
        base_idx = self.ordered_indices[idx]
        sample = self.base_dataset[base_idx]
        if len(sample) == 3:
            img, label, fname = sample
        else:
            img, label = sample
            fname = self.base_dataset.file_names[base_idx]

        case_id = fname.split('_slice')[0] if '_slice' in fname else fname.split('_frame')[0]

        # Reset pseudolabel on new case
        if case_id != self.current_case:
            self.prev_pred = None
            self.current_case = case_id

        # Create 2-channel input: [image, previous_prediction]
        img_2ch = np.zeros((2,) + img.shape[1:], dtype=np.float32)
        img_2ch[0] = img[0]  # Current image

        if self.prev_pred is None:
            img_2ch[1] = 0  # Initialize with zeros for first frame
        else:
            img_2ch[1] = self.prev_pred  # Normalized previous prediction

        img_2ch = torch.from_numpy(img_2ch).float()
        label = torch.from_numpy(label).long()
        
        # Apply augmentation if enabled (training mode)
        if self.augment and self.augmentor is not None:
            # Augmentor expects dict-format with keys 'image', 'label'
            data_dict = {'image': img_2ch, 'label': label.float()}
            data_dict = self.augmentor(data_dict)
            img_2ch = data_dict['image']
            label = data_dict['label'].round().long()

        return img_2ch, label, fname

    def update_prev_pred(self, pred_logits):
        """
        Update the previous prediction for next iteration.
        pred_logits: (1, num_classes, H, W) from model forward pass
        """
        pred_cls = pred_logits.argmax(dim=1)[0].float()  # (H, W)
        self.prev_pred = (pred_cls / max(self.num_classes - 1, 1)).detach().cpu().numpy()


# ──────────────────────────────────────────────────────────────────────
# Load Datasets
# ──────────────────────────────────────────────────────────────────────

train_path = os.path.join('../../Dataset', args.dataset, 'train')
val_path = os.path.join('../../Dataset', args.dataset, 'val')

if args.dataset in ['ACDC_small', 'ACDC', 'MnM', 'LVQuant', 'MyoPS']:
    train_base = MRI_2D_Dataset(train_path, if_test=False)
    val_base = MRI_2D_Dataset(val_path, if_test=False)
else:
    raise NotImplementedError(f"Dataset {args.dataset} wrapper not yet implemented for pseudolabel training")

train_dataset = PseudolabelDatasetWrapper(train_base, num_classes=args.numclasses, augment=True, device=device)
val_dataset = PseudolabelDatasetWrapper(val_base, num_classes=args.numclasses, augment=False, device=device)

train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

print(f'Train samples: {len(train_dataset)}')
print(f'Val samples: {len(val_dataset)}')

# ──────────────────────────────────────────────────────────────────────
# Build Model (2-channel input)
# ──────────────────────────────────────────────────────────────────────

sample_img = train_base[0][0]  # (1, H, W)
inshape = tuple(sample_img.shape[-2:])  # force 2D spatial shape
print(f'Input shape: {inshape}')

if args.checkpoint:
    print(f'Loading pretrained 1-channel model from: {args.checkpoint}')
    model = Unet3DSeg.load(args.checkpoint, device)
    # Expand first layer to accept 2 channels
    # This is a simple approach: average the loaded weights and duplicate for the new channel
    old_conv = model.unet_model.encoder[0][0]  # First conv layer
    if isinstance(old_conv, nn.Conv2d):
        old_weight = old_conv.weight.data  # (out_ch, in_ch=1, 3, 3)
        new_weight = torch.cat([old_weight, old_weight], dim=1)  # (out_ch, in_ch=2, 3, 3)
        new_conv = nn.Conv2d(2, old_weight.shape[0], kernel_size=3, padding=1)
        new_conv.weight.data = new_weight / 2.0
        model.unet_model.encoder[0][0] = new_conv
else:
    print(f'Creating new 2-channel model')
    model = TemplateModel(
        model_type='segmentation',
        inshape=inshape,
        num_classes=args.numclasses,
        device=device
    )
    # Override src_feats in the inner model
    model.model = Unet3DSeg(
        numclasses=args.numclasses,
        inshape=inshape,
        src_feats=2
    )

model.to(device)

core_model = model.model if hasattr(model, 'model') else model
first_conv = core_model.unet_model.encoder[0][0]
first_conv_layer = first_conv.main if hasattr(first_conv, 'main') else first_conv
if not isinstance(first_conv_layer, nn.Conv2d):
    raise RuntimeError(
        f"Model initialized with {type(first_conv_layer).__name__}; expected Conv2d. inshape={inshape}"
    )

print(model)

# ──────────────────────────────────────────────────────────────────────
# Training Setup
# ──────────────────────────────────────────────────────────────────────

os.makedirs(args.model_dir, exist_ok=True)

# ──────────────────────────────────────────────────────────────────────
# Hybrid Dice + CrossEntropy Loss
# ──────────────────────────────────────────────────────────────────────

class DiceCrossEntropyLoss(nn.Module):
    """Hybrid loss combining Dice coefficient and cross-entropy."""
    
    def __init__(self, num_classes, dice_weight=0.5, ce_weight=0.5, smooth=1.0):
        super().__init__()
        self.num_classes = num_classes
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight
        self.smooth = smooth
        self.ce_loss = nn.CrossEntropyLoss()
    
    def dice_loss(self, pred, target):
        """
        Compute Dice loss per class and average.
        pred: (B, num_classes, H, W)
        target: (B, H, W) with class indices
        """
        # One-hot encode target
        target_one_hot = torch.zeros_like(pred)
        for c in range(self.num_classes):
            target_one_hot[:, c] = (target == c).float()
        
        # Compute Dice for each class
        dice_losses = []
        for c in range(self.num_classes):
            pred_c = pred[:, c]  # (B, H, W)
            target_c = target_one_hot[:, c]  # (B, H, W)
            
            intersection = (pred_c * target_c).sum()
            pred_sum = pred_c.sum()
            target_sum = target_c.sum()
            
            dice_coef = 2.0 * intersection / (pred_sum + target_sum + self.smooth)
            dice_loss = 1.0 - dice_coef
            dice_losses.append(dice_loss)
        
        return torch.stack(dice_losses).mean()
    
    def forward(self, pred, target):
        """
        pred: logits (B, num_classes, H, W)
        target: (B, H, W) or (B, num_classes, H, W)
        """
        if target.dim() == 4:
            if target.shape[1] == 1:
                target = target[:, 0]  # (B, H, W) class-index map
            elif target.shape[1] == self.num_classes:
                target = target.argmax(dim=1)  # One-hot to class indices

        target = target.long()
        
        # Compute losses
        ce = self.ce_loss(pred, target)
        dice = self.dice_loss(torch.softmax(pred, dim=1), target)
        
        # Hybrid loss
        return self.dice_weight * dice + self.ce_weight * ce


def batch_dice_per_class(logits, target, num_classes):
    """Compute per-class Dice over a batch using hard predictions."""
    if target.dim() == 4 and target.shape[1] == 1:
        target = target[:, 0]
    elif target.dim() == 4 and target.shape[1] == num_classes:
        target = target.argmax(dim=1)

    pred = logits.argmax(dim=1)
    dices = []
    for c in range(num_classes):
        p = (pred == c).float()
        t = (target == c).float()
        inter = (p * t).sum()
        denom = p.sum() + t.sum()
        if denom == 0:
            dices.append(torch.tensor(1.0, device=logits.device))
        else:
            dices.append((2.0 * inter) / denom)
    return torch.stack(dices)


optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
criterion = DiceCrossEntropyLoss(num_classes=args.numclasses, dice_weight=0.5, ce_weight=0.5)
total_steps = args.epochs * len(train_loader)
scheduler = WarmUpCosineDecayScheduler(optimizer, warmup_steps=1000, total_steps=total_steps)

best_val_loss = float('inf')

# ──────────────────────────────────────────────────────────────────────
# Training Loop
# ──────────────────────────────────────────────────────────────────────

print(f"\nStarting training for {args.epochs} epochs...")
for epoch in range(args.epochs):
    # ──── Training ────
    model.train()
    train_loss = 0.0
    train_dice_sum = torch.zeros(args.numclasses, device=device)
    train_batches = 0

    for batch_idx, (images, labels, fnames) in enumerate(tqdm(train_loader, desc=f'Epoch {epoch+1}/{args.epochs}')):
        images = images.to(device)
        labels = labels.to(device)

        # Forward
        logits = model(images)  # (B, num_classes, H, W)
        loss = criterion(logits, labels)

        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        train_loss += loss.item()
        train_dice_sum += batch_dice_per_class(logits.detach(), labels, args.numclasses)
        train_batches += 1

        # Update pseudolabel for next batch (if same case)
        for i in range(len(fnames)):
            train_dataset.update_prev_pred(logits[i:i+1])

    avg_train_loss = train_loss / len(train_loader)
    avg_train_dice = (train_dice_sum / max(train_batches, 1)).detach().cpu().numpy()

    # ──── Validation ────
    model.eval()
    val_loss = 0.0
    val_dice_sum = torch.zeros(args.numclasses, device=device)
    val_batches = 0

    with torch.no_grad():
        for images, labels, fnames in tqdm(val_loader, desc='Validation'):
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)
            val_loss += loss.item()
            val_dice_sum += batch_dice_per_class(logits, labels, args.numclasses)
            val_batches += 1

            # Update pseudolabel for next batch
            for i in range(len(fnames)):
                val_dataset.update_prev_pred(logits[i:i+1])

    avg_val_loss = val_loss / len(val_loader)
    avg_val_dice = (val_dice_sum / max(val_batches, 1)).detach().cpu().numpy()

    print(f"Epoch {epoch+1}: Train Loss={avg_train_loss:.4f}, Val Loss={avg_val_loss:.4f}")
    print(f"  Train Dice (BG/LV/MYO): {avg_train_dice[0]:.4f}/{avg_train_dice[1]:.4f}/{avg_train_dice[2]:.4f} | FG Mean: {np.mean(avg_train_dice[1:]):.4f}")
    print(f"  Val   Dice (BG/LV/MYO): {avg_val_dice[0]:.4f}/{avg_val_dice[1]:.4f}/{avg_val_dice[2]:.4f} | FG Mean: {np.mean(avg_val_dice[1:]):.4f}")

    # Save best model
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        ckpt_path = os.path.join(args.model_dir, 'best_pseudolabel_model.pt')
        model.save(ckpt_path)
        print(f"  Saved best model to {ckpt_path}")

    # Save periodic checkpoint
    if (epoch + 1) % 20 == 0:
        ckpt_path = os.path.join(args.model_dir, f'pseudolabel_model_epoch{epoch+1}.pt')
        model.save(ckpt_path)

print("\nTraining complete!")
