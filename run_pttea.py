import os
import random
import argparse
import time
import numpy as np
import torch
import glob
import re
from torch.utils.data import DataLoader
from scipy.io import loadmat, savemat
import torch.nn as nn
import time
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from registration_utils import register_and_warp_2d

import copy

from models.template_models import TemplateModel
from dataset import MRI_2D_Dataset, GMSCDataset, ChestXrayDataset

# parse the arguments
parser = argparse.ArgumentParser()

# data organization parameters
parser.add_argument('--dataset', required=True, help='Name of the dataset')
parser.add_argument('--numclasses', type=int, required=True, help='number of classes in the dataset')
parser.add_argument('--model_seg_dir', required=True,
                    help='model output directory (default: models)')
parser.add_argument('--model_energy_dir', required=True, help='model output directory (default: models)')
parser.add_argument('--batch_size', required=True, type=int, help='batch size for training')
parser.add_argument('--result_dir', required=True, help='result directory')

# optimization parameters
parser.add_argument('--num_iterations', type=int, default=10, help='number of epochs to train (default: 100)')
parser.add_argument('--n_blocks', type=int, default=16, help='number of blocks for the patchwise energy model')
parser.add_argument('--lr', default=1e-2, type=float, help='learning rate')

# seg model parameters
parser.add_argument('--model_type', type=str, default='unet', help='type of model to train (default: unet)')
parser.add_argument('--use_pseudolabel', action='store_true', help='use previous-frame pseudolabel as extra input channel')
parser.add_argument('--pseudolabel_mode', type=str, default='prev', choices=['prev', 'best'],
                    help='prev: use previous prediction, best: keep lowest-energy prediction in sequence')
parser.add_argument('--pseudolabel_reset', type=str, default='case', choices=['case', 'none'],
                    help='when to reset pseudolabel state')

args = parser.parse_args()

assert args.dataset in [
                        'ACDC_small',
                        'ACDC',
                        'MnM',
                        'LVQuant',
                        'MyoPS',
                        'gmsc_site1',
                        'gmsc_site2',
                        'gmsc_site3',
                        'gmsc_site4',
                        'chn',
                        'mcu',
                        'jsrt'
                        ]

assert args.model_type in ['unet']

print(os.listdir('../../'))


if args.dataset == 'MnM':
    data_path = os.path.join('../../Dataset/', args.dataset, 'Testing')
elif args.dataset == 'MyoPS':
    # Point to processed tokens
    data_path = os.path.join('../../Code/pttea_seg/MyoPS_Processed/test')
elif args.dataset == 'LVQuant':
    data_path = os.path.join('../../Dataset/', args.dataset, 'train')
else:
    data_path = os.path.join('../../Dataset/', args.dataset, 'test')

test_files = glob.glob(os.path.join(data_path, '*.h5'))
if len(test_files) == 0:
    test_files = glob.glob(os.path.join(data_path, '*.mat'))

assert len(test_files) > 0, f'Could not find any testing data in {data_path}'

if args.dataset == 'ACDC_small' or args.dataset == 'ACDC' or args.dataset == 'MnM' or args.dataset == 'LVQuant' or args.dataset == 'MyoPS':
    test_set = MRI_2D_Dataset(data_path, if_test=True)
if args.dataset == 'gmsc_site1' or args.dataset == 'gmsc_site2' or args.dataset == 'gmsc_site3' or args.dataset == 'gmsc_site4' or args.dataset == 'gmsc_site2_all' or args.dataset == 'gmsc_site2_split1':
    test_set = GMSCDataset(os.path.join('../../Dataset/', args.dataset, 'test'), if_test=True)
if args.dataset == 'chn' or args.dataset == 'mcu' or args.dataset == 'jsrt':
    test_set = ChestXrayDataset(os.path.join('../../Dataset/', args.dataset, 'test'), if_test=True)

if hasattr(test_set, 'file_names'):
    test_set.file_names = sorted(test_set.file_names)

if args.use_pseudolabel and args.batch_size != 1:
    raise ValueError('When --use_pseudolabel is enabled, --batch_size must be 1 to preserve frame order.')

test_data_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)

print('Number of files for testing:', len(test_data_loader.dataset))

# inshape
inshape = np.squeeze(test_data_loader.dataset[0][0]).shape
infeats = test_data_loader.dataset[0][0].shape[0]
print('input shape', inshape)
if infeats == 3:
    # for the rgb image, it is still 2D
    inshape = (inshape[1], inshape[2])
ndim = len(inshape)
print('ndim:', ndim)


# prepare model folder
model_energy_dir = args.model_energy_dir

# prepare result folder
result_dir = args.result_dir
if not os.path.exists(result_dir):
    os.makedirs(result_dir)

# device handling
device = 'cuda'

# enabling cudnn determinism appears to speed up
torch.backends.cudnn.deterministic = True

if args.model_type == 'unet':
    model_seg = TemplateModel(
        model_type='segmentation',
        inshape=inshape,
        num_classes=args.numclasses,
        device=device
    )
    model_seg.load(args.model_seg_dir, device)

model_seg.to(device)
model_seg.eval()

model_seg_copy = copy.deepcopy(model_seg)

# define the optimizer and the rest of the adaptation parameters
optimizer = torch.optim.Adam([p for p in model_seg.parameters() if p.requires_grad], lr=args.lr)
criterion = nn.BCEWithLogitsLoss()
sigmoid_fn = nn.Sigmoid()
softmax_fn = nn.Softmax(dim=1)

# load the energy model
# Create a dummy model that will be replaced by load()
model = TemplateModel(
    model_type='energy',
    inshape=inshape,
    num_classes=args.numclasses,
    patch_size=args.n_blocks,  # Initial value, will be replaced by load()
    device=device
)
model.load(model_energy_dir, device)
model.to(device)
model.eval()

# Update n_blocks to match the loaded model's actual patch_size from config
if hasattr(model.model, 'config') and 'patch_size' in model.model.config:
    args.n_blocks = model.model.config['patch_size']
    print(f'Using patch_size from loaded energy model: {args.n_blocks}')
else:
    print(f'Using default patch_size: {args.n_blocks}')

print(model)

def configure_model(model):
    """Configure model for use with tent."""
    # train mode, because tent optimizes the model to minimize entropy
    model.train()
    # disable grad, to (re-)enable only what tent updates
    model.requires_grad_(False)
    # configure norm for tent updates: enable grad + force batch statisics
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.requires_grad_(True)
            # force use of batch stats in train and eval modes
            m.track_running_stats = False
            m.running_mean = None
            m.running_var = None
    return model

# configure the model
model_seg = configure_model(model_seg)

# check the updated parameters
for name, param in model_seg.named_parameters():
    if param.requires_grad:
        print(name, param.requires_grad)


test_set = DataLoader(test_set, batch_size=args.batch_size, shuffle=True)


def extract_case_id(filename):
    stem = os.path.splitext(os.path.basename(filename))[0]
    stem = stem.replace('.nii', '')
    if '_slice_' in stem:
        return stem.split('_slice_')[0]
    if '_frame' in stem:
        return stem.split('_frame')[0]
    m = re.match(r'(.+?)_(\d+)$', stem)
    if m:
        return m.group(1)
    return stem


start_time = time.time()
prev_label_channel = None
best_label_channel = None
best_energy = None
current_case = None

for batch in test_data_loader:

    # ----------------- reset the model after each batch -----------------
    model_seg = copy.deepcopy(model_seg_copy)
    model_seg = configure_model(model_seg)
    model_seg.to(device)
    model_seg.eval()

    optimizer = torch.optim.Adam([p for p in model_seg.parameters() if p.requires_grad], lr=args.lr)
    # --------------------------------------------------------------------

    # inputs_test, masks_test, _, file_name = batch
    inputs_test, masks_test, file_name = batch

    inputs_test = inputs_test.to(device)
    masks_test = masks_test.to(device)
    # labels_test = labels_test.to(device)

    inputs_test = inputs_test.float()
    masks_test = masks_test.float()

    batch_case = extract_case_id(file_name[0]) if len(file_name) > 0 else None
    if args.use_pseudolabel and args.pseudolabel_reset == 'case':
        if current_case != batch_case:
            prev_label_np = None
            prev_img_np = None
            best_label_np = None
            best_img_np = None
            best_energy = None
            current_case = batch_case

    n_sample = inputs_test.size(0)

    # Prepare Warped Pseudolabel (if possible)
    curr_img_np = inputs_test[0,0].cpu().numpy()
    target_pseudo = None
    
    if args.use_pseudolabel:
        warped_np = None
        if args.pseudolabel_mode == 'prev':
            if prev_label_np is not None and prev_img_np is not None:
                warped_np = register_and_warp_2d(curr_img_np, prev_img_np, prev_label_np)
        elif args.pseudolabel_mode == 'best':
            if best_label_np is not None and best_img_np is not None:
                warped_np = register_and_warp_2d(curr_img_np, best_img_np, best_label_np)
        
        if warped_np is not None:
            # Convert to tensor (B, H, W)
            target_pseudo = torch.from_numpy(warped_np).long().to(device).unsqueeze(0)

    # define the target label
    target_label = torch.zeros((n_sample, 1, args.n_blocks, args.n_blocks)).to(device)
    target = target_label.view(n_sample, 1, args.n_blocks, args.n_blocks).float()
    
    criterion_ce = nn.CrossEntropyLoss()

    for iteration in range(args.num_iterations):

        optimizer.zero_grad()

        # Input is just the image (channels=1 presumably)
        seg_input = inputs_test 

        y_preds = model_seg(seg_input)
        y_preds_prob = softmax_fn(y_preds)
        y_preds_prob = y_preds_prob.float()


        # energy model forward pass
        output = model(y_preds_prob)

        # save the initial score and prediction
        if iteration == 0:
            output_init = output.detach().clone()
            y_preds_prob_init = y_preds_prob.detach().clone()
            print('y_preds_prob_init:', y_preds_prob_init.shape)

        # compute the loss to do gradient ascent
        loss = - criterion(output, target)
        
        if target_pseudo is not None:
             loss_pl = criterion_ce(y_preds, target_pseudo)
             loss += loss_pl # Weight = 1.0

        # backpropagate
        loss.backward()

        # update the model
        optimizer.step()

        print('Iteration: {}/{}, Loss: {}'.format(iteration, args.num_iterations, loss.item()))

    # mask the y_preds_prob with final score
    output_score = sigmoid_fn(model(y_preds_prob))
    upsampled_score = nn.functional.interpolate(output_score, size=(inshape[0], inshape[0]), mode='bilinear', align_corners=False)
    upsampled_mask = torch.where(upsampled_score < 0.5, 0, 1)
    y_preds_prob_mask = y_preds_prob * upsampled_mask

    output_score_init = sigmoid_fn(output_init)
    upsampled_score_init = nn.functional.interpolate(output_score_init, size=(inshape[0], inshape[0]), mode='bilinear', align_corners=False)
    upsampled_mask_init = torch.where(upsampled_score_init < 0.5, 0, 1)
    y_preds_prob_mask_init = y_preds_prob_init * upsampled_mask_init

    # save the results
    pred_cls = y_preds_prob.argmax(dim=1).detach().float()
    pred_energy = sigmoid_fn(model(y_preds_prob)).mean().item()
    
    if args.use_pseudolabel:
        curr_pred_np = pred_cls[0].cpu().numpy().astype(np.uint8) # (H, W)
        prev_label_np = curr_pred_np
        prev_img_np = curr_img_np 
        
        if args.pseudolabel_mode == 'best':
            if (best_energy is None) or (pred_energy < best_energy):
                best_energy = pred_energy
                best_label_np = curr_pred_np
                best_img_np = curr_img_np

    for idx in range(n_sample):
        save_file = {'im': inputs_test.cpu().detach().numpy()[idx,0], 
                     'label': masks_test.cpu().detach().numpy()[idx, 0].astype(np.uint8), 
                     'pred_prob': y_preds_prob.cpu().detach().numpy()[idx],
                     'pred_init': y_preds_prob_init.argmax(dim=1).cpu().detach().numpy()[idx].astype(np.uint8),
                     'pred': y_preds_prob.argmax(dim=1).cpu().detach().numpy()[idx].astype(np.uint8), 
                     'pred_mask': y_preds_prob_mask.argmax(dim=1).cpu().detach().numpy()[idx].astype(np.uint8),
                     'pred_mask_init': y_preds_prob_mask_init.argmax(dim=1).cpu().detach().numpy()[idx].astype(np.uint8),
                     'energy_init': sigmoid_fn(output_init).cpu().numpy()[idx,0],
                     'energy_final': sigmoid_fn(output_score).detach().cpu().numpy()[idx,0]
                     }
        savemat(os.path.join(result_dir, file_name[idx]), save_file)


end_time = time.time()
print('Total time taken:', end_time - start_time)