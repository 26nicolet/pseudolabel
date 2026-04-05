import torch.utils.data as data
import numpy as np
import torch
import os
from scipy.io import loadmat, savemat
from scipy.ndimage import center_of_mass
import h5py

def im_normalize(img):
    img = (img - np.min(img)) / (np.max(img) - np.min(img))
    return img

def crop_to_centroid(img, mask, crop_size=128):
    """
    Crops the image and mask around the centroid of the myocardium (label 2).
    center crop with respect to myocardium centroid.
    
    Args:
        img: input image (H, W)
        mask: mask/label (H, W)
        crop_size: size of square crop (default 128 matching paper)
    
    Returns:
        img_cropped, mask_cropped: both (crop_size, crop_size)
    """
    # print(f"Before squeeze - img: {img.shape}, mask: {mask.shape}")
    # Ensure 2D inputs (squeeze any extra dimensions)
    if img.ndim > 2:
        img = np.squeeze(img)
    if mask.ndim > 2:
        mask = np.squeeze(mask)
    
    # Find the centroid of the myocardium (label 2)
    # If no myocardium is present, fall back to the center of the image
    if np.any(mask == 2):
        centroid = center_of_mass(mask == 2)
        cy, cx = int(centroid[0]), int(centroid[1])
    else:
        cy, cx = img.shape[0] // 2, img.shape[1] // 2
    
    # Calculate crop coordinates
    half_size = crop_size // 2
    
    # Calculate boundaries
    start_y = cy - half_size
    end_y = cy + half_size
    start_x = cx - half_size
    end_x = cx + half_size
    
    # Handle boundary conditions (if centroid is too close to edge)
    if start_y < 0:
        start_y = 0
        end_y = crop_size
    if start_x < 0:
        start_x = 0
        end_x = crop_size
    if end_y > img.shape[0]:
        end_y = img.shape[0]
        start_y = max(0, img.shape[0] - crop_size)
    if end_x > img.shape[1]:
        end_x = img.shape[1]
        start_x = max(0, img.shape[1] - crop_size)
    
    # Perform the crop
    img_cropped = img[start_y:end_y, start_x:end_x]
    mask_cropped = mask[start_y:end_y, start_x:end_x]
    
    # If image is smaller than crop_size, pad it
    if img_cropped.shape[0] < crop_size or img_cropped.shape[1] < crop_size:
        pad_h = max(0, crop_size - img_cropped.shape[0])
        pad_w = max(0, crop_size - img_cropped.shape[1])
        img_cropped = np.pad(img_cropped, ((0, pad_h), (0, pad_w)), mode='constant', constant_values=0)
        mask_cropped = np.pad(mask_cropped, ((0, pad_h), (0, pad_w)), mode='constant', constant_values=0)
    
    return img_cropped, mask_cropped

def pad_to_multiple(img, mask, multiple=16):
    """
    Pad image and mask to dimensions that are multiples of `multiple`.
    This ensures compatibility with UNet architectures that use pooling.
    
    Args:
        img: input image array (C, H, W) or (H, W)
        mask: mask/label array (C, H, W) or (H, W)
        multiple: target multiple (default 16 for 4 pooling layers: 2^4=16)
    
    Returns:
        padded_img, padded_mask
    """
    # Get spatial dimensions (last 2 dims)
    if img.ndim == 3:
        h, w = img.shape[-2:]
    else:
        h, w = img.shape
    
    # Calculate padding needed
    new_h = int(np.ceil(h / multiple) * multiple)
    new_w = int(np.ceil(w / multiple) * multiple)
    
    pad_h = new_h - h
    pad_w = new_w - w
    
    # Pad symmetrically
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left
    
    # Apply padding
    if img.ndim == 3:
        img = np.pad(img, ((0, 0), (pad_top, pad_bottom), (pad_left, pad_right)), mode='constant', constant_values=0)
        mask = np.pad(mask, ((0, 0), (pad_top, pad_bottom), (pad_left, pad_right)), mode='constant', constant_values=0)
    else:
        img = np.pad(img, ((pad_top, pad_bottom), (pad_left, pad_right)), mode='constant', constant_values=0)
        mask = np.pad(mask, ((pad_top, pad_bottom), (pad_left, pad_right)), mode='constant', constant_values=0)
    
    return img, mask

class MRI_2D_Dataset_Classifier(data.Dataset):
    def __init__(self, data_path, if_test=False):
        super(MRI_2D_Dataset_Classifier, self).__init__()
        self.data_path = data_path
        self.file_names = os.listdir(data_path)
        self.if_test = if_test
        super().__init__()

    def __getitem__(self, index):

        if self.if_test:
            input, mask, label, file_name = load_data_mri_2d_classifier(self.data_path, self.file_names[index], self.if_test)

            return input, mask, label, file_name
        else:
            input, mask, label = load_data_mri_2d_classifier(self.data_path, self.file_names[index], self.if_test)
            return input, mask, label

    def __len__(self):
        return len(self.file_names)

def load_data_mri_2d_classifier(data_path, file_name, if_test=False):
    # assert label_name in ['endo_seg', 'epi_seg']
    file_path = os.path.join(data_path, file_name)
    
    # Auto-detect file format and load accordingly
    if file_name.endswith('.h5'):
        file = {}
        with h5py.File(file_path, 'r') as f:
            for key in f.keys():
                file[key] = np.array(f[key])
        # H5 files have 'image' and 'label' keys
        input = file['image']
        input = im_normalize(input)
        # Label already contains segmentation (endocardium=1, myocardium=2)
        mask = file['label']
    else:
        # MAT files have 'im', 'endo_seg', 'myo_seg' keys
        file = loadmat(file_path)
        input = file['im']
        input = im_normalize(input)
        
        # Check if segmentation labels exist (inference mode handling)
        if 'myo_seg' in file and 'endo_seg' in file:
            # Construct mask from separate segmentations
            mask = np.zeros_like(file['myo_seg'])
            mask[file['myo_seg']>0.5] = 2  # label myocardium as 2
            mask[file['endo_seg']>0.5] = 1  # label endocardium as 1
        elif 'endo' in file and 'epi' in file: # LVQuant training labels
             endo_vol = file['endo']
             epi_vol = file['epi']
             mask = np.zeros_like(endo_vol)
             mask[epi_vol > 0.5] = 2
             mask[endo_vol > 0.5] = 1
        else:
            # No labels found (LVQuant test, etc.) - return dummy zeros
            mask = np.zeros_like(input)
    
    # Crop to 128x128 around myocardium centroid (following ACDC paper)
    input, mask = crop_to_centroid(input, mask, crop_size=128)
    
    input = input[np.newaxis, ...]
    mask = mask[np.newaxis, ...]
   
    label = 1
    label = np.array(label)
    label = label[np.newaxis, ...]


    if if_test:
        return input, mask, label, file_name
    else:
        return input, mask, label


#################################################
# Datasets from unet/dataset.py EXCEPT adding a new dimension for label 
#################################################


class MRI_2D_Dataset(data.Dataset):
    def __init__(self, data_path, if_test=False, crop_size=256):
        super(MRI_2D_Dataset, self).__init__()
        self.data_path = data_path
        self.file_names = os.listdir(data_path)
        self.if_test = if_test
        self.crop_size = crop_size
        super().__init__()

    def __getitem__(self, index):

        if self.if_test:
            input, label, file_name = load_data_mri_2d(self.data_path, self.file_names[index], self.if_test, self.crop_size)
            return input, label, file_name
        else:
            input, label = load_data_mri_2d(self.data_path, self.file_names[index], self.if_test, self.crop_size)
            return input, label

    def __len__(self):
        return len(self.file_names)

def load_data_mri_2d(data_path, file_name, if_test=False, crop_size=128):
    # assert label_name in ['endo_seg', 'epi_seg']
    file_path = os.path.join(data_path, file_name)
    
    # Auto-detect file format and load accordingly
    if file_name.endswith('.h5'):
        file = {}
        with h5py.File(file_path, 'r') as f:
            for key in f.keys():
                file[key] = np.array(f[key])
        # H5 files have 'image', 'label', 'scribble' keys
        input = file['image']
        input = im_normalize(input)
        # Label already contains segmentation (endocardium=1, myocardium=2)
        label = file['label']
    elif os.path.isdir(file_path): # RAW MnM directory processing
         # Assume MnM folder structure: patient/patient_sa.nii.gz, patient/patient_sa_gt.nii.gz
         import nibabel as nib
         patient_id = file_name
         img_path = os.path.join(file_path, f'{patient_id}_sa.nii.gz')
         gt_path = os.path.join(file_path, f'{patient_id}_sa_gt.nii.gz')
         
         if not os.path.exists(img_path):
             # Try alternate naming or skip? For now, raise error or return dummy
             print(f"Warning: Image not found for {patient_id}")
             # Return dummy
             return np.zeros((1, crop_size, crop_size)), np.zeros((1, crop_size, crop_size))

         img_nii = nib.load(img_path)
         img_vol = img_nii.get_fdata() # (H, W, S, T)
         pixdim = img_nii.header['pixdim'][1:3]
         
         # For simplicity, during inference on MnM, adaptation usually happens on a per-slice basis.
         # BUT `dataset.py` is designed to return ONE 2D image/label pair per index.
         # So we cannot return a 3D/4D volume here unless we change `__getitem__`.
         # The current `MRI_2D_Dataset` assumes `file_names` list maps 1-to-1 to samples.
         # For raw MnM, `file_names` are patient FOLDERS. One folder contains MANY slices/frames.
         # This architecture mismatch means we cannot simply patch `load_data_mri_2d`.
         
         # Fallback: Raise error that MnM requires pre-processing into 2D slices.
         raise NotImplementedError("Raw MnM dataset requires preprocessing into 2D .mat or .h5 slices for this dataloader.")

    else:
        # MAT files have 'im', 'endo_seg', 'myo_seg' keys
        file = loadmat(file_path)
        if 'im' in file:
            input = file['im']
        elif 'image' in file: # LVQuant key
             input = file['image']

        input = im_normalize(input)
        
        # Check labels
        if 'myo_seg' in file and 'endo_seg' in file:
            # Construct label from separate segmentations
            label = np.zeros_like(file['myo_seg'])
            label[file['myo_seg']>0.5] = 2  # label myocardium as 2
            label[file['endo_seg']>0.5] = 1  # label endocardium as 1
        elif 'endo' in file and 'epi' in file: # LVQuant training labels
             endo_vol = file['endo']
             epi_vol = file['epi']
             label = np.zeros_like(endo_vol)
             label[epi_vol > 0.5] = 2
             label[endo_vol > 0.5] = 1
        else:
             # dummy label
             label = np.zeros_like(input)
    
    # Crop to crop_size around myocardium centroid (following ACDC paper)
    input, label = crop_to_centroid(input, label, crop_size=crop_size)
   
    input = input[np.newaxis, ...]
    label = label[np.newaxis, ...] # required for train_patch

    if if_test:
        return input, label, file_name
    else:
        return input, label


class GMSCDataset(data.Dataset):
    def __init__(self, data_path, if_test=False):
        super(GMSCDataset, self).__init__()
        self.data_path = data_path
        self.file_names = os.listdir(data_path)
        self.if_test = if_test
        super().__init__()

    def __getitem__(self, index):
        if self.if_test:
            input, label, file_name = load_data_gmsc(self.data_path, self.file_names[index], self.if_test)
            return input, label, file_name
        else:
            input, label = load_data_gmsc(self.data_path, self.file_names[index])
            return input, label

    def __len__(self):
        return len(self.file_names)


def load_data_gmsc(data_path, file_name, if_test=False):
    file_path = os.path.join(data_path, file_name)
    
    # Auto-detect file format and load accordingly
    if file_name.endswith('.h5'):
        file = {}
        with h5py.File(file_path, 'r') as f:
            for key in f.keys():
                file[key] = np.array(f[key])
    else:
        file = loadmat(file_path)

    input = file['im']
    input = im_normalize(input)

    gm_mask = file['gm_mask']
    wm_mask = file['wm_mask']

    # label = file['seg']
    # add gm and wm mask but make them stricly 1s and 0s
    label = (gm_mask + wm_mask) > 0

    label = label[np.newaxis, ...] # follow the convention in the train.py

    # check the outlier
    if np.max(label) > 1:
        print('Outlier in', file_name)

    input = input[np.newaxis, ...]

    if if_test:
        return input, label, file_name
    else:  
        return input, label


class ChestXrayDataset(data.Dataset):
    def __init__(self, data_path, if_test=False):
        super(ChestXrayDataset, self).__init__()
        self.data_path = data_path
        self.file_names = os.listdir(data_path)
        self.if_test = if_test
        super().__init__()

    def __getitem__(self, index):

        if self.if_test:
            input, label, file_name = load_data_chestxray(self.data_path, self.file_names[index], self.if_test)
            return input, label, file_name
        else:
            input, label = load_data_chestxray(self.data_path, self.file_names[index])
            return input, label

    def __len__(self):
        return len(self.file_names)


def load_data_chestxray(data_path, file_name, if_test=False):
    file_path = os.path.join(data_path, file_name)
    
    # Auto-detect file format and load accordingly
    if file_name.endswith('.h5'):
        file = {}
        with h5py.File(file_path, 'r') as f:
            for key in f.keys():
                file[key] = np.array(f[key])
    else:
        file = loadmat(file_path)

    input = file['im']
    input = im_normalize(input)

    mask = file['mask']

    # label = file['seg']
    # add gm and wm mask but make them stricly 1s and 0s
    label = mask > 0

    label = label[np.newaxis, ...] #follow the convention in the train.py

    input = input[np.newaxis, ...]

    if if_test:
        return input, label, file_name
    else:  
        return input, label