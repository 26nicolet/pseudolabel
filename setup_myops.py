
import os
import glob
import numpy as np
import nibabel as nib
import scipy.io as sio
from sklearn.model_selection import train_test_split
from scipy.ndimage import zoom, center_of_mass # Replaced skimage 

# ================= CONFIGURATION =================
# Path to your raw MyoPS dataset
# Relative to workspace root (/home/accts/nt428/THESIS)
RAW_DATA_PATH = 'Dataset/MyoPS/train'
OUTPUT_PATH = 'Code/pttea_seg/MyoPS_Processed'

# Target dimensions
TARGET_DIM = 256
TARGET_SPACING = 1.0 # mm

# Label Mapping for Output
# 500: LV Blood Pool -> Endo
# 600: RV Blood Pool -> RV
# 200, 1220, 2221: Myo -> Myo
# =================================================

def centre_crop(img, size, centre):
    """
    Crops the image around the given center to the specified size.
    Pads with zeros if the crop goes outside the image boundaries.
    """
    img_new = np.zeros((size, size))
    h1 = np.amin([size//2, centre[0]])
    h2 = np.amin([size//2, img.shape[0]-centre[0]])
    w1 = np.amin([size//2, centre[1]])
    w2 = np.amin([size//2, img.shape[1]-centre[1]])
    
    # Handle cases where centre is out of bounds or crop region is empty
    if h1 < 0 or h2 < 0 or w1 < 0 or w2 < 0:
         return img_new

    # Correct indices for destination and source
    # Destination center is size//2, size//2
    d_r_start = size//2 - h1
    d_r_end = size//2 + h2
    d_c_start = size//2 - w1
    d_c_end = size//2 + w2
    
    s_r_start = centre[0] - h1
    s_r_end = centre[0] + h2
    s_c_start = centre[1] - w1
    s_c_end = centre[1] + w2

    img_new[d_r_start:d_r_end, d_c_start:d_c_end] = \
        img[s_r_start:s_r_end, s_c_start:s_c_end]
    return img_new

def resize_shape(image, output_shape, order=1):
    """
    Resize image to output_shape using scipy.ndimage.zoom.
    order=1 (bilinear/trilinear), order=0 (nearest) for labels.
    """
    zoom_factors = np.array(output_shape) / np.array(image.shape)
    return zoom(image, zoom_factors, order=order)

def process_subject(subject_dir, subject_id, output_dir):
    """
    Reads bSSFP and Label NIfTI files, processes labels, resizes to 1mm spacing,
    crops to 256x256 around the myocardium centroid of the middle slice.
    """
    # 1. Locate Files
    bssfp_files = glob.glob(os.path.join(subject_dir, '*_C0.nii.gz'))
    if not bssfp_files:
        print(f"  Warning: No C0 file found in {subject_dir}")
        return
    bssfp_path = bssfp_files[0]
    
    seg_files = glob.glob(os.path.join(subject_dir, '*_gd.nii.gz'))
    if not seg_files:
        seg_files = glob.glob(os.path.join(subject_dir, '*_seg*.nii.gz'))
    
    if not seg_files:
        print(f"  Warning: No GT file found in {subject_dir}")
        return
    seg_path = seg_files[0]
    
    # 2. Load NIfTI
    # Use raw load as requested (no reorientation to canonical unless we are sure)
    # The reference notebook uses simple nib.load()
    img_obj = nib.load(bssfp_path)
    seg_obj = nib.load(seg_path)
    
    # Get data as numpy arrays
    img_data = img_obj.get_fdata() # (H, W, S)
    seg_data = seg_obj.get_fdata() # (H, W, S)
    
    # Header info for spacing
    header = img_obj.header
    pixdim = header['pixdim'][1:4] # (x, y, z)
    spacing_x, spacing_y = pixdim[0], pixdim[1]
    
    # 3. Determine Dimensions and Resize Target
    # Original shape: (H, W, S)
    # Target shape: (H * sx, W * sy) -> 1mm isotropic in-plane
    tgt_shape = (int(img_data.shape[0] * spacing_x), int(img_data.shape[1] * spacing_y))
    
    # 4. Find Crop Center (from middle slice Myocardium)
    num_slices = img_data.shape[2]
    mid_slice_idx = num_slices // 2
    
    # Create masks for middle slice
    mid_seg = seg_data[:, :, mid_slice_idx]
    mid_myo = (mid_seg == 200) | (mid_seg == 1220) | (mid_seg == 2221)
    
    # Resize middle slice myocardium to find centroid in resized coordinates
    # Using order=0 (nearest) for mask resizing
    # Zoom factors for 2D slice
    zoom_factors = np.array(tgt_shape) / np.array(mid_myo.shape)
    mid_myo_resized = zoom(mid_myo.astype(float), zoom_factors, order=0)
    
    # Calculate centroid
    if np.sum(mid_myo_resized) > 0:
        center_ED = center_of_mass(mid_myo_resized) # ndimage.center_of_mass
        center_ED = np.round(center_ED).astype(int) # (row, col)
    else:
        # Fallback to image center if no myocardium found in middle slice
        center_ED = np.array([tgt_shape[0]//2, tgt_shape[1]//2]).astype(int)
        
    print(f"  Subject {subject_id}: orig_shape={img_data.shape[:2]}, tgt_shape={tgt_shape}, center={center_ED}")

    # 5. Process All Slices
    for s in range(num_slices):
        # Extract 2D slice
        slice_img = img_data[:, :, s]
        slice_seg = seg_data[:, :, s]
        
        # Create Binary Masks
        lv_bp = (slice_seg == 500)
        rv_bp = (slice_seg == 600)
        lv_normmyo = (slice_seg == 200)
        lv_me = (slice_seg == 1220)
        lv_ms = (slice_seg == 2221)

        endo_mask = lv_bp
        rv_mask = rv_bp
        myo_mask = lv_normmyo | lv_me | lv_ms # Logical OR for myo components

        # Resize (order=3 for image, order=0 for masks)
        zoom_factors = np.array(tgt_shape) / np.array(slice_img.shape)
        slice_img_r = zoom(slice_img, zoom_factors, order=3)
        
        # Normalize to 0-1 if not already (skimage resize returns 0-1 but zoom does not)
        if slice_img_r.max() > slice_img_r.min():
           slice_img_r = (slice_img_r - slice_img_r.min()) / (slice_img_r.max() - slice_img_r.min())
        
        endo_mask_r = zoom(endo_mask.astype(float), zoom_factors, order=0)
        myo_mask_r = zoom(myo_mask.astype(float), zoom_factors, order=0)
        rv_mask_r = zoom(rv_mask.astype(float), zoom_factors, order=0)
        
        # Crop
        img_c = centre_crop(slice_img_r, TARGET_DIM, center_ED)
        endo_c = centre_crop(endo_mask_r, TARGET_DIM, center_ED)
        myo_c = centre_crop(myo_mask_r, TARGET_DIM, center_ED)
        rv_c = centre_crop(rv_mask_r, TARGET_DIM, center_ED)
        
        # Threshold masks back to binary (resize interpolation might introduce artifacts)
        endo_c = (endo_c > 0.5).astype(int)
        myo_c = (myo_c > 0.5).astype(int)
        rv_c = (rv_c > 0.5).astype(int)
        
        # Save only if there is content (following preprocess_myops logic, but maybe less strict?)
        # preprocess_myops checks: np.sum(endo) > 0 and np.sum(myo) > 0 and np.sum(rv) > 0
        # This ignores apex/base slices often.
        # Let's be slightly more permissive for evaluation - maybe just Myo > 0?
        # Actually, for consistency with training (if training used that script), we should match it.
        # But for TEST set, we probably want all slices?
        # The user said "apply this method to setup and *eval*".
        
        # Let's save everything for now, or maybe filter empty frames.
        # If I filter too aggressively, I might miss valid slices for evaluation.
        # However, checking if *any* label exists is good.
        
        # The reference script: if np.sum(endo_slice) > 0 and np.sum(myo_slice) > 0 and np.sum(rv_slice) > 0:
        # I will assume this is checking for valid "mid-cavity" slices.
        # But for a robust setup script, I'll save all slices that have *some* tissue, 
        # or maybe all slices period, to let the evaluator decide.
        # Wait, if I'm generating the *dataset* for training, I should filter.
        # If I'm evaluating, I need the full volume or whatever corresponds to the GT.
        
        # I'll save if (endo + myo) > 0 to be safe.
        if np.sum(endo_c) > 0 or np.sum(myo_c) > 0:
            mat_dict = {
                'im': img_c,
                'endo_seg': endo_c,
                'myo_seg': myo_c,
                'rv_seg': rv_c, # Added RV
                'subject_id': subject_id,
                'slice_idx': s,
                'orig_spacing': pixdim
            }
            
            save_name = f"{subject_id}_slice_{s:02d}.mat"
            save_path = os.path.join(output_dir, save_name)
            sio.savemat(save_path, mat_dict)

def main():
    # 1. Gather Subject Folders
    if not os.path.exists(RAW_DATA_PATH):
        print(f"Error: RAW_DATA_PATH {RAW_DATA_PATH} not found.")
        return

    all_subjects = sorted(glob.glob(os.path.join(RAW_DATA_PATH, 'Case*')))
    
    # Filter to first 25 subjects
    subjects = all_subjects[:25]
    print(f"Found {len(all_subjects)} total subjects. Using first {len(subjects)} for processing.")
    
    # 2. Split Subjects (60/20/20)
    train_val_subs, test_subs = train_test_split(subjects, test_size=0.20, random_state=42)
    train_subs, val_subs = train_test_split(train_val_subs, test_size=0.25, random_state=42)
    
    print("-" * 30)
    print(f"Train: {len(train_subs)}, Val: {len(val_subs)}, Test: {len(test_subs)}")
    print("-" * 30)
    
    # 3. Process and Save
    splits = {
        'train': train_subs,
        'val': val_subs,
        'test': test_subs
    }
    
    if os.path.exists(OUTPUT_PATH):
        import shutil
        shutil.rmtree(OUTPUT_PATH)
    os.makedirs(OUTPUT_PATH)
        
    for split_name, split_subjects in splits.items():
        split_dir = os.path.join(OUTPUT_PATH, split_name)
        os.makedirs(split_dir, exist_ok=True)
        
        print(f"Processing {split_name} set ({len(split_subjects)} subjects)...")
        for sub_path in split_subjects:
            sub_id = os.path.basename(sub_path)
            process_subject(sub_path, sub_id, split_dir)
            
    print("\nProcessing Complete.")

if __name__ == "__main__":
    main()
