import os
import glob
import numpy as np
import nibabel as nib
import scipy.io as sio
from sklearn.model_selection import train_test_split

# ================= CONFIGURATION =================
# Path to your raw MyoPS dataset (folder containing case folders like 'case_01')
# Adjusted for execution from Code/pttea_seg/
RAW_DATA_PATH = '../../Dataset/MyoPS' 

# Output directory for the .mat files
OUTPUT_PATH = './MyoPS_Processed'

# Standard MyoPS Label Mapping (Verify this matches your specific dataset version)
# Raw values usually: 1=LV, 2=RV, 3=Normal Myo, 4=Edema, 5=Scar
# =================================================

from scipy.ndimage import zoom

def resample_slice(image, orig_spacing, target_spacing=1.37, order=3):
    """Resample 2D slice to isotropic target spacing."""
    sx, sy = orig_spacing[0] / target_spacing, orig_spacing[1] / target_spacing
    img_r = zoom(image, (sx, sy), order=order)
    return img_r

def process_myops_subject(subject_dir, subject_id, output_root):
    """
    Reads bSSFP and Label NIfTI files, processes labels, and saves 2D slices as .mat.
    files compatible with MRI_2D_Dataset (keys: im, endo_seg, myo_seg)
    """
    # 1. Locate Files
    # MyoPS usually names bSSFP as '*_C0.nii.gz'
    bssfp_files = glob.glob(os.path.join(subject_dir, '*_C0.nii.gz'))
    if not bssfp_files:
        print(f"  Warning: No C0 file found in {subject_dir}")
        return []
    bssfp_path = bssfp_files[0]
    
    # Label is usually '*_seg*' (e.g., _gd.nii.gz)
    seg_files = glob.glob(os.path.join(subject_dir, '*_gd.nii.gz'))
    if not seg_files:
        # Try generic seg match
        seg_files = glob.glob(os.path.join(subject_dir, '*_seg*.nii.gz'))
    
    if not seg_files:
        print(f"  Warning: No GT file found in {subject_dir}")
        return []
    seg_path = seg_files[0]
    
    # 2. Load NIfTI and reorient to canonical (RAS)
    img_obj = nib.load(bssfp_path)
    img_obj = nib.as_closest_canonical(img_obj)
    
    seg_obj = nib.load(seg_path)
    seg_obj = nib.as_closest_canonical(seg_obj)
    
    # Get data as numpy arrays
    img_data = img_obj.get_fdata()
    seg_data = seg_obj.get_fdata().astype(np.uint8)
    pixdim = img_obj.header['pixdim'][1:3] # Note: this might need adjustment if dims swapped
    
    # Ensure standard (H, W, Slice) orientation where Slice is the smallest dim
    # MyoPS slices are usually 2-10, while H/W are >100.
    shape = img_data.shape
    slice_dim = np.argmin(shape)
    
    if slice_dim != 2:
        # Move slice dim to end
        # print(f"  Swapping dims for {subject_id}: shape {shape} -> slice_dim {slice_dim}")
        img_data = np.moveaxis(img_data, slice_dim, -1)
        seg_data = np.moveaxis(seg_data, slice_dim, -1)
        
        # Adjust pixdim if needed? 
        # header pixdim follows original file dim order (1,2,3... corresponding to x,y,z)
        # after canonical, header is updated?
        # nibabel header usually stays with the object.
        # But 'img_obj' is new.
        new_header = img_obj.header
        # pixdims are for the current axes.
        dims = new_header['pixdim'][1:4]
        # We moved axis `slice_dim` to -1.
        # The remaining axes are the In-Plane resolution.
        # The new dim order is (d1, d2, slice).
        # We want pixdim to be (d1_spacing, d2_spacing).
        # so we remove the spacing of `slice_dim`.
        current_spacings = list(dims)
        slice_spacing = current_spacings.pop(slice_dim)
        pixdim = np.array(current_spacings)
    else:
        # Shape is already (H, W, S) probably. 
        # Check pixdim order
        pixdim = img_obj.header['pixdim'][1:3]
        
    
    # 3. Save Slices

    # 3. Save Slices
    num_slices = img_data.shape[2]
    
    saved_files = []
    for s in range(num_slices):
        # Extract 2D slice
        slice_img = img_data[:, :, s]
        slice_seg = seg_data[:, :, s]
        
        # Resample to common resolution (~1.37mm ACDC mean)
        # This is CRITICAL for matching the model's receptive field
        slice_img = resample_slice(slice_img, pixdim, target_spacing=1.37, order=3)
        slice_seg_r = resample_slice(slice_seg.astype(float), pixdim, target_spacing=1.37, order=0).astype(int)
        
        # Normalize Image (0-1)
        if slice_img.max() > slice_img.min():
            slice_img = (slice_img - slice_img.min()) / (slice_img.max() - slice_img.min())
        else:
            slice_img = np.zeros_like(slice_img)
            
        # Create Masks from resampled label
        endo_mask = np.zeros_like(slice_seg_r)
        myo_mask = np.zeros_like(slice_seg_r)
        
        # LV Pool -> Endo (200)
        endo_mask[slice_seg_r == 200] = 1
        
        # Myocardium (Normal 600 + Scar 1220 + Edema 2221) -> Myo
        myo_mask[(slice_seg_r == 600) | (slice_seg_r == 1220) | (slice_seg_r == 2221)] = 1
        
        # Prepare Dictionary for .mat matching MRI_2D_Dataset expectation
        mat_dict = {
            'im': slice_img,         # (H', W') resampled
            'endo_seg': endo_mask,   # (H', W')
            'myo_seg': myo_mask,     # (H', W')
            'subject_id': subject_id,
            'slice_idx': s,
            'orig_spacing': pixdim
        }
        
        save_name = f"{subject_id}_slice_{s:02d}.mat"
        save_path = os.path.join(output_root, save_name)
        
        sio.savemat(save_path, mat_dict)
        saved_files.append(save_name)
        
    return saved_files

def main():
    # Gather all subject folders
    # Check both train and test inside RAW_DATA_PATH
    subject_dirs = []
    
    # Dataset/MyoPS/train
    train_path = os.path.join(RAW_DATA_PATH, 'train')
    if os.path.exists(train_path):
        dirs = sorted(glob.glob(os.path.join(train_path, '*')))
        subject_dirs.extend([d for d in dirs if os.path.isdir(d)])

    # Dataset/MyoPS/test (optional, but paper mentions 18 test images)
    # The snippet says: "we only retain the testing set for adaptation experiments... compose the ground truth..."
    # The test set in Dataset/MyoPS/test probably does NOT have GT.
    # The paper's "testing set" refers to the 20% random split FROM THE TRAINING SET (45 images).
    # "We randomly split the dataset into training... and testing sets... resulting in 18 testing images."
    # So we should only process the 'train' folder (45 cases) which has GT, and split IT.
    
    print(f"Found {len(subject_dirs)} subjects in 'train' folder.")
    
    all_processed_files = []
    
    # Process each subject
    for s_dir in subject_dirs:
        s_id = os.path.basename(s_dir)
        print(f"Processing {s_id}...")
        
        try:
            files = process_myops_subject(s_dir, s_id, OUTPUT_PATH)
            all_processed_files.extend(files)
        except Exception as e:
            print(f"Skipping {s_id} due to error: {e}")

    # --- SPLITTING LOGIC (Matching the paper) ---
    # The paper says: "randomly split... resulting in 18 testing images"
    # Note: A pure random split of *slices* is technically data leakage (slices from same patient in train and test).
    # However, to match the exact counts (51/23/18), they likely split by SLICE, not PATIENT.
    # Below implements the split on the file list.
    
    if not all_processed_files:
        print("Error: No processed files generated. Check RAW_DATA_PATH and file naming.")
        return

    # --- SPLITTING LOGIC (Matching the paper 60/20/20) ---
    # The paper says: "randomly split ... in a 60/20/20 ratio"
    # resulting in roughly 51 train, 23 val, 18 test (Total ~92 slices)
    
    # 1. Split off Test (20%)
    train_val_files, test_files = train_test_split(
        all_processed_files, test_size=0.20, random_state=42, shuffle=True
    )
    
    # 2. Split Train/Val from remainder (Val is 20% of total, which is 25% of the 80% remainder)
    train_files, val_files = train_test_split(
        train_val_files, test_size=0.25, random_state=42, shuffle=True
    )
    
    print("-" * 30)
    print(f"Total Slices: {len(all_processed_files)}")
    print(f"Train: {len(train_files)} (Not used per paper)")
    print(f"Val:   {len(val_files)}   (Not used per paper)")
    print(f"Test:  {len(test_files)}  (RETAINED for adaptation)")
    print("-" * 30)
    
    # Move 'Test' files to a specific folder if you only want those
    test_output_dir = os.path.join(OUTPUT_PATH, 'adaptation_test_set')
    os.makedirs(test_output_dir, exist_ok=True)
    
    for f in test_files:
        src = os.path.join(OUTPUT_PATH, f)
        dst = os.path.join(test_output_dir, f)
        os.rename(src, dst)
        
    print(f"Moved {len(test_files)} testing files to {test_output_dir}")

if __name__ == "__main__":
    if not os.path.exists(OUTPUT_PATH):
        os.makedirs(OUTPUT_PATH)
    main()