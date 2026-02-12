#!/usr/bin/env python
"""
Split 3D validation volumes into individual 2D slices to match training format.
"""

import h5py
import os
import numpy as np
from tqdm import tqdm

def split_3d_to_slices(input_dir, output_dir=None):
    """
    Split 3D h5 files into individual 2D slice files.
    
    Args:
        input_dir: Directory containing 3D .h5 files
        output_dir: Directory to save 2D slices (default: same as input_dir)
    """
    if output_dir is None:
        output_dir = input_dir
    
    os.makedirs(output_dir, exist_ok=True)
    
    files = [f for f in os.listdir(input_dir) if f.endswith('.h5')]
    
    print(f"Processing {len(files)} files from {input_dir}")
    
    for fname in tqdm(files):
        fpath = os.path.join(input_dir, fname)
        
        try:
            with h5py.File(fpath, 'r') as f:
                image = np.array(f['image'])
                label = np.array(f['label'])
                
                # Check if 3D
                if image.ndim == 3 and image.shape[0] > 1:
                    # 3D volume - split into slices
                    num_slices = image.shape[0]
                    base_name = fname.replace('.h5', '')
                    
                    for slice_idx in range(num_slices):
                        # Extract 2D slice
                        img_slice = image[slice_idx, :, :]
                        label_slice = label[slice_idx, :, :]
                        
                        # Create output filename
                        out_fname = f"{base_name}_slice_{slice_idx}.h5"
                        out_path = os.path.join(output_dir, out_fname)
                        
                        # Save as new h5 file
                        with h5py.File(out_path, 'w') as out_f:
                            out_f.create_dataset('image', data=img_slice)
                            out_f.create_dataset('label', data=label_slice)
                            # Copy scribble if it exists
                            if 'scribble' in f:
                                scribble_slice = np.array(f['scribble'])[slice_idx, :, :]
                                out_f.create_dataset('scribble', data=scribble_slice)
                    
                    print(f"\nSplit {fname} into {num_slices} slices")
                    
                    # Optionally remove original 3D file
                    # os.remove(fpath)
                    # print(f"Removed original: {fname}")
                    
                else:
                    # Already 2D, skip
                    print(f"\n{fname} is already 2D, skipping")
                    
        except Exception as e:
            print(f"\nError processing {fname}: {e}")

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Split 3D h5 volumes into 2D slices')
    parser.add_argument('--input', type=str, required=True, help='Input directory with 3D h5 files')
    parser.add_argument('--output', type=str, default=None, help='Output directory (default: same as input)')
    parser.add_argument('--remove-original', action='store_true', help='Remove original 3D files after splitting')
    
    args = parser.parse_args()
    
    split_3d_to_slices(args.input, args.output)
    
    if args.remove_original:
        print("\nRemoving original 3D files...")
        files = [f for f in os.listdir(args.input) if f.endswith('.h5') and '_slice_' not in f]
        for fname in files:
            fpath = os.path.join(args.input, fname)
            try:
                with h5py.File(fpath, 'r') as f:
                    image = np.array(f['image'])
                    if image.ndim == 3:
                        os.remove(fpath)
                        print(f"Removed: {fname}")
            except:
                pass
    
    print("\nDone!")
