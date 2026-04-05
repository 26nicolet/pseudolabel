import SimpleITK as sitk
import numpy as np
import torch

def register_and_warp_2d(fixed_img_np, moving_img_np, moving_label_np):
    """
    Register moving_img to fixed_img using Demons registration and warp moving_label.
    Expects 2D numpy arrays of shape (H, W).
    """
    # Convert to SimpleITK images
    fixed = sitk.GetImageFromArray(fixed_img_np.astype(np.float32))
    moving = sitk.GetImageFromArray(moving_img_np.astype(np.float32))
    moving_lbl = sitk.GetImageFromArray(moving_label_np.astype(np.float32))

    # Match histograms (intensity normalization/matching)
    matcher = sitk.HistogramMatchingImageFilter()
    matcher.SetNumberOfHistogramLevels(1024)
    matcher.SetNumberOfMatchPoints(7)
    matcher.ThresholdAtMeanIntensityOn()
    moving = matcher.Execute(moving, fixed)

    # Demons Registration
    demons = sitk.FastSymmetricForcesDemonsRegistrationFilter()
    demons.SetNumberOfIterations(20)
    demons.SetStandardDeviations(1.0)
    
    displacement_field = demons.Execute(fixed, moving)

    # Warp the label
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(fixed)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor) # Use Nearest Neighbor for labels
    resampler.SetTransform(sitk.DisplacementFieldTransform(displacement_field))
    
    warped_lbl = resampler.Execute(moving_lbl)
    
    return sitk.GetArrayFromImage(warped_lbl)
