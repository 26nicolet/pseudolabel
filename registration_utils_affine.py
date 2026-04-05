import SimpleITK as sitk
import numpy as np
import torch

def register_and_warp_2d(fixed_img_np, moving_img_np, moving_label_np):
    """
    Register moving_img to fixed_img using Affine registration and warp moving_label.
    Expects 2D numpy arrays of shape (H, W).

    Uses a multi-resolution affine approach with Mattes Mutual Information,
    which is more constrained than Demons and less prone to cascading
    errors when predictions are chained across slices.
    """
    # Convert to SimpleITK images
    fixed = sitk.GetImageFromArray(fixed_img_np.astype(np.float32))
    moving = sitk.GetImageFromArray(moving_img_np.astype(np.float32))
    moving_lbl = sitk.GetImageFromArray(moving_label_np.astype(np.float32))

    # Cast to Float32 (required by registration method)
    fixed = sitk.Cast(fixed, sitk.sitkFloat32)
    moving = sitk.Cast(moving, sitk.sitkFloat32)

    # ── Initial alignment ────────────────────────────────────────────
    initial_transform = sitk.CenteredTransformInitializer(
        fixed, moving,
        sitk.AffineTransform(fixed.GetDimension()),
        sitk.CenteredTransformInitializerFilter.GEOMETRY,
    )

    # ── Registration ─────────────────────────────────────────────────
    registration = sitk.ImageRegistrationMethod()

    # Similarity metric: Mattes Mutual Information
    registration.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    registration.SetMetricSamplingStrategy(registration.RANDOM)
    registration.SetMetricSamplingPercentage(0.5)

    # Interpolator for the moving image during optimization
    registration.SetInterpolator(sitk.sitkLinear)

    # Optimizer: Regular-step gradient descent
    registration.SetOptimizerAsRegularStepGradientDescent(
        learningRate=1.0,
        minStep=1e-4,
        numberOfIterations=200,
        relaxationFactor=0.5,
    )
    registration.SetOptimizerScalesFromPhysicalShift()

    # Multi-resolution: coarse → fine (3 levels)
    registration.SetShrinkFactorsPerLevel(shrinkFactors=[4, 2, 1])
    registration.SetSmoothingSigmasPerLevel(smoothingSigmas=[2.0, 1.0, 0.0])
    registration.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()

    registration.SetInitialTransform(initial_transform, inPlace=False)

    try:
        final_transform = registration.Execute(fixed, moving)
    except RuntimeError:
        # If registration fails (e.g. constant images), return the label unchanged
        return moving_label_np.copy()

    # ── Warp the label ───────────────────────────────────────────────
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(fixed)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)  # Nearest Neighbor for labels
    resampler.SetTransform(final_transform)

    warped_lbl = resampler.Execute(moving_lbl)

    return sitk.GetArrayFromImage(warped_lbl)
