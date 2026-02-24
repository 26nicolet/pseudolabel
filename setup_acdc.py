#!/usr/bin/env python3

import argparse
import os
import random
import re
import shutil
from dataclasses import dataclass

import nibabel as nib
import numpy as np
from scipy.io import savemat
from scipy.ndimage import center_of_mass, zoom


def centre_crop(img: np.ndarray, size: int, centre: np.ndarray) -> np.ndarray:
	img_new = np.zeros((size, size), dtype=img.dtype)
	h1 = np.amin([size // 2, centre[0]])
	h2 = np.amin([size // 2, img.shape[0] - centre[0]])
	w1 = np.amin([size // 2, centre[1]])
	w2 = np.amin([size // 2, img.shape[1] - centre[1]])

	if h1 < 0 or h2 < 0 or w1 < 0 or w2 < 0:
		return img_new

	d_r_start = size // 2 - h1
	d_r_end = size // 2 + h2
	d_c_start = size // 2 - w1
	d_c_end = size // 2 + w2

	s_r_start = centre[0] - h1
	s_r_end = centre[0] + h2
	s_c_start = centre[1] - w1
	s_c_end = centre[1] + w2

	img_new[d_r_start:d_r_end, d_c_start:d_c_end] = img[s_r_start:s_r_end, s_c_start:s_c_end]
	return img_new


def parse_info_cfg(path: str) -> dict:
	info = {}
	with open(path, "r", encoding="utf-8") as f:
		for line in f:
			line = line.strip()
			if not line or ":" not in line:
				continue
			k, v = line.split(":", 1)
			info[k.strip()] = v.strip()
	return info


def patient_numeric_id(patient_name: str) -> int:
	m = re.search(r"(\d+)$", patient_name)
	if not m:
		raise ValueError(f"Could not parse patient id from {patient_name}")
	return int(m.group(1))


def resample_2d(slice_2d: np.ndarray, spacing_xy: tuple, target_spacing: float, order: int) -> np.ndarray:
	scale_y = float(spacing_xy[0]) / target_spacing
	scale_x = float(spacing_xy[1]) / target_spacing
	return zoom(slice_2d, (scale_y, scale_x), order=order)


@dataclass
class PatientResult:
	saved: int
	skipped: int


def process_patient(
	patient_dir: str,
	out_dir: str,
	crop_size: int,
	target_spacing: float,
	require_myo_in_ed: bool,
) -> PatientResult:
	info_path = os.path.join(patient_dir, "Info.cfg")
	if not os.path.exists(info_path):
		raise FileNotFoundError(f"Missing Info.cfg in {patient_dir}")

	info = parse_info_cfg(info_path)
	patient_name = os.path.basename(patient_dir)

	if "ED" not in info or "ES" not in info:
		raise ValueError(f"ED/ES frame not found in {info_path}")

	ed_frame = int(info["ED"])
	es_frame = int(info["ES"])

	ed_img_path = os.path.join(patient_dir, f"{patient_name}_frame{ed_frame:02d}.nii.gz")
	es_img_path = os.path.join(patient_dir, f"{patient_name}_frame{es_frame:02d}.nii.gz")
	ed_gt_path = os.path.join(patient_dir, f"{patient_name}_frame{ed_frame:02d}_gt.nii.gz")
	es_gt_path = os.path.join(patient_dir, f"{patient_name}_frame{es_frame:02d}_gt.nii.gz")

	for required in [ed_img_path, es_img_path, ed_gt_path, es_gt_path]:
		if not os.path.exists(required):
			raise FileNotFoundError(f"Missing expected file: {required}")

	ed_img_nii = nib.load(ed_img_path)
	es_img_nii = nib.load(es_img_path)
	ed_gt_nii = nib.load(ed_gt_path)
	es_gt_nii = nib.load(es_gt_path)

	ed_img = ed_img_nii.get_fdata()
	es_img = es_img_nii.get_fdata()
	ed_gt = ed_gt_nii.get_fdata()
	es_gt = es_gt_nii.get_fdata()

	if ed_img.shape != es_img.shape or ed_gt.shape != es_gt.shape or ed_img.shape != ed_gt.shape:
		raise ValueError(f"Shape mismatch in {patient_name}: ED img {ed_img.shape}, ES img {es_img.shape}, GT {ed_gt.shape}/{es_gt.shape}")

	spacing_xy = tuple(float(v) for v in ed_img_nii.header.get_zooms()[:2])
	num_slices = ed_img.shape[2]

	saved = 0
	skipped = 0

	for s in range(num_slices):
		ed_img_slice = ed_img[:, :, s]
		es_img_slice = es_img[:, :, s]
		ed_gt_slice = ed_gt[:, :, s]
		es_gt_slice = es_gt[:, :, s]

		ed_img_r = resample_2d(ed_img_slice, spacing_xy, target_spacing, order=3).astype(np.float32)
		es_img_r = resample_2d(es_img_slice, spacing_xy, target_spacing, order=3).astype(np.float32)
		ed_gt_r = resample_2d(ed_gt_slice, spacing_xy, target_spacing, order=0).astype(np.int16)
		es_gt_r = resample_2d(es_gt_slice, spacing_xy, target_spacing, order=0).astype(np.int16)

		ed_myo = (ed_gt_r == 2)
		if np.any(ed_myo):
			center = np.round(center_of_mass(ed_myo)).astype(int)
		else:
			center = np.array([ed_img_r.shape[0] // 2, ed_img_r.shape[1] // 2], dtype=int)

		if require_myo_in_ed and not np.any(ed_myo):
			skipped += 1
			continue

		for frame_name, img_r, gt_r in [
			("ED", ed_img_r, ed_gt_r),
			("ES", es_img_r, es_gt_r),
		]:
			img_c = centre_crop(img_r, crop_size, center)
			endo_c = centre_crop((gt_r == 3).astype(np.uint8), crop_size, center)
			myo_c = centre_crop((gt_r == 2).astype(np.uint8), crop_size, center)
			rv_c = centre_crop((gt_r == 1).astype(np.uint8), crop_size, center)

			mat = {
				"im": img_c.astype(np.float32),
				"endo_seg": endo_c.astype(np.uint8),
				"myo_seg": myo_c.astype(np.uint8),
				"rv_seg": rv_c.astype(np.uint8),
				"patient_id": patient_name,
				"frame": frame_name,
				"slice_idx": s,
				"orig_spacing": np.array(spacing_xy, dtype=np.float32),
			}

			out_name = f"{patient_name}_frame_{frame_name}_slice_{s:02d}.mat"
			savemat(os.path.join(out_dir, out_name), mat)
			saved += 1

	return PatientResult(saved=saved, skipped=skipped)


def collect_patients(base_dir: str, subdir: str) -> list:
	root = os.path.join(base_dir, subdir)
	if not os.path.exists(root):
		raise FileNotFoundError(f"Missing directory: {root}")
	dirs = [os.path.join(root, d) for d in os.listdir(root) if d.startswith("patient") and os.path.isdir(os.path.join(root, d))]
	return sorted(dirs, key=lambda p: patient_numeric_id(os.path.basename(p)))


def write_split(
	patient_dirs: list,
	split_name: str,
	output_root: str,
	crop_size: int,
	target_spacing: float,
	require_myo_in_ed: bool,
) -> int:
	split_dir = os.path.join(output_root, split_name)
	os.makedirs(split_dir, exist_ok=True)
	total = 0
	total_skipped = 0
	for p in patient_dirs:
		result = process_patient(
			patient_dir=p,
			out_dir=split_dir,
			crop_size=crop_size,
			target_spacing=target_spacing,
			require_myo_in_ed=require_myo_in_ed,
		)
		total += result.saved
		total_skipped += result.skipped
	print(f"{split_name}: patients={len(patient_dirs)}, samples={total}, skipped_ed_no_myo={total_skipped}")
	return total


def main() -> None:
	parser = argparse.ArgumentParser(description="Convert raw ACDC NIfTI into .mat slices for PTTEA")
	parser.add_argument("--acdc-root", type=str, default="../../Dataset/ACDC", help="ACDC root containing training/ and testing/")
	parser.add_argument("--output-root", type=str, default="../../Dataset/ACDC", help="Output root for train/val/test .mat folders")
	parser.add_argument("--crop-size", type=int, default=256, help="Center crop size")
	parser.add_argument("--target-spacing", type=float, default=1.0, help="In-plane target spacing in mm")
	parser.add_argument("--seed", type=int, default=42, help="Random seed for 80/20 train/val split")
	parser.add_argument("--val-count", type=int, default=20, help="Validation patient count from the 100 training patients")
	parser.add_argument("--subsample-test-count", type=int, default=213, help="Number of random test samples to copy into test_subsample")
	parser.add_argument("--clean-output", action="store_true", help="Delete existing train/val/test/test_subsample output dirs first")
	parser.add_argument("--keep-empty-ed-slices", action="store_true", help="Keep slices even when ED myocardium is absent")
	args = parser.parse_args()

	training_patients = collect_patients(args.acdc_root, "training")
	testing_patients = collect_patients(args.acdc_root, "testing")

	if len(training_patients) != 100:
		print(f"Warning: expected 100 training patients, found {len(training_patients)}")
	if len(testing_patients) != 50:
		print(f"Warning: expected 50 testing patients, found {len(testing_patients)}")

	if args.val_count <= 0 or args.val_count >= len(training_patients):
		raise ValueError(f"val-count must be in [1, {len(training_patients)-1}]")

	train_out = os.path.join(args.output_root, "train")
	val_out = os.path.join(args.output_root, "val")
	test_out = os.path.join(args.output_root, "test")
	subsample_out = os.path.join(args.output_root, "test_subsample")
	if args.clean_output:
		for d in [train_out, val_out, test_out, subsample_out]:
			if os.path.exists(d):
				shutil.rmtree(d)

	rng = random.Random(args.seed)
	shuffled = training_patients[:]
	rng.shuffle(shuffled)
	val_patients = sorted(shuffled[: args.val_count], key=lambda p: patient_numeric_id(os.path.basename(p)))
	train_patients = sorted(shuffled[args.val_count :], key=lambda p: patient_numeric_id(os.path.basename(p)))

	print(f"Split: train_patients={len(train_patients)}, val_patients={len(val_patients)}, test_patients={len(testing_patients)}")

	require_myo_in_ed = not args.keep_empty_ed_slices
	n_train = write_split(train_patients, "train", args.output_root, args.crop_size, args.target_spacing, require_myo_in_ed)
	n_val = write_split(val_patients, "val", args.output_root, args.crop_size, args.target_spacing, require_myo_in_ed)
	n_test = write_split(testing_patients, "test", args.output_root, args.crop_size, args.target_spacing, require_myo_in_ed)

	print(f"Final counts -> train={n_train}, val={n_val}, test={n_test}")

	test_files = [f for f in os.listdir(test_out) if f.endswith(".mat")]
	if len(test_files) == 0:
		print("No test files produced; skipping test subsample.")
		return

	k = min(args.subsample_test_count, len(test_files))
	os.makedirs(subsample_out, exist_ok=True)
	for name in os.listdir(subsample_out):
		if name.endswith(".mat"):
			os.remove(os.path.join(subsample_out, name))

	sampled = rng.sample(test_files, k=k)
	for f in sampled:
		src = os.path.join(test_out, f)
		dst = os.path.join(subsample_out, f)
		shutil.copy2(src, dst)

	print(f"test_subsample: {k} samples written to {subsample_out}")


if __name__ == "__main__":
	main()
