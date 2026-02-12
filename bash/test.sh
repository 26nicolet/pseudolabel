#!/bin/bash

# Test script for PTTEA segmentation with test-time energy adaptation

# Set GPU device
export CUDA_VISIBLE_DEVICES=0
export CUDA_LAUNCH_BLOCKING=1

# Test parameters
DATASET="ACDC_small"
BATCH_SIZE=1
NUM_CLASSES=3  # background + LV + MYO
NUM_ITERATIONS=10
MODEL_TYPE="unet"

# Paths to pretrained models
MODEL_SEG_DIR="checkpoints/unet_acdc_seg.pt"
MODEL_ENERGY_DIR="checkpoints/unet_acdc_energy.pt"

# Results directory
RESULT_DIR="results/test_$(date +%Y%m%d_%H%M%S)"

# Create results directory
mkdir -p ${RESULT_DIR}

# Run test with progressive test-time energy adaptation
python run_pttea.py \
    --dataset ${DATASET} \
    --model_seg_dir ${MODEL_SEG_DIR} \
    --model_energy_dir ${MODEL_ENERGY_DIR} \
    --numclasses ${NUM_CLASSES} \
    --batch_size ${BATCH_SIZE} \
    --num_iterations ${NUM_ITERATIONS} \
    --result_dir ${RESULT_DIR} \
    --model_type ${MODEL_TYPE}

echo "Testing complete! Results saved to ${RESULT_DIR}"
