#!/bin/bash

# Training script for PTTEA segmentation energy model

# Set GPU device
export CUDA_VISIBLE_DEVICES=0
export CUDA_LAUNCH_BLOCKING=1

# Training parameters
DATASET="ACDC_small"
BATCH_SIZE=8
MODEL_DIR="checkpoints"
IMAGE_LOSS="bce"
EPOCHS=150
NUM_CLASSES=3  # background + LV + MYO
TRANSFORM_TYPE="adv"
AUGMENTATION="spatial_aug"
MODEL_SEG_TYPE="unet"
PATCH_SIZE=8
LR=1e-4
SAVE_FREQ=20

# Path to pretrained segmentation model
LOAD_SEG_MODEL="checkpoints"

# Experiment name for wandb logging
WANDB_NAME="acdc_energy_training_$(date +%Y%m%d_%H%M%S)"

# Optional: Load pretrained energy model to continue training
# LOAD_MODEL="checkpoints/unet_acdc_energy.pt"

# Run training
python train_energy.py \
    --dataset ${DATASET} \
    --batch-size ${BATCH_SIZE} \
    --model-dir ${MODEL_DIR} \
    --image-loss ${IMAGE_LOSS} \
    --epochs ${EPOCHS} \
    --load-seg-model ${LOAD_SEG_MODEL} \
    --transform_type ${TRANSFORM_TYPE} \
    --numclasses ${NUM_CLASSES} \
    --augmentation ${AUGMENTATION} \
    --wandb-name ${WANDB_NAME} \
    --model_seg_type ${MODEL_SEG_TYPE} \
    --patch_size ${PATCH_SIZE} \
    --lr ${LR} \
    --save_freq ${SAVE_FREQ}
    # --load-model ${LOAD_MODEL} \  # Uncomment to resume training
    # --debug \  # Uncomment for debug mode (single iteration)
 