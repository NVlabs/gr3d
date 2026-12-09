#!/bin/bash
# Example GR3D training launch script (region-CoT SFT stage).
#
# Usage:
#   bash scripts/v1_5/train/gr3d_sft.sh [INIT_CKPT] [DATA_MIXTURE] [OUTPUT_DIR]
#
# INIT_CKPT and DATA_MIXTURE below are placeholders. DATA_MIXTURE is a
# '+'-joined list of dataset names registered under llava/data/registry/.
# Pretrained checkpoints are not released; for details on training from
# scratch, contact An-Chieh Cheng (a8cheng@ucsd.edu).
#
# Note: train_mem.py stops after ~4h (exit 124) by default; re-run the same
# command to resume from the latest checkpoint in OUTPUT_DIR.

INIT_CKPT=${1:-"/path/to/init_checkpoint"}
DATA_MIXTURE=${2:-"your_dataset_a+your_dataset_b"}
OUTPUT_DIR=${3:-"runs/train/gr3d-8b"}

# Distributed setup (single node by default; override for multi-node).
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-25001}

PER_DEVICE_TRAIN_BATCH_SIZE=${PER_DEVICE_TRAIN_BATCH_SIZE:-12}
GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS:-1}

torchrun \
    --nnodes=$NNODES --nproc_per_node=$GPUS_PER_NODE --node_rank=$NODE_RANK \
    --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT \
    llava/train/train_mem.py \
        --deepspeed scripts/zero3.json \
        --model_name_or_path $INIT_CKPT \
        --chat_template qwen2 \
        --data_mixture $DATA_MIXTURE \
        --vision_tower Efficient-Large-Model/paligemma-siglip-so400m-patch14-448 \
        --mm_vision_select_feature cls_patch \
        --mm_projector mlp_downsample_3x3_fix \
        --points_projector abs_fast_v2 \
        --region_extractor regiongpt \
        --num_video_frames 32 \
        --enable_points True \
        --enable_points_align True \
        --tune_vision_tower False \
        --tune_mm_projector True \
        --tune_points_projector True \
        --tune_region_extractor True \
        --tune_language_model True \
        --mm_vision_select_layer -2 \
        --mm_use_im_start_end False \
        --mm_use_im_patch_token False \
        --image_aspect_ratio dynamic \
        --max_grad_norm 5.0 \
        --bf16 True \
        --output_dir $OUTPUT_DIR \
        --num_train_epochs 1 \
        --per_device_train_batch_size $PER_DEVICE_TRAIN_BATCH_SIZE \
        --gradient_accumulation_steps $GRADIENT_ACCUMULATION_STEPS \
        --evaluation_strategy no \
        --save_strategy steps \
        --save_steps 100 \
        --save_total_limit 2 \
        --learning_rate 2e-5 \
        --weight_decay 0. \
        --warmup_ratio 0.03 \
        --lr_scheduler_type cosine \
        --logging_steps 1 \
        --model_max_length 4096 \
        --gradient_checkpointing True \
        --dataloader_num_workers 4 \
        --report_to wandb
