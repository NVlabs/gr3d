#!/bin/bash

. /lustre/fsw/portfolios/nvr/users/anchiehc/software/miniconda3/etc/profile.d/conda.sh
conda activate rvila
which python

cd /lustre/fsw/portfolios/nvr/users/anchiehc/project/SpatialAgents/RVILA

export VILA_DATASETS="cs-oci-ord"
export WANDB_API_KEY=3f9b537c397aed02cc90d413dc138a781bd8664d
export NCCL_IB_TIMEOUT=31

# sft-1 trys to add perception loss only starting from sft stage and does not use linear projection

DEFAULT_RUN_NAME="RVILA-2B-Dino2-Sft-1-8x8"
DEFAULT_GRADIENT_ACCUMULATION_STEPS=2

STAGE_PATH=${1:-"runs/train/RVILA-2B-Baseline-Unfold-Align"}

# llava_1_5_mm_align
# llava-instruct-150k
# rvila_v13_depth_sft_blend
# rvila_v13_baseline
DATA_MIXTURE=${2:-"sharegpt4v_sft+vflan_no_video_v2"}
OUTPUT_DIR=${3:-"runs/train/$DEFAULT_RUN_NAME"}

source scripts/setups/train.sh

n_node=${SLURM_JOB_NUM_NODES:-1}
PER_DEVICE_TRAIN_BATCH_SIZE=8

torchrun \
    --nnodes=$NNODES --nproc_per_node=$GPUS_PER_NODE --node_rank=$NODE_RANK \
    --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT \
    llava/train/train_mem.py \
        --deepspeed scripts/zero2.json \
        --model_name_or_path $STAGE_PATH \
        --chat_template qwen2 \
        --data_mixture $DATA_MIXTURE \
        --vision_tower Efficient-Large-Model/paligemma-siglip-so400m-patch14-448 \
        --perception_tower facebook/dinov2-large \
        --mm_vision_select_feature cls_patch \
        --mm_projector mlp_downsample_2x2_unfold \
        --vggt_loss_type dino_direct_no_proj \
        --enable_perception_loss True \
        --use_perception_tower True \
        --perception_vision_select_layer -1 \
        --perception_vision_select_feature patch \
        --enable_depth False \
        --use_depth_tower False \
        --enable_vggt_feature False \
        --enable_vggt_loss False \
        --tune_vision_tower True \
        --tune_mm_projector True \
        --tune_language_model True \
        --mm_vision_select_layer -2 \
        --mm_use_im_start_end False \
        --mm_use_im_patch_token False \
        --image_aspect_ratio dynamic \
        --bf16 True \
        --output_dir $OUTPUT_DIR \
        --num_train_epochs 1 \
        --per_device_train_batch_size $PER_DEVICE_TRAIN_BATCH_SIZE \
        --gradient_accumulation_steps $GRADIENT_ACCUMULATION_STEPS \
        --evaluation_strategy no \
        --save_strategy steps \
        --save_steps 100 \
        --save_total_limit 1 \
        --learning_rate 2e-5 \
        --weight_decay 0. \
        --warmup_ratio 0.03 \
        --lr_scheduler_type cosine \
        --logging_steps 1 \
        --model_max_length 4096 \
        --gradient_checkpointing True \
        --dataloader_num_workers 4 \
        --use_one_logger False \
        --report_to tensorboard