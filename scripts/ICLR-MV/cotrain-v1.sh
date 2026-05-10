#!/bin/bash

. /lustre/fsw/portfolios/nvr/users/anchiehc/software/miniconda3/etc/profile.d/conda.sh
conda activate rvila
which python

cd /lustre/fsw/portfolios/nvr/users/anchiehc/project/SpatialAgents/RVILA

export VILA_DATASETS="cs-oci-ord"
export WANDB_API_KEY=3f9b537c397aed02cc90d413dc138a781bd8664d
export NCCL_IB_TIMEOUT=31


DEFAULT_RUN_NAME="rvila-svila-mv-cotrain-v1"
DEFAULT_GRADIENT_ACCUMULATION_STEPS=1


# remember to change it to the correct path
# runs/pretrain/NVILA-Lite-8B-Depth
# runs/train/RVILA-8B-Depth-v0-postalign/checkpoint-3794
# runs/train/rvila-svila-iclr-blend-v0
# runs/pretrain/svila-2d-pretrain
# Efficient-Large-Model/NVILA-Lite-8B
STAGE_PATH=${1:-"runs/train/rvila-svila-iclr-blend-v0"}

# jason_sft_subset_mini_full
# multiview_frame_grounding+point_multiview_blend_gt_v6+rvila_svila_iclr_blend_v1
# llava-video-sft-points
# rvila_svila_iclr_cotrain_v0
DATA_MIXTURE=${2:-"llava-video-sft-points+rvila_svila_iclr_cotrain_v0"}
OUTPUT_DIR=${3:-"/lustre/fsw/portfolios/nvr/users/anchiehc/shared_runs/train/$DEFAULT_RUN_NAME"}

source scripts/setups/train.sh


n_node=${SLURM_JOB_NUM_NODES:-1}
PER_DEVICE_TRAIN_BATCH_SIZE=4

torchrun \
    --nnodes=$NNODES --nproc_per_node=$GPUS_PER_NODE --node_rank=$NODE_RANK \
    --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT \
    llava/train/train_mem.py \
        --deepspeed scripts/zero3_gradient_clipping.json \
        --model_name_or_path $STAGE_PATH \
        --chat_template qwen2 \
        --data_mixture $DATA_MIXTURE \
        --vision_tower Efficient-Large-Model/paligemma-siglip-so400m-patch14-448 \
        --mm_vision_select_feature cls_patch \
        --mm_projector mlp_downsample_3x3_fix \
        --points_projector abs_fast \
        --region_extractor regiongpt \
        --num_video_frames 32 \
        --use_fixed_pinhole True \
        --enable_points True \
        --enable_points_align True \
        --tune_vision_tower True \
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
        --use_one_logger False \
        --report_to wandb  