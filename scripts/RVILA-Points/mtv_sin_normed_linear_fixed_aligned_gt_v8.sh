#!/bin/bash

. /lustre/fsw/portfolios/nvr/users/anchiehc/software/miniconda3/etc/profile.d/conda.sh
conda activate rvila
which python

cd /lustre/fsw/portfolios/nvr/users/anchiehc/project/SpatialAgents/RVILA

export VILA_DATASETS="cs-oci-ord"
export WANDB_API_KEY=3f9b537c397aed02cc90d413dc138a781bd8664d
export NCCL_IB_TIMEOUT=31


DEFAULT_RUN_NAME="RVILA-8B-Points-v0-mtv-sin-normed-linear-fixed-aligned-gt-v8"
DEFAULT_GRADIENT_ACCUMULATION_STEPS=1


# remember to change it to the correct path
# runs/pretrain/NVILA-Lite-8B-Depth
# runs/train/RVILA-8B-Depth-v0-postalign/checkpoint-3794
STAGE_PATH=${1:-"runs/pretrain/NVILA-Lite-8B"}

# llava_1_5_mm_align
# llava-instruct-150k
# rvila_v13_depth_sft_blend
# roborefer_2d_choice_qa_rgbd+sharegpt4v_sft+roborefer_3d_multi_view_qa_rgbd
# ebscan-video3d-global-v3
# point_multiview_blend_gt
DATA_MIXTURE=${2:-"point_multiview_blend_gt_v6"}
OUTPUT_DIR=${3:-"/lustre/fsw/portfolios/nvr/projects/nvr_lpr_nvgptvision/users/anchiehc/shared_runs/train/$DEFAULT_RUN_NAME"}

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
        --enable_points True \
        --enable_points_align False \
        --normalize_points False \
        --enable_depth False \
        --use_depth_tower False \
        --enable_vggt_feature False \
        --enable_vggt_loss False \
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
        --save_total_limit 1 \
        --learning_rate 5e-5 \
        --weight_decay 0. \
        --warmup_ratio 0.03 \
        --lr_scheduler_type cosine \
        --logging_steps 1 \
        --model_max_length 4096 \
        --gradient_checkpointing True \
        --dataloader_num_workers 4 \
        --use_one_logger True \
        --report_to wandb