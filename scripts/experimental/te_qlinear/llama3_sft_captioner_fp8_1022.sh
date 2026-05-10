#!/bin/bash

# CKPT2=/ssh/data/xihaocheng/VILA-Internal/checkpoints/yunhao_stage2/yunhaof-july5-llama3_8b-mmc4_spatial_ocr_coyo-stage2
# CKPT3=checkpoints/CIs-reproduce-stage3
# SFT_DATASET=sharegpt4v_sft \
#     bash scripts/reproduce/3_sft_captioner.sh $SFT_DATASET $CKPT2 $CKPT3

DEFAULT_RUN_NAME="vila1.5-8b-lita-sft"
DEFAULT_GLOBAL_TRAIN_BATCH_SIZE=128
DEFAULT_GRADIENT_ACCUMULATION_STEPS=1

source scripts/setups/train.sh

export VILA_DATASETS=draco-oci-iad
DATA_MIXTURE=(
    # "dummy"
    "sharegpt4v_sft"
)
IFS=$'\n' DATA_MIXTURE=($(sort <<<"${DATA_MIXTURE[*]}"))
DATA_MIXTURE=$(IFS=+; echo "${DATA_MIXTURE[*]}")
echo "DATA_MIXTURE = $DATA_MIXTURE"

torchrun --nnodes=1 --nproc_per_node=4 --standalone \
    llava/train/train_mem.py \
        --deepspeed scripts/zero3.json \
        --model_name_or_path Efficient-Large-Model/Llama-3-VILA1.5-8B-Fix \
        --version llama_3 \
        --data_mixture $DATA_MIXTURE \
        --vision_tower google/siglip-so400m-patch14-384 \
        --mm_projector mlp_downsample \
        --tune_language_model True \
        --tune_vision_tower False \
        --tune_mm_projector False \
        --mm_vision_select_layer -2 \
        --mm_vision_select_feature cls_patch \
        --mm_use_im_start_end False \
        --mm_use_im_patch_token False \
        --image_aspect_ratio resize \
        --num_video_frames 16 \
        --num_time_tokens 100 \
        --bf16 True \
        --output_dir $OUTPUT_DIR/model \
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
        --lazy_preprocess True \
        --report_to wandb \
        --quantize_model "fp8Linear_llama" \
        --fabit "E4M3" \
        --fwbit "E4M3" \
        --bobit "E5M2" \
        --row_blocksize -1 \
        --col_blocksize -1 \
        --pad_to_multiple_of 128 \
        --optim sgd
# NOTE: pad to multiple of 128 because the batch size * seqence length is pad to 1 dimension? Previously it was 2 dimension, so pad to multiple of 8 is enough.

# SFT_DATASET=shot2story_shotonly bash scripts/v1_5/caption/3_sft_captioner.sh /home/ligengz/workspace/video_checkpoint/video-13b
