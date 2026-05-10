#!/bin/bash

DEFAULT_RUN_NAME="vila-qwen2-7b-sft"
DEFAULT_GLOBAL_TRAIN_BATCH_SIZE=2048
DEFAULT_GRADIENT_ACCUMULATION_STEPS=2
# MAX_PER_DEVICE_TRAIN_BATCH_SIZE=8

source scripts/setups/train.sh
STAGE2_PATH=Efficient-Large-Model/qwen25-7b-448-3x3-pretrain-20241029022324

if [ "$NNODES" = "1" ] || [ "$NNODES" = "2" ]; then
    PER_DEVICE_TRAIN_BATCH_SIZE=8
    echo "Detected on single machine. Automatically set batch size to $PER_DEVICE_TRAIN_BATCH_SIZE for debugging purpose."
fi
PER_DEVICE_TRAIN_BATCH_SIZE=8

torchrun \
    --nnodes=$NNODES --nproc_per_node=$GPUS_PER_NODE --node_rank=$NODE_RANK \
    --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT \
    llava/train/train_mem.py \
        --deepspeed ./scripts/zero3_gradient_clipping.json \
        --model_name_or_path $STAGE2_PATH \
        --data_mixture sharegpt4v_gpt4_100k+llava_instruct+sharegpt4v_sft+dvqa_train_200k+chartqa_train_18k+ai2d_train_12k+docvqa_train_10k+geoqa+synthdog_en+chartqa_train_18k+dvqa_train_200k+olmo_doc_table+olmo_doc_doc \
        --chat_template qwen2 \
        --vision_tower Efficient-Large-Model/paligemma-siglip-so400m-patch14-448 \
        --mm_vision_select_feature cls_patch \
        --mm_projector mlp_downsample_3x3_fix \
        --tune_vision_tower True \
        --tune_mm_projector True \
        --tune_language_model True \
        --mm_vision_select_layer -2 \
        --mm_use_im_start_end False \
        --mm_use_im_patch_token False \
        --image_aspect_ratio dynamic \
        --max_grad_norm 5.0 \
        --bf16 True \
        --output_dir $OUTPUT_DIR/model \
        --num_train_epochs 1 \
        --per_device_train_batch_size $PER_DEVICE_TRAIN_BATCH_SIZE \
        --per_device_eval_batch_size 4 \
        --gradient_accumulation_steps $GRADIENT_ACCUMULATION_STEPS \
        --evaluation_strategy "no" \
        --save_strategy "steps" \
        --save_steps 250 \
        --save_total_limit 2 \
        --learning_rate 2e-5 \
        --weight_decay 0. \
        --warmup_ratio 0.03 \
        --lr_scheduler_type "cosine" \
        --logging_steps 1 \
        --tf32 True \
        --model_max_length 4096 \
        --gradient_checkpointing True \
        --dataloader_num_workers 16 \
        --lazy_preprocess True \
        --vflan_no_system_prompt True \
        --report_to wandb \
        --quantize_model "fp8Linear_qwen2" \
        --fabit "E4M3" \
        --fwbit "E4M3" \
        --bobit "E5M2" \
        --row_blocksize -1 \
        --col_blocksize -1 \
        --pad_to_multiple_of 128
