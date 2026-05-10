#!/bin/bash

MODEL_PATH=$1
CONV_MODE=$2
NUM_VIDEO_FRAMES=$3

MODEL_NAME=$(basename $MODEL_PATH)
OUTPUT_DIR="runs/eval/$MODEL_NAME/nv-metropolis-$NUM_VIDEO_FRAMES"

NPROC_PER_NODE=${NPROC_PER_NODE:-$(nvidia-smi -L | wc -l)}
GENERATION_CONFIG='{"max_new_tokens": 32}'


torchrun --nproc-per-node=$NPROC_PER_NODE \
    llava/eval/domain.py \
    --model-path $MODEL_PATH \
    --conv-mode $CONV_MODE \
    --num-video-frames $NUM_VIDEO_FRAMES \
    --generation-config "$GENERATION_CONFIG" \
    --output-dir $OUTPUT_DIR \
    --dataset nv-metropolis/val
