#!/bin/bash

MODEL_PATH=$1
IS_ZERO_SHOT=$2
OUTPUT_DIR=$3

MODEL_NAME=$(basename $MODEL_PATH)
OUTPUT_DIR=${OUTPUT_DIR:-"runs/eval/$MODEL_NAME/its"}
IS_ZERO_SHOT=${IS_ZERO_SHOT:-"False"}

NPROC_PER_NODE=${NPROC_PER_NODE:-$(nvidia-smi -L | wc -l)}
GENERATION_CONFIG='{"max_new_tokens": 1024}'

torchrun --nproc-per-node=$NPROC_PER_NODE \
    -m llava.eval.its \
    --dataset its-drop2/val \
    --model-path $MODEL_PATH \
    --generation-config "$GENERATION_CONFIG" \
    --output-dir $OUTPUT_DIR \
    --is_zero_shot $IS_ZERO_SHOT
