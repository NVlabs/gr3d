#!/bin/bash

MODEL_PATH=$1
OUTPUT_DIR=$2

MODEL_NAME=$(basename $MODEL_PATH)
OUTPUT_DIR=${OUTPUT_DIR:-"runs/eval/$MODEL_NAME/charades-sta"}

NPROC_PER_NODE=${NPROC_PER_NODE:-$(nvidia-smi -L | wc -l)}
GENERATION_CONFIG='{"max_new_tokens": 1024}'

torchrun --nproc-per-node=$NPROC_PER_NODE \
    -m llava.eval.eval_model_loc \
    --dataset charades-sta \
    --model-path $MODEL_PATH \
    --generation-config "$GENERATION_CONFIG" \
    --output-dir $OUTPUT_DIR \
