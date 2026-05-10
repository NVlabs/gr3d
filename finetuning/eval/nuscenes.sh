#!/bin/bash
CKPT=$1

MODEL_PATH=${CKPT}
MODEL_NAME=$(basename $MODEL_PATH)
echo $MODEL_PATH

CONV_MODE=llama_3
if [ "$#" -ge 2 ]; then
    CONV_MODE="$2"
fi

GENERATION_CONFIG='{"max_new_tokens": 128, "temperature": 0}'

torchrun --nproc-per-node=8 \
    llava/eval/nuscenes.py \
    --model-path $MODEL_PATH \
    --conv-mode $CONV_MODE \
    --generation-config "$GENERATION_CONFIG"
