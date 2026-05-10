#!/bin/bash
CKPT=$1

MODEL_PATH=${CKPT}       # Your model path
MODEL_NAME=$(basename $MODEL_PATH)
MODEL_BASE=Efficient-Large-Model/Llama-3-VILA1.5-8B-fix
echo $MODEL_PATH
if [ "$#" -ge 2 ]; then
    MODEL_BASE="$2"
fi

CONV_MODE=llama_3
if [ "$#" -ge 3 ]; then
    CONV_MODE="$3"
fi

GENERATION_CONFIG='{"max_new_tokens": 128, "temperature": 0}'


torchrun --nproc-per-node=8 \
    llava/eval/alfred.py \
    --model-base $MODEL_BASE \
    --model-path $MODEL_PATH \
    --conv-mode $CONV_MODE \
    --generation-config "$GENERATION_CONFIG"
