#!/bin/bash

MODEL_PATH=$1
CONV_MODE=$2
MAX_TILES=12

# Check if MODEL_PATH ends with "/model" and remove it if it does
MODEL_NAME=$(basename $MODEL_PATH)

if [[ "$MODEL_PATH" == */model ]]; then
    SHORT_MODEL_PATH=${MODEL_PATH%/model}
    echo "Removed trailing '/model' from MODEL_PATH: $MODEL_PATH -> $SHORT_MODEL_PATH"
	MODEL_NAME=$(basename $SHORT_MODEL_PATH)
fi

OUTPUT_DIR=${OUTPUT_DIR:-"runs/eval/$MODEL_NAME/textvqa"}

NPROC_PER_NODE=${NPROC_PER_NODE:-$(nvidia-smi -L | wc -l)}
GENERATION_CONFIG='{"max_new_tokens": 128}'

torchrun --nproc-per-node=$NPROC_PER_NODE \
    llava/eval/textvqa.py \
    --model-path $MODEL_PATH \
    --conv-mode $CONV_MODE \
    --max-tiles $MAX_TILES \
    --generation-config "$GENERATION_CONFIG" \
    --output-dir $OUTPUT_DIR
