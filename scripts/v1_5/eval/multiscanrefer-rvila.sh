#!/bin/bash
CKPT_SINGLE=$1
CKPT_MULTI=$2

MODEL_PATH_SINGLE=${CKPT_SINGLE}
MODEL_PATH_MULTI=${CKPT_MULTI}
echo $MODEL_PATH_SINGLE
echo $MODEL_PATH_MULTI
MODEL_NAME=$(basename $MODEL_PATH_MULTI)

CONV_MODE=auto
if [ "$#" -ge 3 ]; then
    CONV_MODE="$3"
fi

export VILA_DATASETS="cs-oci-ord"

NPROC_PER_NODE=${NPROC_PER_NODE:-$(nvidia-smi -L | wc -l)}
OUTPUT_DIR=${OUTPUT_DIR:-"runs/eval/$MODEL_NAME/multiscanrefer-rvila"}
GENERATION_CONFIG='{"max_new_tokens": 128, "temperature": 0}'

torchrun --nproc-per-node=$NPROC_PER_NODE \
    llava/eval/model_multiscanrefer_rvila.py \
    --model-path-single $MODEL_PATH_SINGLE \
    --model-path-multi $MODEL_PATH_MULTI \
    --conv-mode $CONV_MODE \
    --generation-config "$GENERATION_CONFIG" \
    --output-dir $OUTPUT_DIR