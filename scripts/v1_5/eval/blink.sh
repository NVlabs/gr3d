#!/bin/bash
SPLIT=$1
CKPT=$2

MODEL_PATH=${CKPT}
MODEL_NAME=$(basename $MODEL_PATH)
echo $MODEL_PATH
CONV_MODE=auto
if [ "$#" -ge 3 ]; then
    CONV_MODE="$3"
fi

export VILA_DATASETS="cs-oci-ord"

NPROC_PER_NODE=${NPROC_PER_NODE:-$(nvidia-smi -L | wc -l)}
OUTPUT_DIR=${OUTPUT_DIR:-"runs/eval/$MODEL_NAME/blink"}
GENERATION_CONFIG='{"max_new_tokens": 1024, "temperature": 0}'

torchrun --nproc-per-node=$NPROC_PER_NODE \
    llava/eval/model_blink.py \
    --model-path $MODEL_PATH \
    --conv-mode $CONV_MODE \
    --generation-config "$GENERATION_CONFIG" \
    --output-dir $OUTPUT_DIR \
    --split $SPLIT \
    --answer-file /lustre/fsw/portfolios/nvr/projects/nvr_lpr_compgenai/users/yangf/project/SpatialAgent/data/BLINK/val_answers.json \
    --image-dir /lustre/fsw/portfolios/nvr/projects/nvr_lpr_compgenai/users/yangf/project/SpatialAgent/data/BLINK/images