#!/bin/bash
CKPT=$1

MODEL_PATH=${CKPT}
MODEL_NAME=$(basename $MODEL_PATH)
echo $MODEL_PATH
CONV_MODE=auto
if [ "$#" -ge 2 ]; then
    CONV_MODE="$2"
fi

export VILA_DATASETS="cs-oci-ord"

NPROC_PER_NODE=${NPROC_PER_NODE:-$(nvidia-smi -L | wc -l)}
OUTPUT_DIR=${OUTPUT_DIR:-"runs/eval/$MODEL_NAME/sat"}
GENERATION_CONFIG='{"max_new_tokens": 32, "temperature": 0}'
QUESTION_FILE="/lustre/fsw/portfolios/nvr/users/anchiehc/project/SpatialAgents/benchmarks/cvbench/annotations.json"
IMAGE_DIR="/lustre/fsw/portfolios/nvr/users/anchiehc/project/SpatialAgents/benchmarks/cvbench/images"

torchrun --nproc-per-node=$NPROC_PER_NODE \
    llava/eval/model_cvbench.py \
    --model-path $MODEL_PATH \
    --conv-mode $CONV_MODE \
    --generation-config "$GENERATION_CONFIG" \
    --output-dir $OUTPUT_DIR \
    --question-file $QUESTION_FILE \
    --image-dir $IMAGE_DIR