#!/bin/bash
CKPT=$1

MODEL_PATH=${CKPT}
MODEL_NAME=$(basename $MODEL_PATH)
echo $MODEL_PATH
CONV_MODE=auto
if [ "$#" -ge 2 ]; then
    CONV_MODE="$2"
fi

NPROC_PER_NODE=${NPROC_PER_NODE:-$(nvidia-smi -L | wc -l)}
OUTPUT_DIR=${OUTPUT_DIR:-"runs/eval/$MODEL_NAME/vsibench"}
GENERATION_CONFIG='{"max_new_tokens": 32, "temperature": 0}'

torchrun --nproc-per-node=$NPROC_PER_NODE llava/eval/model_vsibench.py \
    --model-path $MODEL_PATH \
    --video-folder /lustre/fsw/portfolios/nvr/users/anchiehc/project/SpatialAgents/data/SVILA-3D-Data \
    --answers-file ./runs/eval/$CKPT/scannet/vsibench/answers/0_1.jsonl \
    --conv-mode $CONV_MODE \
    --generation-config "$GENERATION_CONFIG" \
    --output-dir $OUTPUT_DIR

