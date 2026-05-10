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
OUTPUT_DIR=${OUTPUT_DIR:-"runs/eval/$MODEL_NAME/scanqa"}
GENERATION_CONFIG='{"max_new_tokens": 32, "temperature": 0}'

# torchrun --nproc-per-node=$NPROC_PER_NODE llava/eval/model_scanqa_2.py \
#     --model-path $MODEL_PATH \
#     --question-file /lustre/fsw/portfolios/nvr/users/anchiehc/project/SpatialAgents/data/SVILA-3D-Data/processed/scanqa_val_llava_style.json \
#     --video-folder /lustre/fsw/portfolios/nvr/users/anchiehc/project/SpatialAgents/data/SVILA-3D-Data \
#     --output-dir ./runs/eval/$CKPT/scannet/scanqa/ \
#     --conv-mode $CONV_MODE \
#     --generation-config "$GENERATION_CONFIG" \
#     --output-dir $OUTPUT_DIR

python llava/eval/eval_scanqa.py \
    --annotation-file /lustre/fsw/portfolios/nvr/users/anchiehc/project/SpatialAgents/data/SVILA-3D-Data/processed/scanqa_val_llava_style.json \
    --input-file ./runs/eval/$MODEL_NAME/scanqa/scanqa_output.json \
    --output-file ./runs/eval/$MODEL_NAME/scanqa/metrics.txt