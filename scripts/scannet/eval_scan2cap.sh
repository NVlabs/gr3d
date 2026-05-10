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
OUTPUT_DIR=${OUTPUT_DIR:-"runs/eval/$MODEL_NAME/scan2cap"}
GENERATION_CONFIG='{"max_new_tokens": 32, "temperature": 0}'

# torchrun --nproc-per-node=$NPROC_PER_NODE llava/eval/model_scan2cap.py \
#     --model-path $MODEL_PATH \
#     --question-file /lustre/fsw/portfolios/nvr/users/anchiehc/project/SpatialAgents/data/SVILA-3D-Data/processed/scan2cap_val_llava_style.json \
#     --video-folder /lustre/fsw/portfolios/nvr/users/anchiehc/project/SpatialAgents/data/SVILA-3D-Data \
#     --output-dir ./runs/eval/$CKPT/scannet/scan2cap/ \
#     --conv-mode $CONV_MODE \
#     --generation-config "$GENERATION_CONFIG" \
#     --output-dir $OUTPUT_DIR


# for IDX in $(seq 0 $((CHUNKS-1))); do
#     CUDA_VISIBLE_DEVICES=${GPULIST[$IDX]} python -m llava.eval.model_scan2cap \
#         --model-path $MODEL_PATH \
#         --question-file /lustre/fsw/portfolios/nvr/users/anchiehc/project/SpatialAgents/data/SVILA-3D-Data/processed/scan2cap_val_llava_style.json \
#         --video-folder /lustre/fsw/portfolios/nvr/users/anchiehc/project/SpatialAgents/data/SVILA-3D-Data/ \
#         --answers-file ./runs/eval/$CKPT/scannet/scan2cap_mask/answers/${CHUNKS}_${IDX}.jsonl \
#         --num-chunks $CHUNKS \
#         --chunk-idx $IDX \
#         --conv-mode $CONV_MODE &
# done


python llava/eval/eval_scan2cap.py \
    --input-file ./runs/eval/$MODEL_NAME/scan2cap/scan2cap_output.json \
    --output-file ./runs/eval/$MODEL_NAME/scan2cap/metrics.txt