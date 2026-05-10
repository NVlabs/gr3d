#!/bin/bash
MODEL_PATH=$1
CKPT=$2
CONV_MODE=auto
if [ "$#" -ge 3 ]; then
    CONV_MODE="$3"
fi

gpu_list="${CUDA_VISIBLE_DEVICES:-0}"
IFS=',' read -ra GPULIST <<< "$gpu_list"

CHUNKS=${#GPULIST[@]}

# CUDA_VISIBLE_DEVICES=0 python -m llava.eval.model_sqa3d \
#     --model-path $MODEL_PATH \
#     --question-file /lustre/fsw/portfolios/nvr/projects/nvr_lpr_compgenai/users/yangf/project/SpatialAgent/data/SVILA-3D-Data/processed/sqa3d_val_llava_style.json \
#     --video-folder /lustre/fsw/portfolios/nvr/projects/nvr_lpr_compgenai/users/yangf/project/SpatialAgent/data/SVILA-3D-Data/ \
#     --answers-file ./runs/eval/$CKPT/scannet/sqa3d/answers/0_1.jsonl \
#     --num-chunks 1 \
#     --chunk-idx 0 \
#     --conv-mode $CONV_MODE


for IDX in $(seq 0 $((CHUNKS-1))); do
    CUDA_VISIBLE_DEVICES=${GPULIST[$IDX]} python -m llava.eval.model_sqa3d \
        --model-path $MODEL_PATH \
        --question-file /lustre/fsw/portfolios/nvr/users/anchiehc/project/SpatialAgents/data/SVILA-3D-Data/processed/sqa3d_test_llava_style.json \
        --video-folder /lustre/fsw/portfolios/nvr/users/anchiehc/project/SpatialAgents/data/SVILA-3D-Data/ \
        --answers-file ./runs/eval/$CKPT/scannet/sqa3d/answers/${CHUNKS}_${IDX}.jsonl \
        --num-chunks $CHUNKS \
        --chunk-idx $IDX \
        --conv-mode $CONV_MODE &
done

wait

output_file=./runs/eval/$CKPT/scannet/sqa3d/answers/merge.jsonl
result_file=./runs/eval/$CKPT/scannet/sqa3d/metrics.txt

# Clear out the output file if it exists.
> "$output_file"


# Loop through the indices and concatenate each file.
for IDX in $(seq 0 $((CHUNKS-1))); do
    cat ./runs/eval/$CKPT/scannet/sqa3d/answers/${CHUNKS}_${IDX}.jsonl >> "$output_file"
done

python llava/eval/eval_sqa3d.py --input-file $output_file --output-file $result_file