#!/bin/bash

cd /lustre/fs12/portfolios/nvr/projects/nvr_lpr_nvgptvision/users/anchiehc/project/SpatialAgents/RVILA

. /lustre/fsw/portfolios/nvr/users/anchiehc/software/miniconda3/etc/profile.d/conda.sh
conda activate qwen3
which python

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

for i in {0..7}; do
    PORT=$((8000 + $i))
    CUDA_VISIBLE_DEVICES=$i vllm serve Qwen/Qwen3-VL-32B-Instruct --port $PORT --max-model-len 4096 --served-model-name qwen3vl --async-scheduling --dtype bfloat16 &
done

# wait
# --media-io-kwargs '{"image": {"min_pixels": 1048576}}'

conda activate rvila
vila-eval --model-path qwen3vl32b --conv-mode auto --tasks qwen3vl_ARKitScenes@all@gt -n 8