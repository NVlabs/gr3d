#!/bin/bash
MODEL_PATH=$1
CKPT=$2
CONV_MODE=auto
if [ "$#" -ge 3 ]; then
    CONV_MODE="$3"
fi

bash scripts/scannet/eval_scanqa.sh $1 $2 auto
bash scripts/scannet/eval_scan2cap.sh $1 $2 auto
bash scripts/scannet/eval_sqa3d.sh $1 $2 auto
# bash scripts/spatial_benchmarks/scannet/eval_embodied_region.sh $1 $2 auto
# bash scripts/spatial_benchmarks/scannet/eval_embodied_vg.sh $1 $2 auto
# bash scripts/spatial_benchmarks/scannet/eval_vsibench.sh $1 $2 auto