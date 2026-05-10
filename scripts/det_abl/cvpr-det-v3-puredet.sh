#!/bin/bash

cd /lustre/fs12/portfolios/nvr/projects/nvr_lpr_nvgptvision/users/anchiehc/project/SpatialAgents/RVILA

. /lustre/fsw/portfolios/nvr/users/anchiehc/software/miniconda3/etc/profile.d/conda.sh
conda activate rvila
which python

vila-eval --model-path qwen3vl32b --conv-mode auto --tasks ovmono3d_SUNRGBD@all@gt, -n 8