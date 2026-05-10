#/bin/bash
set -e

# export VILA_SLURM_ACCOUNT=llmservice_nlp_fm
export DATA_MIXTURE=${DATA_MIXTURE:-"sharegpt4v_sft"}

nodes=${1:-"1"}
# fp16, fp8, fp8_memoryefficient
# qwen_fp8, qwen_fp16
BATCHSIZE=${BATCHSIZE:-"12"}
TASK=${TASK:-"fp16"}


# export WANDB_PROJECT="vila-fp8-debug"
export TRITON_HOME=/home/ligengz/.cache/trion
export COAT_BS=$BATCHSIZE
export WANDB_PROJECT="VILA-fp8-dev"

export ngpus=${ngpus:-"8"}
mname=$DATA_MIXTURE-nodes_$nodes-$TASK-bs$COAT_BS
CONV_MODE="auto"

if [ "$nodes" = "1" ] || [ "$nodes" = "2" ]; then
    VILA_SLURM_PARTITION=$VILA_SLURM_PARTITION
fi

export WANDB_MODE=disabled
export SLURM_JOB_GPUS_PER_NODE=$ngpus
export VILA_SLURM_PARTITION=batch
# export VILA_SLURM_PARTITION=batch,hp,large_runs
if [ ! -f runs/bench/$mname/model/config.json ]; then
    vila-run -t 1:00:00 -m bench -J $mname -N $nodes --uuid \
        --gpus-per-node $ngpus --uuid \
        bash scripts/experimental/te_qlinear/sft_${TASK}.sh
fi
exit 0

export WANDB_PROJECT="VILA-fp8-dev-eval"
# pip install lmms-eval==0.2.1
vila-eval \
    --model-path runs/train/$mname/model \
    --model-name $mname \
    --conv-mode $CONV_MODE \
    --tags-include local \
    --report-to wandb

exit 0

VILA_SLURM_PARTITION=$VILA_SLURM_PARTITION,interactive vila-run -m train -J fp8-dev -N 1 bash scripts/experimental/te_qlinear/sft_fp8.sh

for bs in $(seq 32 -2 2); do
    echo $bs
    # TASK=qwen_fp16_nogc BATCHSIZE=$bs bash scripts/experimental/te_qlinear/run.sh
    TASK=qwen_fp16      BATCHSIZE=$bs bash scripts/experimental/te_qlinear/run.sh
    # TASK=qwen_fp8coat   BATCHSIZE=$bs bash scripts/experimental/te_qlinear/run.sh
done

'''
single node
nogc max bs -> 4
fp8coat max bs -> 14
'''

export ngpus=8;

1. vision encoder turn on checkpoiting
2. check video data

TASK=qwen_fp16_nogc  BATCHSIZE=4 bash scripts/experimental/te_qlinear/run.sh 8 &

TASK=qwen_fp8coat    BATCHSIZE=14 bash scripts/experimental/te_qlinear/run.sh 8 &
TASK=qwen_fp8coat    BATCHSIZE=12 bash scripts/experimental/te_qlinear/run.sh 8 &

TASK=qwen_fp16       BATCHSIZE=30 bash scripts/experimental/te_qlinear/run.sh 8 &
TASK=qwen_fp16       BATCHSIZE=28 bash scripts/experimental/te_qlinear/run.sh 8 &

TASK=qwen_fp8        BATCHSIZE=32 bash scripts/experimental/te_qlinear/run.sh 8 &
TASK=qwen_fp8        BATCHSIZE=30 bash scripts/experimental/te_qlinear/run.sh 8 &
TASK=qwen_fp8        BATCHSIZE=28 bash scripts/experimental/te_qlinear/run.sh 8 &
########################################################################################################################
TASK=qwen_fp8        BATCHSIZE=36 bash scripts/experimental/te_qlinear/run.sh 8 &
TASK=qwen_fp16       BATCHSIZE=36 bash scripts/experimental/te_qlinear/run.sh 8 &
TASK=qwen_fp8coat    BATCHSIZE=20 bash scripts/experimental/te_qlinear/run.sh 8 &
TASK=qwen_fp8coat    BATCHSIZE=18 bash scripts/experimental/te_qlinear/run.sh 8 &

TASK=qwen_fp16_nogc  BATCHSIZE=6  bash scripts/experimental/te_qlinear/run.sh 8 &

########################################################################################################################
DATA_MIXTURE=llava-video

DATA_MIXTURE=llava-video-sft TASK=qwen_fp16_nogc  BATCHSIZE=1 bash scripts/experimental/te_qlinear/run.sh 8 &
DATA_MIXTURE=llava-video-sft TASK=qwen_fp8coat    BATCHSIZE=2 bash scripts/experimental/te_qlinear/run.sh 8 &
DATA_MIXTURE=llava-video-sft TASK=qwen_fp16       BATCHSIZE=4 bash scripts/experimental/te_qlinear/run.sh 8 &
DATA_MIXTURE=llava-video-sft TASK=qwen_fp8        BATCHSIZE=4 bash scripts/experimental/te_qlinear/run.sh 8 &
