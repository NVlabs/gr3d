TASK=$1
EPOCH=$2
LR=$3
suffix=$4
MODEL_BASE=$5
CONV_MODE=$6

CKPT=s3-${TASK}_fft_${LR}_${EPOCH}epoch_${suffix}
MODEL_PATH=/lustre/fsw/portfolios/nvr/users/${USER}/checkpoints/${CKPT}
TOTAL_RUNS=2
rm -rf ${MODEL_PATH}

for i in $(seq 1 $TOTAL_RUNS); do
    srun -A nvr_elm_llm -p interactive,interactive_singlenode,grizzly,polar,polar4 \
    -J nvr_elm_llm-eft:lora/lora -t 04:00:00 -N 1 --gpus-per-node 8 --exclusive \
    bash ./finetuning/train/nosp_lora.sh ${TASK} ${EPOCH} ${LR} ${MODEL_BASE} ${CONV_MODE} --vt ft --llm ft --output_dir ${MODEL_PATH}
done

TOTAL_EVAL_RUNS=1
MODEL_BASE_NAME=$(basename $MODEL_BASE)
TASK="${TASK%%_*}"
OUT=./srun_out/${MODEL_BASE_NAME}/${TASK}/${CKPT}
mkdir -p ${OUT}

LLMS_TASKS=("ai2d" "chartqa" "docvqa" "scienceqa")
> ${OUT}/${TASK}.log
if [[ " ${LLMS_TASKS[@]} " =~ " ${TASK} " ]]; then
    SCRIPT=./finetuning/eval/lmms.sh
    ARGS="${TASK} ${MODEL_PATH} ${CONV_MODE}"
else
    SCRIPT=./finetuning/eval/${TASK}.sh
    ARGS="${MODEL_PATH} ${CONV_MODE}"
fi

for i in $(seq 1 $TOTAL_EVAL_RUNS); do
    srun -A nvr_elm_llm -p interactive,interactive_singlenode,grizzly,polar,polar4 \
    -J nvr_elm_llm-eft:lora/lora -t 04:00:00 -N 1 --gpus-per-node 8 --exclusive \
    -o ${OUT}/${TASK}.log \
    bash ${SCRIPT} ${ARGS} &
done

wait
