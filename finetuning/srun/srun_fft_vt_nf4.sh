TASK=$1
EPOCH=$2
LLM_LR=$3
VT_LR=$4
suffix=$5
MODEL_BASE=$6
CONV_MODE=$7



export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

CKPT=s3-${TASK}_ft_vt_${LLM_LR}_nf4_${EPOCH}epoch_${suffix}
MODEL_PATH=/lustre/fsw/portfolios/nvr/users/${USER}/checkpoints/${CKPT}
TOTAL_RUNS=2
rm -rf ${MODEL_PATH}

for i in $(seq 1 $TOTAL_RUNS); do
    srun -A nvr_elm_llm -p interactive,interactive_singlenode \
    -J nvr_elm_llm-eft:lora/lora -t 04:00:00 -N 1 --gpus-per-node 8 --exclusive \
    bash ./finetuning/train/nosp_lora_nf4.sh ${TASK} ${EPOCH} ${LLM_LR} ${VT_LR} ${MODEL_BASE} ${CONV_MODE} --vt ft --llm freeze --output_dir ${MODEL_PATH}
done

TOTAL_EVAL_RUNS=1
MODEL_BASE_NAME=$(basename $MODEL_BASE)
TASK="${TASK%%_*}"
OUT=./srun_out/${MODEL_BASE_NAME}/${TASK}/${CKPT}
mkdir -p ${OUT}

LLMS_TASKS=("ai2d" "chartqa" "docvqa" "scienceqa")
> ${OUT}/${TASK}.log
if [ -d "${MODEL_BASE}/model" ]; then
    MODEL_BASE="${MODEL_BASE}/model"
fi

if [[ " ${LLMS_TASKS[@]} " =~ " ${TASK} " ]]; then
    SCRIPT=./finetuning/eval/lmms_lora.sh
    ARGS="${TASK} ${MODEL_PATH} ${MODEL_BASE} ${CONV_MODE}"
else
    SCRIPT=./finetuning/eval/${TASK}_lora.sh
    ARGS="${MODEL_PATH} ${MODEL_BASE} ${CONV_MODE}"
fi

for i in $(seq 1 $TOTAL_EVAL_RUNS); do
    srun -A nvr_elm_llm -p interactive,interactive_singlenode,grizzly,polar,polar4 \
    -J nvr_elm_llm-eft:lora/lora -t 04:00:00 -N 1 --gpus-per-node 8 --exclusive \
    -o ${OUT}/${TASK}.log \
    bash ${SCRIPT} ${ARGS} &
done

wait
