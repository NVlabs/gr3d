TASK=$1
EPOCH=$2
LLM_LR=$3
VT_LR=$4
suffix=$5
MODEL_BASE=$6
VERSION=$7
CONV_MODE=$8



CKPT=s3-${TASK}_ln_vt_${VT_LR}_${EPOCH}epoch_${VERSION}_${suffix}
MODEL_PATH=${HOME}/checkpoints/${CKPT}
TOTAL_RUNS=2
rm -rf ${MODEL_PATH}

for i in $(seq 1 $TOTAL_RUNS); do
   vila-run \
    -J peft_ln_f_${CKPT} \
    bash ./finetuning/train/ln_nosp_lora_grouped_lr.sh ${TASK} ${EPOCH} ${LLM_LR} ${VT_LR} ${MODEL_BASE} ${VERSION} ${CONV_MODE} --vt ft --llm freeze --output_dir ${MODEL_PATH}
done

TOTAL_EVAL_RUNS=1
MODEL_BASE_NAME=$(basename $MODEL_BASE)
TASK="${TASK%%_*}"
OUT=./srun_out/${MODEL_BASE_NAME}/${TASK}/${CKPT}

mkdir -p ${OUT}
> ${OUT}/${TASK}.log

for i in $(seq 1 $TOTAL_EVAL_RUNS); do
    vila-eval \
    --model-path $MODEL_PATH \
    --conv-mode auto \
    -ti $TASK

done

wait
