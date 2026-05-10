TASK=$1
LLMS_TASKS=("ai2d" "chartqa" "docvqa" "scienceqa")
# CHECKPOINTS=("Efficient-Large-Model/Llama-3-VILA1.5-8B-fix")
CHECKPOINTS=("/home/jasonlu/workspace/VILA-Internal/runs/train/qwen2-vl-7b-dynamic-pretrain_sft-20240908141045")
# CHECKPOINTS=("/home/jasonlu/workspace/latest/VILA-Internal/runs/train/qwen2-7b-448-ft-sft-20241021125306")
for checkpoint in "${CHECKPOINTS[@]}"; do
    CHECKPOINT_SAFE=$(basename $checkpoint)
    OUT=./srun_out/${CHECKPOINT_SAFE}
    mkdir -p ${OUT}

    if [[ " ${LLMS_TASKS[@]} " =~ " ${TASK} " ]]; then
        # If TASK is in LLMS_TASKS, choose between lmms.sh and lmms_lora.sh
        if [[ $checkpoint == *"lora"* ]]; then
            SCRIPT=./finetuning/eval/lmms_lora.sh
        else
            SCRIPT=./finetuning/eval/lmms.sh
        fi
        ARGS="${TASK} ${checkpoint}"
    else
        # Default behavior for other tasks
        if [[ $checkpoint == *"lora"* ]]; then
            SCRIPT=./finetuning/eval/${TASK}_lora.sh
        else
            SCRIPT=./finetuning/eval/${TASK}.sh
        fi
        ARGS="${checkpoint}"
    fi

    > ${OUT}/${TASK}.log
    srun -A $VILA_SLURM_ACCOUNT -p interactive,$VILA_SLURM_PARTITION \
    -J $VILA_SLURM_ACCOUNT-eft:lora/lora -t 04:00:00 -N 1 --gpus-per-node 8 --exclusive \
    -o ${OUT}/${TASK}.log \
    bash $SCRIPT $ARGS &
done
