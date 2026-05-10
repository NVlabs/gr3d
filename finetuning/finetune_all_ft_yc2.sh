MODEL_BASE="Efficient-Large-Model/NVILA-Lite-8B"
if [ "$#" -ge 1 ]; then
    MODEL_BASE="$1"
    shift
fi

MODEL_NAME=$(basename $MODEL_BASE)


CONV_MODE="auto"
if [ "$#" -ge 1 ]; then
    CONV_MODE="$1"
    shift
fi

#source $HOME/miniconda3/bin/activate
#conda init
source ~/.bashrc
conda activate vilaft
#which python
#export HF_HOME="$HOME/hf_cache"
export WANDB_WATCH=gradients
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True


#TASKS=("ai2d" "chartqa_large" "docvqa" "scienceqa_fix" "alfred" "tallyqa" "pmcvqa" "pathvqa" "nuscenes" "widgetcap" "aitz"))
TASKS=("youcook2-ft")
log_dir="./srun_logs"

VT_LRS=(1e-5)
LLM_LRS=(1e-5)

GROUP_SUFFIX=video_rerun_v2

for TASK in "${TASKS[@]}"; do
    OUT=${log_dir}/${TASK}/${MODEL_NAME}/paper_run
    mkdir -p $OUT
    for VT_LR in "${VT_LRS[@]}"; do
        for LLM_LR in "${LLM_LRS[@]}"; do
            echo "Computing: LLM LR: ${LLM_LR} and VT LR: ${VT_LR}"
            echo ""
            echo "    Running F/LORA"
            bash ./finetuning/srun/srun_lora_llm.sh ${TASK} 1 ${LLM_LR} ${VT_LR} ${GROUP_SUFFIX} ${MODEL_BASE} ${CONV_MODE} > ${OUT}/${TASK}_lora_llm_${LLM_LR}_${GROUP_SUFFIX}.log 2>&1 &
            #echo "    Running FT/F"
            #bash ./finetuning/srun/srun_fft_vt.sh ${TASK} 1 ${LLM_LR} ${VT_LR} ${GROUP_SUFFIX} ${MODEL_BASE} ${CONV_MODE} > ${OUT}/${TASK}_ft_vt_${VT_LR}_${GROUP_SUFFIX}.log 2>&1 &
            #echo "    Running LN/F"
            #bash ./finetuning/srun/srun_ln_vt.sh ${TASK} 1 ${LLM_LR} ${VT_LR} ${GROUP_SUFFIX} ${MODEL_BASE} ${CONV_MODE} > ${OUT}/${TASK}_ln_vt_${VT_LR}_${GROUP_SUFFIX}.log 2>&1 &
            #echo "    Running F/QLORA"
            #bash ./finetuning/srun/srun_lora_llm_nf4.sh ${TASK} 1 ${LLM_LR} ${VT_LR} ${GROUP_SUFFIX} ${MODEL_BASE} ${CONV_MODE} > ${OUT}/${TASK}_lora_llm_${LLM_LR}_nf4_${GROUP_SUFFIX}.log 2>&1 &
            #echo "    Running LORA/QLORA"
            #bash ./finetuning/srun/srun_lora_vt_llm_grouped_nf4.sh ${TASK} 1 ${LLM_LR} ${VT_LR} ${GROUP_SUFFIX} ${MODEL_BASE} ${CONV_MODE} > ${OUT}/${TASK}_lora_vt_${VT_LR}_llm_${LLM_LR}_nf4_${GROUP_SUFFIX}.log 2>&1 &
            #echo "    Running LORA/LORA"
            #bash ./finetuning/srun/srun_lora_vt_llm_grouped.sh ${TASK} 1 ${LLM_LR} ${VT_LR} ${GROUP_SUFFIX} ${MODEL_BASE} ${CONV_MODE} > ${OUT}/${TASK}_lora_vt_${VT_LR}_llm_${LLM_LR}_${GROUP_SUFFIX}.log 2>&1 &
            #echo "    Running LN/QLORA"
            #bash ./finetuning/srun/srun_ln_vt_lora_llm_grouped_nf4.sh ${TASK} 1 ${LLM_LR} ${VT_LR} ${GROUP_SUFFIX} ${MODEL_BASE} ${CONV_MODE} > ${OUT}/${TASK}_ln_vt_${VT_LR}_lora_llm_${LLM_LR}_nf4_${GROUP_SUFFIX}.log 2>&1 &
            #echo "    Running LN/LORA"
            #bash ./finetuning/srun/srun_ln_vt_lora_llm_grouped.sh ${TASK} 1 ${LLM_LR} ${VT_LR} ${GROUP_SUFFIX} ${MODEL_BASE} ${CONV_MODE} > ${OUT}/${TASK}_ln_vt_${VT_LR}_lora_llm_${LLM_LR}_${GROUP_SUFFIX}.log 2>&1 &
            #echo "    Running FT/LORA"
            #bash ./finetuning/srun/srun_fft_vt_lora_llm_grouped.sh ${TASK} 1 ${LLM_LR} ${VT_LR} ${GROUP_SUFFIX} ${MODEL_BASE} ${CONV_MODE} > ${OUT}/${TASK}_ft_vt_${VT_LR}_lora_llm_${LLM_LR}_${GROUP_SUFFIX}.log 2>&1 &
            #echo "    Running FT/FT"
            #bash ./finetuning/srun/srun_fft_grouped.sh ${TASK} 1 ${LLM_LR} ${VT_LR} ${GROUP_SUFFIX} ${MODEL_BASE} ${CONV_MODE} > ${OUT}/${TASK}_ft_vt_${VT_LR}_ft_llm_${LLM_LR}_${GROUP_SUFFIX}.log 2>&1 &
        done
    done
done
