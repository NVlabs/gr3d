MODEL_BASE="Efficient-Large-Model/NVILA-Lite-8B"
if [ "$#" -ge 2 ]; then
    MODEL_BASE="$1"
    shift
    VERSION="$1"
    shift
fi


MODEL_NAME=$(basename $MODEL_BASE)


CONV_MODE="auto"
if [ "$#" -ge 1 ]; then
    CONV_MODE="$1"
    shift
fi

source ~/.bashrc
conda activate vilaft

export WANDB_WATCH=gradients
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True


#TASKS=("ai2d" "chartqa_large" "docvqa" "scienceqa_fix" "alfred" "tallyqa" "pmcvqa" "pathvqa" "nuscenes" "widgetcap" "aitz"))
TASK="lmms-youcook2_val-8"
log_dir="./srun_logs"

VT_LR=1e-4
LLM_LR=1e-5
RANKS=16

echo "Running Finetuning on Model Base: ${MODEL_BASE}"
echo "Nvila Variant: ${VERSION}"

GROUP_SUFFIX=ft_lora_v5

ft_ft="s3-${TASK}_fft_vt_${VT_LR}_llm_${LLM_LR}_${EPOCH}epoch_${VERSION}_${suffix}"
ft_lora="s3-${TASK}_fft_vt_${VT_LR}_lora_llm_${LLM_LR}_${EPOCH}epoch_rank_${RANK}_${VERSION}_${suffix}"
ft_f="s3-${TASK}_ft_vt_${VT_LR}_${EPOCH}epoch_${VERSION}_${suffix}"
ln_f="s3-${TASK}_ln_vt_${VT_LR}_${EPOCH}epoch_${VERSION}_${suffix}"
ln_lora="s3-${TASK}_ln_vt_${VT_LR}_lora_llm_${LLM_LR}_${EPOCH}epoch_rank_${RANK}_${VERSION}_${suffix}"
ln_qlora="s3-${TASK}_ln_vt_${VT_LR}_lora_llm_nf4_${LLM_LR}_${EPOCH}epoch_rank_${RANK}_${VERSION}_${suffix}"
lora_lora="s3-${TASK}_lora_vt_${VT_LR}_llm_${LLM_LR}_${EPOCH}epoch_rank_${RANK}_${VERSION}_${suffix}"
lora_qlora="s3-${TASK}_lora_vt_${VT_LR}_llm_nf4_${LLM_LR}_${EPOCH}epoch_rank_${RANK}_${VERSION}_${suffix}"
f_lora="s3-${TASK}_lora_llm_${LLM_LR}_${EPOCH}epoch_rank_${RANK}_${VERSION}_${suffix}"
f_qlora="s3-${TASK}_lora_llm_nf4_${LLM_LR}_${EPOCH}epoch_rank_${RANK}_${VERSION}_${suffix}"

eval_folder = "./runs/eval/"
