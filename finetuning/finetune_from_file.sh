JOB_LIST=$1


log_dir="./srun_logs"

#conda init
source ~/.bashrc
conda activate vilaft
#which python
#export HF_HOME="$HOME/hf_cache"
export WANDB_WATCH=gradients
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

while IFS=, read -r task model_base peft_mode vt_lr llm_lr conv_mode group_suffix;
do
    model_name="${model_base%/*}"
    OUT=${log_dir}/${task}/${model_name}/sheet_ablations
    mkdir -p $OUT

    echo "task: $task, model name: $model_name, model base: $model_base, peft_mode: $peft_mode, vt_lr: $vt_lr, llm_lr: $llm_lr, conv_mode: $conv_mode, suffix: $group_suffix"
    if [[ $peft_mode == "F/LORA" ]]; then
        bash ./finetuning/srun/srun_lora_llm.sh ${task} 1 ${llm_lr} ${vt_lr} ${group_suffix} ${model_base} ${conv_mode} > ${OUT}/${task}_lora_llm_${llm_lr}_${group_suffix}.log 2>&1 &
    fi
    if [[ $peft_mode == "FT/F" ]]; then
        bash ./finetuning/srun/srun_fft_vt.sh ${task} 1 ${llm_lr} ${vt_lr} ${group_suffix} ${model_base} ${conv_mode} > ${OUT}/${task}_ft_vt_${vt_lr}_${group_suffix}.log 2>&1 &
    fi
    if [[ $peft_mode == "LN/F" ]]; then
        bash ./finetuning/srun/srun_ln_vt.sh ${task} 1 ${llm_lr} ${vt_lr} ${group_suffix} ${model_base} ${conv_mode} > ${OUT}/${task}_ln_vt_${vt_lr}_${group_suffix}.log 2>&1 &
    fi
    if [[ $peft_mode == "F/QLORA" ]]; then

        bash ./finetuning/srun/srun_lora_llm_nf4.sh ${task} 1 ${llm_lr} ${vt_lr} ${group_suffix} ${model_base} ${conv_mode} > ${OUT}/${task}_lora_llm_${llm_lr}_nf4_${group_suffix}.log 2>&1 &
    fi
    if [[ $peft_mode == "LORA/LORA" ]]; then
        bash ./finetuning/srun/srun_lora_vt_llm_grouped.sh ${task} 1 ${llm_lr} ${vt_lr} ${group_suffix} ${model_base} ${conv_mode} > ${OUT}/${task}_lora_vt_${vt_lr}_llm_${llm_lr}_${group_suffix}.log 2>&1 &
    fi
    if [[ $peft_mode == "LORA/QLORA" ]]; then
        bash ./finetuning/srun/srun_lora_vt_llm_grouped_nf4.sh ${task} 1 ${llm_lr} ${vt_lr} ${group_suffix} ${model_base} ${conv_mode} > ${OUT}/${task}_lora_vt_${vt_lr}_llm_${llm_lr}_nf4_${group_suffix}.log 2>&1
    fi
    if [[ $peft_mode == "FT/LORA" ]]; then
        bash ./finetuning/srun/srun_fft_vt_lora_llm_grouped.sh ${task} 1 ${llm_lr} ${vt_lr} ${group_suffix} ${model_base} ${conv_mode} > ${OUT}/${task}_ft_vt_${vt_lr}_lora_llm_${llm_lr}_${group_suffix}.log 2>&1 &
    fi
    if [[ $peft_mode == "LN/LORA" ]]; then
        bash ./finetuning/srun/srun_ln_vt_lora_llm_grouped.sh ${task} 1 ${llm_lr} ${vt_lr} ${group_suffix} ${model_base} ${conv_mode} > ${OUT}/${task}_ln_vt_${vt_lr}_lora_llm_${llm_lr}_${group_suffix}.log 2>&1 &
    fi
    if [[ $peft_mode == "LN/QLORA" ]]; then
        bash ./finetuning/srun/srun_ln_vt_lora_llm_grouped_nf4.sh ${task} 1 ${llm_lr} ${vt_lr} ${group_suffix} ${model_base} ${conv_mode} > ${OUT}/${task}_ln_vt_${vt_lr}_lora_llm_${llm_lr}_nf4_${group_suffix}.log 2>&1 &
    fi
    if [[ $peft_mode == "FT/FT" ]]; then
        bash ./finetuning/srun/srun_fft_grouped.sh ${task} 1 ${llm_lr} ${vt_lr} ${group_suffix} ${model_base} ${conv_mode} > ${OUT}/${task}_ft_vt_${vt_lr}_ft_llm_${llm_lr}_${group_suffix}.log 2>&1 &
    fi
done < "$JOB_LIST"
