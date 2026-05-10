#!/bin/bash
TASK=$1
shift
EPOCH=$1
shift
LLM_LR=$1
shift
VT_LR=$1
shift
BASE=$1
shift
VERSION=$1
shift
rank=16
# check if model dir is under $BASE, if yes, set BASE to $BASE/model
if [ -d "${BASE}/model" ]; then
    BASE="${BASE}/model"
fi
CONV_MODE=$1
shift
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --vt) vt_mode="$2"; shift ;;
        --llm) llm_mode="$2"; shift ;;
        --output_dir) output_dir="$2"; shift ;;
        --rank) rank="$2"; shift ;;
        *) BASE=$1 ;;
    esac
    shift
done

master_addr=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_ADDR=$master_addr
echo "MASTER_ADDR="$MASTER_ADDR

n_node=$SLURM_JOB_NUM_NODES
bs=$((128 / n_node / 8 / 2))
#bs=$((16))
echo "number of nodes:" $n_node
echo "per device batch size:" $bs
echo "node rank:" $SLURM_PROCID

echo "LLM Learning Rate"
echo $LLM_LR
echo "Vision Encoder Learning Rate"
echo $VT_LR

echo $TASK
echo $EPOCH
echo "vt mode"
echo $vt_mode
echo "llm mode"
echo $llm_mode

# Check for valid modes
valid_modes=("freeze" "ft" "lora")
if [[ ! " ${valid_modes[@]} " =~ " ${vt_mode} " ]]; then
    echo "Invalid vt mode: $vt_mode. Valid options are: ${valid_modes[*]}"
    exit 1
fi
if [[ ! " ${valid_modes[@]} " =~ " ${llm_mode} " ]]; then
    echo "Invalid llm mode: $llm_mode. Valid options are: ${valid_modes[*]}"
    exit 1
fi

# Set configurations based on vt_mode
tune_vision_tower="False"
lora_vt="False"
if [[ "$vt_mode" == "lora" ]]; then
    lora_vt="True"
    tune_vision_tower="True"
elif [[ "$vt_mode" == "ft" ]]; then
    tune_vision_tower="True"
elif [[ "$vt_mode" == "freeze" ]]; then
    tune_vision_tower="False"
fi

# Set configurations based on llm_mode
tune_language_model="False"
lora_llm="False"
if [[ "$llm_mode" == "lora" ]]; then
    lora_llm="True"
    tune_language_model="True"
elif [[ "$llm_mode" == "ft" ]]; then
    tune_language_model="True"
elif [[ "$llm_mode" == "freeze" ]]; then
    tune_language_model="False"
fi

# Add --lora_enable if any module uses lora
lora_enable=""
if [[ "$lora_vt" == "True" ]] || [[ "$lora_llm" == "True" ]]; then
    lora_enable="--lora_enable"
fi

# --lora_x apply lora on x, if not --lora_x, --tune_x enable ft for x

if [[ "$VERSION" == "standard" ]]; then
    image_aspect_ratio=dynamic_s2
    mm_projector=mlp_downsample
elif [[ "$VERSION" == "lite" ]]; then
    image_aspect_ratio=dynamic
    mm_projector=mlp_downsample_3x3_fix
elif [[ "$VERSION" == "video" ]]; then
    image_aspect_ratio=resize
    mm_projector=mlp_downsample_2x2_fix
fi


torchrun --nnodes=$n_node --nproc_per_node=8 --master_port=25001 \
    --master_addr $MASTER_ADDR --node_rank=$SLURM_PROCID \
    llava/train/train_mem.py \
    $lora_enable \
    --lora_llm $lora_llm \
    --lora_vt $lora_vt \
    --lora_r $rank \
    --deepspeed ./scripts/zero3.json \
    --model_name_or_path  ${BASE}\
    --version ${CONV_MODE} \
    --data_mixture ${TASK} \
    --vision_tower Efficient-Large-Model/paligemma-siglip-so400m-patch14-448 \
    --mm_vision_select_feature cls_patch \
    --mm_projector $mm_projector \
    --tune_vision_tower $tune_vision_tower \
    --tune_mm_projector True \
    --tune_language_model $tune_language_model \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --image_aspect_ratio $image_aspect_ratio \
    --group_by_modality_length True \
    --bf16 True \
    --output_dir $output_dir\
    --num_train_epochs ${EPOCH} \
    --per_device_train_batch_size $bs \
    --per_device_eval_batch_size $bs \
    --gradient_accumulation_steps 2 \
    --save_strategy "steps" \
    --save_steps 100 \
    --save_total_limit 1 \
    --learning_rate ${LLM_LR} \
    --vision_tower_lr ${VT_LR} \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --model_max_length 4096 \
    --gradient_checkpointing True \
    --dataloader_num_workers 16 \
    --lazy_preprocess True \
    --vflan_no_system_prompt True \
    --report_to wandb \
    # --do_eval True \
    # --evaluation_strategy "steps" \
    # --eval_steps 100 \
