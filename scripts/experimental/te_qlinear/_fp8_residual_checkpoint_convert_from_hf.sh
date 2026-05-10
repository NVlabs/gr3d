#/bin/bash
set -e

export HF_MODEL_NAME="Efficient-Large-Model/qwen2-vl-7b-instruct-pretrain"

CACHE_DIR=$(python -c "
from huggingface_hub import snapshot_download
print(snapshot_download('$HF_MODEL_NAME'))
")
# huggingface-cli download $HF_MODEL_NAME

export MODEL_NAME="${CACHE_DIR}/llm"
export SAVE_DIR="${CACHE_DIR}/fp8_llm"

python -m llava.model.language_model.fp8_qwen2_convert_from_hf \
    --model_name $MODEL_NAME \
    --save_path $SAVE_DIR \
    --quantize_model true \
    --fabit E4M3 \
    --fwbit E4M3 \
    --fobit E4M3 \
    --bwbit E5M2 \
    --babit E5M2 \
    --bobit E5M2 \
    --group_size 16
