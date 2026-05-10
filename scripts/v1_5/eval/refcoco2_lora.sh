
#!/bin/bash
CKPT=$1

MODEL_PATH=${CKPT}
MODEL_NAME=$(basename $MODEL_PATH)
echo $MODEL_PATH

MODEL_BASE=Efficient-Large-Model/Llama-3-VILA1.5-8B-fix
if [ "$#" -ge 2 ]; then
    MODEL_BASE="$2"
fi

CONV_MODE=llama_3   # Convolution mode
if [ "$#" -ge 2 ]; then
    CONV_MODE="$2"
fi

GENERATION_CONFIG='{"max_new_tokens": 32, "do_sample": true, "temperature": 4.0, "top_p": 0.2, "top_k": 100}'

torchrun --nproc-per-node=8 \
    llava/eval/refcoco.py \
    --model-base $MODEL_BASE \
    --model-path $MODEL_PATH \
    --conv-mode $CONV_MODE \
    --generation-config "$GENERATION_CONFIG" \
    --num-resample 20 \
    --vis_interval 100 \
    --run_name ${CKPT} \
    --box_format vila \
    --use-wandb True
