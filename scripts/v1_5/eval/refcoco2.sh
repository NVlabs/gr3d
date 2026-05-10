
#!/bin/bash
CKPT=$1

MODEL_PATH=${CKPT}
MODEL_NAME=$(basename $MODEL_PATH)
echo $MODEL_PATH
CONV_MODE=llama_3   # Convolution mode
if [ "$#" -ge 2 ]; then
    CONV_MODE="$2"
fi

GENERATION_CONFIG='{"max_new_tokens": 32, "do_sample": false}'
OUTPUT_DIR=${OUTPUT_DIR:-"runs/eval/$MODEL_NAME/refcoco"}

torchrun --nproc-per-node=8 \
    llava/eval/refcoco.py \
    --model-path $MODEL_PATH \
    --conv-mode $CONV_MODE \
    --generation-config "$GENERATION_CONFIG" \
    --num-resample 0 \
    --vis_interval 100 \
    --run_name ${CKPT} \
    --box_format vila \
    --output-dir $OUTPUT_DIR \
    --use-wandb False
