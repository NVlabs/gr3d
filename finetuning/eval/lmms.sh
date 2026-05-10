#!/bin/bash
TASK=$1
CKPT=$2

echo $TASK
MODEL_PATH=${CKPT}
MODEL_NAME=$(basename $MODEL_PATH)
echo $MODEL_PATH

CONV_MODE=auto
if [ "$#" -ge 3 ]; then
    CONV_MODE="$3"
fi

LORA_ENABLE=$4

NUM_VIDEO_FRAMES=8
MAX_TILES=12

OUTPUT_DIR=${OUTPUT_DIR:-"runs/eval/$MODEL_NAME/lmms-$TASK"}

NPROC_PER_NODE=${NPROC_PER_NODE:-$(nvidia-smi -L | wc -l)}

export LMMS_EVAL_PLUGINS=llava.eval.lmms

torchrun --nproc_per_node=$NPROC_PER_NODE \
	-m lmms_eval \
	--model vila_internal \
	--model_args model_path=$MODEL_PATH,conv_mode=$CONV_MODE,num_video_frames=$NUM_VIDEO_FRAMES,max_tiles=$MAX_TILES \
	--tasks $TASK \
	--log_samples \
	--output_path $OUTPUT_DIR

mv $OUTPUT_DIR/*_vila_internal_*/* $OUTPUT_DIR
rm -r $OUTPUT_DIR/*_vila_internal_*
rm -r $OUTPUT_DIR/rank*_metric_eval_done.txt
