#!/bin/bash
TASK=$1
CKPT=$2
MODEL_BASE=$3

MODEL_PATH=${CKPT}       # Your model path
MODEL_NAME=$(basename $MODEL_PATH)
#MODEL_BASE=Efficient-Large-Model/Llama-3-VILA1.5-8B-fix
echo $MODEL_PATH
if [ "$#" -ge 3 ]; then
    MODEL_BASE="$3"
fi

CONV_MODE=llama_3
if [ "$#" -ge 4 ]; then
    CONV_MODE="$4"
fi

NUM_VIDEO_FRAMES=8
MAX_TILES=12

OUTPUT_DIR=${OUTPUT_DIR:-"runs/eval/$MODEL_NAME/lmms-$TASK"}

NPROC_PER_NODE=${NPROC_PER_NODE:-$(nvidia-smi -L | wc -l)}

export LMMS_EVAL_PLUGINS=llava.eval.lmms

torchrun --nproc_per_node=$NPROC_PER_NODE \
	-m lmms_eval \
	--model vila_internal \
	--model_args model_base=$MODEL_BASE,model_path=$MODEL_PATH,conv_mode=$CONV_MODE,num_video_frames=$NUM_VIDEO_FRAMES,max_tiles=$MAX_TILES \
	--tasks $TASK \
	--log_samples \
	--output_path $OUTPUT_DIR

mv $OUTPUT_DIR/*_vila_internal_*/* $OUTPUT_DIR
rm -r $OUTPUT_DIR/*_vila_internal_*
rm -r $OUTPUT_DIR/rank*_metric_eval_done.txt
