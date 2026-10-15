#!/usr/bin/env bash

# Usage: bash llava/data_aug/srun_cap2qa.sh [job_limit] [caption_directory]
# huggingface-cli download Efficient-Large-Model/coyo-25m-recap --local-dir coyo-25m-recap --repo-type dataset
JOBS_LIMIT=${1:-32}
data_dir=${2:-${CAPTION_DATA_DIR:-coyo-25m-recap}}
task=${TASK:-rephrase}
log_dir=${LOG_DIR:-slurm-logs/dev-$task}

if ! [[ "$JOBS_LIMIT" =~ ^[1-9][0-9]*$ ]]; then
  echo "job_limit must be a positive integer." >&2
  exit 2
fi
: "${SLURM_ACCOUNT:?Set SLURM_ACCOUNT to your Slurm account}"
: "${SLURM_PARTITION:?Set SLURM_PARTITION to your Slurm partition(s)}"

shopt -s nullglob
files=("$data_dir"/*.json)
if [ "${#files[@]}" -eq 0 ]; then
  echo "No caption JSON files found in $data_dir." >&2
  exit 2
fi
mkdir -p "$log_dir"

run_caption_job() {
  local f=$1 model_id=$2
  shift 2
  local fname=${f##*/} model=${model_id##*/}
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS_LIMIT" ]; do
    sleep 1
  done
  echo "[$model_id] Processing $task on $f"
  srun --label -A "$SLURM_ACCOUNT" -N 1 \
    -p "$SLURM_PARTITION" \
    -t 4:00:00 \
    -J "vila:cap2qa-$fname-$model" --gpus-per-node 8 --exclusive \
    -e "$log_dir/$fname-$model.err" \
    -o "$log_dir/$fname-$model.out" \
    torchrun --nproc-per-node 8 llava/data_aug/caption2qa.py \
    --data_path="$f" --task="$task" --model_id="$model_id" "$@" &
}

for f in "${files[@]}"; do
  run_caption_job "$f" "mistralai/Mistral-7B-Instruct-v0.2"
  for model_id in "deepseek-ai/deepseek-llm-67b-chat" "mit-han-lab/Meta-Llama-3-70B-Instruct"; do
    run_caption_job "$f" "$model_id" --load_in_4bit=True
  done
done
wait
