log_dir="./srun_logs"

source $HOME/miniconda3/bin/activate
conda init
source ~/.bashrc
conda activate vila-cs
which python
export HF_HOME="$HOME/hf_cache"
cd $HOME/vila-new

# bash ./finetuning/srun/srun_eval_all.sh alfred > ${log_dir}/eval_all_alfred.log 2>&1 &
TASKS=("alfred" "tallyqa" "pmcvqa" "pathvqa" "nuscenes" "widgetcap" "aitz")
# TASKS=("aitz")
for TASK in "${TASKS[@]}"; do
    bash ./finetuning/srun/srun_eval_all.sh ${TASK} > ${log_dir}/eval_all_${TASK}.log 2>&1 &
done
