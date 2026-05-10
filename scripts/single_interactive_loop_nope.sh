for i in {1..8}; do
  echo "===== Run $i / 8 ====="

  srun -A nvr_lpr_nvgptvision \
       --partition "interactive" \
       --gpus 8 \
       -c 248 \
       --time=04:00:00 \
       --pty bash -lc "
          set -e
          cd /lustre/fs12/portfolios/nvr/projects/nvr_lpr_nvgptvision/users/anchiehc/project/SpatialAgents/RVILA
          conda activate rvila
          vila-eval \
            --model-name cvpr-det-v1 \
            --model-path runs/shared_train/cvpr-det-v1 \
            --conv-mode auto \
            -ti cotdet3d \
            -n 8
       "
done