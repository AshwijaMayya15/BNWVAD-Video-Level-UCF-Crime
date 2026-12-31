#!/bin/bash
#SBATCH --job-name=bnwvad_seed
#SBATCH --partition=h100
#SBATCH --qos=mtech
#SBATCH --gres=gpu:ugpg_3g47gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=7

# Launch via:  ./submit_bnwvad.sh <config_name>
# Mirrors run.sh's structure exactly -- see that file's comments.

SEEDS=(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14)
SEED="${SEEDS[$SLURM_ARRAY_TASK_ID]}"

echo "config=$CONFIG_NAME  rundir=$RUNDIR  seed=$SEED  job=$SLURM_JOB_ID  task=$SLURM_ARRAY_TASK_ID  node=$(hostname)  $(date)"
nvidia-smi

source /home/shared/miniconda/etc/profile.d/conda.sh
conda activate stride
cd "$HOME/BNWVAD"   # <-- adjust if your BN-WVAD repo lives elsewhere

python ucf_main_bnwvad.py \
  --model_path "$RUNDIR/models/" \
  --log_path "$RUNDIR/outputs/" \
  --seed "$SEED" \
  --lr "[0.0001]*1000" \
  --batch_size 64 \
  --num_workers "0"

echo "training for seed=$SEED finished: $(date) -- starting eval"

CKPT="$RUNDIR/models/ucf_trans_${SEED}.pkl"
if [ ! -f "$CKPT" ]; then
  echo "ERROR: $CKPT does not exist -- training never hit a new best AP, "
  echo "       so no checkpoint was ever saved for this seed."
  exit 1
fi

python ucf_video_eval_bnwvad.py \
  --model_path "$RUNDIR/models/" \
  --model_file "ucf_trans_${SEED}.pkl" \
  --seed "$SEED" \
  --num_workers "$SLURM_CPUS_PER_TASK" \
  --out_dir "$RUNDIR/eval_results/"

echo "task $SLURM_ARRAY_TASK_ID (seed=$SEED) fully finished (train+eval): $(date)"