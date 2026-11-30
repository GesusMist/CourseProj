#!/bin/bash
#SBATCH --job-name=cs689-user-background
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --nodelist=fc024
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=00:30:00
#SBATCH --signal=TERM@90
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.err
set -euo pipefail
: "${SLURM_JOB_ID:?Run through Slurm}"
: "${REPO_ROOT:?Set repository root}"
: "${RUN_CONFIG:?Set configuration}"
cd "$REPO_ROOT"
source scripts/env_paths.sh
source scripts/activate_env.sh
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MPLBACKEND=Agg HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
srun python scripts/run_user_background_study.py --config "$RUN_CONFIG"
