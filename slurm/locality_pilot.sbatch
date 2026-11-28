#!/bin/bash
#SBATCH --job-name=cs689-guidance
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=00:30:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.err
set -euo pipefail
: "${SLURM_JOB_ID:?Run through Slurm}"
: "${REPO_ROOT:?Set the repository root}"
: "${RUN_CONFIG:?Set the pilot configuration}"
cd "$REPO_ROOT"
source scripts/env_paths.sh
source scripts/activate_env.sh
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MPLBACKEND=Agg HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
srun python scripts/run_pilot.py --config "$RUN_CONFIG"
