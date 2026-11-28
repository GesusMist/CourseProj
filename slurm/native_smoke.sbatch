#!/bin/bash
#SBATCH --job-name=cs689-native
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.err
set -euo pipefail
: "${SLURM_JOB_ID:?Run through Slurm}"
: "${REPO_ROOT:?Export repository root}"
cd "$REPO_ROOT"
source scripts/env_paths.sh
source scripts/activate_env.sh
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MPLBACKEND=Agg
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
nvidia-smi
python -m causal_guidance.cli validate --suite gpu --config configs/milestone2/native_smoke.yaml
srun python -m causal_guidance.cli run --config "${RUN_CONFIG:-configs/milestone2/native_smoke.yaml}" --resume
