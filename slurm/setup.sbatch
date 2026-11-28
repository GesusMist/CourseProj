#!/bin/bash
#SBATCH --job-name=cs689-setup
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.err
set -euo pipefail
: "${SLURM_JOB_ID:?Run through Slurm}"
: "${REPO_ROOT:?Export repository root}"
cd "$REPO_ROOT"
source scripts/env_paths.sh
module load Anaconda3/2024.02-1 WebProxy/0000
if [[ ! -x "$PROJECT_STORAGE/env/bin/python" ]]; then
  python -m venv "$PROJECT_STORAGE/env"
fi
source scripts/activate_env.sh
python -m pip install --no-compile --upgrade 'pip==25.1.1'
python -m pip install --no-compile 'torch==2.7.1' 'torchvision==0.22.1' --index-url https://download.pytorch.org/whl/cu126
python -m pip install --no-compile -r requirements-runtime.txt
python scripts/repair_decord_metadata.py
python -m pip check
python -m pip freeze > docs/environment/requirements.lock.txt
python -c 'import torch, diffusers, transformers, decord, mediapy; print(torch.__version__, diffusers.__version__, transformers.__version__)'
printf '%s\n' "$SLURM_JOB_ID" > docs/environment/setup_completed_job.txt
