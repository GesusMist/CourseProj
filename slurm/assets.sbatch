#!/bin/bash
#SBATCH --job-name=cs689-assets
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:45:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.err
set -euo pipefail
: "${SLURM_JOB_ID:?Run through Slurm}"
: "${REPO_ROOT:?Export repository root}"
cd "$REPO_ROOT"
source scripts/env_paths.sh
module load Anaconda3/2024.02-1 WebProxy/0000
python scripts/fetch_assets.py --download
