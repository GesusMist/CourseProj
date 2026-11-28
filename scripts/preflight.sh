#!/bin/bash
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p docs/environment
{
  date --iso-8601=seconds
  hostname
  whoami
  pwd
  printf 'SCRATCH=%s\nSLURM_JOB_ID=%s\n' "${SCRATCH:-UNSET}" "${SLURM_JOB_ID:-UNSET}"
  if [[ -d .git ]]; then git status --short; else printf 'Project is not yet a Git repository.\n'; fi
  showquota
  sinfo -o '%P %a %l %D %G'
  squeue -u "$USER" -o '%.18i %.12P %.30j %.8T %.10M %.6D %R'
  scontrol show partition gpu
  myproject -l
  module list
  module spider Anaconda3/2024.02-1
} > docs/environment/preflight.txt 2>&1
cat docs/environment/preflight.txt
