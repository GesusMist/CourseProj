#!/bin/bash
module load Anaconda3/2024.02-1
: "${PROJECT_STORAGE:?Source scripts/env_paths.sh first}"
if [[ ! -f "$PROJECT_STORAGE/env/bin/activate" ]]; then
  printf 'Project environment missing: %s/env\n' "$PROJECT_STORAGE" >&2
  return 1
fi
source "$PROJECT_STORAGE/env/bin/activate"
export PYTHONPATH="${REPO_ROOT:-$PWD}/src${PYTHONPATH:+:$PYTHONPATH}"
