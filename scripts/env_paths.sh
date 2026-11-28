#!/bin/bash
: "${SCRATCH:?Set SCRATCH to the verified FASTER scratch location}"
export PROJECT_STORAGE="${PROJECT_STORAGE:-$SCRATCH/cs689_causal_guidance}"
# Preserve an existing credential/cache location; never copy or print tokens.
export HF_HOME="${HF_HOME:-$PROJECT_STORAGE/cache/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export HF_DATASETS_CACHE="$PROJECT_STORAGE/cache/datasets"
export TORCH_HOME="$PROJECT_STORAGE/cache/torch"
export XDG_CACHE_HOME="$PROJECT_STORAGE/cache/xdg"
export PIP_CACHE_DIR="$PROJECT_STORAGE/cache/pip"
export CONDA_PKGS_DIRS="$PROJECT_STORAGE/cache/conda_pkgs"
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export SWANLAB_MODE=disabled
mkdir -p "$PROJECT_STORAGE" "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" \
  "$TORCH_HOME" "$XDG_CACHE_HOME" "$PIP_CACHE_DIR" "$CONDA_PKGS_DIRS" \
  "$PROJECT_STORAGE/assets" "$PROJECT_STORAGE/results/milestone2"
