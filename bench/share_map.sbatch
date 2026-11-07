#!/bin/bash
# Sampler-share map (Qwen2.5-0.5B -> 1.5B)
# Usage: sbatch -w n02 bench/share_map.sbatch
#SBATCH -J specsamp-share
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 2
#SBATCH -t 01:00:00
#SBATCH -o logs/share-%j-%N.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source env/activate.sh  # conda activate.d scripts are not set -u safe
export HF_HUB_OFFLINE=1
python env/collect_env.py
python -m bench.share_map
