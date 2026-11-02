#!/bin/bash
# Usage: sbatch -w n01 env/smoke_test.sbatch   (or -w n03)
#SBATCH -J specsamp-smoke
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -t 00:30:00
#SBATCH -o logs/smoke-%j-%N.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source env/activate.sh  # conda activate.d scripts are not set -u safe
nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv
python env/smoke_test.py
