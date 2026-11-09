#!/bin/bash
# S1/S2/S4 tests + stage comparison + hyperparameter sweep
# Usage: sbatch -w n03 bench/stages.sbatch [--quick]
#SBATCH -J specsamp-stages
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 2
#SBATCH -t 02:00:00
#SBATCH -o logs/stages-%j-%N.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source env/activate.sh  # conda activate.d scripts are not set -u safe
nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv
[ "${SKIP_COMPARE:-0}" = 1 ] || python -m pytest tests/test_kernels.py -q -p no:warnings
[ "${SKIP_COMPARE:-0}" = 1 ] || python -m bench.stages compare "$@"
python -m bench.stages sweep "$@"
