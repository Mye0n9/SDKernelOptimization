#!/bin/bash
# 노드 점검: 환경 기록(P0) + CUDA extension smoke test + pytest
# Usage: sbatch -w n02 env/check_node.sbatch
#SBATCH -J specsamp-check
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 2
#SBATCH -t 00:30:00
#SBATCH -o logs/check-%j-%N.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source env/activate.sh  # conda activate.d scripts are not set -u safe
python env/collect_env.py
python env/smoke_test.py
python -m pytest -q tests
