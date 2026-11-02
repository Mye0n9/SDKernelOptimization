#!/bin/bash
# P1: baseline 래퍼 분포 검사 + 실행 경로 trace
# Usage: sbatch -w n02 bench/p1.sbatch
#SBATCH -J specsamp-p1
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 2
#SBATCH -t 01:00:00
#SBATCH -o logs/p1-%j-%N.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source env/activate.sh  # conda activate.d scripts are not set -u safe
python env/collect_env.py
python -m pytest -q tests/test_baselines.py
python -m bench.p1_trace
