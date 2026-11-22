#!/bin/bash
# GPU 종류 하나에 대해 지금까지의 측정 과정을 한 번에 제출한다.
#   1) 정확성 테스트(one-hot·greedy 포함) + 호출 시간 분해(host / RNG / GPU)   job 1개
#   2) percall compare: 기존 구현 대비 S1–S4 (cold/warm L2)                    job 1개
#   3) percall sweep:   S1–S4 hyperparameter (block, vec, G)                    job 2개 (shard)
# register/spill(ptxas)은 컴파일만 필요하므로 login 노드에서 scripts/ptxas_resources.py로 따로 만든다.
# Slurm 설정(partition, gres, 제외 노드, CPU, 메모리)은 env/cluster.sh.
#
# Usage: bash bench/pipeline.sh <GPU_TYPE: RTX3090|RTX4090|A6000|PRO6000> <tag>
#   예) bash bench/pipeline.sh RTX3090 rtx3090_v2_
# 끝난 뒤:
#   python -m bench.percall merge --tag <tag> --kind compare
#   python -m bench.percall merge --tag <tag> --kind sweep
set -eo pipefail
cd "$(dirname "$0")/.."
source env/cluster.sh
GPU_TYPE=$1 TAG=$2
[ -n "$GPU_TYPE" ] && [ -n "$TAG" ] || { echo "usage: $0 <RTX3090|RTX4090> <tag>"; exit 1; }
SB=$(sb_gpu "$GPU_TYPE")
mkdir -p logs
sbatch --parsable -J "specsamp-check-$GPU_TYPE" $SB --mem=$SB_MEM -t 03:00:00 -o "logs/check-$GPU_TYPE-%j-%N.out" \
  --wrap="bash -c 'set -eo pipefail; source env/activate.sh && $GPU_INFO && python env/collect_env.py && python -m pytest tests/ -q -p no:warnings && python -m bench.overhead --min-bytes 0'"
GPU_TYPE=$GPU_TYPE bash bench/submit_shards.sh 1 bench.percall compare --tag "$TAG"
GPU_TYPE=$GPU_TYPE bash bench/submit_shards.sh 2 bench.percall sweep --tag "$TAG"
