#!/bin/bash
# 측정을 N개 shard로 나눠 PRO 6000 노드(n03–n05) 중 빈 GPU에 제출한다.
# 노드를 지정하지 않고 GPU 종류(gres PRO6000)만 요구하므로 스케줄러가 빈 노드를 고른다.
# 사용자 CPU 상한(8)을 넘지 않도록 job당 CPU 2개, N은 4 이하로 쓴다.
#
# Usage: bash bench/submit_shards.sh N <module> <mode> [args...]
#   예) bash bench/submit_shards.sh 3 bench.percall compare --tag v1_
#       bash bench/submit_shards.sh 3 bench.stages compare --min-bytes 536870912 --tag graph_
# 끝난 뒤: python -m <module> merge --tag <tag> [--kind <mode>]
set -eo pipefail
cd "$(dirname "$0")/.."
N=$1 MODULE=$2 MODE=$3
shift 3
mkdir -p logs
for ((i = 0; i < N; i++)); do
  sbatch -J "specsamp-shard$i" -p gpu --gres=gpu:PRO6000:1 -c 2 -t 02:00:00 \
    -o "logs/shard-%j-%N.out" \
    --wrap="bash -c 'set -eo pipefail; source env/activate.sh && nvidia-smi --query-gpu=name,clocks.max.sm,power.limit --format=csv && python -m $MODULE $MODE --shard $i/$N $*'"
done
