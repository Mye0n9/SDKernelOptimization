#!/bin/bash
# compare를 N개 shard로 나눠 PRO 6000 노드(n03–n05) 중 빈 GPU에 제출한다.
# 노드를 지정하지 않고 GPU 종류(gres PRO6000)만 요구하므로 스케줄러가 빈 노드를 고른다.
# 사용자 CPU 상한(8)을 넘지 않도록 job당 CPU 2개, 기본 N=3.
#
# Usage: bash bench/submit_shards.sh [N] -- <bench.stages compare 인자...>
#   예) bash bench/submit_shards.sh 3 -- --min-bytes 536870912 --tag graph_
# 끝난 뒤: python -m bench.stages merge --tag graph_
set -eo pipefail
cd "$(dirname "$0")/.."
N=${1:-3}
shift || true
[ "${1:-}" = "--" ] && shift
mkdir -p logs
for ((i = 0; i < N; i++)); do
  sbatch -J "specsamp-shard$i" -p gpu --gres=gpu:PRO6000:1 -c 2 -t 02:00:00 \
    -o "logs/shard-%j-%N.out" \
    --wrap="bash -c 'set -eo pipefail; source env/activate.sh && nvidia-smi --query-gpu=name,clocks.max.sm,power.limit --format=csv && python -m bench.stages compare --shard $i/$N $*'"
done
