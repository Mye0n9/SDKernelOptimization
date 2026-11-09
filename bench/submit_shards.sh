#!/bin/bash
# 측정을 N개 shard로 나눠 같은 종류의 GPU 중 빈 곳에 제출한다.
# 노드를 지정하지 않고 GPU 종류(gres)만 요구하므로 스케줄러가 빈 노드를 고른다.
#   GPU_TYPE=PRO6000 (기본, n03–n05) 또는 A6000 (n01–n02)
# 사용자 CPU 상한(8) 때문에 동시에 도는 job은 4개까지다(job당 CPU 2개). 나머지는 대기한다.
#
# Usage: [GPU_TYPE=A6000] bash bench/submit_shards.sh N <module> <mode> [args...]
#   예) GPU_TYPE=A6000 bash bench/submit_shards.sh 2 bench.percall sweep --tag a6000_v2_
# 끝난 뒤: python -m <module> merge --tag <tag> [--kind <mode>]
set -eo pipefail
cd "$(dirname "$0")/.."
GPU_TYPE=${GPU_TYPE:-PRO6000}
N=$1 MODULE=$2 MODE=$3
shift 3
mkdir -p logs
for ((i = 0; i < N; i++)); do
  sbatch --parsable -J "specsamp-$MODE$i" -p gpu --gres=gpu:$GPU_TYPE:1 -c 2 -t 03:00:00 \
    -o "logs/$MODE-%j-%N.out" \
    --wrap="bash -c 'set -eo pipefail; source env/activate.sh && nvidia-smi --query-gpu=name,clocks.max.sm,power.limit --format=csv && python -m $MODULE $MODE --shard $i/$N $*'"
done
