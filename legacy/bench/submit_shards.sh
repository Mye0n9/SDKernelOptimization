#!/bin/bash
# 측정을 N개 shard로 나눠 같은 종류의 GPU 중 빈 곳에 제출한다.
# 노드를 지정하지 않고 GPU 종류(gres)만 요구하므로 스케줄러가 빈 노드를 고른다.
#   GPU_TYPE=RTX3090 (기본, P2) 또는 RTX4090 (P3). Slurm 설정은 env/cluster.sh.
#
# Usage: [GPU_TYPE=RTX4090] bash bench/submit_shards.sh N <module> <mode> [args...]
#   예) GPU_TYPE=RTX4090 bash bench/submit_shards.sh 2 bench.percall sweep --tag rtx4090_v2_
# 끝난 뒤: python -m <module> merge --tag <tag> [--kind <mode>]
set -eo pipefail
cd "$(dirname "$0")/.."
source env/cluster.sh
GPU_TYPE=${GPU_TYPE:-RTX3090}
SB=$(sb_gpu "$GPU_TYPE")
N=$1 MODULE=$2 MODE=$3
shift 3
mkdir -p logs
for ((i = 0; i < N; i++)); do
  sbatch --parsable -J "specsamp-$MODE$i-$GPU_TYPE" $SB --mem=$SB_MEM -t 04:00:00 \
    -o "logs/$MODE-$GPU_TYPE-%j-%N.out" \
    --wrap="bash -c 'set -eo pipefail; source env/activate.sh && $GPU_INFO && python -m $MODULE $MODE --shard $i/$N $*'"
done
