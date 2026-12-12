#!/bin/bash
# 여러 speculative decoding workload 측정 (bench/spec_workloads.py): dump 1회 → GPU 종류마다 measure.
#   1) dump: workload 입력 생성 (모델 forward). 이미 있는 파일은 건너뛴다. GPU 종류 무관, job 1개.
#   2) measure: GPU 종류마다 workload 목록을 N_SHARDS개로 나눠 job N_SHARDS개 (dump 성공 후 시작).
#      정확성 검사(FP64 reference 대비)도 각 job 안에서 먼저 한다.
#      shard 결과 파일 이름에 shard 번호가 붙으므로 같은 노드에 shard가 몰려도 겹치지 않는다.
# Slurm 설정은 env/cluster.sh.
#
# Usage: [DUMP_GPU=RTX3090] [N_SHARDS=2] bash bench/spec_pipeline.sh [tag] [GPU 종류...]
#   예) bash bench/spec_pipeline.sh sw_v1_ RTX3090 RTX4090
# 끝난 뒤: python -m bench.spec_workloads report RTX3090 RTX4090 --tag sw_v1_   (host 폴더는 GPU 이름으로 자동)
set -eo pipefail
cd "$(dirname "$0")/.."
source env/cluster.sh
TAG=${1:-sw_v1_}
shift || true
GPUS=${*:-$GPU_TYPES_DEFAULT}
N_SHARDS=${N_SHARDS:-2}
mkdir -p logs
DUMP=$(sbatch --parsable -J specsamp-swdump $(sb_gpu "${DUMP_GPU:-$DUMP_GPU_DEFAULT}") --mem=$SB_MEM_DUMP -t 06:00:00 \
  -o "logs/swdump-%j-%N.out" \
  --wrap="bash -c 'set -eo pipefail; source env/activate.sh && $GPU_INFO && $GPU_GUARD && python -m bench.spec_workloads dump'")
echo "dump $DUMP"
for g in $GPUS; do
  for ((i = 0; i < N_SHARDS; i++)); do
    sbatch --parsable -J "specsamp-sw-$g$i" $(sb_gpu "$g") --mem=$SB_MEM -t 06:00:00 --dependency=afterok:$DUMP \
      -o "logs/sw-$g-%j-%N.out" \
      --wrap="bash -c 'set -eo pipefail; source env/activate.sh && $GPU_INFO && python -m bench.spec_workloads measure --tag $TAG --shard $i/$N_SHARDS'"
  done
done
