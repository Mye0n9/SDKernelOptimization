#!/bin/bash
# 여러 speculative decoding workload 측정 (bench/spec_workloads.py): dump 1회 → GPU 종류마다 measure.
#   1) dump: workload 입력 생성 (모델 forward). 이미 있는 파일은 건너뛴다. GPU 종류 무관, job 1개.
#   2) measure: GPU 종류마다 workload 목록을 N_SHARDS개로 나눠 job N_SHARDS개 (dump 성공 후 시작).
#      정확성 검사(FP64 reference 대비)도 각 job 안에서 먼저 한다.
# 사용자 CPU 상한(8) 때문에 동시에 도는 job은 4개까지다(job당 CPU 2개).
#
# Usage: [DUMP_GPU=A6000] [N_SHARDS=2] bash bench/spec_pipeline.sh [tag] [GPU 종류...]
#   예) bash bench/spec_pipeline.sh sw_v1_ A6000 PRO6000
# 끝난 뒤: python -m bench.spec_workloads report A6000=<host> PRO6000=<host> --tag sw_v1_
#   (host는 results/spec_workloads/ 아래 폴더 이름)
set -eo pipefail
cd "$(dirname "$0")/.."
TAG=${1:-sw_v1_}
shift || true
GPUS=${*:-A6000 PRO6000}
N_SHARDS=${N_SHARDS:-2}
mkdir -p logs
DUMP=$(sbatch --parsable -J specsamp-swdump -p gpu --gres=gpu:${DUMP_GPU:-A6000}:1 -c 2 -t 04:00:00 \
  -o "logs/swdump-%j-%N.out" \
  --wrap="bash -c 'set -eo pipefail; source env/activate.sh && python -m bench.spec_workloads dump'")
echo "dump $DUMP"
for g in $GPUS; do
  for ((i = 0; i < N_SHARDS; i++)); do
    sbatch --parsable -J "specsamp-sw-$g$i" -p gpu --gres=gpu:$g:1 -c 2 -t 04:00:00 --dependency=afterok:$DUMP \
      -o "logs/sw-$g-%j-%N.out" \
      --wrap="bash -c 'set -eo pipefail; source env/activate.sh && nvidia-smi --query-gpu=name,clocks.max.sm,power.limit --format=csv && python -m bench.spec_workloads measure --tag $TAG --shard $i/$N_SHARDS'"
  done
done
