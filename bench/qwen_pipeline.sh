#!/bin/bash
# 실제 Qwen2.5 logits 측정: dump 1회(GPU 종류 무관) → GPU 종류마다 measure 1개 (dump 성공 후 시작).
# Usage: [DUMP_GPU=A6000] bash bench/qwen_pipeline.sh [tag] [GPU 종류...]
#   예) bash bench/qwen_pipeline.sh qwen_v1_ A6000 PRO6000
# 끝난 뒤: python -m bench.qwen_logits report A6000=a6000_v2_ PRO6000=pro6000_v2_ --tag qwen_v1_
set -eo pipefail
cd "$(dirname "$0")/.."
TAG=${1:-qwen_v1_}
shift || true
GPUS=${*:-A6000 PRO6000}
mkdir -p logs
DUMP=$(sbatch --parsable -J specsamp-qdump -p gpu --gres=gpu:${DUMP_GPU:-A6000}:1 -c 2 -t 01:00:00 -o "logs/qdump-%j-%N.out" \
  --wrap="bash -c 'set -eo pipefail; source env/activate.sh && python -m bench.qwen_logits dump'")
echo "dump $DUMP"
for g in $GPUS; do
  sbatch --parsable -J "specsamp-qwen-$g" -p gpu --gres=gpu:$g:1 -c 2 -t 03:00:00 --dependency=afterok:$DUMP \
    -o "logs/qwen-$g-%j-%N.out" \
    --wrap="bash -c 'set -eo pipefail; source env/activate.sh && nvidia-smi --query-gpu=name,clocks.max.sm,power.limit --format=csv && python -m bench.qwen_logits measure --tag $TAG'"
done
