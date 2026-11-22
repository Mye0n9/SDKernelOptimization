#!/bin/bash
# 실제 Qwen2.5 logits 측정: dump 1회(GPU 종류 무관) → GPU 종류마다 measure 1개 (dump 성공 후 시작).
# dump 파일(data/qwen_logits/*.pt)이 이미 있으면 dump job 없이 measure만 제출한다(FORCE_DUMP=1이면 다시 dump).
# Slurm 설정은 env/cluster.sh.
# Usage: [DUMP_GPU=RTX3090] bash bench/qwen_pipeline.sh [tag] [GPU 종류...]
#   예) bash bench/qwen_pipeline.sh qwen_v2_ RTX3090 RTX4090
# 끝난 뒤: python -m bench.qwen_logits report RTX3090=rtx3090_v2_ RTX4090=rtx4090_v2_ --tag qwen_v2_
set -eo pipefail
cd "$(dirname "$0")/.."
source env/cluster.sh
TAG=${1:-qwen_v2_}
shift || true
GPUS=${*:-$GPU_TYPES_DEFAULT}
mkdir -p logs
DEP=""
# 쌍마다 파일이 다 있어야 dump를 건너뛴다 (실패한 dump가 일부 쌍만 남길 수 있음). dump은 있는 쌍을 건너뛴다.
MISSING=""
for pr in 0.5b-1.5b 0.5b-7b; do [ -f "data/qwen_logits/$pr.pt" ] || MISSING="$MISSING $pr"; done
if [ -n "$FORCE_DUMP" ] || [ -n "$MISSING" ]; then
  echo "dump 필요:${MISSING:- (FORCE_DUMP)}"
  DUMP=$(sbatch --parsable -J specsamp-qdump $(sb_gpu "${DUMP_GPU:-$DUMP_GPU_DEFAULT}") --mem=$SB_MEM_DUMP -t 02:00:00 \
    -o "logs/qdump-%j-%N.out" \
    --wrap="bash -c 'set -eo pipefail; source env/activate.sh && $GPU_INFO && $GPU_GUARD && FORCE_DUMP=$FORCE_DUMP python -m bench.qwen_logits dump'")
  echo "dump $DUMP"
  DEP="--dependency=afterok:$DUMP"
else
  echo "dump 건너뜀 (data/qwen_logits/ 쌍 파일 모두 있음)"
fi
for g in $GPUS; do
  sbatch --parsable -J "specsamp-qwen-$g" $(sb_gpu "$g") --mem=$SB_MEM -t 04:00:00 $DEP \
    -o "logs/qwen-$g-%j-%N.out" \
    --wrap="bash -c 'set -eo pipefail; source env/activate.sh && $GPU_INFO && python -m bench.qwen_logits measure --tag $TAG'"
done
