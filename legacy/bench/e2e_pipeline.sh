#!/bin/bash
# 실제 speculative decoding loop (bench/decode_e2e.py): GPU 종류마다 job 1개.
# attention 구현마다 loop 정확성 check 후 측정한다. GPU 메모리가 이미 2 GiB 넘게 쓰여 있으면 바로 중단(GPU_GUARD, b25·b30 사례).
#   eager, sdpa        : fp32 check (cache 없는 전체 forward와 logits 차이 0이어야 함)
#   flash_attention_2  : bf16만 지원 → bf16 check (KL 1e-3 이하, argmax 일치). flash_attn 패키지가 없으면 건너뜀
# Usage: [ATTNS="eager sdpa flash_attention_2"] [STRATEGIES="..."] [PAIRS="0.5b-1.5b 0.5b-7b"] bash bench/e2e_pipeline.sh [tag] [GPU 종류...]
#   STRATEGIES 기본: decode_e2e.py의 STRATEGIES. 배율 기준(softmax+flashinfer)은 같은 job 안에 넣어야 세션끼리 짝지어진다.
#   예) bash bench/e2e_pipeline.sh e2e_v1_ RTX3090
# 끝난 뒤: python -m bench.decode_e2e report --tag e2e_v1_
set -eo pipefail
cd "$(dirname "$0")/.."
source env/cluster.sh
TAG=${1:-e2e_v1_}
shift || true
GPUS=${*:-$GPU_TYPES_DEFAULT}
ATTNS=${ATTNS:-"eager sdpa flash_attention_2"}
STRAT_ARG=${STRATEGIES:+--strategies $STRATEGIES}
PAIRS=${PAIRS:-"0.5b-1.5b 0.5b-7b"}
CHECKS=""
for a in $ATTNS; do
  if [ "$a" = flash_attention_2 ]; then
    CHECKS="$CHECKS { python -c \"import flash_attn\" 2>/dev/null && python -m bench.decode_e2e check --B 4 --K 4 --steps 12 --attn $a || echo \"flash_attn 없음: check 건너뜀\"; } &&"
  else
    CHECKS="$CHECKS python -m bench.decode_e2e check --B 4 --K 4 --steps 12 --fp32 --attn $a &&"
  fi
done
mkdir -p logs
for g in $GPUS; do
  sbatch --parsable -J "specsamp-e2e-$g" $(sb_gpu "$g") --mem=$SB_MEM_DUMP -t 12:00:00 \
    -o "logs/e2e-$g-%j-%N.out" \
    --wrap="bash -c 'set -eo pipefail; source env/activate.sh && $GPU_INFO && $GPU_GUARD && $CHECKS \
python -m bench.decode_e2e measure --tag $TAG --attn $ATTNS --pair $PAIRS --B 1 4 16 64 --K 4 8 --steps 32 $STRAT_ARG'"
done
