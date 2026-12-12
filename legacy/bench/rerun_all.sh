#!/bin/bash
# 이전 클러스터(A6000, RTX PRO 6000)에서 한 측정 전체를 현재 클러스터 GPU에서 다시 한다 (PROGRESS.md §7.3).
#
#   submit : GPU 종류마다 정확성(+one-hot/greedy)·오버헤드·compare·sweep, 실제 Qwen logits, SD workload job 제출
#   report : 끝난 뒤 merge → GPU 간 비교(이전 GPU 포함) → Qwen report → SD workload report
#   status : 내 specsamp job 상태와 최근 로그의 실패 여부
#
# Usage: bash bench/rerun_all.sh submit [GPU 종류...]   (기본: env/cluster.sh의 GPU_TYPES_DEFAULT = RTX3090)
#        bash bench/rerun_all.sh report [GPU 종류...]
#        bash bench/rerun_all.sh status
# tag (환경변수로 바꿀 수 있음):
#   합성 입력 <gpu 소문자>_v2_ (예 rtx3090_v2_, 이전 a6000_v2_과 같은 방법) · 실제 logits QWEN_TAG=qwen_v1_rtx_ ·
#   SD workload SW_TAG=sw_v1_
set -eo pipefail
cd "$(dirname "$0")/.."
source env/cluster.sh
MODE=${1:-}
shift || true
GPUS=${*:-$GPU_TYPES_DEFAULT}
QWEN_TAG=${QWEN_TAG:-qwen_v1_rtx_}
SW_TAG=${SW_TAG:-sw_v1_}
synth_tag() { echo "$(echo "$1" | tr 'A-Z' 'a-z')_v2_"; }

case "$MODE" in
submit)
  for g in $GPUS; do
    echo "== $g: 정확성 + 오버헤드 + compare + sweep (tag $(synth_tag "$g"))"
    bash bench/pipeline.sh "$g" "$(synth_tag "$g")"
  done
  echo "== 실제 Qwen logits (tag $QWEN_TAG)"
  bash bench/qwen_pipeline.sh "$QWEN_TAG" $GPUS
  echo "== SD workload (tag $SW_TAG)"
  bash bench/spec_pipeline.sh "$SW_TAG" $GPUS
  echo
  squeue -u "$USER" -o "%.10i %.28j %.9P %.2t %.10M %.20R"
  echo "끝나면: bash bench/rerun_all.sh report $GPUS"
  ;;
report)
  source env/activate.sh
  CROSS=""
  [ -f results/percall/a6000_v2_compare_summary.csv ] && CROSS="A6000=a6000_v2_"
  [ -f results/percall/pro6000_v2_compare_summary.csv ] && CROSS="$CROSS PRO6000=pro6000_v2_"
  QWEN_ARGS=""
  for g in $GPUS; do
    t=$(synth_tag "$g")
    python -m bench.percall merge --tag "$t" --kind compare
    python -m bench.percall merge --tag "$t" --kind sweep
    CROSS="$CROSS $g=$t"
    QWEN_ARGS="$QWEN_ARGS $g=$t"
  done
  python -m bench.cross_gpu $CROSS
  python -m bench.qwen_logits report $QWEN_ARGS --tag "$QWEN_TAG"
  python -m bench.spec_workloads report $GPUS --tag "$SW_TAG"
  ;;
status)
  squeue -u "$USER" -o "%.10i %.28j %.9P %.2t %.10M %.20R" | grep -E "JOBID|specsamp" || true
  echo "-- 실패한 로그 (Traceback / Error / FAILED)"
  grep -lE "Traceback|Error|FAILED|CANCELLED" logs/*.out 2>/dev/null | tail -20 || true
  ;;
*)
  sed -n 2,14p "$0"
  exit 1
  ;;
esac
