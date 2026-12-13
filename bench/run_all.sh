#!/bin/bash
# 전체 재현: 정확성 테스트 → 입력 dump(없을 때만) → 정확성(분포) → 커널 시간 → 메모리 → 전체 decoding 시간.
# GPU 1장. RTX 3090 기준 약 2–3시간(처음이면 모델·데이터셋 다운로드와 확장 빌드 시간 추가).
#   bash bench/run_all.sh                         # 전부
#   STEPS="test kernel" bash bench/run_all.sh     # 일부만 (test dump exact kernel memory e2e sweep 7b)
#   sweep: Logit-Fused Verification tile 설정 sweep + Nsight Compute 지표.  7b: target 7B dump·커널·전체 시간 (GPU 메모리 24 GB 이상)
# Slurm: sbatch --gres=gpu:1 -c 4 -t 02:00:00 -o logs/run-%j.out bench/run_all.sh
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source env/activate.sh
nvidia-smi --query-gpu=name,clocks.max.sm,power.limit,memory.used --format=csv
STEPS="${STEPS:-test dump exact kernel memory e2e sweep 7b}"
has() { [[ " $STEPS " == *" $1 "* ]]; }

has test   && python -m pytest tests -q
if has dump; then
  for ds in sharegpt humaneval gsm8k; do
    [ -f "data/spec_workloads/${ds}__model-qwen0.5b-1.5b__T1.pt" ] || python -m bench.dump --datasets "$ds"
  done
fi
has exact  && python -m bench.kernel exact
has kernel && python -m bench.kernel time && python -m bench.kernel report
has memory && python -m bench.memory
has e2e    && python -m bench.e2e
has sweep  && python -m bench.sweep time && python -m bench.sweep resample && python -m bench.sweep ncu && python -m bench.sweep report
if has 7b; then
  for ds in sharegpt humaneval gsm8k; do
    [ -f "data/spec_workloads/${ds}__model-qwen0.5b-7b__T1.pt" ] || python -m bench.dump --pair 0.5b-7b --datasets "$ds"
  done
  python -m bench.kernel time --pair 0.5b-7b && python -m bench.kernel report
  python -m bench.e2e --pair 0.5b-7b --Bs 1 32 --Ks 2 4   # B=64는 24 GB에서 메모리 부족
fi
