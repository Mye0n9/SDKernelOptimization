#!/bin/bash
# 전체 decoding 시간(128토큰, prompt 처리 포함, 세션 10회): graph loop + 검증 3종(FlashInfer, S4, vLLM main), K=2·8, B=1·64.
# 발표의 "FlashInfer 1.07 s / S4 1.01 s (B=1), 7.42 / 7.26 s (B=64)"(b06/x9_hfswap_n10, graph-K2)와 같은 코드·조건.
#   python -m bench.framework_gaps ablation --cfgset vllmmain --n 10 --suffix _n10
# 결과: results/framework_gaps/<host>/x9_vllmmain_n10.csv, _summary.csv (x_mean = 같은 K, 같은 세션의 FlashInfer 대비 배율)
# 필요: specsamp 환경, Qwen2.5-0.5B·1.5B와 ShareGPT(HF에서 자동 다운로드). dump는 필요 없음.
# 시간: 3090에서 약 15–25분(graph capture 포함). B=64 decoder 2개(K=2, K=8)는 기존 ablation 측정과 같은 구성(24 GB에서 동작).
# Slurm 없이: nohup bash bench/vllm_main_e2e.sh > logs/vllmmain-e2e-$(hostname -s).out 2>&1 &
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source env/activate.sh
nvidia-smi --query-gpu=name,clocks.max.sm,power.limit,memory.used --format=csv
python -m bench.framework_gaps ablation --cfgset vllmmain --n "${N:-10}" --suffix "${SUFFIX:-_n10}"
