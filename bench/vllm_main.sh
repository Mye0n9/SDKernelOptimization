#!/bin/bash
# vLLM main(Model Runner V2, b338d20) logits 기반 검증 vs S4 비교 (bench/vllm_main_compare.py).
#
# 다른 서버에서 실행하는 순서
#   0) 환경: env/setup_cluster.sh 또는 env/environment.yml로 specsamp conda 환경을 만든다.
#      vLLM 설치는 필요 없다(specsamp/vllm_main/에 필요한 Triton 코드만 들어 있다). 이 서버 기준 torch 2.8.0, Triton 3.4.0.
#   1) 입력 dump (git에 없음, 파일당 약 330 MB). 둘 중 하나:
#      a) 원래 서버에서 복사:
#         scp <원래 서버>:/shared/s3/lab07/myeongseopkim/SDKernelOptimization/data/spec_workloads/\
#{sharegpt,humaneval,gsm8k}__model-qwen0.5b-1.5b__T1.pt data/spec_workloads/
#      b) 새로 만들기 (Qwen2.5-0.5B/1.5B와 데이터셋을 HF에서 받는다. GPU 필요):
#         python -m bench.spec_workloads dump --workloads \
#           sharegpt__model-qwen0.5b-1.5b__T1,humaneval__model-qwen0.5b-1.5b__T1,gsm8k__model-qwen0.5b-1.5b__T1
#      새로 만든 dump는 원래 것과 값이 조금 다를 수 있다. 같은 job 안에서 S4·vLLM·FlashInfer가 같은 입력을 쓰므로
#      비교 자체는 공정하지만, 숫자를 원래 3090 결과와 섞지 않는다.
#   2) 실행 (GPU 1장, 5–10분, S4 확장을 처음 빌드하면 +약 8분):
#         bash bench/vllm_main.sh
#      Slurm이면:
#         sbatch -p <partition> --gres=gpu:1 -c 4 -t 00:30:00 -o logs/vllmmain-%j-%N.out bench/vllm_main.sh
#   3) 결과: results/vllm_main_compare/<host>/exact.csv, kernel.csv. 요약은 python -m bench.vllm_main_compare report
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source env/activate.sh
nvidia-smi --query-gpu=name,clocks.max.sm,power.limit,memory.used --format=csv
for w in sharegpt humaneval gsm8k; do
  f=data/spec_workloads/${w}__model-qwen0.5b-1.5b__T1.pt
  [ -f "$f" ] || { echo "입력 없음: $f (위 1단계 참고)"; exit 2; }
done
python -m bench.vllm_main_compare exact
python -m bench.vllm_main_compare bench
python -m bench.vllm_main_compare report
