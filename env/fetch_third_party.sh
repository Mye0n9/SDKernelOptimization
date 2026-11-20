#!/bin/bash
# 기존 구현 소스를 results/baseline_manifest.csv의 commit으로 받는다 (third_party/는 git에 넣지 않는다).
# - optimized-speculative-sampling: Wagner exact 비교 대상. specsamp/baselines.py가 JIT 빌드한다(tests/test_baselines.py).
# - flashinfer, vllm: 소스 확인용(선택). FlashInfer 실행은 pip flashinfer-python, vLLM sampler는 specsamp/vllm_port.py 이식본.
# Usage: bash env/fetch_third_party.sh [--all]
set -eo pipefail
cd "$(dirname "$0")/.."
fetch() {  # dir url commit
  if [ -d "third_party/$1/.git" ]; then echo "skip $1 (있음)"; return; fi
  git clone --filter=blob:none "$2" "third_party/$1"
  git -C "third_party/$1" checkout --quiet "$3"
  echo "ok $1 @ $3"
}
fetch optimized-speculative-sampling https://github.com/dwgnr/optimized-speculative-sampling.git 823428fefc2ac256975ab023d327a92dcd811ebf
if [ "$1" = "--all" ]; then
  fetch flashinfer https://github.com/flashinfer-ai/flashinfer.git beabf5004585b03da60e927bbb803acbaa62fe36
  fetch vllm https://github.com/vllm-project/vllm.git 5689c2790c911a55c75825aac5166305df0b591d
fi
