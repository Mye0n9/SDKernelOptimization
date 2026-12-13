# Usage: source env/activate.sh
# conda 환경(specsamp)을 켜고 CUDA 확장 빌드 변수를 설정한다. 아래 변수는 실행 전에 바꿔 지정할 수 있다.
#   SPECVERIFY_CONDA_ENV          conda 환경 이름 (기본 specsamp)
#   TORCH_CUDA_ARCH_LIST  빌드할 GPU 아키텍처 (기본 8.6 = RTX 3090; 4090은 8.9, H100은 9.0)
#   HF_HOME               Hugging Face 캐시 (모델·데이터셋). 지정하지 않으면 HF 기본값(~/.cache/huggingface)
# conda가 PATH에 없으면(비대화형 셸, sbatch) 흔한 설치 위치에서 찾는다. SPECVERIFY_CONDA로 직접 지정 가능.
if ! command -v conda >/dev/null 2>&1; then
  for c in "$SPECVERIFY_CONDA" "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/miniforge3"; do
    if [ -n "$c" ] && [ -x "$c/bin/conda" ]; then export PATH="$c/bin:$PATH"; break; fi
  done
fi
eval "$(conda shell.bash hook)"
conda activate "${SPECVERIFY_CONDA_ENV:-specsamp}"

export CUDA_HOME="$CONDA_PREFIX"
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6}"
# 확장 빌드 캐시는 저장소 안 build/ (arch 목록별)
_ARCH_KEY="sm$(echo "$TORCH_CUDA_ARCH_LIST" | tr -d '.' | tr ';' '_')"
export TORCH_EXTENSIONS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/build/torch_extensions/$_ARCH_KEY"
unset _ARCH_KEY
# conda toolkit의 driver stub(lib/stubs): FlashInfer JIT 링크(-lcuda)용. 실행 시에는 시스템 libcuda를 쓴다.
export LIBRARY_PATH="$CUDA_HOME/lib/stubs:$CUDA_HOME/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
