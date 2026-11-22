# Usage: source env/activate.sh
# specsamp 환경을 켜고 CUDA extension 빌드 변수를 설정한다.

# conda가 PATH에 없으면(sbatch, 비대화형 셸) 흔한 설치 위치에서 찾는다. SPECSAMP_CONDA로 직접 지정 가능.
if ! command -v conda >/dev/null 2>&1; then
  for c in "$SPECSAMP_CONDA" "$HOME/anaconda3" "$HOME/miniconda3" /data3/myeongseopkim/miniconda3; do
    if [ -n "$c" ] && [ -x "$c/bin/conda" ]; then export PATH="$c/bin:$PATH"; break; fi
  done
fi
eval "$(conda shell.bash hook)"
conda activate specsamp

export CUDA_HOME="$CONDA_PREFIX"
export PATH="$CUDA_HOME/bin:$PATH"
# SASS를 직접 만들어 PTX JIT를 피한다. 현재 클러스터: RTX 3090(8.6), RTX 4090(8.9).
# 이전 클러스터: A6000(8.6), RTX PRO 6000(12.0) → TORCH_CUDA_ARCH_LIST="8.6;12.0"으로 덮어쓴다.
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6;8.9}"
# 빌드 캐시는 arch 목록별로 하나를 노드끼리 공유한다(노드가 30개라 host별이면 노드마다 다시 빌드한다).
# login 노드에서 한 번 미리 빌드해 두면 job은 빌드 없이 불러온다(env/setup_cluster.sh).
# torch가 소스·옵션 hash로 재빌드 여부를 정하고 lock 파일로 동시 빌드를 막는다.
# job이 빌드 중 죽어 lock이 남으면: rm build/torch_extensions/<arch>/specsamp_kernels/lock
_ARCH_KEY="sm$(echo "$TORCH_CUDA_ARCH_LIST" | tr -d '.' | tr ';' '_')"
export TORCH_EXTENSIONS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/build/torch_extensions/${SPECSAMP_EXT_KEY:-$_ARCH_KEY}"
unset _ARCH_KEY
# 큰 파일 저장 위치 (/home 할당량이 작음). HF 관련 파일(모델·데이터셋·xet·modules·token)은 모두 $SPECSAMP_STORE/huggingface 하나에 둔다.
#   HF_HOME           = $SPECSAMP_STORE/huggingface
#   HF_HUB_CACHE      = $HF_HOME/hub       (모델, 데이터셋 파일: hf_hub_download)
#   HF_DATASETS_CACHE = $HF_HOME/datasets  (datasets 라이브러리를 쓸 때)
# ~/.cache/huggingface도 이 폴더를 가리키는 링크다(env/setup_cluster.sh). 환경변수 없이 실행한 다른 코드도 같은 곳을 쓴다.
# dump 입력은 data/ → $SPECSAMP_STORE/SDKernelOptimization/data 링크.
export SPECSAMP_STORE="${SPECSAMP_STORE:-/shared/s3/lab07/myeongseopkim}"
export HF_HOME="${HF_HOME:-$SPECSAMP_STORE/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
# conda toolkit은 driver stub을 lib/stubs에 둔다. FlashInfer JIT 링크(-lcuda)용이며,
# 실행 시에는 LD_LIBRARY_PATH가 아니므로 시스템의 실제 libcuda가 쓰인다.
export LIBRARY_PATH="$CUDA_HOME/lib/stubs:$CUDA_HOME/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
