# Usage: source env/activate.sh
# specsamp 환경을 켜고 CUDA extension 빌드 변수를 설정한다.
eval "$(conda shell.bash hook)"
conda activate specsamp

export CUDA_HOME="$CONDA_PREFIX"
export PATH="$CUDA_HOME/bin:$PATH"
# n01 A6000(8.6), n03 RTX PRO 6000(12.0). SASS를 직접 만들어 driver 550에서 PTX JIT를 피한다.
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6;12.0}"
# NFS 공유 폴더에서 노드끼리 빌드 캐시가 충돌하지 않도록 노드별로 분리한다.
export TORCH_EXTENSIONS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/build/torch_extensions/$(hostname -s)"
# conda toolkit은 driver stub을 lib/stubs에 둔다. FlashInfer JIT 링크(-lcuda)용이며,
# 실행 시에는 LD_LIBRARY_PATH가 아니므로 시스템의 실제 libcuda가 쓰인다.
export LIBRARY_PATH="$CUDA_HOME/lib/stubs:$CUDA_HOME/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
