#!/bin/bash
# 새 클러스터에서 한 번 실행하는 준비 (login 노드, GPU 불필요). 각 단계는 이미 되어 있으면 건너뛴다.
#   1) conda env 'specsamp' 생성 (env/environment.yml)
#   2) Wagner 비교 대상 소스 (third_party/)
#   3) CUDA extension 미리 빌드 (TORCH_CUDA_ARCH_LIST 기본 8.6;8.9 → job이 노드마다 다시 빌드하지 않게)
#   4) ptxas 자원 표 (results/resources/ptxas_sm{86,89}.csv)
#   5) HF 모델·데이터셋 미리 받기 (dump job 시간을 줄임. --no-download로 건너뜀)
#   6) --smoke: GPU 종류마다 짧은 확인 job (환경 기록 + 전체 테스트) 제출
#
# Usage: bash env/setup_cluster.sh [--smoke] [--no-download]
set -eo pipefail
cd "$(dirname "$0")/.."
SMOKE="" DOWNLOAD=1
for a in "$@"; do
  case $a in --smoke) SMOKE=1 ;; --no-download) DOWNLOAD="" ;; *) echo "모르는 인자 $a"; exit 1 ;; esac
done
mkdir -p logs

# conda 찾기 (env/activate.sh와 같은 규칙)
if ! command -v conda >/dev/null 2>&1; then
  for c in "$SPECSAMP_CONDA" "$HOME/anaconda3" "$HOME/miniconda3"; do
    if [ -n "$c" ] && [ -x "$c/bin/conda" ]; then export PATH="$c/bin:$PATH"; break; fi
  done
fi
command -v conda >/dev/null || { echo "conda를 찾지 못함: SPECSAMP_CONDA=<conda 설치 경로>"; exit 1; }

echo "== 1) conda env"
if conda env list | awk '{print $1}' | grep -qx specsamp; then echo "skip (specsamp 있음)"
else conda env create -f env/environment.yml; fi

source env/activate.sh
echo "TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST  TORCH_EXTENSIONS_DIR=$TORCH_EXTENSIONS_DIR"

# dump 입력(data/)은 /home 할당량을 피해 SPECSAMP_STORE 아래에 두고 심볼릭 링크로 연결한다.
mkdir -p "$SPECSAMP_STORE/SDKernelOptimization/data" "$HF_HUB_CACHE" "$HF_DATASETS_CACHE"
if [ ! -e data ]; then ln -s "$SPECSAMP_STORE/SDKernelOptimization/data" data
elif [ ! -L data ]; then echo "경고: data/가 실제 폴더임 (링크로 바꾸려면 내용을 $SPECSAMP_STORE/SDKernelOptimization/data로 옮긴 뒤 삭제)"; fi
# ~/.cache/huggingface → HF_HOME 링크: 환경변수 없이 실행한 코드(다른 프로젝트 포함)도 같은 위치를 쓰게 한다.
# 이미 실제 폴더가 있으면 내용을 HF_HOME으로 합친 뒤 지워야 하므로(용량 큼) 자동으로 하지 않고 안내만 한다.
mkdir -p "$HOME/.cache"
if [ ! -e "$HOME/.cache/huggingface" ]; then ln -s "$HF_HOME" "$HOME/.cache/huggingface"
elif [ ! -L "$HOME/.cache/huggingface" ]; then
  echo "경고: ~/.cache/huggingface가 실제 폴더임 → rsync -a ~/.cache/huggingface/ $HF_HOME/ 로 합치고 확인한 뒤 지우고 링크로 바꿀 것"
fi
echo "data -> $(readlink -f data)  HF_HOME=$HF_HOME  (~/.cache/huggingface -> $(readlink -f "$HOME/.cache/huggingface"))"

echo "== 2) third_party"
bash env/fetch_third_party.sh

echo "== 3) extension 빌드 (처음이면 수 분)"
python -c "from specsamp import kernels; kernels.ext(); print('ok specsamp_kernels')"

echo "== 4) ptxas 자원"
python scripts/ptxas_resources.py --archs 86 89

if [ -n "$DOWNLOAD" ]; then
  echo "== 5) HF 모델·데이터셋 (HF_HUB_CACHE=$HF_HUB_CACHE)"
  python - <<'EOF'
from huggingface_hub import snapshot_download
from bench.spec_workloads import DEFAULT, MODELS, PAIRS, prompts
names = set()
for w in DEFAULT:
    kind, arg = w.source.split("-", 1)
    names |= set(PAIRS[arg]) if kind == "model" else {arg}
for n in sorted(names):
    snapshot_download(MODELS[n], allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "tokenizer*"])
    print("ok", MODELS[n])
for d in sorted({w.dataset for w in DEFAULT}):
    prompts(d, 1)
    print("ok dataset", d)
EOF
fi

if [ -n "$SMOKE" ]; then
  echo "== 6) 확인 job"
  source env/cluster.sh
  for g in $GPU_TYPES_DEFAULT; do
    sbatch --parsable -J "specsamp-smoke-$g" $(sb_gpu "$g") --mem=$SB_MEM -t 01:00:00 -o "logs/smoke-$g-%j-%N.out" \
      --wrap="bash -c 'set -eo pipefail; source env/activate.sh && $GPU_INFO && python env/collect_env.py && python -m pytest tests/ -q -p no:warnings'"
  done
  echo "결과: logs/smoke-*.out"
fi
echo "done"
