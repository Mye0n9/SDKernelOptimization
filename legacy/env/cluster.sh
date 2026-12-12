# Usage: source env/cluster.sh   (bench/*.sh가 source 한다)
# 클러스터마다 다른 Slurm 설정을 한곳에 모은다. GPU 종류 이름 → partition, gres, 제외 노드.
#
# 현재 클러스터 (login2, 2026-11-20 확인)
#   P2: RTX 3090 (sm_86, 82 SM, L2 6 MiB, 24 GB) b00–b31, 노드당 4장
#   P3: RTX 4090 (sm_89, 128 SM, L2 72 MiB, 24 GB) c00, c01, c03, 노드당 4장 — 이 프로젝트는 사용 안 함(11/22). c00은 job이 시작 즉시 실패(0:53, 로그 없음, 11/21)
#   driver 580.65 (CUDA 13.0), job 최대 12시간, DefMemPerNode=UNLIMITED(--mem 없으면 노드 메모리 전체를 요구)
# 이전 클러스터 이름(A6000, PRO6000; partition gpu)도 그대로 받는다.

# 문제 노드 (2026-11-20 확인)
#   b24: GPU 장치 파일 없음 (nvidia-smi "No devices were found")
#   b25: Slurm 밖의 죽은 프로세스가 GPU마다 약 13 GB를 잡고 있음 → 7B dump OOM
#   b30: 같은 증상(GPU에 약 13 GB, 2026-11-22 확인) → e2e 7B 모델 로드 OOM
#   b12: 같은 증상(GPU에 약 13.5 GB, 2026-11-27 확인) → GPU_GUARD가 job 중단
#   b07: job 안에서 nvidia-smi "No devices were found"(2026-11-27, b24와 같은 증상. 11/20에는 정상)
SB_EXCLUDE_P2=${SB_EXCLUDE_P2:-b07,b12,b24,b25,b30}
SB_EXCLUDE_P3=${SB_EXCLUDE_P3:-}
SB_CPUS=${SB_CPUS:-2}
SB_MEM=${SB_MEM:-32G}          # measure job
SB_MEM_DUMP=${SB_MEM_DUMP:-64G} # 모델 forward(7B 포함) dump job
GPU_TYPES_DEFAULT=${GPU_TYPES_DEFAULT:-"RTX3090"}  # 11/22: RTX 4090은 측정하지 않기로 함 (PROGRESS §7.4). 필요하면 인자로 RTX4090을 직접 준다
DUMP_GPU_DEFAULT=${DUMP_GPU_DEFAULT:-RTX3090}

# sb_gpu <GPU 종류> : 그 GPU 한 장을 요구하는 sbatch 인자 (partition, gres, 제외 노드, CPU)
sb_gpu() {
  local base
  case "$1" in
    RTX3090 | 3090) base="-p P2 --gres=gpu:rtx_3090:1${SB_EXCLUDE_P2:+ -x $SB_EXCLUDE_P2}" ;;
    RTX4090 | 4090) base="-p P3 --gres=gpu:rtx_4090:1${SB_EXCLUDE_P3:+ -x $SB_EXCLUDE_P3}" ;;
    A6000 | PRO6000) base="-p gpu --gres=gpu:$1:1" ;;  # 이전 클러스터
    *) echo "sb_gpu: 모르는 GPU 종류 '$1' (RTX3090 | RTX4090 | A6000 | PRO6000)" >&2; return 1 ;;
  esac
  echo "$base -c $SB_CPUS --mem=${SB_MEM:-64G}"  # 지정 안 하면 노드 메모리 전체(420 GB)를 요구해 다른 job이 있는 노드에 못 들어간다
}

# 측정 job 앞에 붙이는 GPU 정보 출력 (로그에 남김)
# 시작할 때 GPU 메모리를 이미 누가 쓰고 있으면(Slurm 밖 프로세스) 경고한다. 노드 이름과 사용량을 로그에 남긴다.
GPU_INFO="nvidia-smi --query-gpu=name,clocks.max.sm,power.limit,temperature.gpu,memory.used --format=csv && \
U=\$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) && \
{ [ \"\$U\" -lt 2048 ] || echo \"경고: \$(hostname -s) GPU에 이미 \${U} MiB 사용 중 (Slurm 밖 프로세스) → env/cluster.sh SB_EXCLUDE_P2/P3에 추가 고려\"; }"
# dump job용: 이미 2 GiB 넘게 쓰고 있으면 바로 실패 (모델 forward가 OOM으로 한참 뒤 실패하는 것보다 빠름)
GPU_GUARD="U=\$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) && \
{ [ \"\$U\" -lt 2048 ] || { echo \"중단: \$(hostname -s) GPU에 이미 \${U} MiB 사용 중 (Slurm 밖 프로세스) → env/cluster.sh SB_EXCLUDE_P2/P3에 추가 후 다시 제출\"; exit 3; }; }"
