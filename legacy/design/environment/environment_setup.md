# 프로젝트 환경 구축 개요

## Pre-method 검증(P0–P6)과 Proposal 실험을 위한 실행 환경

**작성일:** 2026-11-02  
**연결 문서:** `design/pre_analysis/pre_analysis.md`, `design/proposal/proposal.md`  
**상태:** 1·3단계 진행. §2의 표는 처음에 로그인 노드(master)에서 확인한 값이다(`n03:/data3`는 NFS 마운트였다). 실제 실험 노드와 확정된 환경은 §0을 따른다.

## 0. 확정된 실행 환경 (2026-11-02)

| 노드 | GPU | Driver (CUDA 상한) | 비고 |
|---|---|---|---|
| master | RTX 4090 ×3, sm_89 | 550.127.05 (12.4) | 로그인 노드. 환경 생성·빌드 확인용 |
| n01 | RTX A6000 ×8, sm_86, 48 GB | 550.127.05 (12.4) | 실험 노드 후보. `RmProfilingAdminOnly: 1`. 11/02 빈 GPU가 있어도 작업이 들어가지 않음 |
| n02 | RTX A6000 ×8, sm_86, 48 GB (84 SM, L2 6 MiB) | 550.127.05 (12.4) | n01과 같은 GPU. **smoke test 통과(11/02)** |
| n03 | RTX PRO 6000 ×8 (Blackwell) | 미확인 (GPU 전부 할당 중) | Blackwell은 CUDA ≥ 12.8 필요 |

- 환경: `conda env create -f env/environment.yml` → `specsamp` (Python 3.11, torch 2.8.0+cu128, conda CUDA toolkit 12.8.1, ninja)
- n03의 Blackwell 때문에 cu128로 통일했다. driver 550 노드에서는 CUDA minor version compatibility로 동작하며, PTX JIT를 피하려고 extension은 `TORCH_CUDA_ARCH_LIST="8.6;12.0"`으로 SASS를 직접 만든다.
- 사용: `source env/activate.sh` (CUDA_HOME, arch, 노드별 extension 빌드 캐시 설정)
- 확인: `sbatch -w n01 env/smoke_test.sbatch` / `sbatch -w n03 env/smoke_test.sbatch`. 로그는 `logs/`
- Slurm QOS `normal`: 사용자당 CPU 8, GPU 4, 메모리 80 GB, 최대 2일. 작업당 CPU는 최대 2개(`-c 2`)로 둔다.

## 1. 환경이 충족해야 할 요구사항

두 문서에서 환경에 대한 요구만 추리면 다음과 같다.

| 요구 | 출처 | 환경에 주는 의미 |
|---|---|---|
| 단일 NVIDIA GPU, CUDA C++ + PyTorch extension | proposal §2 | PyTorch의 CUDA 버전과 major가 같은 `nvcc`, `ninja`, C++ 컴파일러 |
| Wagner exact 코드, FlashInfer API, vLLM sampler 경로 | pre §3, proposal §3 | 고정 commit/release로 확보하고 서로 의존성이 섞이지 않게 분리 |
| Nsight Systems / Nsight Compute | pre §4, proposal §4 | GPU 아키텍처를 지원하는 버전, **성능 카운터 접근 권한** |
| 버전·commit·GPU·빌드 옵션 고정 | pre §2, proposal §4 | `environment.json`, `baseline_manifest.csv`를 자동 생성 |
| FP64 참조, 10만 회 이상 분포 검정 | pre §7 | NumPy/SciPy, 고정 seed 관리 |
| 실제 draft/target 쌍의 p/q 추출 | pre §8 | `transformers`, 로컬 모델 캐시, vocabulary 정합성 확인 |
| CUDA events, 5회 이상 독립 세션, paired 결과 | pre §6 | 공용 벤치마크 harness와 원시 결과 저장 형식 |

## 2. 현재 서버 상태 (2026-11-02 확인)

| 항목 | 확인 값 | 판단 |
|---|---|---|
| GPU | RTX 4090 × 3 (Ada, sm_89, 24 GB) | 단일 GPU 실험에 충분. 실험 GPU 1개를 고정한다. |
| Driver | 550.127.05, 지원 CUDA ≤ 12.4 | **CUDA 12.4 이하 런타임만 사용 가능** |
| GPU 사용 | 확인 시점 세 GPU 모두 0%, 1 MiB | 공용 서버이므로 측정 직전마다 다시 확인 |
| CPU / RAM | 64 threads / 503 GB | 충분 |
| 디스크 `/data3` | 7.0 TB 중 988 GB 여유(86% 사용) | trace·logits 저장량 관리 필요 |
| base conda python | torch 2.13.0+cu130 | **driver보다 높은 CUDA → `cuda.is_available()=False`, 사용 불가** |
| conda env `spec` | torch 2.6.0+cu124, triton 3.2.0, transformers 4.53.3, CUDA 사용 가능 | 출발점으로 쓸 수 있으나 다른 작업용 환경일 수 있으므로 복제 권장 |
| 기본 `nvcc` | `/usr/local/cuda` → 11.7, PATH에 없음 | sm_89 미지원, torch cu124와 major 불일치 → 사용하지 않음 |
| HPC SDK 23.3 | nvcc 11.8 / 12.0, ncu 2023.1, nsys 포함 | 임시 대안. 가능하면 12.4 toolkit을 별도 설치 |
| 프로파일링 권한 | `RmProfilingAdminOnly: 1` | **ncu가 일반 사용자로 카운터를 읽지 못한다. P2의 핵심 blocker** |
| 로컬 모델 캐시 | Qwen2.5-0.5B/1.5B/3B/7B, Llama-3.1-8B-Instruct, SmolLM2-135M/360M/1.7B 등 | P6 후보 쌍을 새로 받지 않고 시작 가능 |
| 프로젝트 폴더 | git 저장소가 아님 | commit SHA를 남기려면 `git init` 필요 |

## 3. 소프트웨어 스택 구성

### 3.1 Conda 환경 분리

baseline 라이브러리가 PyTorch 버전을 끌어올리거나 내리는 일을 막기 위해 환경을 나눈다.

| 환경 | 용도 | 핵심 구성 |
|---|---|---|
| `specsamp` (주 환경) | 직접 구현한 eager/lazy CUDA 커널, FP64 참조, 벤치마크, 정확성 검증, Wagner 코드, FlashInfer | `spec`을 복제(`conda create --clone spec`)하거나 torch 2.6.0+cu124로 새로 구성. conda로 `cuda-nvcc`/`cuda-toolkit` 12.4 설치, `ninja`, `numpy`, `scipy`, `pandas`, `pytest`, `nvtx` |
| `specsamp-vllm` (선택) | vLLM rejection sampler의 실제 호출 경로 확인(P1) | torch 2.6 계열을 쓰는 vLLM release 하나를 고정. 전체 서버 기능은 쓰지 않는다. |

- FlashInfer는 torch 2.6 / CUDA 12.4와 맞는 release를 골라 `specsamp`에 설치하고, 설치 직후 `chain_speculative_sampling` 호출이 sm_89에서 동작하는지 확인한다. JIT 빌드 방식이면 위의 12.4 `nvcc`를 사용한다.
- vLLM 설치가 torch를 바꾸려 하면 주 환경에 설치하지 않는다. 경로 분석만 필요하면 소스를 고정 commit으로 받아 해당 sampler 함수만 독립 실행하는 방법도 허용된다(pre §3).
- 설치가 끝나면 `pip freeze`와 `conda env export`를 `env/`에 저장한다.

### 3.2 CUDA toolkit과 빌드 설정

- PyTorch extension은 `torch.utils.cpp_extension`(JIT `load` 또는 `setup.py`)로 빌드한다.
- `CUDA_HOME`은 conda 환경의 12.4 toolkit을 가리키게 하고, `TORCH_CUDA_ARCH_LIST="8.9"`로 고정한다.
- 12.4 toolkit 설치가 막히면 HPC SDK의 `cuda/12.0`을 쓸 수 있다(major 12 일치). 이때 버전 경고를 기록하고 manifest에 실제 사용한 `nvcc` 경로를 남긴다.
- 빌드 옵션(`-O3`, `-lineinfo`, `--use_fast_math` 사용 여부)은 eager/lazy에 동일하게 적용하고 manifest에 기록한다. `-lineinfo`는 ncu 소스 대응에 필요하다.

### 3.3 프로파일러

| 도구 | 용도 | 준비할 것 |
|---|---|---|
| Nsight Systems | timeline, launch 수, CPU 동기화, `.item()` 위치 | HPC SDK 23.3의 `nsys` 또는 더 새 버전. NVTX 구간을 harness에 미리 넣는다. |
| Nsight Compute | DRAM bytes, occupancy, register/spill, warp stall | Ada 지원 버전(2023.1은 지원). **관리자에게 프로파일링 권한 허용 요청** |

`RmProfilingAdminOnly=1`을 해결하는 방법은 두 가지다. (1) 관리자가 driver 옵션 `NVreg_RestrictProfilingToAdminUsers=0`을 적용하거나, (2) 해당 명령만 `sudo`로 실행할 수 있게 해 준다. 둘 다 불가능하면 다음 대체 지표로 범위를 줄이고 문서에 한계를 적는다.

- 커널 시간: CUDA events, `torch.profiler`(CUPTI activity는 카운터 권한 없이도 대체로 동작하나 직접 확인 필요)
- 메모리 트래픽: 이론 bytes 계산 + 유효 대역폭 추정
- 레지스터/spill: `nvcc -Xptxas -v`, `cuobjdump --dump-resource-usage`
- 이론 occupancy: `cudaOccupancyMaxActiveBlocksPerMultiprocessor`

### 3.4 측정 안정성

- 실험 GPU를 `CUDA_VISIBLE_DEVICES`로 하나만 노출하고, 측정 전후 `nvidia-smi`로 다른 프로세스가 없는지 기록한다.
- clock 고정(`nvidia-smi -lgc`)은 root 권한이 필요하다. 가능하면 관리자에게 요청하고, 불가능하면 측정마다 SM/메모리 clock과 온도를 함께 기록한다.
- RTX 4090의 SM 수·L2 크기는 하드코딩하지 않고 `torch.cuda.get_device_properties`와 `nvidia-smi -q`로 수집해 `environment.json`에 넣는다.

## 4. 디렉터리 구조

```
Comp2_TermProject/
├── design/                  # 기존 계획 문서 (proposal, pre_analysis, methods, environment)
├── env/                     # environment.yml, requirements.lock, collect_env.py
├── third_party/             # 고정 commit으로 받은 외부 코드 (읽기 전용)
│   ├── optimized-speculative-sampling/   # Wagner exact 코드
│   └── vllm/                              # 경로 분석용 소스 (선택)
├── csrc/                    # 직접 작성하는 CUDA 커널과 바인딩 (eager, lazy, 공용 유틸)
├── specsamp/                # Python 패키지
│   ├── reference.py         # FP64 / PyTorch 참조 구현
│   ├── baselines.py         # Wagner, FlashInfer, vLLM 호출 래퍼 (동일 입출력 형식)
│   ├── inputs.py            # q=(1-λ)p+λr 합성 입력, 실제 q에서 후보 샘플링
│   └── ext.py               # CUDA extension 로더
├── bench/                   # CUDA events harness, shape grid 설정 파일
├── tests/                   # 정확성·분포 검정 (pytest)
├── profiling/               # nsys/ncu 실행 스크립트와 report 위치 규칙
├── scripts/                 # 실모델 p/q 추출 등 일회성 스크립트
└── results/
    ├── environment.json     # P0 산출물
    ├── baseline_manifest.csv
    ├── raw/                 # 원시 측정값 (세션·seed·shape별 JSONL)
    └── traces/              # .nsys-rep, .ncu-rep (용량 커서 git 제외)
```

`git init` 후 `results/traces/`, 대형 logits 덤프, `third_party/`의 빌드 산출물은 `.gitignore`에 둔다. `third_party/`는 submodule 또는 clone 후 SHA 기록 중 하나로 통일한다.

## 5. 공용 도구 (먼저 만들어 둘 것)

모든 P 단계가 같은 도구를 공유해야 결과를 비교할 수 있다.

| 도구 | 기능 | 사용 단계 |
|---|---|---|
| `env/collect_env.py` | GPU 이름·SM 수·L2·VRAM·driver·CUDA·torch·nvcc·라이브러리 버전·commit SHA·clock을 `environment.json`으로 저장 | P0, 모든 측정 시작 시 |
| `baseline_manifest.csv` | baseline별 release/commit, 호출 API, dtype, 포함 범위(A/B/C), eager/lazy 분류 | P0–P1 |
| 입력 생성기 `specsamp/inputs.py` | B·K·V·λ·seed로 p `[B,K+1,V]`, q `[B,K,V]`, 후보 ID 생성; 실제 수락 길이 기록 | P3–P6 |
| 공통 sampler 인터페이스 | 모든 구현이 `(cand_ids, q, p, rng) → (accepted_len, out_tokens)` 같은 형식을 따르도록 래핑 | P3–P5 |
| 벤치마크 harness `bench/` | warm-up, CUDA events, 전략 교대 실행, paired 기록, NVTX 구간, API 시간과 kernel 진단 시간 구분 | P2–P4 |
| 통계 유틸 | median/p95, paired speedup bootstrap CI, total variation 오차 | P4–P5 |

메모리 참고: 가장 큰 proposal shape(B=64, K=16, V=131072)에서 FP32 q는 512 MiB, p는 544 MiB이다. 24 GB에 여러 입력 묶음을 올려도 여유가 있지만, 실모델 logits 저장은 디스크 용량을 함께 계산한다.

## 6. 실모델 입력 준비 (P6)

로컬 캐시에 있는 후보는 다음과 같다. 사용 전 `config.json`의 `vocab_size`와 tokenizer의 token ID 매핑을 반드시 대조한다.

| 후보 쌍 (draft → target) | 확인할 점 |
|---|---|
| Qwen2.5-0.5B → Qwen2.5-1.5B / 3B | 같은 계열. 소형 쌍이라 단일 4090에서 가장 쉽다. |
| Qwen2.5-0.5B → Qwen2.5-7B | 7B는 LM head 크기가 소형 모델과 다를 수 있다. **embedding 행 수와 실제 tokenizer 크기 차이를 처리하는 방식을 정해야 한다.** |
| SmolLM2-135M/360M → SmolLM2-1.7B | 작은 V. 작은 vocabulary 구간 확인용 |
| Llama-3.1-8B-Instruct (target) | V가 proposal의 131072와 가깝다. 같은 tokenizer의 소형 draft는 캐시에 없어 추가 다운로드가 필요하다. |

p/q 추출 스크립트는 같은 prefix에서 draft 후보 경로를 만들고 target을 teacher-forcing으로 평가해 `[B,K+1,V]`와 정렬 정보를 저장한다(pre §8). 저장 dtype과 temperature 적용 시점을 manifest에 남긴다.

## 7. 구축 순서와 일정

pre_analysis §10의 일정(11/03 P0–P1)에 맞춰 환경 구축은 11/03 안에 끝내는 것을 목표로 한다.

| 순서 | 작업 | 완료 확인 |
|---|---|---|
| 1 | `git init`, 디렉터리 생성, `.gitignore` | 첫 commit SHA 존재 |
| 2 | 관리자에게 ncu 카운터 권한과 clock 고정 가능 여부 문의 (먼저 보내 두기) | 답변 또는 대체 경로 결정 |
| 3 | `specsamp` 환경 생성, CUDA 12.4 toolkit·ninja 설치 | `torch.cuda.is_available()`; `nvcc --version` 12.x |
| 4 | 빈 CUDA extension 하나를 빌드하고 sm_89에서 실행 | `TORCH_CUDA_ARCH_LIST=8.9` 빌드 성공, 결과 일치 |
| 5 | Wagner 코드 clone(commit 고정), 빌드·예제 실행 | manifest에 SHA와 실행 명령 기록 |
| 6 | FlashInfer 설치, `chain_speculative_sampling` 소규모 호출 | 출력 shape·dtype 기록 |
| 7 | (선택) vLLM 소스 고정, rejection sampler 경로 독립 실행 | eager/lazy 분류 근거 trace |
| 8 | `collect_env.py`로 `environment.json` 생성 | P0 산출물 완료 |
| 9 | nsys로 baseline 하나의 timeline 확보, ncu 단일 커널 시험 | 권한 문제 여부 확정 |
| 10 | 입력 생성기·harness·FP64 참조 뼈대 작성 | 12개 screening shape가 한 명령으로 실행됨 |

## 8. 위험 요소와 대응

| 위험 | 영향 | 대응 |
|---|---|---|
| ncu 권한이 끝내 허용되지 않음 | DRAM bytes, occupancy, stall 등 P2 지표 상실 | §3.3의 대체 지표 사용, 보고서에 한계 명시 |
| FlashInfer/vLLM이 torch 2.6 + cu124와 맞지 않음 | baseline 비교 불가 | 맞는 과거 release를 찾거나 vLLM은 소스 경로 분석으로 축소. 최소 구성(Wagner + 최신 baseline 1개, pre §3)만 지킨다. |
| driver 상한(CUDA 12.4) | 최신 wheel(cu126 이상) 사용 불가 | 모든 패키지를 cu124 이하 빌드로 맞춘다. driver 업그레이드는 공용 서버라 기대하지 않는다. |
| 공용 GPU 사용자 경합 | 측정 변동 증가 | 측정 전후 GPU 상태 기록, 세션 교대 실행, 이상치 세션은 원인과 함께 표시 |
| 디스크 여유 부족 | trace·logits 저장 실패 | trace는 필요한 구간만 수집, 대형 덤프는 압축·정리 규칙 마련 |
| 기존 `spec` 환경 변경으로 다른 작업 손상 | 다른 프로젝트 재현성 훼손 | 복제한 `specsamp`에서만 설치 |

## 9. 단계별 환경 의존성 요약

| 단계 | 반드시 필요한 환경 요소 |
|---|---|
| P0 | `collect_env.py`, git, manifest 형식 |
| P1 | Wagner 코드, FlashInfer, (선택) vLLM 소스, nsys |
| P2 | harness + NVTX, nsys, ncu 권한(또는 대체 지표) |
| P3–P4 | CUDA extension 빌드 체인, 입력 생성기, paired 측정 harness |
| P5 | FP64 참조, 통계 유틸, 고정 seed 관리 |
| P6 | transformers, 로컬 모델, p/q 추출 스크립트, vocabulary 정합성 검사 |
