# 진행 기록 (PROGRESS)

> 이 파일은 진행 상황, 결과, 결정 사항, 환경 이전 방법을 한곳에 모은다. 새 서버나 새 작업 세션에서 이어 갈 때 이 파일부터 읽는다.
> **최종 갱신:** 2026-11-20 · 기준 commit `37025d7` 이후 · 저장소 https://github.com/Mye0n9/SDKernelOptimization (`master`)

## 0. 한눈에 보기

| 항목 | 상태 |
|---|---|
| 커널 | Fused-Eager(S1), Lazy(S2), Split-Lazy(S3), Logits-Fused(S4) 완료 · one-hot draft 경로, Greedy-Verify **구현 완료, GPU 검증 전** |
| 정확성 | S1–S4: tests 95개 통과 (A6000 n01, PRO 6000 n05, commit `aaa54c4`) · `tests/test_onehot.py` **미실행** |
| 측정 (합성 입력) | 두 GPU에서 compare + sweep + 오버헤드 분해 완료 (`*_v2_*`) |
| 측정 (실제 Qwen logits) | 0.5B→1.5B, 0.5B→7B · 두 GPU 완료 (`qwen_v1_`) |
| 여러 SD 방식 (1단계) | `bench/spec_workloads.py` + `bench/spec_pipeline.sh` **구현만, 미실행** |
| 그림 | Fig 1–6 (`figures/out/`) |
| 남은 큰 일 | spec_workloads 실행 → ablation → Roofline → decoding step 측정 → 발표(12/07) · 보고서(12/13) |

**다음에 할 일 (순서대로)**
1. 새 커널 정확성: `python -m pytest tests/test_onehot.py -q` (GPU 노드에서)
2. SD workload 측정: `bash bench/spec_pipeline.sh sw_v1_ A6000 PRO6000` → `python -m bench.spec_workloads report ...`
3. 실제 logits에서 불일치 1–2건(§5.5) 원인 확인
4. ablation(`__expf`/`expf`, cache hint, RNG, last-block vs 별도 커널), Roofline, Qwen decoding loop step 시간

---

## 1. 목표와 범위

- 대상: **exact token-wise chain speculative sampling의 검증 단계**(logits → tokens). 후보 K개를 target 분포로 수락/거부하고, 첫 거부 위치에서 max(p−q, 0)로 보정 토큰, 전부 수락이면 p_K에서 bonus 토큰을 뽑는다(Leviathan et al.). 결과 분포가 target과 정확히 같아야 한다.
- 비교 대상: FlashInfer `chain_speculative_sampling`(v0.7.2.post1), vLLM v1 rejection sampler(이식본, commit `5689c27`), Wagner exact(B=1 전용). logits 입력이면 PyTorch softmax를 앞에 붙인다.
- 설계 문서: `design/proposal/proposal_final.md` (일정: 11/29 ablation·Roofline·baseline 비교, 12/07 발표, 12/13 보고서·코드).

## 2. 타임라인

| 날짜 | 내용 | commit |
|---|---|---|
| 11/02 | 환경(`specsamp`), FP64 reference, 합성 입력, 비교 대상 래퍼, P1 경로 분석 | `fffbf23`–`685a626` |
| 11/03–11/08 | P2 설계, 제안서(영/한, PDF), decoding step 중 sampler 비중 측정(n03) | `0ff3b3f`–`3217c23` |
| 11/09 | S1/S2/S4 커널과 테스트, stage 비교·sweep, 오버헤드 분해, CUDA Graph 기준 측정, ptxas 자원 | `5208086`–`ab9bfc6` |
| 11/09 | S3(Split-Lazy) 커널, 호출 단위 cold/warm L2 측정(percall), GPU 종류별 파이프라인, A6000·PRO 6000 비교 | `90b3c80`–`cd967ed` |
| 11/09–11/10 | 실제 Qwen2.5 logits dump·측정 (A6000 n02, PRO 6000 n05) | `0e06a08` |
| 11/12 | 키워드 이름, 설명 그림 Fig 1–6 | `3a04b44` |
| 11/20 | one-hot draft 경로, Greedy-Verify, vLLM no-draft/greedy 경로, SD workload 모듈, README, GitHub 연동 | `37025d7` |

## 3. 구현 현황

### 3.1 커널 (`csrc/specsamp/kernels.cu`, `common.cuh`)

| 키워드 (id) | grid | 핵심 | 기본 설정 |
|---|---|---|---|
| Fused-Eager (s1) | (K+1, B) | 위치마다 block이 보정 토큰을 미리 뽑고, 마지막 block(atomic counter)이 첫 거부 위치 선택 | block 1024, vec |
| Lazy (s2) | B | warp lane K개가 동시에 수락 판정 → `__ballot_sync`/`__ffs`로 j → 행 j만 reduce + scan(조기 종료) | block 1024, vec |
| Split-Lazy (s3) | (G, B) | 행 j를 G개 block이 나눠 부분합 → 마지막 block이 G개 합을 scan해 구간 선택 → 그 구간만 scan | block 256, G = clamp(⌈4·SM/B⌉, 16, 128) |
| Logits-Fused (s4) | B·(2K+1)·G | 구간별 online softmax (m, Σexp) → 마지막 block이 LSE 병합, log-domain 수락, lazy 샘플링. FP32 확률 텐서 없음 | block 1024, G = min(⌈2·SM/(B(2K+1))⌉, V/16384) |
| *(one-hot)* `*_onehot` | 위와 같음 | q = e_x: 수락 확률 p(x), residual = p에서 x만 0. draft 행을 읽지 않음(s4는 행 K+1개만) | 위와 같음 |
| Greedy-Verify (greedy) | B·(K+1)·G | 행별 argmax를 G개 구간으로 나눠 계산(첫 최댓값 규칙) → 첫 불일치 j에서 argmax_j | block 1024, G는 s4 규칙(행 K+1) |

- 공통: 16-byte vectorized load(fp32 4개, bf16 8개), warp-shuffle reduce/scan, 커널 내부 Philox(`curand_init(seed, b, offset+slot)`, 호출당 offset 64), 외부 uniform을 넣으면 reference와 token 단위 대조 가능.
- 확률 입력 커널은 draft policy 템플릿(`DenseDraft` / `OneHotDraft`), s4는 `ONEHOT` 템플릿 플래그.
- 빌드: `torch.utils.cpp_extension` JIT, `-O3 -lineinfo --expt-relaxed-constexpr`, `TORCH_CUDA_ARCH_LIST="8.6;12.0"`(SASS 직접 생성).

### 3.2 Python (`specsamp/`)
- `kernels.py`: `s1_eager … s4_logits`, `*_onehot`, `greedy_verify`, 키워드 별칭(`lazy`, `split_lazy`, `logits_fused`, `*_onehot`), `auto_row_split`, `auto_lse_split`.
- `names.py`: id → 키워드 표시 이름(`label()`). 결과 파일은 id를 유지한다.
- `reference.py`(FP64), `baselines.py`(FlashInfer, vLLM, Wagner 래퍼), `vllm_port.py`(vLLM Triton 커널 이식: stochastic + NO_DRAFT_PROBS + greedy), `inputs.py`(합성 입력 q=(1−λ)p+λr).

### 3.3 측정 코드 (`bench/`)

| 모듈 | 용도 | 결과 위치 |
|---|---|---|
| `percall.py` | 합성 입력, 호출 단위 cold/warm, compare / sweep / sweep_s3, shard | `results/percall/<host>/`, merge 후 `results/percall/<tag>*_summary.csv` |
| `overhead.py` | eager / seed 고정 / graph / host 시간, CUPTI kernel 수 | `results/overhead/<host>/` |
| `qwen_logits.py` | 실제 Qwen logits dump·측정·report | `data/qwen_logits/*.pt`(git 제외), `results/qwen_logits/` |
| `spec_workloads.py` | (데이터셋, draft 방식, T) workload dump·측정·report | `data/spec_workloads/*.pt`(git 제외), `results/spec_workloads/` |
| `cross_gpu.py` | GPU 간 compare 배율, sweep 기본값 손해 | `results/cross_gpu/` |
| `graphable.py` | CUDA Graph로 capture 가능한 호출 목록(FIXED, FIXED_ONEHOT, FIXED_GREEDY) | – |
| `pipeline.sh`, `qwen_pipeline.sh`, `spec_pipeline.sh`, `submit_shards.sh` | Slurm 제출 | `logs/`(git 제외) |

### 3.4 테스트 (`tests/`)
- `test_kernels.py`, `test_baselines.py`: S1–S4, 비교 대상 (95개 통과, 두 GPU).
- `test_onehot.py`: one-hot = dense(one-hot q) = FP64 reference, Logits-Fused one-hot LSE, 수락률 = p(x) 분포 검사, Greedy-Verify = torch argmax = vLLM greedy, 동률 규칙, PLD. **미실행.**

## 4. 측정 방법과 이유

| 결정 | 이유 (발견한 문제) |
|---|---|
| **CUDA Graph replay 시간**을 기본 지표 | eager 호출은 host 오버헤드가 지배. FlashInfer eager 88–103 µs 중 GPU는 22–52 µs(A6000, V=32K, K=8). generator 상태 처리만 약 29 µs |
| **고정 buffer + 호출 단위 시간** (percall) | 입력 묶음 수백 개를 순환하면 (a) lazy 커널이 읽는 행이 L2에 남아 S3가 9–15배 부풀고, (b) 수 GB 순환은 TLB miss로 S2 B=1이 103 µs(flush 방식 25 µs)로 부풂 |
| **cold / warm 둘 다** | cold: 호출 전 L2의 4배(최소 64 MiB) buffer를 0으로 써서 비움. warm: 직전에 같은 입력을 읽은 상태(작은 B에서 LM head 직후와 비슷) |
| 세션 5회, 세션 안 순서 무작위, paired bootstrap 95% CI | 노드·시간 변동을 같은 조건 안에서 상쇄 |
| graph 8개가 seed(와 실제 logits면 요청 묶음)를 다르게 | 거부 위치·난수에 따른 변동을 평균. B=1에서 한 요청에 결과가 좌우되지 않게 |
| shard마다 ANCHOR (16, 8, 151936) | 노드 간 편차 확인(같은 노드 GPU 간 1–3%) |
| 정확성: 같은 uniform으로 FP64 reference와 token 대조 | FP32 누적 vs FP64 cumsum의 CDF 경계 차이만 허용(1 + 0.1%·B) |

한계: Blackwell event 해상도 약 2.05 µs(cold 값이 양자화됨) · n03에서 CUPTI kernel 기록 누락 → graph 시간 사용 · 일부 노드만 측정(A6000 n01/n02, PRO 6000 n05).

## 5. 결과

### 5.1 합성 입력, 두 GPU (K=8, V=151936, cold, µs) — `results/percall/{a6000,pro6000}_v2_compare_summary.csv`

| 구현 | A6000 B=1 | 4 | 16 | 64 | PRO 6000 B=1 | 4 | 16 | 64 |
|---|---|---|---|---|---|---|---|---|
| FlashInfer | 95.7 | 103.4 | 111.6 | 196.6 | 90.2 | 93.2 | 101.1 | 124.9 |
| Lazy | 65.5 | 66.6 | 89.1 | 189.4 | 55.6 | 59.3 | 63.6 | 111.3 |
| Split-Lazy | 10.2 | 17.4 | 45.1 | 130.0 | 10.9 | 14.2 | 25.3 | 73.5 |
| Softmax + FlashInfer | 217.1 | 434.2 | 1436.7 | 5486.6 | 174.1 | 206.7 | 434.2 | 2509.8 |
| Logits-Fused | 62.5 | 84.0 | 184.8 | 596.0 | 48.5 | 59.4 | 110.5 | 299.0 |

- 같은 구현 수준에서 Lazy > Fused-Eager. Fused-Eager/Lazy 배율이 A6000에서 더 빨리 나빠짐(B=4: 0.57 vs 0.85, B=64: 0.13 vs 0.17).
- Split-Lazy가 Lazy의 병렬도 부족(block = B개)을 해소. 이득은 B가 커질수록 줄고, SM이 적은 A6000에서 더 빨리 줄어듦.
- A6000(L2 6 MiB)은 warm ≈ cold. PRO 6000(L2 128 MiB)은 warm 이득이 큼.
- Logits-Fused 이득은 A6000 중·대 B에서 더 큼(B=16: 7.8배 vs 3.9배): softmax 결과가 작은 L2에 안 들어가 DRAM 왕복.

### 5.2 hyperparameter sweep — `results/cross_gpu/sweep_defaults.csv`
- 기본 설정은 조건별 최적 대비 geomean 0–3% 손해(최대 약 17%). 두 GPU에서 가장 좋은 고정 설정이 같음: Fused-Eager·Lazy b1024/vec, Split-Lazy b256/G32, Logits-Fused b1024/G1. S4 자동 G는 약 2–4% 손해.

### 5.3 자원 (ptxas) — `results/resources/ptxas_sm{86,120}.csv`
- 기본 설정은 두 아키텍처 모두 spill 0. sm_120에서 6개 변형이 8–16 B spill. block 1024는 이론 occupancy 0.67이지만 grid가 SM 수보다 작아 행당 메모리 병렬성이 더 중요해 가장 빠름.

### 5.4 실제 Qwen logits (K=8, V=151936, cold, µs) — `results/qwen_logits/{n02,n05}/qwen_v1_compare_summary.csv`
입력: ShareGPT 64 요청, target이 T=1로 32 토큰 생성한 뒤 draft 0.5B가 후보 8개, target 1.5B(또는 7B) 검증.

| 구현 (0.5B→1.5B) | A6000 B=1 | 4 | 16 | 64 | PRO 6000 B=1 | 4 | 16 | 64 |
|---|---|---|---|---|---|---|---|---|
| FlashInfer | 59.4 | 61.4 | 73.7 | 157.7 | 58.0 | 59.4 | 72.5 | 102.4 |
| Lazy | 28.7 | 32.8 | 58.9 | 140.3 | 26.6 | 28.7 | 41.0 | 77.8 |
| Split-Lazy | 11.3 | 17.4 | 44.0 | 122.9 | 10.2 | 13.1 | 24.6 | 71.7 |
| Softmax + FlashInfer | 179.2 | 393.2 | 1402.9 | 5445.6 | 143.3 | 170.4 | 407.3 | 2495.4 |
| Logits-Fused | 39.9 | 67.6 | 165.4 | 555.0 | 28.7 | 43.0 | 92.2 | 278.5 |

입력 특성 (`qwen_v1_input_stats.csv`, K=8):

| | 실제 0.5B→1.5B | 실제 0.5B→7B | 합성 λ=0.5 |
|---|---|---|---|
| 평균 수락 길이 | 2.88 | 2.84 | 1.23 |
| p entropy (nats) | 1.93 | 1.49 | 9.93 |
| 보정 token id / V (중앙값) | 2.2% | 1.1% | 51% |

- 실제 입력에서는 보정 토큰이 vocab 앞쪽에 몰려 **lazy scan이 일찍 끝난다** → FlashInfer와 Lazy가 약 2배 빨라지고 Split-Lazy는 거의 그대로. Split-Lazy/Lazy 배율은 B=1에서 2.5–2.6배(합성 5–6배), B=64에서 약 1.1배.
- Split-Lazy는 여전히 가장 빠름(B=1에서 FlashInfer 대비 5.3–5.7배). Logits-Fused 이득은 실제 입력에서 더 큼(B=1: 4.5–5.0배, B=64: 9–10배).
- 두 GPU 모두 같은 양상. 결론: **합성 입력은 Split-Lazy 이득을 과대평가, Logits-Fused 이득은 과소평가**.
- 7B target의 LM head는 152064행 → 공통 151936행으로 자름(잘린 확률 질량 최대 3×10⁻⁷).

### 5.5 정확성 메모
- 실제 logits 1024개 검사 중 S1–S4 모두 1–2개 불일치(네 stage가 같은 요청). FP32/FP64 CDF 경계로 추정되나 **미확인**.

### 5.6 그림 (`figures/out/`, `bash figures/make_all.sh`)
| 파일 | 내용 |
|---|---|
| fig1a/1b_decomposition | 요청 하나의 데이터를 기법별로 어떤 block이 읽는지 |
| fig2_parallelism_model | block 수, DRAM 바이트, block당 critical path (분석 모델) |
| fig3_latency_qwen, fig4_speedup_real_vs_synthetic | 실측 지연, 기준 대비 배율(실제 vs 합성) |
| fig5_sequential_to_parallel | 순차 단계 → 병렬 연산 대응 (수락 루프 → ballot, 합 → 트리, 역CDF → 2단계 scan, softmax → online 병합) |
| fig6_depth_model_vs_measured | 순차 단계 수 vs 병렬 깊이(work-depth 모델)와 실측 |

## 6. 남은 작업

| 우선 | 작업 | 메모 |
|---|---|---|
| 1 | `tests/test_onehot.py` 실행 | one-hot·greedy 커널 첫 GPU 검증 |
| 1 | `spec_pipeline.sh` 실행 → report | workload 12개: 모델 쌍 4종, T 1.0/0.6/0, prompt lookup(one-hot), ShareGPT/HumanEval/GSM8K |
| 2 | 불일치 1–2건 원인 확인 | §5.5 |
| 2 | Logits-Fused 마지막 block 병목 | 행 j sampling을 Split-Lazy처럼 분할 (Fig 2c, Fig 6b) |
| 2 | ablation | `__expf` vs `expf`, cache hint, 내부 Philox vs 외부 uniform, last-block vs 별도 커널 |
| 2 | Roofline | 바이트·병렬도 모델 예측 vs 측정 |
| 3 | Qwen decoding loop step 시간 | proposal 약속 항목. 검증 단계만 교체해 tokens/s 비교 |
| 3 | DFlash / EAGLE | 전용 추론 코드 필요 → `--external name=path`로 입력 파일만 넣으면 측정 가능 |
| 3 | 트리 검증 (SpecInfer/Medusa/EAGLE tree) | 형제 후보 순차 루프 병렬화. 비교 대상 sgl-kernel `tree_speculative_sampling_target_only` |
| 3 | S3 Python wrapper 오버헤드 | eager host 약 14 µs vs GPU 6 µs (graph 사용 시 무관) |

## 7. 새 서버로 옮기기

### 7.1 체크리스트
```bash
git clone https://github.com/Mye0n9/SDKernelOptimization.git && cd SDKernelOptimization
conda env create -f env/environment.yml          # torch 2.8.0+cu128, flashinfer-python 0.7.2.post1, pyarrow ...
# conda가 PATH에 없으면 먼저: export PATH=<miniconda>/bin:$PATH  (env/activate.sh가 `conda shell.bash hook`을 씀)
export TORCH_CUDA_ARCH_LIST="<새 GPU의 compute capability>"   # 예: H100 9.0, A100 8.0, L40S 8.9. 기본값은 8.6;12.0
source env/activate.sh
bash env/fetch_third_party.sh                    # Wagner 비교 대상(테스트에 필요). --all 이면 FlashInfer/vLLM 소스도
python env/collect_env.py                        # results/environment/<host>.json
python -c "from specsamp import kernels; kernels.ext()"   # 커널 빌드 확인 (수 분)
python -m pytest tests/ -q                       # GPU 노드에서
```

### 7.2 서버마다 바꿔야 하는 것

| 항목 | 현재 값 | 위치 | 바꾸는 법 |
|---|---|---|---|
| GPU 아키텍처 | `8.6;12.0` | `env/activate.sh` | `TORCH_CUDA_ARCH_LIST` 환경변수로 덮어씀 |
| CUDA / driver | toolkit 12.8 (conda), driver ≥ 12.4(minor compat), Blackwell은 12.8 이상 필요 | `env/environment.yml` | driver가 12.8 미만이면 SASS 직접 생성으로 PTX JIT 회피(현재 방식) |
| Slurm GPU 이름 | `--gres=gpu:A6000:1`, `gpu:PRO6000:1` | `bench/*.sh` | 스크립트 인자 `<GPU 종류>`, `DUMP_GPU` |
| Slurm partition / 제한 | `-p gpu`, `-c 2`, `-t 03:00:00`–`04:00:00` | `bench/*.sh` | 이 클러스터는 사용자당 CPU 8 → 동시 job 4개. 다른 서버는 정책에 맞게 |
| conda 경로 | `/data3/myeongseopkim/miniconda3` | 로그인 셸 PATH, `figures/make_all.sh`의 `PY` | `PY=<python> bash figures/make_all.sh` |
| 빌드 캐시 | `build/torch_extensions/<host>` | `env/activate.sh` | 노드별 자동. NFS 공유여도 충돌 없음 |
| HF 캐시 | `~/.cache/huggingface` | 모델·데이터셋 | 없으면 자동 다운로드(Qwen2.5 0.5B/1.5B/7B, SmolLM2, ShareGPT 464 MB, HumanEval, GSM8K). `HF_HOME`으로 위치 변경 |
| 디스크 | dump 입력 workload당 약 0.15–0.33 GB, 12개 약 3 GB | `data/` | git 제외. 새 서버에서 dump job이 다시 만든다 |
| GPU 의존 기본값 | auto G는 SM 수, flush 크기는 L2 크기에서 자동 | `specsamp/kernels.py`, `bench/percall.py` | 코드 수정 불필요. 새 GPU에서는 `bench/pipeline.sh`로 sweep을 다시 돌려 기본값 손해를 확인 |
| 그림 스타일 helper | research-loop Claude Code 플러그인의 `research_plot` | `figures/make_all.sh`의 `PL` | 플러그인이 없으면 그림 스크립트의 `rp.style_context`/`save_figure`를 matplotlib 기본으로 대체해야 함 |
| 프로파일러 | ncu 카운터 권한 없음(`RmProfilingAdminOnly=1`), nsys 2022.1은 너무 오래됨 | – | 새 서버에서 권한이 있으면 ncu로 DRAM bytes·stall 측정 가능 |

### 7.3 새 GPU에서 처음 돌릴 순서
1. `bash bench/pipeline.sh <GPU> <tag>`: 정확성 + 오버헤드 분해 + compare + sweep (job 4개)
2. `python -m bench.percall merge --tag <tag> --kind compare` / `--kind sweep`
3. `python -m bench.cross_gpu A6000=a6000_v2_ PRO6000=pro6000_v2_ <NEW>=<tag>` 로 기존 GPU와 비교
4. `bash bench/qwen_pipeline.sh <tag> <GPU>` (실제 logits), `bash bench/spec_pipeline.sh <tag> <GPU>` (SD workload)
5. 결과를 이 파일 §5에 추가하고 commit

## 8. 겪은 문제와 해결 (재발 방지)

| 증상 | 원인 | 해결 |
|---|---|---|
| sbatch/로그인 셸에서 `python`·`conda` 없음 | 기본 PATH에 miniconda 없음 | `export PATH=<miniconda>/bin:$PATH` 후 `source env/activate.sh` |
| `--wrap`에서 `source` 없음 | sbatch wrap은 `sh` | `--wrap="bash -c '...'"` |
| graph replay 중 illegal memory access | capture 뒤 입력 사본이 GC로 해제 | replay 함수가 call 객체를 계속 참조 (`bench/graphable.py capture`) |
| 순환 측정 결과가 비현실적 | L2 잔류 / TLB miss | percall 방식(고정 buffer, 명시적 flush) |
| FlashInfer JIT 링크 실패 | `-lcuda` stub 위치 | `LIBRARY_PATH=$CUDA_HOME/lib/stubs` (activate.sh) |
| 7B dump assert 실패 | Qwen2.5-7B LM head 152064행 vs 0.5B 151936행 | 공통 V로 자르고 잘린 질량 기록 |
| afterok 의존 job이 영원히 대기 | 선행 job 실패 | `scancel` 후 재제출 |
| HumanEval/GSM8K 로드 실패 | pyarrow 없음 | `environment.yml`에 추가 (이 서버 env에는 11/20 설치) |
| CUPTI kernel 기록 누락(n03) | 드라이버/권한 | GPU 시간은 graph replay로 대체 |

## 9. 이 파일 갱신 규칙
- 측정을 돌리면 §0 상태표, §5 결과(파일 경로와 tag 포함), §6 남은 작업을 고친다.
- 새 서버를 쓰면 §7.2에 그 서버 값을 한 줄 추가하고, 문제가 생기면 §8에 남긴다.
- 숫자는 결과 CSV에서 옮기고 출처 파일을 같이 적는다.
