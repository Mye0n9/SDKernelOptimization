# 진행 기록 (PROGRESS)

> 이 파일은 진행 상황, 결과, 결정 사항, 환경 이전 방법을 한곳에 모은다. 새 서버나 새 작업 세션에서 이어 갈 때 이 파일부터 읽는다.
> **최종 갱신:** 2026-11-30 · 기준 commit `69e0d6d` 이후 · 저장소 https://github.com/Mye0n9/SDKernelOptimization (`master`)

## 0. 한눈에 보기

| 항목 | 상태 |
|---|---|
| 커널 | Fused-Eager(S1), Lazy(S2), Split-Lazy(S3), Logits-Fused(S4), one-hot draft 경로, Greedy-Verify 완료 |
| 정확성 | S1–S4: tests 95개 통과 (A6000 n01, PRO 6000 n05, commit `aaa54c4`) · RTX 3090(b01): `test_onehot.py` 포함 **155개 통과** (11/20) |
| 측정 (합성 입력) | A6000·PRO 6000·**RTX 3090**에서 compare + sweep + 오버헤드 분해 완료 (`*_v2_*`) |
| 측정 (실제 Qwen logits) | 0.5B→1.5B, 0.5B→7B · A6000·PRO 6000 (`qwen_v1_`), RTX 3090 (`qwen_v1_rtx_`) 완료 |
| 여러 SD 방식 (1단계) | workload 12개 RTX 3090 완료 (`sw_v1_`, §5.7) |
| decoding 전체 (e2e) | `bench/decode_e2e.py` 실제 SD loop, RTX 3090 · eager/sdpa · S1–S4 모두 완료(`e2e_v1_` S3·S4, `e2e_v1_s12_` S1·S2, §5.8) · flash_attention_2는 flash-attn 미설치로 미측정 |
| 그림 | Fig 1–6 (`figures/out/`) |
| **방향 수정 (11/27)** | 검증 커널은 최대 약 10배인데 step 전체는 B=64에서도 수 % → 범위를 **speculative decoding loop 전체(검증 커널 + forward·loop 엔지니어링)**로 확대. 근거·변경 항목·테스트 계획: **`design/plan/direction_20261127.md`** |
| loop 최적화 | ③ step 전체 CUDA Graph 완료(`bench/decode_graph.py`, §5.9): 기존 HF loop 대비 1.5B B=1 4.9배·B=64 1.8배, K=4·S4까지 누적 B=1 6.9배·B=64 2.4배 (7B B=64 1.23–1.32배) · ① K 조정, ②④ cache rollback, ⑤ fused draft 샘플링 예정 |
| 남은 큰 일 | ③ 결과 → ① → ②④ → 발표(12/07) · 보고서(12/13). Roofline·ablation은 ② 이후 |
| **새 클러스터 (11/20~)** | login2 · **RTX 3090(P2)만 사용**. RTX 4090(P3)은 측정하지 않기로 함(11/22, §7.4). 환경·스크립트 이전 완료 |

**다음에 할 일 (순서대로)**
순서와 테스트 기준은 `design/plan/direction_20261127.md` §3–4가 기준이다.
1. 11/30 J1·J2·J3·X1–X3·X5 완료(§5.10). 남은 일: X4(vLLM·FlashInfer 최신 버전 확인), 발표 그림·슬라이드, 보고서
2. (이전 계획) ① 고정 K 비교(graph 모드, K 2/3/4/6/8) → 조기 종료
3. ②④ cache rollback + 요청별 길이 attention(FlashInfer). 착수 전 `repeat_kv` 추정을 profile로 확인
4. 발표 구성안에 loop 최적화 절 추가, 그림 F1·F2
5. (시간이 되면) ⑤ fused draft 샘플링 커널, Roofline, ablation, 불일치 1–3건(§5.5) 원인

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
| 11/20–11/23 | RTX 3090 클러스터 이전, 전체 재측정, 실제 SD loop(`decode_e2e.py`)로 step 단위 측정(S1–S4) | `b443c43`, `60e5a8b` |
| 11/27 | e2e 결과 분석(왜 step 개선이 작은가) → forward profile → **방향 수정**(`design/plan/direction_20261127.md`), step 전체 CUDA Graph 구현 | 이 commit |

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

### 5.7 RTX 3090: S1–S4 개선 폭 요약 (K=8, V=151936, cold, CUDA Graph 시간)
기준선: 확률 입력 커널(S1–S3)은 FlashInfer, Logits-Fused(S4)는 Softmax + FlashInfer, Greedy-Verify는 vLLM greedy. 값 = 기준선 시간 / 전략 시간.
dense 8개 = 실제 model draft workload(ShareGPT/HumanEval/GSM8K, T 1·0.6, 모델 쌍 4종), one-hot 3개 = n-gram(prompt lookup) draft. 범위(geomean).
출처: `results/percall/rtx3090_v2_compare_summary.csv`, `results/qwen_logits/b07/qwen_v1_rtx_compare_summary.csv`, `results/spec_workloads/b{07,18}/sw_v1_*compare_summary.csv`

| 전략 | 입력 | B=1 | B=4 | B=16 | B=64 |
|---|---|---|---|---|---|
| S1 Fused-Eager | 합성 | 1.42 | 1.05 | – | 0.15 |
| | 실제 Qwen 2쌍 | 1.32–1.46 | 0.71–0.95 | 0.32–0.34 | 0.15–0.16 |
| | dense workload 8개 | 1.24–1.82 (1.45) | 0.70–0.96 (0.81) | 0.31–0.42 (0.34) | 0.14–0.21 (0.16) |
| | one-hot 3개 (one-hot 경로) | 2.46–2.76 | 1.66–1.83 | 1.22–1.27 | 1.05–1.08 |
| S2 Lazy | 합성 | 1.50 | 1.64 | – | 1.06 |
| | 실제 Qwen 2쌍 | 1.97–2.00 | 1.87–2.50 | 1.48–1.52 | 1.04–1.15 |
| | dense workload 8개 | 1.86–2.61 (2.04) | 1.87–2.50 (2.07) | 1.44–1.54 (1.49) | 1.04–1.34 (1.16) |
| | one-hot 3개 (one-hot 경로) | 3.22–3.28 | 4.16–4.50 | 3.93–5.14 | 6.16–6.60 |
| S3 Split-Lazy | 합성 | 9.15 | 6.56 | – | 1.56 |
| | 실제 Qwen 2쌍 | 5.40–5.70 | 3.75–4.38 | 2.06–2.14 | 1.23–1.31 |
| | dense workload 8개 | 3.37–6.10 (5.13) | 2.95–4.67 (3.89) | 2.06–2.26 (2.16) | 1.24–1.64 (1.38) |
| | one-hot 3개 (one-hot 경로) | 5.90–6.44 | 6.42–6.75 | 6.42–6.48 | 7.74–8.03 |
| S4 Logits-Fused | 합성 | 3.46 | 4.88 | – | 9.10 |
| | 실제 Qwen 2쌍 | 4.45–4.49 | 5.52–5.78 | 8.38–8.46 | 9.82–9.84 |
| | dense workload 8개 | 3.52–4.96 (4.39) | 4.02–5.83 (5.41) | 6.78–8.45 (8.11) | 9.06–9.99 (9.71) |
| | one-hot 3개 (one-hot 경로) | 4.03–4.07 | 5.00–5.10 | 7.82–8.40 | 10.49–10.82 |
| Greedy-Verify | T=0 2개 | 2.27–2.43 | 1.70 | 1.58–1.61 | 1.24 |

- S1은 B=1에서만 이득(1.2–1.8배), B≥4에서 기준선보다 느림(B=64: 0.15배). 위치마다 보정 토큰을 미리 뽑아 일이 K+1배.
- S2는 실제 입력에서 B=1–4 약 2배, B=64 1.0–1.3배. S3는 B=1 5–6배, B가 커질수록 줄어 B=64 1.2–1.6배.
- S4는 B가 클수록 커짐(B=1 약 4.5배 → B=64 약 10배): softmax 결과 FP32 텐서를 쓰고 다시 읽는 DRAM 왕복이 사라짐.
- n-gram draft에서는 one-hot 경로가 필수: dense 경로 S2·S3는 B=64에서 1.0–1.1배뿐(수락이 거의 없어 lazy 조기 종료 이점 없음), one-hot 경로는 6–8배.
- eager 호출(Python에서 바로, host 포함, `results/overhead/b01/breakdown.csv`): B=1에서 FlashInfer 126 µs → S1 50, S2 46, S3 28 µs(2.5·2.7·4.6배), Softmax+FlashInfer 199 → S4 46 µs(4.3배). B=64는 graph와 거의 같음.

### 5.8 decoding 전체 (RTX 3090, `results/decode_e2e/e2e_v1_summary.csv`)
HF Qwen2.5 실제 SD loop(draft K회 + target 1회 + 검증 + cache 갱신), bf16, eager·sdpa attention, 32 step × 세션 5회. loop 정확성은 fp32에서 cache 없는 전체 forward와 logits 차이 0으로 확인.
- 검증 단계 시간 자체(같은 loop 안): S4가 Softmax + FlashInfer 대비 B=1 5.0–5.3배, B=64 9.8–9.9배 — 커널 단위 결과와 같음. Softmax + S3는 1.0–1.4배뿐(softmax가 검증 시간 대부분).
- step 전체: 검증 단계 비중이 작아 개선 폭이 작다. S4로 줄어드는 시간 / 기준 step 시간 = GPU kernel 기준 B=1 0.3%, B=64 1.5–3.5% (1.5B > 7B), wall 기준 B=64 0.7–1.5%.
- HF eager는 CPU launch에 묶임(B=1 wall 약 235–245 ms 중 GPU kernel 43–45 ms). wall step 시간이 세션마다 ±5% 흔들려 검증 단계 차이는 wall에서 보이지 않는다.
- S1·S2(`results/decode_e2e/e2e_v1_s12_summary.csv`, b30·b20·b23, 기준선 포함 별도 job): 검증 단계 배율 S1 1.10–1.14(B=1) → 0.86–0.87(B=64), S2 1.18–1.19(B=1) → 1.00(B=64). 검증 시간 대부분이 softmax라 커널 배율이 희석됨. step 기준 S1 −0.3~−0.6%(B=64, 느려짐), S2 0.0–0.1%.
- 정리(K=8, kernel 기준 step 단축, B=1 / B=64): S1 0.05% / −0.3~−0.6%, S2 0.06% / 0.01–0.02%, Softmax+S3 0.1% / 0.02–0.05%, **S4 0.3% / 1.5–3.5%**. 기준선 검증 비중 0.3–0.4% / 1.6–3.9%.
- 메모: `e2e_v1_`의 7B sdpa wall 시간(B=4 820–918 ms)은 b01 노드 문제였다. `e2e_v1_s12_`(b23)에서는 232–402 ms로 eager와 비슷. kernel 기준 수치는 두 측정 모두 정상.

### 5.9 step 전체 CUDA Graph (③, RTX 3090, `results/decode_graph/graph_v1_summary.csv`, job 919131)
같은 job에서 세 방식 비교: dynamic(기존 HF loop) / static(StaticCache만) / graph(step 전체 CUDA Graph). 모두 같은 Gumbel-max draft 샘플러, sdpa, 32 step × 세션 5회. fp32 loop 정확성 check 통과(worst KL 7.7e-8).

graph의 step 시간 배율 (dynamic 대비, 검증 전략 3개 모두 비슷):

| target | K | B=1 | B=4 | B=16 | B=64 |
|---|---|---|---|---|---|
| 1.5B | 8 | 4.9 | 4.1–4.3 | 2.9–3.1 | 1.8 |
| 1.5B | 4 | 4.5–4.8 | 4.1 | 3.0 | 1.6 |
| 7B | 8 | 3.5–3.6 | 2.9–3.0 | 1.9 | 1.32 (S4만, 나머지 OOM) |
| 7B | 4 | 2.9–3.0 | 2.5 | 1.7 | 1.23 |

- static(StaticCache만)은 dynamic과 거의 같다(0.94–1.08배): KV cache 복사는 사라지지만 attention이 최대 길이(640칸)를 다 읽는다.
- graph에서 S4 효과(같은 방식 안 Softmax + FlashInfer 대비 step): 1.5B B=64 1.028–1.031배 (dynamic 1.019–1.020배). loop가 빨라진 만큼 검증 몫이 커짐. Softmax + S3는 모든 방식에서 1.00배 안팎.
- graph에서도 K=4가 K=8보다 처리량이 높다(1.5B B=64 2614 vs 1961 tokens/s, B=1 138 vs 97).
- 누적 효과 (tokens/s, 수락 길이 공통 적용):

| 단계 | 1.5B B=1 | 1.5B B=64 | 7B B=1 | 7B B=16 |
|---|---|---|---|---|
| 기존 HF loop, K=8, Softmax + FlashInfer | 20 | 1076 | 18 | 251 |
| + S4 | 20 | 1097 | 17 | 252 |
| + step CUDA Graph | 97 | 1961 | 62 | 488 |
| + K=4 | **138 (6.9배)** | **2614 (2.4배)** | **83 (4.6배)** | **675 (2.7배)** |

- 7B B=64 (job 921339, b19): decoder 하나를 공유하도록 고친 뒤 재측정. K=4는 세 전략 모두 graph 1.23배(186–188 ms, dynamic 228–230 ms). K=8은 **S4만 메모리에 들어감**(graph 1.32배, 277 vs 366 ms). Softmax + FlashInfer / Softmax + S3는 FP32 확률 텐서(q·p 약 0.66 GB)와 softmax 임시 메모리 때문에 OOM. 단, 이 측정은 graph용 StaticCache를 잡은 채 dynamic도 돌리므로 실제 serving보다 메모리가 빡빡하다.
- 7B B=64는 GPU 계산이 무거워(step 186–277 ms) launch 대기의 비중이 작아 graph 이득이 작다.

### 5.10 11/30 측정: K 선택, n-gram loop, 최종 누적 표, 기존 프레임워크 한계 (RTX 3090, 0.5B→1.5B)
모든 loop 측정 전에 fp32 정확성 check 통과(model·n-gram 모두 worst KL < 1e-7, static과 graph 토큰열 일치).

**J1 K 선택** (`results/decode_graph/graph_k_v1_summary.csv`): graph + S4 최적 K는 1.5B에서 **모든 B에서 K=2**(B=1 148, B=64 2775 tokens/s; K=3도 비슷), 7B는 B=1 K=4·B=16 K=2. 수락률 모델(α≈0.77)의 K=2 예측 수락 1.36개, 실측 1.31–1.40개. 최적 K는 B가 커져도 커지지 않음.

**J2 n-gram draft loop** (`graph_ng_v1_summary.csv`): S4 one-hot vs FlashInfer one-hot step 배율 B=64 K=4 1.021, K=8 1.035, B=16 K=8 1.042. ShareGPT에서 n-gram 수락은 0.01–0.15개로 낮음.

**J3 최종 누적 표** (`ladder_v1_summary.csv`, 세션 10회, 같은 세션 L0 대비, bootstrap 95% CI):

| 단계 | B=1 tokens/s | B=1 배율 | B=64 tokens/s | B=64 배율 |
|---|---|---|---|---|
| L0 dynamic, K=8, Softmax + FlashInfer | 17.7 | 1.00 | 1042 | 1.00 |
| L1 + S4 | 20.7 | 0.99 [0.85, 1.47] | 1075 | 1.02 [0.98, 1.06] |
| L2 + step CUDA Graph (K=8) | 92.3 | 5.34 [3.97, 6.03] | 1904 | 1.80 [1.76, 1.86] |
| L3 + 최적 K (K=2) | **146.4** | **8.01 [6.07, 9.45]** | **2776** | **2.67 [2.58, 2.73]** |
| n-gram draft, graph, K=4, S4 | 121.8 | 6.86 | 1464 | 1.43 |

- 같은 단계 안 S4 / Softmax + FlashInfer step 배율: B=64 L2 1.030 [1.030, 1.031], L3 1.022, n-gram K=8 1.035 [1.033, 1.036]. B=1은 1.003–1.008.
- B=1 tokens/s 배율은 요청 하나라 수락 길이 흔들림이 커서 CI가 넓다(step 시간 배율은 L3 12.1배).

**X1 HF 공식 assisted generation** (`results/framework_gaps/b19/x1_*`, B=1, K=8): HF 33.3 tokens/s, 우리 dynamic 22.0, **우리 graph + S4 88.6 (2.66배)**. B=2는 `ValueError: assisted generate is only supported for batch_size = 1`. 생성 토큰당 kernel launch HF 1459 / dynamic 2739 / graph 0.8, `.item()` 동기화 HF 6.6 / dynamic 1.9 / graph 0, stream sync HF 9.3 / graph 0.
- **주의**: 이전에 "HF loop 대비"라고 한 배율(§5.9의 4.9배 등)은 우리가 HF 모델로 짠 dynamic loop 대비다. 이 loop는 HF 공식보다 B=1에서 약 1.5배 느리다. HF 공식 대비로는 graph K=8 2.66배, 최적 K 4.4배(tokens/s).

**X2 ncu** (`x2_ncu_summary.csv`, K=8, V=151936, base clock): FlashInfer B=1 grid 1, SM 활성 1.2%, 96 µs ↔ S3 grid 128, SM 활성 49.9%, 10.5 µs. B=64 DRAM 읽기 vLLM 884 MiB / FlashInfer 110 MiB / S3 76 MiB. Softmax + FlashInfer B=64 읽기 2315 MiB + 쓰기 1259 MiB, 4574 µs ↔ S4 읽기 369 MiB + 쓰기 2 MiB, 515 µs.

**X3 검증 단계 추가 메모리** (`x3_verify_memory.csv`): B=64·K=8에서 Softmax + FlashInfer 965 MiB, Softmax + vLLM 1039 MiB, **S4 0 MiB**(B=256에서도 0.1 MiB). softmax 방식은 FP32 확률 텐서 이론값의 약 1.5배(FP32 변환 복사본). one-hot FlashInfer도 dense와 같음.

**X4 최신 소스 확인** (웹, 11/30): FlashInfer v0.7.6(최신)도 chain sampling은 요청당 block 1개·확률 입력 그대로. vLLM main은 rejection sampler를 `vllm/v1/worker/gpu/spec_decode/`로 옮기며 lazy(수락 먼저) + 거부 위치만 vocab 1024 단위 분할 재샘플 + logits 기반(block별 max·Σexp, softmax 없음) + 커널 안 Gumbel로 바뀜(FP32 logits 버퍼는 있음). 우리 비교 대상 vLLM(5689c27)은 예전 구조 → 발표·보고서에서 버전을 명시하고, 최신 vLLM이 같은 설계 방향으로 바뀐 것을 근거로 쓴다.

**X5 전체 decoding 시간** (`results/framework_gaps/b14/x5_e2e_summary.csv`, 요청당 새 토큰 128개, prompt 처리 포함, graph capture 제외, 세션 5회):

| B | 구현 | 전체 시간 | 배율 |
|---|---|---|---|
| 1 | HF 공식 (K=8) | 3.84 s | 1.00 |
| 1 | 우리 dynamic (K=8, FlashInfer) | 6.05 s | 0.77 |
| 1 | 우리 graph K=8 S4 | 1.71 s | 2.25 |
| 1 | **우리 graph K=2 S4** | **1.00 s** | **3.76** |
| 1 | 우리 n-gram graph K=4 S4 | 1.28 s | 3.08 |
| 64 | 우리 dynamic (K=8, FlashInfer) | 14.46 s | 1.00 (HF 공식은 B>1 불가) |
| 64 | 우리 graph K=8 S4 | 10.94 s | 1.32 |
| 64 | **우리 graph K=2 S4** | **7.66 s** | **1.96** |

- B=64 전체 시간 배율(1.96)이 step 배율(2.67)보다 작은 이유: prompt 처리 약 1.2 s(graph 아님, 전체의 16%), batch 안 가장 느린 요청이 128개를 채울 때까지 기다림.
- 전체 시간에서 S4 vs FlashInfer: B=64 K=2 7.66 vs 7.73 s(0.9%), B=1은 차이 없음.

### 5.11 ablation: 세 방법(step CUDA Graph, S4, K=2)의 단독·조합 효과 (11/30 보강, RTX 3090, 0.5B→1.5B)
**전체 decoding 시간** (`results/framework_gaps/b04/x6_ablation_e2e_summary.csv`, job 931050, 요청당 128토큰, prompt 처리 포함, 세션 5회 median, 같은 job):

| 구성 | B=1 시간 | B=1 기준 loop 대비 | B=64 시간 | B=64 기준 loop 대비 |
|---|---|---|---|---|
| HF 공식 assisted generation (K=8) | 3.41 s | 1.70 | – (batch 1만) | – |
| 기준 loop (dynamic, K=8, Softmax + FlashInfer) | 5.80 s | 1.00 | 14.07 s | 1.00 |
| + S4만 | 5.89 s | 0.98 | 14.14 s | 0.99 |
| + Graph만 | 1.60 s | 3.61 | 11.20 s | 1.26 |
| + K=2만 | 3.53 s | 1.64 | 7.91 s | 1.78 |
| Graph + S4 | 1.67 s | 3.46 | 10.63 s | 1.32 |
| Graph + K=2 | 0.97 s | 5.95 | 7.52 s | 1.87 |
| S4 + K=2 | 3.81 s | 1.52 | 7.83 s | 1.80 |
| **세 방법 모두** | **0.99 s** | **5.88 (HF 대비 3.48)** | **7.42 s** | **1.90 (세션별 1.96)** |

(배율은 median 시간의 비. 그림 `figures/out/r1130_f9_ablation_e2e`. HF 대비 배율은 X5(별도 job)에서 3.76, 이 job에서 3.48. → n=10 반복(§5.12)으로 대체: HF 대비 3.62 ± 0.39배, B=64 2.04 ± 0.19배. 발표 숫자는 §5.12.)

**파트별 시간, 생성 토큰당** (`x6_ablation_parts.csv`, job 931175, 그림 `r1130_f10_ablation_parts`):

| 구성 | B=1 ms/token (GPU 계산 + GPU 대기) | B=1 검증 | B=64 ms/token | B=64 검증 |
|---|---|---|---|---|
| 기준 loop | 45.0 (11.7 + 33.3) | 0.05 | 71.0 (38.0 + 33.0) | 1.14 |
| + S4 | 45.7 | 0.01 | 69.1 | 0.12 |
| + Graph | 12.2 (대기 ≈ 0) | 0.04 | 39.4 | 1.14 |
| Graph + S4 | 12.7 | 0.01 | 38.3 | 0.11 |
| Graph + S4 + K=2 | 7.3 | 0.01 | 31.8 | 0.08 |

- **방법마다 줄이는 파트가 다르다**: Graph는 GPU 대기(CPU launch·동기화)를 없앰(B=1에서 45 → 12 ms/token). K=2는 draft 계산을 줄임(버려지는 forward 제거, B=64에서 가장 큼). S4는 검증 파트를 약 10배 줄이지만(B=64 1.14 → 0.11 ms/token) step에서 비중이 작아 전체는 1–5%(B=64 Graph+S4 vs Graph: 10.63 vs 11.20 s, 5%).
- B=1은 Graph가, B=64는 K 선택이 가장 큰 몫. 세 방법을 합치면 B=1 5.9배, B=64 1.9배.
- Graph만 켜면 B=64에서 target GPU 시간이 61 → 66 ms/step으로 늘어남: StaticCache라 attention이 최대 길이를 읽음(향후 과제: rollback).
- 측정 메모: 파트별 측정에서 B=1 dynamic + S4의 wall이 FlashInfer보다 15% 높게 두 번 나왔으나(195 vs 226 ms/step), J3(세션 10회)과 전체 시간 측정에서는 같음 → 측정 순서(직전 graph decoder 해제) 영향으로 보고, 그림의 B=1 wall은 전체 시간 측정 값을 씀. 첫 파트별 측정(16 step 1회)은 `x6_ablation_parts_v0.csv`로 남김.

### 5.12 n=10 반복 측정: 평균 ± 표준편차로 본 일관성 (11/30 보강, job 931468, b28, RTX 3090, 0.5B→1.5B)
ablation(§5.11), 전체 방법(X5), 파트별 측정을 **한 job에서 순서대로**(같은 노드, 다른 job과 병렬 없음) n=10으로 다시 잼.
`python -m bench.framework_gaps {ablation|e2e|parts} --n 10 --suffix _n10` → `results/framework_gaps/b28/*_n10*.csv`.
- 전체 시간(ablation·X5): 세션 10개, **세션마다 다른 prompt**(B=1 1개, B=64 64개, 640개 모두 다름), 세션 안에서 구성 순서 무작위. 표준편차는 표본 표준편차(ddof=1), CV = 표준편차/평균.
  배율은 같은 세션(같은 prompt)끼리 짝지은 비율의 평균 ± 표준편차(B=1: HF 공식 기준, B=64: 기준 loop 기준).
- 파트별: 같은 prompt로 16 step × 10회 반복 → 반복 간 표준편차(측정 잡음).

**전체 decoding 시간, 128토큰, prompt 처리 포함** (`x6_ablation_e2e_n10_summary.csv`, 그림 `r1130_f9`(평균), `r1130_f11`(세션 분포)):

| 구성 | B=1 시간 (CV) | B=1 HF 대비 | B=64 시간 (CV) | B=64 기준 loop 대비 [최소, 최대] |
|---|---|---|---|---|
| HF 공식 (K=8) | 3.65 ± 0.32 s (9%) | 1 | – | – |
| 기준 loop (dynamic, K=8, Softmax + FI) | 6.61 ± 1.81 s (27%) | 0.60 ± 0.19 | 15.15 ± 1.41 s (9%) | 1 |
| + S4만 | 6.30 ± 1.32 s (21%) | 0.60 ± 0.12 | 14.59 ± 1.78 s (12%) | 1.05 ± 0.18 [0.77, 1.38] |
| + Graph만 | 1.76 ± 0.27 s (15%) | 2.12 ± 0.29 | 11.17 ± 0.98 s (9%) | 1.37 ± 0.19 [0.98, 1.61] |
| + K=2만 | 3.73 ± 0.26 s (7%) | 0.98 ± 0.06 | 7.83 ± 0.44 s (6%) | 1.94 ± 0.22 [1.66, 2.34] |
| Graph + S4 | 1.62 ± 0.19 s (12%) | 2.28 ± 0.33 | 10.84 ± 0.69 s (6%) | 1.40 ± 0.16 [1.22, 1.65] |
| Graph + K=2 | 1.06 ± 0.11 s (10%) | 3.46 ± 0.41 | 7.59 ± 0.15 s (2%) | 2.00 ± 0.20 [1.72, 2.32] |
| S4 + K=2 | 3.78 ± 0.28 s (7%) | 0.97 ± 0.10 | 7.82 ± 0.44 s (6%) | 1.95 ± 0.24 [1.55, 2.27] |
| **세 방법 모두** | **1.01 ± 0.07 s (7%)** | **3.62 ± 0.39 [3.27, 4.32]** | **7.43 ± 0.16 s (2%)** | **2.04 ± 0.19 [1.79, 2.34]** |

평균 시간끼리의 비(기준 loop 대비, B=1): Graph 3.77, K=2 1.77, S4 1.05, Graph + K=2 6.22, 세 방법 6.52(세션별 짝 비율 6.53 ± 1.84, 10/10 세션에서 빠름).

**전체 방법(X5) n=10** (`x5_e2e_n10_summary.csv`, 그림 `r1130_f7`, `r1130_f12`): B=1 세 방법 1.01 ± 0.07 s = HF 대비 **3.63 ± 0.30배**(10/10 세션 3.3배 이상), n-gram draft(Graph, K=4) 3.29 ± 0.93배(FI) / 3.04 ± 0.38배(S4).
B=64 세 방법 **2.04 ± 0.18배**, n-gram 1.31–1.33 ± 0.12배(가장 느린 요청이 한 번도 수락받지 못해 매 세션 128 step 고정 → 시간 CV 0.1%).

**파트별 step 시간의 반복 간 표준편차** (`x6_ablation_parts_n10.csv`): 16개 조합 모두 CV 0.01–2.4%(graph B=1 K=2만 1.5–2.4%, 나머지 ≤ 0.8%).
그림 `r1130_f10`은 이 파일과 n=10 전체 시간(B=1 wall)을 씀. 토큰당: B=1 51.4 → Graph 13.4 → 세 방법 7.6 ms, B=64 70.1 → 39.7 → 31.7 ms, 검증(B=64) 1.14 → 0.11 ms.

**해석**
- **우리 방법의 편차는 HF 공식과 같은 수준이다.** B=1 CV 7%(HF 7–9%), B=64 2%. 10개 세션 모두에서 HF 대비 3.27배 이상, 기준 loop 대비(B=64) 1.79배 이상 → 배율은 특정 prompt에 기댄 값이 아님.
- **B=1 기준 loop의 큰 편차(CV 27%)는 측정 잡음이 아니라 샘플링 무작위성이다.** T=1 샘플링이라 같은 128토큰에 필요한 step 수가 세션마다 17–50번으로 다르고, dynamic K=8은 step 하나가 180 ms로 길어 그 차이가 시간에 그대로 커진다. 같은 prompt·같은 step 수로 잰 파트별 측정에서는 같은 loop의 CV가 0.4%.
  Graph + K=2는 step이 16 ms로 짧고 수락 길이 분산도 작아 편차가 작다(B=1 CV 7%).
- **S4의 단독 효과(1–3%)는 전체 시간에서는 세션 간 편차에 묻힌다.** 짝 비율 S4/FI: B=64 Graph K=2 1.023 ± 0.038(7/10 세션 빠름), Graph K=8 1.034 ± 0.105.
  step 수를 고정한 파트별 측정에서는 유의하다: B=64 step 시간 Graph K=2 74.25 ± 0.20 → 73.05 ± 0.20 ms(−1.6%), Graph K=8 152.26 ± 0.53 → 148.31 ± 0.63 ms(−2.6%), dynamic K=8 274.63 ± 1.50 → 270.04 ± 1.00 ms(−1.7%) — 차이가 표준편차의 5–10배.
  발표에서는 S4를 "검증 파트 10배, 전체 step 1.6–2.6%(B=64, 잡음보다 큼)"로 말하고, 전체 시간 배율에는 S4 단독 효과를 주장하지 않는다.
- 파트별 측정의 B=1 dynamic + S4(K=8) wall 이상(225 vs 180 ms/step)은 n=10에서도 재현됨(표준편차 1 ms) → 잡음이 아닌 이 harness 순서의 계통 효과. K=2·B=64·전체 시간 n=10(6.30 vs 6.61 s)에서는 나타나지 않아 S4 자체 문제로 보지 않음. 원인 미확정, 그림의 B=1 wall은 전체 시간 측정 값을 씀.
- 발표 숫자는 이 절(n=10)로 통일: **HF 대비 3.6배(±0.4, B=1), 기준 loop 대비 2.0배(±0.2, B=64)**. §5.11(5세션 median)의 3.48·1.90배와 X5의 3.76배는 이 범위 안.

### 5.13 데이터셋 일반화: HumanEval·GSM8K (12/03 제출, job 942891·942892, b09, n=10)
`python -m bench.framework_gaps ablation --dataset {humaneval|gsm8k} --cfgset {ablation|kselect|ngram} --n 10 --suffix _n10`
→ `results/framework_gaps/b09/data_{humaneval,gsm8k}/x8_*_n10*.csv`. 그림 `r1130_f13_datasets`, `r1130_f14_kselect`.
- prompt: 두 데이터 모두 문제 하나가 256토큰보다 짧아 **few-shot 예시를 앞에 붙여** 마지막 256토큰을 씀(대상 문제가 항상 끝).
  GSM8K: train 문제+풀이 → test 질문(641개 모두 다름). HumanEval: 다른 문제 prompt+정답 코드 → 대상 문제(164문제 순환, 641개 중 604개 다름).
  `bench/spec_workloads.py:fewshot_token_prompts`. 두 job이 같은 노드(b09, GPU는 다름)에서 동시에 돌았음.

| 데이터 | 세 방법, B=1 HF 대비 | 세 방법, B=64 기준 loop 대비 | Graph만 (B=1 / B=64) | K=2만 | S4만 | 최적 K (B=1 / B=64) |
|---|---|---|---|---|---|---|
| ShareGPT (§5.12) | 3.62 ± 0.39 | 2.04 ± 0.19 | 3.77 / 1.37 | 1.77 / 1.94 | 1.05 / 1.05 | 2 / 2 |
| HumanEval | 3.67 ± 0.44 | 1.80 ± 0.12 | 4.07 / 1.39 | 1.50 / 1.74 | 1.07 / 1.07 | 2 / 3 |
| GSM8K | 3.87 ± 0.58 | 1.92 ± 0.20 | 3.93 / 1.42 | 1.56 / 1.82 | 1.00 / 1.07 | 2 / 3 |

(B=1의 단독 배율은 평균 시간의 비, B=64는 세션별 짝 비율 평균.)
- **개선율이 데이터와 무관하게 유지됨**: 세 방법 B=1 3.6–3.9배(HF 대비), B=64 1.8–2.0배. 방법별 역할(B=1은 Graph, B=64는 K)도 같음.
- **K 선택**: code·math는 수락이 높아 B=64 최적이 K=3으로 옮겨가지만 K=2와 차이는 표준편차 안(HumanEval 7.00 ± 0.29 vs 7.15 ± 0.20 s, GSM8K 7.11 ± 0.14 vs 7.22 ± 0.21 s). K=6·8은 모든 데이터에서 확실히 느림 → "K=2–3" 규칙이 데이터에 강건.
- **n-gram draft**: B=1 HF 대비 HumanEval 3.01 ± 0.31(K=2 S4), GSM8K 3.66 ± 0.61 — 모델 draft보다 약간 낮음. few-shot prompt에서도 모델 draft를 넘지 못함. B=64 1.5–1.6배(가장 느린 요청 기준이라 매 세션 step 수 고정, CV < 1%).

### 5.14 SonicSampler(arXiv 2607.20475) 공식 코드와 비교 (12/03–04, job 943262, b04)
코드: github.com/tachyontrails/sonic-sampler @cf51dd8 (v1.0.0, Apache-2.0, 제1저자 커밋). `/shared/s3/lab07/myeongseopkim/ext/sonic-sampler`에 고정,
별도 conda 환경 `/shared/s3/lab07/myeongseopkim/envs/sonic`(Python 3.12, torch 2.9.1, Triton 3.5.1)에 설치. `bench/sonic_compare.py`
(`sonic` 모드는 그 환경, `ours`·`report`는 specsamp). 결과 `results/sonic_compare/b04/{ours,sonic}.csv`, 그림 `r1130_f15_sonic`.
- 조건: 같은 logits dump 4종(K=8, V=151936, T=1), 같은 CUDA Graph timer, 같은 노드. 3090(sm_86)은 공식 지원 밖이라 sm90 dispatch 표를 빌리고 PDL을 끔.
  Sonic 규약대로 draft 확률은 bf16. 노이즈 재생성(step마다 Gumbel [B,K+1,V] bf16 + uniform)은 엔진 몫이라 따로 잼(우리 커널은 난수를 커널 안에서 만듦).
- 코드에서 확인한 구조: target 확률을 **상위 128개 후보 안에서만 다시 정규화**(`ops/multistep.py:215`) → T=1 전체 vocab 샘플링에서는 exact 아님.
  거부된 행 하나만 잔차 계산(Lazy 구조는 Sonic에도 있음). draft 확률 [B,γ,V] 입력 필요. 수락 판정 uniform·Gumbel이 bf16.

**ShareGPT, µs/호출** (괄호: S4 대비 배율)

| B | softmax+FlashInfer | **S4** | Sonic 커널만 | Sonic + 노이즈 재생성 | Sonic + draft softmax + 노이즈 |
|---|---|---|---|---|---|
| 1 | 184 | **33** | 65 (2.0) | 79 (2.4) | 150 (4.6) |
| 4 | 333 | **55** | 113 (2.1) | 162 (3.0) | 314 (5.8) |
| 16 | 1144 | **133** | 371 (2.8) | 551 (4.1) | 1167 (8.8) |
| 64 | 4437 | **447** | 1334 (3.0) | 2039 (4.6) | 4612 (10.3) |

HumanEval·GSM8K도 같음(Sonic 시간은 데이터와 무관, B=64 약 1340 µs). n-gram(one-hot) B=64: S4 251 vs Sonic 1344 µs(5.4배).

**상위 128개 밖으로 버려지는 target 확률 질량(T=1)**: 평균 ShareGPT 4.2%, HumanEval 2.2%, GSM8K 0.2%, n-gram 4.5%.
1% 넘게 버려지는 위치 비율 38.5% / 27.1% / 4.9% / 55.9%. 같은 입력 B=64 평균 수락 길이: ShareGPT S4 2.91 vs Sonic 2.76(약 5% 낮음,
target 상위 128개 밖 draft 토큰은 항상 거부되는 것으로 추정; 유의성 검정은 안 함), HumanEval 3.99 vs 3.95, GSM8K 4.59 vs 4.56.
- 해석: **우리 설정(순수 T=1, 전체 vocab exact)에서, 3090 기준으로 S4가 Sonic보다 2.4–4.6배 빠르고(노이즈 포함) exact.**
  Sonic은 top-k/top-p·penalty·grammar까지 하는 범용 파이프라인이고 B200·Hopper용으로 튜닝됨 → "Sonic보다 일반적으로 빠르다"고는 말하지 않음.

### 5.15 Wagner et al. 2024 (arXiv 2406.11016) 공식 코드와 비교 (12/04, job 944695, b27)
코드: github.com/dwgnr/optimized-speculative-sampling @823428f, `speculative_sampling_fp32.cu`(exact 경로)를 그대로 빌드(torch cpp_extension, sm_86, -O3).
`bench/wagner_compare.py`, 결과 `results/wagner_compare/b16/wagner_compare.csv`(946583; 처음 946695 b27 결과는 HF 버그로 대체), 그림 `r1130_f16_wagner`. 이전 표의 "Wagner 대비"는 softmax+S1 대리값이었고 이것이 실측.
- 조건: B=1, K=8, V=151936, T=1, 같은 logits dump 3종(요청 64개 순환). Wagner·HF는 fp32 logits 입력(변환은 측정 밖).
  Wagner는 내부에 cudaDeviceSynchronize·`.item()`이 있어 CUDA Graph 불가 → 모두 호출마다 동기화한 지연(median, 300회)과 profiler GPU 시간으로 잼.
  기준선으로 Wagner 논문이 비교한 HF `_speculative_sampling`(transformers)도 같은 조건으로 잼.

**ShareGPT, µs/호출** (HumanEval·GSM8K도 ±10% 안에서 같음)

| 구현 | 지연(호출당 동기화) | GPU kernel 시간 | 내역 |
|---|---|---|---|
| HF `_speculative_sampling` | 756 | 193 | softmax 104 + 나머지 89 (job 946583 재측정*) |
| **Wagner exact (fp32)** | 866 | 510 | softmax 104 + sampling_kernel 325 + 나머지 81 |
| softmax+FlashInfer | 210 | 167 | softmax 96 + 나머지 71 |
| **S4** | **56** | **30** | 커널 1개 (graph replay 33) |

- S4 vs Wagner: 지연 **15–18배**, GPU 시간 **17–19배**(3개 데이터셋). 대리값(4.9배)보다 훨씬 큼.
- **Wagner는 3090·V=152k에서 HF보다 느림**(GPU 2.8배, 지연 1.2–1.4배). 원인 추정: (batch, 위치)당 block 1개라 B=1·K=8이면 block 8개로 SM 82개 중 8개만 씀,
  모든 위치의 p/q·잔차를 [K,V]에 eager로 씀. 반면 HF는 후보 토큰만 gather하고 잔차를 거부 위치 하나에서만 계산. 논문(A100, 다른 모델·vocab, 6–13% 개선)과
  조건이 달라 "논문 결과가 틀렸다"가 아니라 "우리 조건에서는 재현 안 됨"으로만 말함.
- 수락 길이(요청 64 × 32회, 평균 ± SE): ShareGPT Wagner 2.905±0.062 vs S4 2.896±0.062, HumanEval 4.114±0.069 vs 3.981±0.069, GSM8K 4.576±0.069 vs 4.526±0.069
  → 모두 비대응 SE 기준 1.4σ 이내(둘 다 exact라 기대값 같음). 같은 요청이라 대응 검정이 더 엄격하지만 표본별 값을 저장하지 않아 안 함.
- *버그 수정: transformers 5.x `_speculative_sampling`의 5번째 인자는 `assistant_ensemble_weight`라 처음(job 944695)에 `False`를 넘겨 항상 수락하는 경로를 쟀음
  (707/181 µs). 인자를 빼고 재측정(946583, b16). Wagner·S4·FlashInfer 숫자와 수락 길이는 영향 없음.

### 5.16 전체 decoding 시간: SD 없는 기준(target 단독)·외부 검증 구현을 loop에 (12/04, n=10, 128토큰, ShareGPT)
`python -m bench.framework_gaps ablation --cfgset {baselines,sonic} [--pair 0.5b-7b --Bs .. --only ar|sd] --n 10`.
결과 `results/framework_gaps/b16/x9_baselines_n10*`(946582), `b04/x9_sonic_n10*`(946726, envs/sonic), 7B는
`b26/x9_baselines_0.5b-7b_{B1,B64ar}_n10*`(946795·946796), `b27/x9_baselines_0.5b-7b_B64sd_n10*`(946797). 그림 `r1130_f17_vs_ar`.
- 새 기준: **AR-HF**(HF `generate`, target만) · **AR-graph**(`decode_graph.ARDecoder`: 같은 StaticCache + CUDA Graph, step당 1토큰,
  토큰 수가 정해져 중간 동기화 없음). 배율은 같은 세션의 AR-graph 대비(세션 짝지음).

**(a) SD가 target 단독보다 빠른가** (평균 ± 표준편차, s)

| 조합 | B | AR-HF | **AR-graph** | 우리 SD (graph+S4, 최적 K) | AR-graph 대비 | HF 공식 SD |
|---|---|---|---|---|---|---|
| 0.5B→1.5B | 1 | 2.87±0.03 | 0.93±0.00 | 1.02±0.07 (K=2) | **0.91±0.07배** | 3.83±0.37 |
| 0.5B→1.5B | 64 | 3.67±0.01 | 2.23±0.00 | 7.44±0.16 (K=2) | **0.30배** | – |
| 0.5B→7B | 1 | 2.91±0.02 | 2.78±0.01 | 1.86±0.14 (K=4) | **1.51±0.11배** (K=2 1.46) | 거부됨* |
| 0.5B→7B | 64 | 8.45±0.19 | 8.08±0.15 | 16.97±0.57 (K=2) | **0.48±0.02배** | – |

- **1.5B target에서는 SD가 최적화된 target 단독보다 느림**(B=1 −9%, B=64 3.3배 느림). HF 공식끼리도 SD 3.83 s > AR 2.87 s.
  draft 0.5B가 target의 1/3이라 draft 비용이 크고, 1.5B는 3090에서 토큰당 약 7 ms로 이미 빠름.
- **7B target, B=1에서는 SD가 1.5배 빠름**(AR-graph 대비, 10/10 세션). 7B는 memory-bound라 AR에서 graph 이득이 작음(2.91→2.78 s).
- **B=64에서는 두 조합 모두 SD가 손해**(0.30–0.48배): target 단독도 GPU 계산을 채우므로 K+1토큰 검증·draft 비용이 그대로 추가됨.
  7B B=64 AR·SD는 메모리 때문에 별도 job(b26·b27, 같은 prompt·seed)으로 잼.
- *HF assisted generation은 7B(152064)·0.5B(151936) vocab 크기 차이로 "다른 tokenizer"라며 거부.

**(b) Graph 없는 loop(B=1, 1.5B)에서 검증만 교체**: 세션 짝 S4 대비 시간 비 Wagner 0.98±0.11(K=2)·0.98±0.26(K=8),
HF `_speculative_sampling` 0.98±0.12·0.98±0.26, FlashInfer 0.99±0.08·1.06±0.26 → **차이 없음**(검증 1 ms 미만 × 수십 step이
수락 길이에 따른 step 수 편차보다 작음). Wagner는 내부 동기화로 graph loop에는 넣을 수 없음.

**(c) 같은 graph loop에서 S4 vs SonicSampler**(envs/sonic, 1.5B): Sonic/S4 시간 비 B=1 K=2 1.03±0.11, K=8 1.10±0.16,
B=64 K=2 1.02±0.04, K=8 1.04±0.12 → S4가 평균 2–10% 빠르나 대부분 편차 안(B=64 K=2는 평균의 SE 약 1.5배).
Sonic step 수가 일관되게 많음(K=8 B=1 33.9→36.7): top-128 절단으로 수락이 줄어드는 것과 같은 방향. 이 환경에서 다시 잰 S4·AR-graph는 specsamp 환경과 1–3% 안.
- 해석: 커널 이득(Sonic 대비 2.4–4.6배, Wagner 대비 15–18배)은 전체 시간에서 수 % 이하로 줄어든다. 전체 시간 이득은 step graph와 K 선택에서 나오고,
  S4의 실질 장점은 "exact + graph에 들어감".

### 5.17 전체 시간에서 Wagner·SonicSampler와 비교: HF loop에 검증만 교체 vs 우리 loop (12/04, job 946982, b06, n=10)
`python -m bench.framework_gaps ablation --cfgset hfswap --n 10` → `results/framework_gaps/b06/x9_hfswap_n10*`. 그림 `r1130_f20_e2e_vs_all`(발표 06).
- HF+Wagner: transformers `_speculative_sampling`(모듈 수준 이름)을 Wagner 공식 커널로 바꿔 HF assisted generation 그대로 실행(Wagner 논문의 통합 방식).
  HF+S4: 같은 자리에 S4(HF가 주는 fp32 logits 그대로). 세션별 짝 배율:

| B=1 (HF 3.51 ± 0.32 s 기준) | 배율 | | B=64 (Graph 없는 loop 15.01 s 기준) | 배율 |
|---|---|---|---|---|
| HF + Wagner | 0.97 ± 0.10 | | 우리 loop + FlashInfer | 2.02 ± 0.20 |
| HF + S4 | 0.96 ± 0.11 | | 우리 loop + Sonic (환산) | 2.03 |
| 우리 loop (graph K=2) + FlashInfer | 3.31 ± 0.37 | | 우리 loop + S4 | 2.07 ± 0.19 |
| 우리 loop + Sonic (환산) | 3.38 | | | |
| 우리 loop + S4 | 3.46 ± 0.18 | | | |

- **HF loop에 커널만 바꾸면 Wagner·S4 모두 개선 없음**(Wagner 논문의 1.2–10.9%는 이 조건에서 재현 안 됨). HF loop는 GPU가 대부분 CPU를 기다려 검증 커널 차이가 묻힘.
- 우리 loop에서는 검증 종류와 무관하게 3.3–3.5배(B=1)·2.0배(B=64) → 이득 대부분은 loop 구조. S4가 그 위에서 가장 빠름(FlashInfer 대비 B=1 +5%, B=64 +2%).
- Sonic은 별도 환경이라 HF 측정값이 job마다 다름(3.51 vs 3.75 s) → HF 대비 배율을 직접 옮기지 않고, 이 job의 S4 배율 × Sonic job 안의 세션별 S4시간/Sonic시간(B=1 0.976 ± 0.095, B=64 0.983 ± 0.038)으로 환산.
- HF 대비 우리 방법: 이 job 3.46 ± 0.18배, §5.12 job 3.63 ± 0.30배 → 발표에서는 "3.5–3.6배".

### 5.18 draft 크기: 0.5B→7B vs 1.5B→7B (12/04, jobs 946983–946994, n=10, 128토큰, ShareGPT)
`python -m bench.framework_gaps ablation --cfgset pair7b --pair {0.5b-7b,1.5b-7b} --Bs {1,32,64} [--only ar|sd] --n 10` → `results/framework_gaps/{b04,b06,b09}/x9_pair7b_*`. 그림 `r1130_f21_draft_size`(backup B14).
- 기준: 같은 StaticCache + CUDA Graph로 돌린 target 단독(AR-graph). B=1 2.776 s(0.5B job)·2.760 s(1.5B job). 배율은 세션별 짝.
- HF assisted generation은 두 쌍 모두 거부(vocab 152064 vs 151936) → HF SD 기준 없음. AR-HF(target.generate) 0.94–0.95.

| B=1 (우리 loop, S4) | 0.5B→7B | 수락 tok/step | 1.5B→7B | 수락 tok/step |
|---|---|---|---|---|
| K=2 | 1.47 ± 0.09 | 2.20 | 1.31 ± 0.11 | 2.40 |
| K=3 | 1.50 ± 0.17 | 2.55 | 1.30 ± 0.13 | 2.86 |
| K=4 | **1.51 ± 0.11** | 2.95 | 1.25 ± 0.12 | 3.24 |
| K=6 | 1.24 ± 0.18 | 3.0 | 1.09 ± 0.18 | 3.66 |
| K=4 FlashInfer | 1.52 ± 0.17 | | 1.29 ± 0.16 | |

| 큰 batch (K=2, S4) | 0.5B→7B | 1.5B→7B |
|---|---|---|
| B=32 | 0.59 ± 0.02 (SD 8.42 s vs AR 4.95 s), FI 0.57 | 0.51 ± 0.02 (9.64 s vs 4.89 s), FI 0.51 |
| B=64 | 0.45 ± 0.02 (16.21 s vs 7.27 s), FI 0.45 | OOM (capture 중 prefill, 24 GB) |

- 1.5B draft는 수락이 10–15% 높지만 draft 비용이 약 3배라 모든 K에서 0.5B보다 느림. 최적 K: 0.5B 3–4, 1.5B 2–3.
- B≥32에서는 두 쌍 모두 target 단독보다 느림(0.45–0.59배). SD 이득은 7B target, B=1에서만.
- B=32/64는 메모리 때문에 AR과 SD를 별도 job(`--only`)으로 실행(같은 프롬프트·seed).

## 6. 남은 작업

| 우선 | 작업 | 메모 |
|---|---|---|
| ~~1~~ | ~~③ step CUDA Graph 측정~~ | 완료(§5.9). 1.5B K=8 기준 충족(4.9배, 1.8배). 7B B=64 1.23–1.32배 |
| 1 | ① K 조정 | graph 모드에서 K 2–8 비교 → batch 단위 조기 종료 |
| 2 | ②④ cache rollback, 전부 수락 구멍 | 요청별 쓰기 위치 + FlashInfer 요청별 길이 attention |
| 3 | ⑤ fused draft 샘플링 커널 | bf16 logits에서 Gumbel-max, S4에 logits 그대로 전달 |
| ~~1~~ | ~~`tests/test_onehot.py` 실행~~ | 11/20 RTX 3090 통과 |
| ~~1~~ | ~~`spec_pipeline.sh` 실행 → report~~ | 11/20 RTX 3090 완료 (§5.7) |
| 2 | 불일치 1–2건 원인 확인 | §5.5 |
| 2 | Logits-Fused 마지막 block 병목 | 행 j sampling을 Split-Lazy처럼 분할 (Fig 2c, Fig 6b) |
| 2 | ablation | `__expf` vs `expf`, cache hint, 내부 Philox vs 외부 uniform, last-block vs 별도 커널 |
| 2 | Roofline | 바이트·병렬도 모델 예측 vs 측정 |
| 3 | decoding loop: flash_attention_2 | S1–S4 완료(§5.8). flash-attn은 env에 미설치(설치 권한 필요) |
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
| HF 캐시 | `HF_HOME=$SPECSAMP_STORE/huggingface` (hub, datasets, xet, modules 모두 그 아래) | `env/activate.sh` | 없으면 자동 다운로드(Qwen2.5 0.5B/1.5B/7B, SmolLM2, ShareGPT 464 MB, HumanEval, GSM8K). `~/.cache/huggingface`는 이 폴더로 가는 링크(`env/setup_cluster.sh`) |
| 디스크 | dump 입력 workload당 약 0.15–0.33 GB, 12개 약 3 GB | `data/` | git 제외. 새 서버에서 dump job이 다시 만든다 |
| GPU 의존 기본값 | auto G는 SM 수, flush 크기는 L2 크기에서 자동 | `specsamp/kernels.py`, `bench/percall.py` | 코드 수정 불필요. 새 GPU에서는 `bench/pipeline.sh`로 sweep을 다시 돌려 기본값 손해를 확인 |
| 그림 스타일 helper | research-loop Claude Code 플러그인의 `research_plot` | `figures/make_all.sh`의 `PL` | 플러그인이 없으면 그림 스크립트의 `rp.style_context`/`save_figure`를 matplotlib 기본으로 대체해야 함 |
| 프로파일러 | ncu 카운터 권한 없음(`RmProfilingAdminOnly=1`), nsys 2022.1은 너무 오래됨 | – | 새 서버에서 권한이 있으면 ncu로 DRAM bytes·stall 측정 가능 |
| Slurm 설정 전체 | (이전) `-p gpu`, gres `A6000`/`PRO6000` | `env/cluster.sh` | 11/20부터 한곳에 모음: `sb_gpu <GPU 종류>`가 partition·gres·제외 노드·CPU를 준다. 새 클러스터는 이 파일만 고친다 |

### 7.3 새 GPU에서 처음 돌릴 순서
1. `bash bench/pipeline.sh <GPU> <tag>`: 정확성 + 오버헤드 분해 + compare + sweep (job 4개)
2. `python -m bench.percall merge --tag <tag> --kind compare` / `--kind sweep`
3. `python -m bench.cross_gpu A6000=a6000_v2_ PRO6000=pro6000_v2_ <NEW>=<tag>` 로 기존 GPU와 비교
4. `bash bench/qwen_pipeline.sh <tag> <GPU>` (실제 logits), `bash bench/spec_pipeline.sh <tag> <GPU>` (SD workload)
5. 결과를 이 파일 §5에 추가하고 commit

### 7.4 현재 클러스터: login2 (RTX 3090, 2026-11-20부터)

**RTX 4090(P3)은 측정하지 않는다 (11/22 결정).** 11/20에 제출한 4090 job 8개 중 smoke는 취소, 나머지 7개는 11/21 c00에서 시작 즉시 실패(§8). 다시 제출하지 않았다. `GPU_TYPES_DEFAULT=RTX3090`(env/cluster.sh)이라 `rerun_all.sh` 등은 기본으로 3090만 제출한다. 4090 결과 파일은 없다.

| 항목 | 값 |
|---|---|
| 노드 | P2: RTX 3090 ×4, b00–b31 (sm_86, 82 SM, L2 6 MiB, 24 GB). (P3: RTX 4090 c00/c01/c03 — 사용 안 함) |
| driver | 580.65.06 (CUDA 13.0) → cu128 환경 그대로 실행. 노드에 인터넷 있음 |
| Slurm | gres `gpu:rtx_3090`, job 최대 12시간, 사용자 CPU 상한 없음(확인 시점), `DefMemPerNode=UNLIMITED` → 모든 job에 `--mem` 지정(측정 32G, dump 64G) |
| 제외 노드 | b24: GPU 장치 파일 없음(`No devices were found`), b25: Slurm 밖 프로세스가 GPU 메모리 약 13 GB 점유 → `SB_EXCLUDE_P2=b24,b25` |
| 저장 위치 | `/home` 할당량이 작아(11/20 HF 다운로드 중 초과) HF 파일 전체를 `HF_HOME=/shared/s3/lab07/myeongseopkim/huggingface`(hub·datasets·xet·modules)에 둔다. `~/.cache/huggingface` → 같은 폴더 링크라 환경변수 없이 실행한 코드도 같은 곳을 씀(11/21: 기존 ~/.cache의 Qwen3-8B·dflash·SDAR 24 GB를 합쳐 옮김). dump 입력은 `data/` → `/shared/s3/lab07/myeongseopkim/SDKernelOptimization/data` 링크. `SPECSAMP_STORE`로 변경 (env/activate.sh) |
| conda | `~/anaconda3` (env/activate.sh가 PATH에 없으면 자동으로 찾음, `SPECSAMP_CONDA`로 지정 가능) |
| arch / 빌드 캐시 | `TORCH_CUDA_ARCH_LIST=8.6;8.9`(8.9는 4090용으로 넣었던 것, 그대로 둬도 무방), 캐시 `build/torch_extensions/sm86_89`(노드 공유, login에서 미리 빌드) |
| 프로파일러 | `RmProfilingAdminOnly=0` → **ncu 카운터 사용 가능** (Roofline·DRAM bytes 측정에 쓸 수 있음) |
| 그림 | research-loop 플러그인이 이 서버에 없음 → `PL=<플러그인 경로>` 지정 전에는 `figures/make_all.sh` 실행 불가 |

순서 (login 노드에서):
```bash
bash env/setup_cluster.sh --smoke      # env 생성, third_party, 커널 미리 빌드, ptxas(sm_86/89), HF 모델·데이터 받기, GPU별 테스트 job
bash bench/rerun_all.sh submit         # RTX 3090: 정확성(test_onehot 포함)+오버헤드+compare+sweep, Qwen logits, SD workload
bash bench/rerun_all.sh status         # job 상태, 실패 로그
bash bench/rerun_all.sh report         # merge → cross_gpu(A6000·PRO 6000·RTX 3090) → Qwen report → SD workload report
bash bench/e2e_pipeline.sh e2e_v1_ RTX3090   # decoding 전체 (ATTNS, STRATEGIES로 선택)
FIG_GPUS=RTX3090 PL=<plugin> bash figures/make_all.sh
```
tag: 합성 `rtx3090_v2_`(이전 `*_v2_`와 같은 방법), 실제 logits `qwen_v1_rtx_`, SD workload `sw_v1_`, decoding 전체 `e2e_v1_`(S3·S4), `e2e_v1_s12_`(S1·S2).
결과 폴더는 노드 이름(b??)으로 나뉘고, report는 jsonl의 GPU 이름으로 묶는다.

11/20 코드 변경 (이전 결과와의 비교에 영향 없음):
- `bench/spec_workloads.py`: shard별 결과 파일 이름에 `shard{i}of{n}_`를 붙임(이전에는 같은 노드에 shard 두 개가 오면 덮어씀), report가 GPU 이름만으로 host 폴더를 찾음
- `scripts/ptxas_resources.py`: SM당 block 상한을 아키텍처별로(sm_86 16, sm_89 24, sm_120 32). 이전 표는 모두 32로 계산 → block ≤ 64 변형의 이론 occupancy만 달라짐
- `bench/pipeline.sh` 정확성 job이 `tests/` 전체(= `test_onehot.py` 포함)를 돌림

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
| (login2) b24에서 `No devices were found` | 노드에 `/dev/nvidia[0-3]` 없음 | `env/cluster.sh`의 `SB_EXCLUDE_P2` |
| (login2) HF 다운로드 중 `Disk quota exceeded` | /home 할당량. 이 HF 캐시는 실제 파일을 `hub/blobs/`에 모아 두고 모델 폴더는 링크라 `models--*`만 지우면 공간이 안 생김 | 큰 파일은 `SPECSAMP_STORE`(/shared) 아래 |
| (login2) dump job CUDA OOM → measure job `DependencyNeverSatisfied` | b25 GPU마다 Slurm 밖 죽은 프로세스가 약 13 GB 점유(GPU 격리는 정상: job마다 다른 UUID) | b25 제외, 모든 job 시작 시 GPU 사용량 기록·경고, dump job은 2 GiB 넘게 쓰여 있으면 바로 중단(`GPU_GUARD`). 실패한 dump이 남긴 일부 쌍 파일은 건너뛰고 없는 쌍만 다시 dump |
| (login2) qwen_logits·spec_workloads measure가 B=64에서 CUDA OOM (자기 프로세스가 23 GB) | 전략마다 입력 묶음 8개를 따로 복사(B=64·V=151936에서 묶음 하나 약 0.7 GB × 전략 5–8개). A6000 48 GB에서는 들어갔으나 24 GB GPU에서 넘침 | `subset_args()`로 묶음을 한 번만 만들고 전략들이 공유(커널·vLLM 이식본 모두 입력을 읽기만 함, seed·묶음 동일). 실패 job의 부분 jsonl은 `results/_failed_oom_20261120/`로 옮김 |
| (login2) RTX 4090 job 7개가 c00에서 시작 즉시 FAILED (ExitCode 0:53, 0초, 로그 파일 없음, 11/21 19:36) | job step이 로그 파일을 만들기 전에 실패 → c00의 노드 문제로 추정(c03에서는 같은 job이 정상 시작). c00이 다른 사용자에게 할당돼 있어 확인 못 함 | 4090은 측정하지 않기로 해 재제출 안 함. 쓸 경우 `SB_EXCLUDE_P3=c00` |
| (login2) e2e 7B 모델 로드 OOM (b30, 11/22) | b25와 같은 증상: Slurm 밖 프로세스가 GPU에 13 GB. 측정 job은 경고만 하고 계속 진행 | b30 제외(`SB_EXCLUDE_P2=b24,b25,b30`), `e2e_pipeline.sh`에 `GPU_GUARD`(2 GiB 넘게 쓰여 있으면 중단) |
| (login2) b12 GPU 13.5 GB 점유, b07 `No devices were found` (11/27) | b25·b30·b24와 같은 노드 문제 | `SB_EXCLUDE_P2=b07,b12,b24,b25,b30` |
| (login2) `decode_graph` 7B·B=64 OOM (11/27) | static·graph 방식이 StaticCache를 각각 할당(7B B=64 target cache 약 2.4 GB × 2) | 두 방식이 decoder 하나를 공유(`run(use_graph)`) |
| (login2) 256토큰 이상 ShareGPT 프롬프트 부족으로 e2e 실패 | 2000개 중 293개만 조건 만족(320개 필요) | `decode_e2e.load_prompts`가 20000개까지 살펴봄 |
| (login2) `--mem` 없는 job이 오래 대기할 수 있음 | `DefMemPerNode=UNLIMITED` + `CR_CORE_MEMORY` | 모든 sbatch에 `--mem` |

## 9. 이 파일 갱신 규칙
- 측정을 돌리면 §0 상태표, §5 결과(파일 경로와 tag 포함), §6 남은 작업을 고친다.
- 새 서버를 쓰면 §7.2에 그 서버 값을 한 줄 추가하고, 문제가 생기면 §8에 남긴다.
- 숫자는 결과 CSV에서 옮기고 출처 파일을 같이 적는다.
