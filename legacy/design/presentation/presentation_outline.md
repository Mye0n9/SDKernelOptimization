# 최종 발표 구성안 (12/07)

> 제목(제안서와 같게): **Where Does Verification Time Go? CUDA Optimization of Exact Speculative Sampling from Logits to Tokens**
> 이 파일은 발표 자료를 만들기 위한 구성안이다. 숫자는 2026-11-22 기준 결과 파일에서 옮겼고, 슬라이드마다 출처를 적었다.
> 길이는 15분 내외(본문 13장 + 부록)로 잡았다. 시간이 다르면 §4의 "줄일 때" 순서대로 뺀다.

---

## 0. 발표 전체의 한 줄 메시지

> **검증 단계 시간의 대부분은 sampling이 아니라 확률 텐서를 만드는 데 쓰인다. 이것을 없앤 Logits-Fused(S4)는 검증 커널을 B=64에서 약 10배 줄이고, 작은 배치에서는 Split-Lazy(S3)가 5–6배 줄인다. 다만 decoding step 전체에서 검증이 차지하는 몫이 작아 step 이득은 수 % 수준이다.**

이야기 흐름(4막):
1. **문제**: 검증 단계 시간은 어디로 가나 → 확률 텐서 만들기(softmax)와 놀고 있는 SM
2. **해법**: 순차 단계를 병렬 연산으로 바꾼 S1 → S2 → S3 → S4
3. **결과**: 커널 단위 개선 폭(합성 → 실제 logits → 여러 SD 방식)
4. **현실 점검**: decoding step 전체에서 얼마나 줄어드나(Amdahl) + 한계

발표에서 일관되게 쓸 규칙:
- 배율은 항상 **기준선 시간 ÷ 전략 시간** (1보다 크면 빠름). 기준선: S1–S3 → FlashInfer, S4 → Softmax + FlashInfer, Greedy-Verify → vLLM greedy.
- 기본 조건은 **RTX 3090, K=8, V=151936(Qwen2.5), cold L2, CUDA Graph 시간**. 다른 조건은 슬라이드에 명시.
- 전략 이름은 키워드로: Fused-Eager(S1), Lazy(S2), Split-Lazy(S3), Logits-Fused(S4).

---

## 0.4 확정 발표 흐름 (11/30, 5단계) — 그림·숫자 연결

개선 방법은 **세 가지**: ① step 전체 CUDA Graph(loop의 순차 launch 제거) ② Logits-Fused 검증(S4, 확률 텐서 제거) ③ K 선택(버려지는 draft 제거).
"HF 대비"는 HF 공식 assisted generation 대비, "기준 loop 대비"는 우리 HF 구조 loop(K=8, Softmax + FlashInfer) 대비.

| 단계 | 내용 | 그림 (`figures/out/`) | 핵심 숫자 |
|---|---|---|---|
| 1 | speculative decoding 간단 설명 | `c1130_c1_sd_overview` | draft K번 → target 1번 → 수락/보정 |
| 2 | 기존 처리 방식과 순차적인 부분: draft K번 순차 forward, CPU가 kernel을 하나씩 launch, 검증의 softmax → FP32 확률 → sampler 왕복 | `c1130_c2_sequential_parts`, `r1130_f4_step_breakdown`, (보조) `fig5_sequential_to_parallel` | B=1 step 180 ms 중 GPU 47 ms(GPU 74% 대기, n=10), 토큰당 kernel launch 1459·동기화 6.6(HF 공식), 검증 시간의 64–96%가 softmax, K=8 draft의 61% 버려짐 |
| 3 | 세 가지 개선: (a) CUDA Graph (b) Logits-Fused (c) K 선택 | `c1130_c3_three_fixes`, (b) `fig1b_decomposition_logits`·`r1130_f2`·`r1130_f3`·`r1130_f8`·`r1130_f1`, (c) `r1130_f5_k_sweep` | (a) launch 1459 → 0.8/토큰, 동기화 0, step 180 → 41 ms(4.4배) (b) 검증 B=64 4.47 → 0.45 ms(9.9배), DRAM 3575 → 371 MiB, 추가 메모리 0.96 GiB → 0 (c) 최적 K=2, graph B=1 80 → 127 tok/s(1.6배) |
| 4 | 베이스라인과 전체 decoding 개선율 (n=10, 평균 ± 표준편차) | `r1130_f7_e2e_time`, 일관성은 `r1130_f12_e2e_consistency` | 128토큰: HF 공식 3.65 ± 0.32 s → 세 방법 1.01 ± 0.07 s = **3.6 ± 0.4배**(10/10 세션 3.3배 이상), B=64 기준 loop 대비 **2.0 ± 0.2배**(최소 1.79). 편차 CV: 우리 7%(B=1)·2%(B=64), HF 9%. HF 공식은 batch 1만 지원 |
| 5 | ablation: 방법별 단독·조합, 파트별 개선 (n=10) | `r1130_f9_ablation_e2e`(평균 ± 표준편차), `r1130_f11_ablation_consistency`(세션 분포), `r1130_f10_ablation_parts`, (보조) `r1130_f6_ladder` | 단독(평균 시간 비, B=1/B=64, 기준 loop 대비): S4 1.05/1.04, Graph 3.77/1.36, K=2 1.77/1.94 → 셋 모두 6.52/2.04. 파트(토큰당): Graph는 GPU 대기 제거(B=1 51 → 13 ms), K=2는 draft 계산 감소, S4는 검증 10배 감소 → step −1.6–2.6%(B=64, 반복 표준편차의 5–10배; 전체 시간에서는 세션 편차에 묻힘). PROGRESS §5.11–5.12 |

## 0.45 관련 연구와 우리 위치 (12/03–04 추가, 비교 근거: PROGRESS §5.13–5.14)

| 갈래 | 연구 | 그들이 하는 것 | 우리와의 관계 |
|---|---|---|---|
| 검증 커널 | Wagner et al. 2024 (arXiv 2406.11016) | exact 검증을 vocab 타일로 병렬화(확률 입력, 모든 위치), sigmoid 변형은 근사 | 같은 문제, **공식 코드로 직접 비교함**(B=1, 3090): S4가 지연 15–18배, GPU 시간 17–19배 빠름. Wagner는 이 조건에서 HF 기준보다도 느림(GPU 2.8배; block = 위치 1개라 SM 8개만 씀, 모든 위치 eager). 확률 입력이라 softmax도 남음. 인용 필수 |
| 검증 커널 | SonicSampler 2026 (arXiv 2607.20475, Together AI, 코드 공개) | 후처리 전체+검증 융합, top-128 후보 기반, CUDA Graph 호환 | **동시기 연구, 직접 비교함**: 3090에서 S4가 2.4–4.6배 빠름(노이즈 포함), Sonic은 top-128 절단으로 T=1 exact 아님(ShareGPT 평균 4.2% 확률 질량 손실). Lazy 구조는 Sonic에도 있음 → 우리 기여로 주장 안 함 |
| step 실행 | µSmith (2612.02898), TensorRT-LLM (SPEED-Bench 2604.09557) | serving step 전체를 CUDA Graph 하나로 | 아이디어 자체는 기존. 우리 기여 = HF 연구 경로에 적용·정량화(GPU 74% 대기 → HF 대비 3.6배) |
| 설정 선택 | SmartSpec (2406.14066), SpecSearch (2611.22296), MineDraft (2603.18016) | K·SD 사용 여부·pipelining을 부하에 맞게 선택 | K 선택은 그들 결과의 적용(인용). 우리 데이터(K=2–3, 3개 데이터셋)는 그들 결론을 뒷받침 |
| 분석 | Lossless but Not Free (2607.17283) | 소비자 HW(MPS, B=1)에서 SD 해부: 프레임워크 오버헤드 지배 | 같은 결론을 CUDA·HF·batch>1에서 정량화 |

발표용 한 문장: "기존 exact 검증 커널은 확률 텐서가 필요해 시간의 75–84%가 softmax이고, 최신 융합 커널(SonicSampler)은 top-128로 잘라 exact가 아니다.
S4는 exact를 지키면서 logits에서 바로 검증해 softmax+FlashInfer 대비 5–10배, SonicSampler 대비 2.4–4.6배, Wagner 대비 15–18배(B=1, 3090) 빠르다."

## 0.5 발표의 뼈대: 기존 프레임워크가 못하는 점 → 우리가 고친 점 → 테스트 (11/30 추가)

발표 전체를 아래 표 한 장으로 묶는다. 1부(S3)에서 왼쪽 두 열(한계와 근거)을 보여 주고, 2–4부의 각 결과 슬라이드가 한 행씩 답한다. 마지막 결론 슬라이드에서 이 표를 결과 열까지 채워 다시 보여 준다.

**근거의 종류를 구분해서 말한다**: (코드) = 해당 버전의 소스에서 확인, (측정) = 우리가 같은 조건에서 잰 값. 엔진 전체(vLLM·SGLang의 forward, scheduler)는 재지 않았으므로 엔진이 느리다고 말하지 않는다. 비교는 **검증 단계 커널**과 **HF transformers 기반 loop**에 한정한다.

| # | 대상 | 못하는 점 | 근거 | 우리가 고친 점 | 테스트 | 결과 |
|---|---|---|---|---|---|---|
| G1 | **vLLM** rejection sampler (v1, `5689c27` = 우리 비교 대상. **최신 main에서는 구조가 바뀜, X4**) | 수락 여부를 알기 전에 모든 (요청, 위치)의 보정 토큰을 미리 뽑는다(eager). 필요한 양의 약 K배를 읽고, 난수 노이즈 [B,V]도 2번 만든다. 호출 하나에 kernel 9–10개 | (코드) `rejection_sampler.py:544`, `:1071`, P1 trace. (측정) B=64 K=8 V=151936: 1292 µs, eager host 220 µs | 수락 판정을 먼저 하고 거부된 행 하나만 처리(Lazy, S2), 그 행을 여러 block으로 나눔(Split-Lazy, S3). kernel 1개 | E2·E3 커널 비교, FP64 reference 대조 | S3 102 µs → vLLM 대비 12.6배 (B=64). ncu(X2): vLLM DRAM 읽기 884 MiB vs FlashInfer 110 MiB vs S3 76 MiB |
| G2 | **FlashInfer** `chain_speculative_sampling` (0.7.2.post1) | (a) 요청 하나에 block 하나(grid=[B]) → B=1이면 SM 82개 중 1개만 일함. (b) 확률 입력만 받아 softmax를 밖에서 해야 함 | (코드) `sampling.cuh` ChainSpeculativeSampling. (측정) B=1: 읽는 양 2 MiB 이하인데 66 µs | (a) Split-Lazy: G = SM 수 기준 자동 분할. (b) Logits-Fused(S4): logits에서 바로 online softmax, FP32 확률 텐서 없음 | E2·E3, B=1–64 | (a) ncu(X2): FlashInfer B=1 grid 1·SM 활성 1.2%·96 µs ↔ S3 grid 128·SM 활성 49.9%·10.5 µs. (b) 아래 G3 |
| G3 | **softmax + 기존 sampler** (vLLM·FlashInfer 공통 사용 방식) | 검증 시간의 대부분이 sampling이 아니라 확률 텐서 생성. FP32 q·p 텐서가 메모리도 차지 | (측정) softmax가 검증 시간의 64%(B=1) → 96%(B=64). 7B·B=64·K=8에서 softmax 기반 두 전략은 OOM, S4만 실행 | S4 Logits-Fused | E1 분해, E3, E5(메모리 관찰) | 실제 workload geomean B=1 4.4배, B=64 9.7배. ncu(X2): DRAM 읽기 2315 → 369 MiB, 쓰기 1259 → 2 MiB. 메모리(X3): B=64·K=8 검증 단계 추가 965 MiB → 0 MiB |
| G4 | **FlashInfer**의 n-gram(결정적) draft 처리 | draft 확률 텐서가 필요해, q가 one-hot이어도 [B,K,V] 텐서를 만들어 넘겨야 함 | (코드) API가 `draft_probs` 필수. (측정) n-gram workload에서 dense 경로 S3도 B=64 1.07배뿐 | one-hot 전용 경로: draft 행을 읽지 않음(S1–S4 모두) | E3 n-gram workload 3개, J2 | 커널: S3 one-hot B=64 7.7–8.0배, S4 one-hot 10.5–10.8배. step(J2·J3): S4 one-hot 3.5% 단축(B=64 K=8). 메모리: one-hot FlashInfer도 965 MiB, S4 one-hot 0 MiB |
| G5 | **HF transformers** assisted generation (5.23.0, 연구에서 가장 많이 쓰는 기준) | (a) batch 1만 지원. (b) 매 step 수락 개수를 CPU로 읽는 분기(`if n_matches < gamma`)가 있어 GPU–CPU 동기화. (c) q·p 전체 softmax. (d) eager 실행이라 kernel 수천 개를 CPU가 하나씩 launch | (코드) `generation/utils.py:4030` "assisted generate is only supported for batch_size = 1", `_speculative_sampling`. (측정) 같은 구조의 HF loop: B=1 wall 약 235 ms 중 GPU 45 ms, step당 kernel 약 11,000개 | 직접 만든 loop: (a) 요청마다 수락 길이가 달라도 되는 batch 처리(거부 칸 mask). (b) 수락 길이·다음 입력·mask를 GPU 안에서 갱신(동기화 0). (c) S4. (d) step 전체를 CUDA Graph 하나로 | E4, E5, J1. fp32에서 cache 없는 전체 forward와 logits 일치 | X1: B=2 → `ValueError`(batch 1만). 토큰당 kernel launch 1459 → 0.8, `.item()` 동기화 6.6 → 0. tokens/s HF 33.3 → graph K=8 88.6(2.66배). 전체 시간 128토큰(X5, n=10): HF 3.65 ± 0.32 s → graph K=2 S4 1.01 ± 0.07 s(3.6 ± 0.4배, 10/10 세션 3.3배 이상). B=64 지원(우리 dynamic 대비 전체 시간 2.04 ± 0.18배) |
| G6 | **HF transformers** 기본 cache·attention | `DynamicCache`가 토큰을 붙일 때마다 cache 전체를 복사. mask가 있는 2토큰 이상 forward에서 KV head를 복사(GQA) | (측정) profile: cat 9.8 ms, KV head 복사 추정 10.2 ms (B=64) | StaticCache(고정 크기, GPU 텐서 쓰기 위치) | E5 static vs dynamic | 복사는 사라짐. 대신 attention이 최대 길이를 읽어 static만으로는 0.94–1.08배 → 향후 과제(rollback) |
| G7 | 고정 K 설정 (vLLM·HF 모두 사용자가 K 지정) | K=8이면 draft 후보의 약 61%가 버려짐 | (측정) 평균 수락 2.8–2.9개 | 수락률 모델로 최적 K 예측·선택 | J1 | J1: 최적 K=2 (1.5B, 모든 B). K=8 대비 graph tokens/s B=1 1.53배, B=64 1.44배. 수락률 모델 예측(1.36개)과 실측(1.31–1.40개) 일치 |

발표 흐름에서 쓰는 방법:
- **1부 S3 "기존 구현의 빈틈"**: 표의 왼쪽 네 열(대상, 못하는 점, 근거)만 G1–G5로 보여 준다. 메시지: "커널은 확률 텐서와 놀고 있는 SM 때문에, loop는 CPU 때문에 느리다."
- **2부 해법**: G1–G4 → S1–S4 설계, G5–G7 → loop 설계(batch mask, GPU 안 갱신, step graph, K).
- **3부 결과**: 슬라이드마다 제목에 해당 G 번호를 붙인다(예: S8 "G1·G2·G3: 커널 비교").
- **4부 S12**: G5·G7(loop) 결과와 J3 누적 표.
- **결론**: 표 전체를 결과 열까지 채워 다시 보여 준다.

숫자 주의: "HF 대비"는 반드시 **HF 공식 assisted generation 대비**(X1·X5)로 말한다. 우리 dynamic loop는 HF 공식보다 B=1에서 약 1.5배 느려, 그 대비 배율(예: 4.9배)을 쓰면 과장이 된다.

**X4 (11/30, 최신 소스 확인)**:
- FlashInfer 최신 v0.7.6(2026-11-25): `ChainSpeculativeSampling`은 여전히 `dim3 nblks(batch_size)`(요청당 block 1개), API는 여전히 확률 입력 → **G2·G4 주장은 최신에도 유효**.
- vLLM main: rejection sampler가 `vllm/v1/worker/gpu/spec_decode/rejection_sampler{,_utils}.py`로 옮겨지며 **수락 판정 먼저(`_rejection_kernel[(num_reqs,)]`) → 거부 위치 하나만 vocab 분할 재샘플(`_resample_kernel[(num_reqs, cdiv(V,1024))]`)**, softmax 없이 block별 max·Σexp(logits 기반), 커널 안 Gumbel 난수, one-hot draft 경로로 바뀜. 단 FP32 target logits 버퍼(`apply_sampling_params`, chunk 상한 1 GiB)는 만든다.
- 따라서 **G1은 "우리가 비교한 vLLM 버전(5689c27)"의 한계**로만 말하고, "최신 vLLM도 lazy·vocab 분할·logits 기반으로 옮겨 왔다 = 우리 설계 방향과 같은 결론"으로 연결한다. 최신 vLLM 커널과의 직접 비교는 하지 않았다(한계).

말하지 않을 것: "vLLM보다 decoding이 빠르다"(엔진 전체는 안 잼), "CUDA Graph·StaticCache를 새로 제안했다"(이미 있는 기법). 말할 것: "검증 단계는 기존 커널보다 빠르고, HF 기반 연구 loop의 구조적 한계를 speculative decoding에 맞게 고쳐 처리량을 수 배 올렸다."

---

## 1. 슬라이드 구성

### 1부. 문제 (3장)

**S1. 제목 + 한 줄 요약**
- 제목, 이름, 과목.
- 부제로 결론 한 문장: "Logits → tokens 검증을 커널 하나로: 작은 B 5–6배, 큰 B 약 10배".

**S2. Speculative decoding과 검증 단계**
- 그림: draft K개 → target forward 1회 → **검증(수락 / 보정 / bonus)** 흐름도. 검증 단계를 강조.
- 알고리즘 3줄(수락 min(1, p/q), 첫 거부 j에서 max(p−q, 0)로 보정, 전부 수락이면 bonus). 결과 분포가 target과 **정확히** 같아야 한다는 제약.
- 입력 크기: logits [B, K+1, V], V=151936 → B=64·K=8이면 target logits만 약 175 MB(bf16).

**S3. 시간은 어디로 가나 (동기)**
- 제안서의 측정표 재사용(PRO 6000, 0.5B→1.5B, K=8): B=1 → 64에서 target forward는 1.9배, **softmax는 25배**(0.10 → 2.38 ms). sampler 자체는 0.07–0.52 ms.
- RTX 3090 커널 단위 확인: Softmax + FlashInfer 4482 µs 중 FlashInfer 162 µs → **약 96%가 softmax**(B=64, `results/overhead/b01/breakdown.csv` graph_us).
- 기존 구현의 빈틈 3개를 한 줄씩: vLLM(eager, 모든 위치 미리 sampling, kernel 10개), FlashInfer(lazy지만 block = 요청 1개 → 작은 B에서 SM 대부분 유휴, 확률 입력 필요), Wagner(B=1 전용, CPU sync).
- 메시지: **확률 텐서를 없애고(큰 B), 남는 SM을 쓰자(작은 B)**.

### 2부. 해법 (3장)

**S4. 설계: 순차 단계 → 병렬 연산**
- 그림: `figures/out/fig5_sequential_to_parallel.png` (수락 루프 → warp ballot, 합 → 트리 reduce, 역CDF → 2단계 scan, softmax → online 병합).
- 표 하나로 S1–S4 요약(grid, 핵심 아이디어). PROGRESS §3.1 표를 줄여서.

**S5. 누가 어떤 데이터를 읽나**
- 그림: `figures/out/fig1a_decomposition_prob.png`, `fig1b_decomposition_logits.png`.
- S1은 K+1행 전부, S2는 수락 판정 후 행 j 하나만, S3는 행 j를 G개 block이 나눔, S4는 logits에서 바로(FP32 확률 텐서 없음).

**S6. 분석 모델: 병렬도와 바이트**
- 그림: `figures/out/fig2_parallelism_model.png` (block 수, DRAM 바이트, block당 critical path).
- 예측: 작은 B에서는 병렬도(S3 유리), 큰 B에서는 DRAM 바이트(S4 유리). → 다음 슬라이드에서 실측으로 확인.
- (Roofline을 11/29까지 끝내면 여기에 ncu 실측 DRAM throughput을 겹친다. 3090 노드는 ncu 카운터 사용 가능.)

### 3부. 결과 (5장) — 발표의 중심

**S7. 정확성 먼저**
- tests 155개 통과(RTX 3090, one-hot·greedy 포함), FP64 reference와 같은 uniform으로 token 대조.
- 실제 logits 1024개 중 1–3개 불일치 → FP32/FP64 CDF 경계 차이로 추정(원인 확인 중이면 그렇게 말한다).
- 짧게(30초). "빠른데 틀리면 의미 없다"는 순서상 필요.

**S8. 핵심 결과: 전략별 개선 폭 (실제 workload)** ← 가장 중요한 슬라이드
- 그림(새로 만들 것, §2 F1): 가로축 B(1, 4, 16, 64), 세로축 배율(log), 전략별 선 4개 + 1배 기준선. 실제 model draft workload 8개의 geomean, 범위는 음영.
- 숫자(출처: `results/spec_workloads/b{07,18}/sw_v1_*compare_summary.csv`, PROGRESS §5.7):

| 전략 | B=1 | B=4 | B=16 | B=64 |
|---|---|---|---|---|
| S1 Fused-Eager | 1.45 | 0.81 | 0.34 | 0.16 |
| S2 Lazy | 2.04 | 2.07 | 1.49 | 1.16 |
| S3 Split-Lazy | **5.13** | 3.89 | 2.16 | 1.38 |
| S4 Logits-Fused | 4.39 | 5.41 | 8.11 | **9.71** |

- 말할 것 3개: (1) S1은 B=1에서만 이득, 큰 B에서는 일을 K+1배 해서 느려짐 → lazy가 필요한 이유. (2) S3는 작은 B의 유휴 SM 문제를 해결, B가 커지면 이미 SM이 차서 이득 감소. (3) S4는 B가 클수록 커짐 = softmax 텐서의 DRAM 왕복 제거.
- 결론 문장: **작은 B는 S3, 큰 B는 S4**. 분석 모델(S6) 예측과 같은 방향.

**S9. 합성 입력 vs 실제 logits**
- 그림: `figures/out/fig4_speedup_real_vs_synthetic.png` (3090 데이터로 다시 그리면 좋음: `FIG_GPUS=RTX3090`).
- 숫자: S3 B=1 합성 9.15배 vs 실제 5.4–5.7배, S4 B=1 합성 3.46배 vs 실제 4.45–4.49배.
- 이유: 실제 분포는 보정 토큰이 vocab 앞쪽(중앙값 V의 2.2%)에 몰려 기준선의 lazy scan이 일찍 끝난다(p entropy 1.9 vs 합성 9.9 nats).
- 메시지: **합성 입력은 Split-Lazy 이득을 과대평가, Logits-Fused 이득은 과소평가** → 실제 logits로 재야 한다.

**S10. draft 방식이 바뀌면: n-gram(one-hot)과 greedy**
- 표(출처 같음):

| | B=1 | B=64 |
|---|---|---|
| n-gram, dense 경로 S3 | 3.4 | 1.07 |
| n-gram, **one-hot 경로** S3 | 5.9–6.4 | **7.7–8.0** |
| n-gram, one-hot 경로 S4 | 4.0–4.1 | **10.5–10.8** |
| greedy(T=0) Greedy-Verify vs vLLM greedy | 2.3–2.4 | 1.24 |

- 메시지: n-gram draft는 수락이 거의 없어(평균 수락 0.1–0.9) dense 경로로는 이득이 사라진다. q가 one-hot이라는 구조를 쓰면 draft 행을 읽지 않아 큰 B에서도 8–10배.

**S11. GPU가 달라도 같은가 (짧게)**
- RTX 3090 / A6000 / PRO 6000 세 GPU에서 순위 동일(Split-Lazy < Lazy < FlashInfer, Logits-Fused ≪ Softmax + FlashInfer).
- 숫자 한 줄: Logits-Fused B=64 = 3090 4484 → 493 µs, A6000 5487 → 596 µs, PRO 6000 2510 → 299 µs (`results/percall/*_v2_compare_summary.csv`).
- 기본 설정은 GPU별 최적 대비 손해 geomean 0–2%(최대 7%) → 튜닝 없이 이식 가능(`results/cross_gpu/sweep_defaults.csv`).
- 시간이 부족하면 부록으로 보낸다.

### 4부. 현실 점검과 정리 (3장)

**S12. decoding step 전체에서는? (Amdahl)**
- 그림(새로 만들 것, §2 F2): B별 step 시간 누적 막대(draft / target / verify / update), Softmax + FlashInfer vs Logits-Fused 나란히. GPU kernel 시간 기준.
- 숫자(출처: `results/decode_e2e/e2e_v1_summary.csv`, PROGRESS §5.8, 0.5B→1.5B, K=8, sdpa):
  - 같은 loop 안 검증 단계: S4가 B=1 5.0배, B=64 9.9배 → 커널 단위 결과가 loop 안에서도 그대로.
  - step에서 검증 비중(기준선): B=1 0.4%, B=64 3.9% → S4로 줄어드는 몫: B=1 0.3%, **B=64 3.5%** (7B target이면 1.7%).
- 정직하게 말할 것: HF eager loop는 CPU launch에 묶여 wall 시간의 약 20%만 GPU가 일한다 → wall 기준 개선은 0.7–1.5%(B=64). GPU kernel 기준이 CUDA Graph를 쓰는 엔진에 가까운 값.
- 메시지: **검증 커널은 10배 빨라졌지만, step 이득은 검증 비중(큰 B에서 수 %)이 상한**. 큰 B·작은 target·n-gram draft처럼 forward가 가벼울수록 이득이 커진다.
- (S1·S2 e2e 결과가 나오면 같은 그림에 추가. 예상: S1은 B=64에서 오히려 step이 늘어남.)

**S13. 한계와 남은 일**
- 측정은 HF eager loop(엔진 아님), RTX 3090 중심, chain 검증만(트리 검증 제외), temperature 1·전체 vocab.
- Logits-Fused의 마지막 block 병목(행 j sampling 분할 여지), FP32/FP64 경계 불일치 1–3건 원인 확인.
- 다음: 엔진(vLLM) 통합으로 step 이득 확인, 트리 검증으로 확장.
- **SD 자체의 이득은 모델 조합에 달림 (§5.16, `r1130_f17_vs_ar`)**: 같은 CUDA Graph로 최적화한 target 단독 decoding 대비 0.5B→1.5B는 B=1 0.91배·B=64 0.30배(SD가 느림),
  0.5B→7B는 B=1 **1.51배**·B=64 0.48배. → "큰 target, 작은 batch에서 SD가 이득"이라는 알려진 조건을 3090에서 재확인. 1.5B 결과(HF 공식 SD 대비 3.7배)는 "HF SD 경로의 오버헤드 제거"로만 말한다.
- 검증 커널 이득은 전체 시간에서 수 % 이하: 같은 loop에서 Wagner·HF·FlashInfer와 차이 없음(graph 없음), SonicSampler보다 평균 2–10% 빠르나 편차 안.

**S14. 결론 (3문장)**
- S1(Fused-Eager)은 B=1에서만 이득이고, S2·S3(Lazy, Split-Lazy)는 작은 배치에서 검증 커널을 2–5배, S4(Logits-Fused)는 softmax를 없애 큰 배치(B=64)에서 약 10배 줄인다.
- 실제 logits와 n-gram(one-hot) draft에서도 같은 경향이며, 합성 입력은 이 이득을 잘못 추정한다.
- decoding step 전체 이득은 검증 비중이 상한이라 B=64에서 수 % 수준이다.

### 부록 (질문 대비)
- A1. 측정 방법: CUDA Graph replay, cold/warm L2(flush), 세션 5회·순서 무작위·paired bootstrap CI, 고정 buffer를 쓰는 이유(L2 잔류·TLB miss로 9–15배 부풀던 문제). PROGRESS §4.
- A2. eager 호출 시간(host 포함): B=1 FlashInfer 126 µs → S1 50 / S2 46 / S3 28 µs, Softmax + FlashInfer 199 → S4 46 µs. Split-Lazy는 eager에서 host 27 µs에 묶임(GPU 7 µs) → wrapper 오버헤드가 남은 일. `results/overhead/b01/breakdown.csv`.
- A3. hyperparameter sweep과 기본값 손해. `results/cross_gpu/sweep_defaults.csv`.
- A4. ptxas 자원(register, spill, occupancy). `results/resources/ptxas_sm86.csv`.
- A5. work-depth 모델 vs 실측: `figures/out/fig6_depth_model_vs_measured.png`.
- A6. attention 구현(eager vs sdpa)에 따른 step 시간: B=64 kernel step 1.5B 151 vs 115 ms → attention이 바뀌어도 검증 단계 결론은 같음.
- A7. 실제 Qwen logits 절대 시간표(µs), workload 12개 입력 특성(수락 길이, entropy, 보정 토큰 위치).

---

## 2. 새로 만들 그림

| ID | 내용 | 데이터 | 비고 |
|---|---|---|---|
| F1 | 전략별 배율 vs B (선 4개 + 범위 음영, log y) | `results/spec_workloads/b*/sw_v1_*compare_summary.csv` (dense workload 8개, cold, K=8) | S8 핵심 그림. 기존 `figures/src/` 스타일에 맞춤 |
| F2 | step 시간 누적 막대(draft/target/verify/update), 기준선 vs S4, B별 | `results/decode_e2e/e2e_v1_summary.csv`의 `kernel_*_ms` | S12. 검증 막대가 얇다는 게 메시지. 오른쪽에 "줄어드는 몫 %" 표시 |
| F3 | n-gram: dense 경로 vs one-hot 경로 막대 | sw_v1 one-hot workload 3개 | S10. 표로 대체 가능 |
| F4 | fig3/fig4를 RTX 3090 데이터로 다시 | `FIG_GPUS=RTX3090 PL=<plugin> bash figures/make_all.sh` | 플러그인 경로가 없으면 matplotlib 기본 스타일로 대체 필요(PROGRESS §7.4) |

---

### 2.1 만든 그림 (11/30, `figures/out/r1130_*.png|pdf`, `python figures/src/fig_results_1130.py`, base anaconda Python으로 실행)
| 파일 | 내용 | 쓸 슬라이드 |
|---|---|---|
| r1130_f1_kernel_speedup | 전략별 커널 배율 vs B (실제 workload 8개 geomean) | S8 (G1·G2·G3) |
| r1130_f2_verify_breakdown | 검증 단계 = softmax 64–96% + sampler, S4 대비 | S3 (G3) |
| r1130_f3_ncu | B=1 SM 활성 비율(FlashInfer 1.2% vs S3 49.9%), B=64 DRAM 트래픽 | S3·S8 (G1·G2·G3) |
| r1130_f4_step_breakdown | HF 구조 loop의 step 분해: 검증은 얇고 GPU 대부분 대기 | S12 (G5) |
| r1130_f5_k_sweep | K별 처리량(dynamic vs graph), 최적 K=2 | G7 |
| r1130_f6_ladder | 누적 배율 L0→L3 (B=1 8.0배, B=64 2.67배, 95% CI) | 결론 직전 |
| r1130_f7_e2e_time | 요청당 128토큰 전체 시간(n=10 평균 ± 표준편차): HF 공식 3.65 s → 1.01 s (3.6 ± 0.4배) | 결론 (G5) |
| r1130_f8_memory | 검증 단계 추가 메모리: softmax 방식 vs S4 0 GiB | G3 |
| r1130_f9_ablation_e2e | ablation 8구성 + HF, n=10 평균 ± 표준편차, 기준 loop 대비 배율 | 5단계 |
| r1130_f10_ablation_parts | 파트별 토큰당 시간(draft/target/검증/update/GPU 대기) | 5단계 |
| r1130_f11_ablation_consistency | ablation 세션 10개 분포(점), CV, 짝 비율 평균 ± 표준편차 | 5단계 (일관성) |
| r1130_f12_e2e_consistency | 전체 방법(n-gram 포함) 세션 10개 분포, CV | 4단계 (일관성) |
| r1130_f13_datasets | ShareGPT·HumanEval·GSM8K에서 방법별 배율(n=10) — 개선율이 데이터와 무관 | 4·5단계 (일반화) |
| r1130_f14_kselect | 데이터별 K 2–8 전체 시간: 최적 K=2–3 | 3단계 (c) K 선택 |
| r1130_f15_sonic | SonicSampler 공식 코드 대비 검증 시간 + top-128 절단으로 버려지는 확률 질량 | 관련 연구 / 3단계 (b) |
| r1130_f16_wagner | Wagner 공식 코드 대비 GPU 시간 분해(B=1) + 데이터셋별 지연 | 관련 연구 / 3단계 (b) |
| r1130_f17_vs_ar | SD 없는 target 단독(AR-graph) 대비 전체 시간: 1.5B·7B × B=1·64, + 검증 구현 교체 시 전체 시간 | 한계 / 질문 대비 |
| r1130_f18_summary | 결과 요약 표: 커널·전체 시간·ablation·한계 (한 장) | 결론 |
| r1130_f19_kernel_vs_all | 검증 커널 통합 비교: S4 vs softmax+FlashInfer·SonicSampler(B=1–64)·Wagner·HF(B=1, GPU 시간) | 결과 ① (본 슬라이드 05) |
| r1130_f20_e2e_vs_all | 전체 시간 통합 비교: HF loop에 검증만 교체(Wagner·S4, 개선 없음) vs 우리 loop + FlashInfer·Sonic·S4 (B=1 3.3–3.5배, B=64 2.0배) | 결과 ② (본 슬라이드 06) |
| r1130_f21_draft_size | 7B target에서 draft 0.5B vs 1.5B: B=1 K별 배율(1.51 vs 1.31배 최적), B=32 0.59/0.51배, B=64 0.45배/OOM (target 단독 대비) | 백업 B14 (질문: 더 큰 draft?) |
| c1130_c4_related | 관련 연구 비교 표: 검증 커널(exact·입력·graph·batch·3090 실측) + 시스템 수준 연구 | 2. related works |
| c1130_c5_objective | 연구 목적: 한 줄 목표 + 문제 3개 → 방법 3개(S4, step CUDA Graph, K 선택) | 3. 연구 목적 (본 슬라이드 04) |
| c1130_c6_significance | 연구 의의: 기여 4개, 한계 4개, 다음 단계 4개 | 6. 연구 의의 (본 슬라이드 09) |

개념도 `c1130_c1–c4`는 `python figures/src/fig_concepts_1130.py`(12/04: c2·c3 숫자를 n=10 측정 x6_ablation_parts_n10·x5_e2e_n10으로 갱신).
`r1130_f6_ladder`(dynamic loop 기준 8.0배)는 HF 공식 대비 3.6배와 섞이면 과장으로 보이므로 본 발표에서는 쓰지 않는다. HF 대비 배율 출처는 `x5_e2e_n10`(3.6배) 하나로 통일.

그림 글자는 영어(서버에 한글 글꼴 없음). 색은 엔티티 고정: S4 파랑, S3 주황, S2 청록, S1 노랑, 기준선 회색.

## 3. 발표 전까지 채울 것 (우선순위)

1. **S1·S2 e2e 결과**(job 884218) → S12 그림에 추가. `python -m bench.decode_e2e report --tag e2e_v1_s12_`
2. **Roofline**(제안서 약속 항목) → S6에 실측 점 추가. 3090에서 ncu 사용 가능.
3. **ablation**(`__expf`/`expf`, cache hint, 내부 Philox vs 외부 uniform, last-block vs 별도 커널) → 시간이 있으면 부록 A8.
4. 7B sdpa wall 시간 재측정(이상값), flash_attention_2(flash-attn 설치 필요) → 부록 A6 보강. 없어도 결론에는 영향 없음.

## 4. 시간이 줄 때 / 늘 때

- **10분으로 줄일 때**: S5 → S11 → S6 → S7 순서로 빼거나 부록으로 보낸다. S3, S8, S12, S14는 남긴다.
- **20분으로 늘릴 때**: S10을 그림(F3)으로, Roofline을 독립 슬라이드로, ablation 1장 추가.

## 5. 예상 질문과 답

| 질문 | 답의 요지 |
|---|---|
| 커널은 10배인데 step은 왜 수 %인가? | Amdahl. 검증 비중이 B=64에서 약 4%(HF·1.5B). forward가 가벼운 설정(작은 target, n-gram draft, 큰 B, 최적화된 엔진)일수록 비중이 커져 이득도 커진다. |
| 분포가 정확히 같다는 걸 어떻게 보장하나? | 같은 uniform을 넣어 FP64 reference와 token 단위 대조, one-hot/greedy 포함 155개 테스트. 남는 불일치 1–3건은 FP32 누적과 FP64 cumsum의 CDF 경계 차이. |
| 왜 S1이 큰 B에서 느린가? | 모든 위치에서 보정 토큰을 미리 뽑아 일이 K+1배. 수락 여부를 먼저 정하고 행 하나만 처리하는 lazy가 필요한 이유. |
| FlashInfer도 lazy인데 S3는 무엇이 다른가? | FlashInfer는 요청 1개 = block 1개라 B=1이면 SM 82개 중 1개만 일한다. S3는 행 j를 G개 block으로 나눈다(G는 SM 수로 자동). |
| 합성 입력을 왜 썼나? | 조건을 넓게 훑기 위해. 실제 logits에서 배율이 달라지는 것을 확인해 결론은 실제 입력 기준으로 냈다. |
| 다른 GPU에서도 되나? | A6000, PRO 6000, 3090에서 같은 순위. 기본 설정 손해 geomean 0–2%. |
| 트리 검증(EAGLE, Medusa)은? | 범위 밖. 형제 후보 루프를 병렬화하면 같은 구조를 쓸 수 있다(남은 일). |
| SD를 안 쓰는 것보다 빠른가? | 같은 CUDA Graph로 최적화한 target 단독과 비교: 0.5B→7B B=1에서 1.5배 빠름. 0.5B→1.5B와 B=64에서는 target 단독이 더 빠름(draft가 target 대비 크고, 큰 batch는 이미 GPU를 채움). PROGRESS §5.16 |
| 커널이 15배 빠르면 전체도 빨라지나? | 아님. 같은 loop에서 검증만 바꾸면 전체 시간 차이는 수 % 이하(Wagner·HF·FI와 통계적 차이 없음, Sonic보다 2–10% 빠름). 전체 이득은 step graph·K 선택에서 나오고, S4는 exact이면서 graph에 들어가는 것이 핵심 |
| SonicSampler(2026)가 더 빠르지 않나? | 공식 코드를 3090에서 같은 입력·같은 timer로 돌렸다: S4가 2.4–4.6배 빠름(노이즈 재생성 포함). 단 Sonic은 3090이 공식 지원 밖(sm90 표 차용, PDL 끔)이고 top-k/top-p·grammar까지 하는 범용 파이프라인. 또 target을 상위 128개로 잘라 T=1 전체 vocab에서는 exact가 아님(ShareGPT 평균 4.2% 확률 질량 손실). PROGRESS §5.14 |
| Wagner et al.(2024)와 무엇이 다른가? | 그들은 exact지만 확률을 입력받아 softmax가 그대로 남고(우리 측정상 검증 시간의 75–84%), logits에서 하는 sigmoid 변형은 근사. S4는 online LSE merge로 exact이면서 확률 텐서를 없앰. 공식 코드를 3090에서 같은 입력으로 돌림: S4가 지연 15–18배·GPU 시간 17–19배 빠르고 수락 길이는 통계적으로 같음. Wagner는 B=1 전용(내부 sync → CUDA Graph 불가)이고, 이 조건에선 그들이 기준으로 쓴 HF 구현보다도 느렸음(논문 6–13% 개선은 A100·다른 vocab 조건). PROGRESS §5.15 |
| step 전체 CUDA Graph는 새로운가? | 아니다. TensorRT-LLM·µSmith가 이미 쓴다. 우리 기여는 연구에서 가장 많이 쓰는 HF 경로에 batch>1·동기화 0으로 적용하고 손해(GPU 74% 대기)를 정량화한 것 |
| 데이터가 바뀌면? | ShareGPT·HumanEval·GSM8K에서 세 방법 B=1 HF 대비 3.6–3.9배, B=64 1.8–2.0배(n=10), 최적 K=2–3으로 같다(f13, f14). 단 HumanEval·GSM8K는 few-shot으로 prompt 길이를 맞춤 |
