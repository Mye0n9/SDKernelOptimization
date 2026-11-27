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
