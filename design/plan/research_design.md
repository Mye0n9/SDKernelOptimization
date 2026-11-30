# 연구 설계: exact speculative decoding의 검증 단계와 decoding loop 최적화

> 이 문서는 지금까지의 구현·측정을 **하나의 연구**로 묶기 위한 설계다. 연구 질문(§2), 가설과 예측(§3), 실험 설계(§4–5), 분석 방법(§6), 타당성 위협(§7), 결과물 구성(§8), 일정(§9)을 정한다.
> 기준 날짜 2026-11-30. 근거 수치는 PROGRESS.md §5와 `results/`에 있다. 방향 수정의 배경은 `design/plan/direction_20261127.md`.

---

## 0. 한 문단 요약 (초록 초안)

Speculative decoding은 draft 모델이 K개 후보를 내고 target 모델이 한 번에 검증해 decoding을 빠르게 한다. 결과 분포가 target과 **정확히** 같아야 하는 exact 방식에서, 검증 단계(logits → tokens)는 확률 텐서 생성, 수락 판정, 보정 sampling으로 이루어진다. 우리는 (1) 이 검증 단계가 어디서 시간을 쓰는지 측정하고, (2) 순차 단계를 병렬 연산으로 바꾼 커널 4종(Fused-Eager, Lazy, Split-Lazy, Logits-Fused)을 설계해 기존 구현(FlashInfer, vLLM) 대비 커널 단위로 작은 배치에서 5–6배, 큰 배치에서 약 10배 줄였다. (3) 그러나 실제 decoding loop에서 검증은 step의 0.4–3.9%에 불과해 step 이득은 수 %에 그쳤다. 이에 (4) speculative decoding의 구조(고정된 step 형태, 버려지는 후보, 거부된 cache 칸)를 이용한 loop 최적화를 더해, HF 기반 loop의 처리량을 작은 배치에서 6.9배, 큰 배치에서 2.4배 높였다. 검증 커널의 효과는 loop가 빨라질수록 커진다.

---

## 1. 문제 정의

- **대상**: exact token-wise chain speculative sampling (Leviathan et al.). 입력 candidate [B,K], draft logits [B,K,V], target logits [B,K+1,V]. 출력 [B,K+1] 토큰. temperature 1, 전체 vocab.
- **제약**: 결과 분포 = target 분포 (근사 금지). 같은 uniform을 쓰면 FP64 reference와 토큰 단위로 일치해야 한다.
- **범위 밖**: tree verification, approximate/typical acceptance, top-k/top-p, 엔진(vLLM) 통합, 학습.
- **두 층위**:
  - 커널 층위: 검증 단계 한 번의 GPU 시간
  - 시스템 층위: decoding step 한 번의 wall 시간과 tokens/s

---

## 2. 연구 질문

| RQ | 질문 | 층위 |
|---|---|---|
| **RQ1 (특성 분석)** | exact speculative decoding의 한 step에서 시간은 어디로 가는가? 검증 단계 안(softmax vs sampler)과 step 안(draft / target / 검증 / 갱신 / CPU 대기)으로 나눠 보면, B·K·V·모델 크기에 따라 어떻게 바뀌는가? | 커널 + 시스템 |
| **RQ2 (검증 커널)** | 정확성을 유지하면서 검증 단계를 얼마나 줄일 수 있는가? 어떤 설계(eager / lazy / 분할 lazy / logits 직접 처리 / one-hot)가 어떤 조건(B, K, 입력 분포, draft 종류)에서 이기며, 그 이유는 병렬도·DRAM 바이트 모델로 설명되는가? | 커널 |
| **RQ3 (커널 → 시스템)** | 커널 단위 이득 중 얼마가 step 시간으로 이어지는가? 이어지지 않는 몫을 막는 것은 무엇이며, speculative decoding 구조를 이용한 loop 최적화(step 전체 CUDA Graph, K 선택, cache rollback, fused draft sampling)로 얼마나 되찾는가? | 시스템 |
| **RQ4 (일반성)** | 결론이 입력(합성 vs 실제 logits), draft 방식(model / n-gram / greedy), 모델 크기(1.5B / 7B target), GPU(RTX 3090 / A6000 / PRO 6000)에 걸쳐 유지되는가? | 둘 다 |

---

## 3. 가설과 검증 가능한 예측

각 가설에 "무엇을 보면 기각되는지"를 함께 적는다. 상태: ✅ 지지(데이터 있음), ◐ 일부, ☐ 미검증.

| H | 가설 | 예측 (측정값) | 기각 조건 | 상태 |
|---|---|---|---|---|
| H1 | 검증 단계 시간의 대부분은 sampling이 아니라 확률 텐서 생성(softmax)이며, 그 비중은 B·K·V에 비례해 커진다 | softmax 비중이 B=1 60%대 → B=64 90% 이상 | 비중이 B와 무관하거나 50% 미만 | ✅ 64% → 96% (`results/overhead/b01/`) |
| H2 | 작은 B에서는 SM 병렬도가 병목이라 행을 여러 block으로 나누는 Split-Lazy가, 큰 B에서는 DRAM 바이트가 병목이라 softmax를 없앤 Logits-Fused가 이긴다 | 최적 전략이 B≈4–16 사이에서 S3 → S4로 바뀜 | 전 구간 한 전략이 우세 | ✅ S3 B=1 5.1배, S4 B=64 9.7배 (§5.7) |
| H3 | 합성 입력(uniform 섞기)은 실제 logits와 보정 토큰 위치 분포가 달라 lazy 계열 이득을 과대평가하고, logits-fused 이득을 과소평가한다 | S3 B=1 합성 > 실제, S4 합성 < 실제 | 차이가 측정 오차(CI) 안 | ✅ S3 9.2 vs 5.4–5.7, S4 3.5 vs 4.5 |
| H4 | draft가 결정적(n-gram)이면 one-hot 구조를 쓰는 경로가 dense 경로보다 크게 이기며, 이득은 큰 B에서 유지된다 | one-hot S3·S4 B=64에서 dense 대비 수 배 | 차이 < 1.2배 | ✅ dense 1.07 vs one-hot 7.7–8.0 |
| H5 | step 이득은 검증 비중(Amdahl)으로 상한이 정해지며, HF eager loop에서는 그 비중이 작다 | S4 step 단축 ≤ 기준선 검증 비중 | 단축 > 비중 | ✅ 비중 0.4–3.9%, 단축 0.3–3.5% (§5.8) |
| H6 | HF eager loop의 step 시간은 CPU launch에 묶여 있어, step 전체를 CUDA Graph로 만들면 작은 B에서 수 배 빨라지고 B가 커질수록 이득이 준다 | graph/dynamic 배율 B=1 ≥ 4, B=64 ≤ 2 | B=1 배율 < 2 | ✅ 1.5B 4.9 → 1.8, 7B 3.6 → 1.2–1.3 (§5.9) |
| H7 | loop가 빨라질수록 같은 검증 커널(S4)의 step 이득이 커진다 | S4/FlashInfer step 배율이 dynamic보다 graph에서 큼 | graph에서 같거나 작음 | ◐ 1.5B B=64 1.019 → 1.03 (작지만 방향 일치, CI 필요) |
| H8 | 버려지는 후보가 많아 고정 K=8보다 작은 K가 처리량이 높고, loop가 빨라질수록 최적 K는 더 작아진다 | tokens/s 최고 K가 dynamic ≥ graph | graph에서 최적 K가 커짐 | ◐ K=4 > K=8 (dynamic·graph 모두). K=2,3,6 미측정 |
| H9 | 거부된 칸을 되돌리면(rollback) attention·cache 바이트가 버려진 칸 비율만큼 줄어든다 | attention GPU 시간 감소율 ≈ 낭비 칸 비율(K=8에서 약 55%) × attention 비중 | 감소 < 예측의 절반 | ☐ |
| H10 | logits에서 바로 처리하면 FP32 확률 텐서가 없어 메모리 사용량도 준다 → 같은 GPU에서 더 큰 B·K를 돌릴 수 있다 | Softmax 기반 경로가 OOM인 조건에서 S4는 실행됨, peak 메모리 차이 ≈ q·p 텐서 크기 | peak 메모리 차이 없음 | ◐ 7B B=64 K=8에서 S4만 실행됨(§5.9). peak 메모리 직접 측정 필요 |

---

## 4. 실험 설계

### 4.1 독립 변수 (factor)

| 변수 | 수준 | 비고 |
|---|---|---|
| 검증 전략 | FlashInfer, vLLM(이식본), Wagner(B=1), S1 Fused-Eager, S2 Lazy, S3 Split-Lazy, S4 Logits-Fused, one-hot 경로, Greedy-Verify | 확률 입력 전략은 logits 입력 실험에서 FP32 softmax를 앞에 붙임 |
| loop 구성 | dynamic(HF DynamicCache) → static(StaticCache) → graph(step 전체 CUDA Graph) → + K 선택 → + rollback → + fused draft sampling | **누적 ladder**. 단계마다 직전 단계 대비 효과를 따로 보고 |
| B | 1, 4, 16, 64 | |
| K | 4, 8 (K 실험: 2, 3, 4, 6, 8) | |
| V | 32000(합성), 49152(SmolLM2), 151936(Qwen2.5) | |
| 입력 | 합성 λ=0.5 / 실제 Qwen logits / SD workload 12개(ShareGPT·HumanEval·GSM8K, T 1·0.6·0, model·n-gram draft) | |
| 모델 쌍 | 0.5B→1.5B(주), 0.5B→7B, 1.5B→7B, SmolLM2 135M→1.7B | 시스템 실험은 0.5B→1.5B, 0.5B→7B |
| attention 구현 | sdpa(주), eager, (flash_attention_2: 설치 권한 필요) | |
| GPU | RTX 3090(주), A6000, PRO 6000 | 시스템 실험은 3090만 |
| L2 상태 | cold(주), warm | 커널 실험만 |

### 4.2 종속 변수 (response)

| 층위 | 지표 | 측정 도구 |
|---|---|---|
| 커널 | 검증 한 번 GPU 시간(CUDA Graph replay, median) | `bench/percall.py`, `qwen_logits.py`, `spec_workloads.py` |
| 커널 | eager 호출 시간, host 제출 시간 | `bench/overhead.py` |
| 커널 | 자원(register, spill, occupancy), (예정) DRAM bytes·throughput | ptxas, (예정) ncu |
| 시스템 | step wall 시간, tokens/s(수락 길이 공통 적용 `tps_eq`), 평균 수락 길이 | `bench/decode_e2e.py`, `bench/decode_graph.py` |
| 시스템 | step 안 단계별 GPU kernel 시간, kernel 수, CPU 시간 | `bench/forward_profile.py` |
| 시스템 | (예정) peak GPU 메모리 | `torch.cuda.max_memory_allocated` |
| 정확성 | FP64 reference와 토큰 일치, 분포 TV 거리, loop logits = cache 없는 전체 forward | `tests/`, `check` 모드 |

### 4.3 통제와 반복
- 고정: torch 2.8.0+cu128, transformers 5.23.0, FlashInfer 0.7.2.post1, bf16, prompt 256토큰, 32 step(+warmup 4).
- 반복: 세션 5회, 세션 안 전략·loop 순서 무작위, 세션마다 다른 요청 묶음·seed. 커널은 seed가 다른 graph 8개 순환.
- 쌍 비교: 같은 세션의 기준선과 비율을 계산(paired). 다른 job·노드의 결과끼리는 배율을 만들지 않는다.
- 노드 위생: `GPU_GUARD`(GPU가 이미 2 GiB 넘게 쓰이고 있으면 중단), 문제 노드 제외(b07, b12, b24, b25, b30), 시작 시 GPU 상태 기록.
- 공정성: 모든 loop가 같은 draft 샘플러(Gumbel-max)와 같은 검증 함수를 쓴다.

### 4.4 정확성 프로토콜 (모든 실험의 전제)
1. 커널: 같은 uniform으로 FP64 reference와 토큰 대조(허용: FP32/FP64 CDF 경계 1 + 0.1%·B건), 분포 TV 검사(≥ 10만 샘플).
2. loop: fp32 모델로 일부 수락·전부 수락 step이 섞이게 12 step 실행 → 마지막 step logits를 cache 없는 전체 forward와 비교(KL < 1e-6).
3. loop 구성 간: 같은 seed에서 static과 graph가 같은 토큰열.
4. 새 샘플러(조기 종료, fused draft sampling): 분포 TV 검사 추가.

---

## 5. 실험 목록과 상태

| E | 목적 (RQ/H) | 설계 | 상태 | 데이터 |
|---|---|---|---|---|
| E1 | 검증 단계 시간 분해 (RQ1, H1) | 전략 × B × V, eager/graph/host/kernel 분해 | ✅ 3 GPU | `results/overhead/` |
| E2 | 커널 비교, 합성 입력 (RQ2, H2) | 전략 × B × K × V × L2, 세션 5 | ✅ 3 GPU | `results/percall/*_v2_*` |
| E3 | 실제 logits와 SD workload (RQ2·RQ4, H3·H4) | 전략 × B × K × workload 12개 | ✅ 3090 (실제 logits는 3 GPU) | `results/qwen_logits/`, `results/spec_workloads/` |
| E4 | step 단위 효과, HF loop (RQ3, H5) | 검증 전략 7개 × B × K × attention 2 × 모델 2 | ✅ | `results/decode_e2e/` |
| E5 | step 전체 CUDA Graph (RQ3, H6·H7) | loop 3종 × 전략 3 × B × K × 모델 2 | ✅ (7B B=64 K=8은 S4만) | `results/decode_graph/graph_v1_*` |
| E6 | K 선택 (RQ3, H8) | graph loop × K ∈ {2,3,4,6,8} × B × 전략 2, 이후 batch 조기 종료 τ ∈ {0.3,0.5,0.7} | ☐ | (예정) `graph_k_v1_`, `graph_es_v1_` |
| E7 | cache rollback (RQ3, H9) | graph(mask) vs graph(rollback + FlashInfer 요청별 길이 attention), profile 전후 비교 | ☐ | (예정) `graph_rb_v1_` |
| E8 | 메모리 (RQ2·RQ3, H10) | 전략 × B × K, peak 메모리와 최대 실행 가능 B | ☐ (OOM 관찰만) | (예정) |
| E9 | Roofline·바이트 모델 검증 (RQ2) | ncu DRAM bytes·throughput vs 분석 모델 예측 | ☐ | (예정) |
| E10 | ablation (RQ2) | `__expf`/`expf`, cache hint, 내부 Philox vs 외부 uniform, last-block vs 별도 커널 | ☐ | (예정) |
| E11 | fused draft sampling (RQ3) | PyTorch Gumbel-max vs 전용 커널 | ☐ (선택) | (예정) |

우선순위: E6 → E8 → E7 → E9 → E10 → E11. E8은 측정 코드 몇 줄로 H10을 확정할 수 있어 비용 대비 가치가 크다.

---

## 6. 분석 방법

- **배율과 신뢰구간**: 세션 단위 paired 비율의 median, bootstrap 95% CI(커널은 `bench/harness.paired_speedup`, 시스템은 세션 5개의 min–max를 함께 보고, 최종본은 bootstrap으로 통일).
- **효과의 분리**: loop ladder는 단계마다 "직전 단계 대비"와 "기존 대비 누적"을 둘 다 보고. 수락 길이 차이는 `tps_eq`(같은 조건의 평균 수락 길이 공통 적용)로 제거하고, 원값도 같이 둔다.
- **모델 대비 측정**:
  - 커널: 바이트·병렬도 모델(Fig 2)과 work-depth 모델(Fig 6)의 예측 vs 실측.
  - 시스템: Amdahl 예측 `step 단축 ≈ 검증 비중 × (1 − 1/커널 배율)` vs 실측. graph loop에서는 비중을 profile로 다시 잰다.
- **조건별 최적 전략 지도**: (B, K, draft 종류)별로 가장 빠른 검증 전략과 loop 구성 표 → "어떤 조건에서 무엇을 쓰라"는 실무 지침.
- **이상값 처리**: 노드 문제로 의심되는 값(예: 11/21 b01 7B sdpa wall 820–918 ms)은 다른 노드에서 다시 재서 확인한 뒤 원래 값을 보고서 부록에 기록하고 본문에서 제외.

---

## 7. 타당성 위협과 대응

| 종류 | 위협 | 대응 |
|---|---|---|
| 내부 | 노드 간섭(Slurm 밖 프로세스, GPU 장치 문제) | `GPU_GUARD`, 제외 노드, 같은 job 안 paired 비교, 이상값 재측정 |
| 내부 | profiler 오버헤드 | 시간 지표는 profiler 없이 CUDA event / wall. profiler는 분해(비율)에만 |
| 내부 | Blackwell event 해상도 약 2 µs | 커널 결과는 3090·A6000 기준으로 보고, PRO 6000은 보조 |
| 내부 | 난수 차이로 전략마다 수락 길이가 달라짐 | `tps_eq`, 세션 5회, 같은 seed 체계 |
| 구성 | HF loop는 실제 serving 엔진(vLLM)과 다름 | "HF 기반 loop"로 명시. graph loop를 엔진에 가까운 조건으로 제시하되 엔진 결과라고 주장하지 않음 |
| 구성 | static cache는 attention이 최대 길이를 읽어 불리 | E7(rollback)으로 분리 측정, static 결과를 별도 보고 |
| 구성 | E5의 OOM은 static decoder와 dynamic 실행을 같은 프로세스에서 해서 생긴 측정 환경 요인일 수 있음 | E8에서 전략별로 따로 실행해 peak 메모리 측정 |
| 외부 | GPU 한 종류(3090) 중심 | 커널은 3 GPU 결과 제시. 시스템 결론은 3090 한정이라고 명시 |
| 외부 | 모델 계열 하나(Qwen2.5), T=1 위주 | SmolLM2, T 0.6·0, n-gram draft로 일부 보완. 트리 검증·top-p는 범위 밖으로 명시 |
| 통계 | 세션 5회 | 핵심 비교(E5·E6 주요 조건)는 세션 10회로 늘려 CI 보고 |

---

## 8. 결과물 구성

### 8.1 주장할 기여
1. **특성 분석**: exact speculative decoding 검증 단계와 step의 시간 분해. "검증 시간의 대부분은 확률 텐서 생성"이고 "HF loop step은 CPU launch가 지배"함을 B·K·모델별로 정량화.
2. **검증 커널 설계 공간**: eager / lazy / 분할 lazy / logits 직접 처리 / one-hot의 조건별 승자와 그 이유(병렬도 vs 바이트), 실제 logits·여러 draft 방식에서의 검증.
3. **커널 → 시스템 연결**: 커널 이득이 step 이득으로 이어지는 조건(Amdahl)과, speculative decoding 구조를 이용한 loop 최적화로 누적 2.4–6.9배.
4. **실무 지침**: 조건별 권장 구성 표, 합성 입력 사용 시 주의점.

주장하지 않는 것: CUDA Graph·StaticCache·online softmax·multi-block 분할 자체의 새로움(이미 알려진 기법). 기여는 이들을 exact speculative 검증과 speculative decoding loop에 맞춰 설계·결합하고 효과를 분해해 보인 것.

### 8.2 그림과 표 (보고서·발표 공용)
| # | 내용 | 데이터 | 상태 |
|---|---|---|---|
| T1 | 검증 전략별 배율 (workload geomean, B별) | E3 | 표 있음 (§5.7) |
| F1 | 전략별 배율 vs B 곡선 | E3 | 그림 예정 |
| F2 | 검증 단계 분해 (softmax vs sampler, B별) | E1 | 그림 예정 |
| F3 | step 분해 누적 막대 (draft / target / 검증 / CPU 대기) | E4·E5 profile | 그림 예정 |
| T2 | loop ladder 누적 효과 (tokens/s) | E5·E6·E7 | 일부 (§5.9) |
| F4 | Amdahl 예측 vs 실측 (dynamic·graph) | E4·E5 | 예정 |
| F5 | K별 처리량 (dynamic vs graph) | E6 | 예정 |
| F6 | 합성 vs 실제 배율 | E2·E3 | 기존 Fig 4 (3090로 다시) |
| F7 | 메모리: 전략별 peak와 실행 가능 최대 B | E8 | 예정 |
| F8 | Roofline / 바이트 모델 vs 실측 | E9 | 예정 |
| T3 | 조건별 권장 구성 | 전체 | 예정 |

### 8.3 보고서 목차 (12/13)
1. 서론: speculative decoding, 검증 단계, 질문(RQ1–4), 기여
2. 배경: 알고리즘, 기존 구현(FlashInfer, vLLM, Wagner)의 구조
3. 특성 분석 (RQ1): E1, E4 profile
4. 검증 커널 설계 (RQ2): S1–S4, one-hot, Greedy-Verify, 분석 모델
5. 커널 평가 (RQ2·RQ4): E2, E3, E8, E9, E10
6. 커널에서 시스템으로 (RQ3): E4, E5, E6, E7 — Amdahl과 loop ladder
7. 논의: 조건별 지침, 한계(§7), 엔진 통합과 트리 검증으로의 확장
8. 결론
부록: 측정 방법 상세, 정확성 검사, 이상값 기록, 재현 명령

---

## 9. 일정 (발표 12/07, 보고서 12/13)

| 기간 | 할 일 | 산출물 |
|---|---|---|
| 11/30–12/01 | E6(K 선택, graph loop), E8(peak 메모리) | F5, F7, T2 갱신 |
| 12/01–12/03 | 그림 F1–F4, 발표 구성안 개편(1–4막 + loop ladder) | 발표 초안 |
| 12/03–12/05 | E7(rollback) 착수. 늦으면 보고서로 미룸 | T2 마지막 행 |
| 12/05–12/06 | 발표 리허설, 수치 최종 확인 | 발표 자료 |
| 12/07 | 발표 | |
| 12/08–12/12 | E9(Roofline), E10(ablation), 남은 E7·E11, 세션 10회 재측정(핵심 조건) | 보고서 §5–6 |
| 12/13 | 보고서·코드 제출 | |

발표 범위: RQ1–RQ3 + H1–H8. RQ4와 H9–H10은 확보된 만큼.
