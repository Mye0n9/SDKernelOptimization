# P2 설계: 병목의 크기와 개선 상한

**작성일:** 2026-11-03  
**연결 문서:** `pre_analysis.md` §4, `p1_baseline_paths.md`  
**상태:** 실행 전 설계. 아래의 판단 기준은 측정 전에 고정한다.

## 0. 연구 질문 (P1 이후 수정본)

> 동일한 최적화 수준에서 **eager**(병렬성↑, 작업량 ×K), **lazy**(작업량↓, 요청당 block 1개), 그리고 둘을 절충한 **multi-block lazy**(작업량↓, 거부 행 하나를 여러 block이 처리)의 성능이 B·K·V와 수락 패턴에 따라 어떻게 달라지며, 그 전환점은 메모리 대역폭과 SM 사용률로 설명되는가?

P1 근거: B=1, K=4, V=131072에서 vLLM eager의 보정 kernel(4행, 4 block)이 55 μs, FlashInfer lazy(1행, 1 block)가 57 μs였다(profiler on). 작업량이 4배인데 시간이 같다. 즉 작은 B에서는 작업량보다 **병렬성**이 시간을 정한다는 가설이 나온다.

**선행 사례:** FlashInfer의 radix top-k(`include/flashinfer/topk.cuh`)는 이미 한 행을 여러 CTA가 group barrier로 처리한다. 따라서 multi-block 기법 자체의 새로움은 주장하지 않는다. 기여는 이 기법을 chain speculative sampling의 lazy 경로에 적용했을 때의 **성능 전환 조건 분석**이다.

## 1. P2가 답할 질문

| ID | 질문 | 왜 필요한가 |
|---|---|---|
| Q1 | 실제 speculative decoding 한 iteration에서 sampler가 차지하는 비율 f는? | 전체 가속을 주장할 수 있는지, sampler 수준 연구로 범위를 좁힐지 결정 (pre_analysis §9 6행) |
| Q2 | 기존 eager(vLLM)와 lazy(FlashInfer)의 시간이 B·K·V·수락 패턴에 따라 어떻게 변하고, 교차점이 있는가? | 연구 질문의 출발점. 단, 구현 품질 차이가 섞여 있다(§6-W2) |
| Q3 | 작은 B에서 lazy가 하드웨어 한계보다 얼마나 느린가 (개선 상한)? | multi-block lazy를 P4에서 구현할 가치가 있는지 판단 |
| Q4 | eager 비용 중 보정 계산과 난수 생성은 각각 얼마인가? | 공정한 비교를 위한 비용 분해 (pre_analysis §6) |

## 2. 실험 구성

### P2-a: 실제 decoding iteration의 단계별 시간 (Q1)

- **모델:** draft Qwen2.5-0.5B, target Qwen2.5-1.5B (로컬 캐시, bf16 가중치, logits는 FP32로 변환). 시작 시 두 모델의 `vocab_size`, LM head 행 수, tokenizer 크기가 같은지 assert한다.
- **루프:** `scripts/spec_decode_loop.py`에 HF `generate`를 쓰지 않는 최소 루프를 직접 작성한다. KV cache를 쓰고, 거부 시 cache를 잘라낸다.
- **설정:** temperature=1, top-k/top-p 없음, K∈{2,4,8}, B=1, prompt 20개(로컬 캐시의 ShareGPT_Vicuna), prompt당 새 토큰 128개, seed 고정.
- **단계 구분 (CUDA events + NVTX):**
  1. draft K step (forward + softmax + 후보 샘플링)
  2. target forward (K+1 토큰)
  3. 정규화: target/draft logits → 확률 (측정 단위 B의 추가분)
  4. sampler (단위 A): FlashInfer, vLLM 이식본, reference를 번갈아 사용
  5. 결과 반영과 KV cache crop
- **산출:** iteration wall time(동기화 포함)과 단계별 시간. `f_A = sampler / wall`, `f_B = (정규화 + sampler) / wall`. 수락 길이 분포도 기록한다.
- **B>1:** HF로 요청별 수락 길이가 다른 batch를 돌리려면 cache 관리가 복잡하다. 그래서 target forward(B×(K+1) 토큰)와 sampler를 각각 측정해 합성한 **추정 f**로 보고하고, 실측이 아님을 표시한다.
- **부산물:** prompt 5개분의 실제 p/q와 후보를 `results/p2/real_pq/`에 저장해 P2-b에서 재실행한다(P6의 일부, git 제외).

### P2-b: sampler 단독 측정 grid (Q2, Q4)

- **도구:** `bench/harness.run_paired`. 세션 5회, 세션 안에서 전략 순서 무작위, 측정 블록 하나가 약 2 ms 이상이 되도록 iters 고정. 입력 묶음 4개(seed 다름)를 순환한다.
- **Grid:** B∈{1,2,4,8,16,32,64}, K∈{2,4,8}, V∈{32768, 131072, 151936(Qwen 실제 V)}, λ∈{0.2, 0.5, 0.8}. 총 189 조건.
- **전략과 구성 요소:**

| 이름 | 측정 범위 |
|---|---|
| `flashinfer` | 전체 API (RNG는 kernel 내부 Philox) |
| `vllm_full` | 이식본 전체: bonus 노이즈·argmax, uniform, 보정 노이즈, 보정 kernel, 수락 kernel |
| `vllm_recovered` | 보정 kernel만 (노이즈는 미리 생성, 진단용) |
| `vllm_rng` | 노이즈 생성과 reciprocal, bonus argmax만 (진단용) |

- **함께 기록할 것:** reference로 같은 입력의 실제 수락 길이 평균과 분포, 전부 수락 비율(bonus 경로). λ는 수락률이 아니므로 수락 지표는 실측값으로 쓴다.
- **유효 대역폭:** 아래 byte 모델로 `bytes / time`을 계산한다.
  - eager 보정: `2·B·K·V·4`
  - lazy: 요청당 첫 pass `(2 또는 bonus면 1)·V·4`, 둘째 pass는 같은 양 이하(조기 종료)
  - L2(6 MiB)에 들어가는 작은 B에서는 둘째 pass가 L2에서 읽힐 수 있다. 그래서 DRAM 기준으로는 1-pass와 2-pass 두 값을 범위로 보고한다.
- **실제 분포 재실행:** P2-a에서 저장한 p/q로 같은 측정을 반복해 합성 입력의 경향이 유지되는지 확인한다.

### P2-c: 하드웨어 한계 probe (Q3)

multi-block lazy를 구현하기 전에, 거부 행 하나를 여러 block이 읽을 때 **얼마나 빨라질 수 있는지의 상한**을 잰다.

- **probe kernel** `csrc/probe/row_residual_sum.cu`: B개 요청의 (p행, q행)에 대해 `Σ max(p−q, 0)`을 계산한다. grid는 `[B, G]`, 블록당 V/G 구간, vectorized load, 2단계 reduction(블록 부분합 → 2번째 kernel 또는 atomic)이다.
- **sweep:** G∈{1,2,4,8,16,32,64}, 위 B·V grid. `T_probe(B,V) = min_G`. G=1은 FlashInfer의 첫 pass 구조와 같다.
- **개선 상한 지표:**
  - `H_2pass = T_flashinfer / (2 · T_probe)`: 두 pass를 모두 다시 읽는다고 보는 보수적 상한
  - `H_1pass = T_flashinfer / T_probe`: 둘째 pass가 L2에 맞는 경우의 낙관적 상한
  - probe는 샘플링 scan과 block 간 조정 비용을 뺀 값이다. 실제 multi-block lazy는 이 상한보다 느리다.
- **eager 이상치:** 같은 probe로 B·K행, G=1을 재면 "eager를 잘 짰을 때"의 보정 계산 시간도 얻는다(Q2 보조).

### P2-d: ncu 지표 (권한 확보 시)

FlashInfer B∈{1,4,16,64}, vLLM 보정 kernel, probe G=1/최적 G에 대해 DRAM throughput, SM throughput, achieved occupancy, 활성 block 수, warp stall 상위 사유를 수집한다. 권한이 없으면 P2-c의 B·G sweep 곡선이 간접 증거가 된다. 이때 "SM 사용률로 설명"이라는 표현은 쓰지 않고 "병렬도 sweep으로 설명"이라고 쓴다.

## 3. 판단 기준 (측정 전 고정)

| ID | 조건 | 결정 |
|---|---|---|
| R1 | B=1 실측 `f_B` < 2% (모든 K) | 전체 decoding 가속은 주장하지 않는다. sampler 수준 연구로 명시한다. 진행은 계속. |
| R2 | 작은 B(≤4)에서 `H_2pass` ≥ 1.5, 인접한 V 2개 이상, paired CI 하한 기준 | P4에서 multi-block lazy를 구현한다. |
| R3 | 모든 조건에서 `H_1pass` < 1.2 | multi-block lazy를 포기한다. eager/lazy 전환 분석(동일 최적화 수준 구현, P4)만 남긴다. |
| R4 | R2와 R3 사이 | 이득 구간이 좁다. P4에서 최소 구현 1회로 실제 이득을 확인한 뒤 결정한다. |
| R5 | `vllm_recovered` < `flashinfer`인 (B,K,V)가 존재 | 기존 구현 사이에 eager 우위 구간이 있음을 기록한다. 원인이 병렬성인지 구현 차이인지 P2-c의 eager 이상치로 구분한다. |

수치 기준(2%, 1.5, 1.2)은 과제 일정과 장비 변동을 고려한 **내부 기준**이며, 보고서에도 그렇게 적는다.

## 4. 산출물

| 파일 | 내용 |
|---|---|
| `scripts/spec_decode_loop.py` | P2-a 루프와 단계 계측 |
| `bench/p2_sampler_grid.py` | P2-b grid 측정 |
| `csrc/probe/row_residual_sum.cu`, `bench/p2_probe.py` | P2-c |
| `bench/p2.sbatch` | 위 실행 (CPU 2개, GPU 1개) |
| `results/p2/<host>/f_iteration.csv` | 단계별 시간, f_A, f_B, 수락 길이 |
| `results/p2/<host>/sampler_grid.jsonl` | 원시 세션 기록 |
| `results/p2/<host>/probe.csv` | T_probe(B,V,G) |
| `results/p2/figs/` | B별 시간 곡선(V·K별), H 곡선, 유효 대역폭 |
| `design/pre_analysis/p2_results.md` | 결과, R1–R5 판정, 한계 |

## 5. 일정

| 날짜 | 작업 |
|---|---|
| 11/03 | P2-b, P2-c 구현과 n02 실행 |
| 11/04 | P2-a 구현과 실행, real p/q 재실행, `p2_results.md`와 R1–R5 판정 |

pre_analysis §10의 11/04 P2 일정과 같다. 시간이 부족하면 P2-b의 λ를 0.5 하나로 줄이고 B를 {1,4,16,64}로 줄인다.

## 6. 알려진 약점과 대응

| ID | 약점 | 대응 |
|---|---|---|
| W1 | HF eager 루프의 forward는 최적화된 엔진(CUDA Graph, fused kernel)보다 느리다. 그래서 f가 실제 serving보다 **작게** 나올 가능성이 크다. | f를 "이 루프에서의 값"으로만 보고한다. target forward 시간을 줄였을 때 f가 어떻게 변하는지 민감도 표를 함께 제시한다(예: forward ×0.5, ×0.25). |
| W2 | FlashInfer(CUDA, 수작업 튜닝) 대 vLLM(Triton, Exp 노이즈)은 eager/lazy 차이에 **구현 품질과 RNG 방식 차이가 섞인다.** | P2-b는 기존 구현의 현황 측정으로만 쓴다. eager/lazy 결론은 동일 최적화 수준의 자체 구현(P4)에서 낸다. P2-c의 probe가 양쪽에 같은 기준선을 준다. |
| W3 | ncu 권한이 없으면 병렬성 부족을 직접 보이지 못한다. | G sweep 곡선(같은 bytes에서 G만 바꿨을 때의 시간 변화)을 간접 증거로 쓴다. 관리자에게 권한을 요청한다. |
| W4 | probe 상한은 샘플링 scan과 block 간 조정 비용(추가 launch 또는 grid 동기화, 수 μs)을 뺀 값이다. 50 μs 규모에서는 무시할 수 없다. | 상한으로만 쓰고, R4에서 최소 구현으로 확인한다. 2단계 reduction의 launch 비용을 probe 결과에 포함해 일부 반영한다. |
| W5 | 합성 분포(Gaussian logits의 softmax)는 실제 LLM 분포보다 평탄하다. 수락률, bonus 비율, FlashInfer 둘째 pass의 조기 종료 위치가 달라진다. | P2-a의 real p/q로 재실행한다. 합성 grid는 경향 확인용으로 둔다. |
| W6 | B>1의 f는 합성 추정이다. | 추정임을 표시한다. B=1만 실측으로 인용한다. |
| W7 | A6000 한 종류뿐이다. Blackwell(n03)은 SM 수와 대역폭이 달라 전환점이 이동한다. | n03이 비면 P2-b·P2-c 일부를 재실행한다. 결론은 장비 의존으로 쓴다. |
| W8 | 기법(multi-block per row)의 선행 사례가 FlashInfer top-k에 있다. | §0에서 밝혔다. 기여를 분석으로 한정한다. |

## 7. 빌더 재량 (내가 정한 것)

- 모델 쌍 Qwen2.5-0.5B→1.5B: 로컬 캐시에 있고, V가 같고, A6000에 둘 다 올라간다.
- prompt 출처 ShareGPT_Vicuna, 20개, 새 토큰 128개
- 측정 블록 길이 약 2 ms, 입력 묶음 4개 순환
- probe의 2단계 reduction 방식(2번째 kernel)과 G 범위
- 그림 형식은 `research-plot` 스타일을 따른다.
