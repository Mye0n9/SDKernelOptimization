# loop·forward 개선 실험 세부 설계 (확장안)

> **11/30: 이 문서는 확장안이다.** 반학기 범위에 맞춰 `design/plan/research_design.md`(가설 4개, job 3개)로 줄였다.
> 이번 범위에서 실행하는 것은 E6a(→ J1), E12(→ J2), E14 일부(→ J3)뿐이고, 나머지(E6b, E7, E8, E11, E13)는 향후 과제다.

> `design/plan/research_design.md` §5의 남은 실험(E6–E8, E11)과 새로 추가하는 E12–E14를 실험 단위로 자세히 정한다.
> 각 실험은 **여러 변형(variant)을 같은 job 안에서 비교**하도록 짠다. 기준 날짜 2026-11-30.
> 개선 항목 번호는 대화에서 정리한 두 목록을 따른다: A(forward 구조) ①–⑥, B(speculative decoding 구조) ①–⑥.

---

## 0. 모든 실험의 공통 규칙

### 0.1 기준 구성(base)
특별히 적지 않으면 아래 구성에서 **한 요소만 바꿔** 비교한다(one-factor-at-a-time).

| 항목 | 기준값 |
|---|---|
| loop | graph(step 전체 CUDA Graph, `bench/decode_graph.py`) |
| cache | StaticCache + 유효 칸 mask |
| 검증 | S4 Logits-Fused (비교용으로 Softmax + FlashInfer를 항상 같이 잼) |
| draft 샘플러 | Gumbel-max (PyTorch 연산) |
| attention | sdpa |
| 모델 | 0.5B → 1.5B (주), 0.5B → 7B (보조) |
| K | 4 (11/27 측정에서 최고) |
| B | 1, 4, 16, 64 |
| 입력 | ShareGPT 프롬프트 256토큰, T=1, 32 step + warmup 4 |
| 반복 | 세션 5회, 세션 안 변형 순서 무작위. 핵심 조건은 10회 |

### 0.2 공통 측정값
| 지표 | 정의 | 도구 |
|---|---|---|
| step_ms | step 한 번 wall 시간의 median | `decode_graph` |
| tps_eq | 같은 조건 모든 변형의 평균 수락 길이를 공통으로 쓴 tokens/s | `decode_graph report` |
| 단계별 GPU 시간 | draft / target / verify / update, kernel 종류별(GEMM, attention, cat/copy, 작은 연산, 샘플링) | `bench/forward_profile.py` (graph 모드 지원 추가 필요, §0.4) |
| peak_mem | `torch.cuda.max_memory_allocated()`, 실행 전에 reset | (추가 예정) |
| 수락 길이 | 평균, 전부 수락 비율 | 공통 |

### 0.3 공통 정확성 검사
| 검사 | 언제 | 통과 기준 |
|---|---|---|
| loop check (fp32, cache 없는 전체 forward와 logits 비교) | cache·attention·forward 입력을 바꾸는 모든 변형 | KL < 1e-6, argmax 일치 |
| 모드 일치 | graph 변형마다 | 같은 seed에서 graph와 static(같은 코드, graph 없이)의 토큰열이 같음 |
| 분포 검사 | 샘플러나 정지 규칙을 바꾸는 변형 | 고정 logits에서 10만 회 이상, target 분포와 TV 거리가 기존 테스트 허용 오차 이내 |
| 커널 테스트 | 새 CUDA 커널 | `pytest tests/` 통과 + 새 커널 단위 테스트 |

### 0.4 먼저 해 둘 공통 작업 (모든 실험이 씀)
1. `decode_graph.py`에 **변형 선택 옵션** 구조: `--variant` 이름으로 cache·attention·샘플러·정지 규칙을 조합.
2. **peak 메모리 기록**: 실행마다 `reset_peak_memory_stats()` → 측정 → `max_memory_allocated()`를 jsonl에 기록.
3. **graph 모드 profile**: `forward_profile.py`가 graph replay도 분해할 수 있게. graph 안에서는 단계 구분 annotation이 안 되므로, 같은 코드를 static(graph 없이)으로 돌려 kernel 분해를 얻고 graph는 총 시간만 비교한다.
4. 결과 파일: `results/decode_graph/<host>/<tag>runs.jsonl`, 요약 `<tag>summary.csv`. tag는 실험마다 아래 표의 값.

---

## E6. K 선택과 조기 종료 (B①)

**질문**: 고정 K는 몇이 최적이고, draft가 자신 없을 때 멈추면 더 빨라지는가?
**가설 H8**: 버려지는 후보가 많아 작은 K가 유리하고, loop가 빨라질수록 최적 K는 작아진다.

### E6a. 고정 K 비교
| 변형 | 설명 |
|---|---|
| K1, K2, K3, K4, K6, K8 | K만 바꿈 |

- 조건: graph와 dynamic 두 loop 모두(최적 K가 loop에 따라 달라지는지 보려면 둘 다 필요). 검증 S4, Softmax + FlashInfer.
- 측정: tps_eq, step_ms, 평균 수락 길이, 검증 비중.
- 분석: B별 최고 K. "수락 기대 길이 / step 시간" 모델(수락률 α에서 기대 길이 (1−α^(K+1))/(1−α))로 최적 K를 예측하고 실측과 비교.
- 성공 기준: B별 최적 K 결정, 모델 예측과 ±1 이내.
- 비용: graph는 조건당 약 1분, dynamic은 약 5–10분. 1.5B만 약 1.5시간, 7B 포함 약 3시간.
- tag: `graph_k_v1_`

### E6b. batch 단위 조기 종료
draft가 다음 후보를 낼 때 확신(최대 확률 또는 entropy)이 낮으면 그 step은 거기서 멈춘다. 멈춤 판단은 draft 정보만 써서 **결과 분포는 그대로 정확**하다.

| 변형 | 정지 규칙 | graph 구현 방식 |
|---|---|---|
| ES0 | 없음 (고정 Kmax) | graph 1개 |
| ES-max-τ | batch 안 모든 요청의 draft 최대 확률 < τ이면 정지. τ ∈ {0.3, 0.5, 0.7, 0.9} | 아래 G1/G2 |
| ES-ent-τ | batch 평균 entropy > τ이면 정지. τ ∈ {1, 2, 3} nats | 아래 G1/G2 |
| ES-row | 요청별로 정지(정지한 요청은 이후 후보를 버림). batch 시간은 줄지 않지만 수락률·검증 비용 비교용 | graph 1개 |

graph로 만드는 방식(조기 종료는 분기가 있어 graph 안에 넣을 수 없음):
| 방식 | 설명 | 비용 |
|---|---|---|
| G1 | draft 1토큰 forward를 graph 조각으로 잘라 두고, 조각마다 정지 여부를 CPU로 읽어(동기화 1회) 다음 조각을 실행할지 결정. target·검증·갱신은 K별 graph | 조각마다 동기화 약 수십 µs |
| G2 | K별 step graph를 미리 모두 잡아 두고, step 시작 전에 "이전 step 기준 예상 K"로 고름(정지 판단을 한 step 늦게 반영) | 동기화 step당 1회 |
| G0 | 비교용: 같은 규칙을 dynamic loop에서 실행 | – |

- 정확성: 분포 검사(정지 규칙이 들어간 상태에서 target 분포와 같아야 함), loop check.
- 측정: tps_eq, 평균 실제 K, 동기화 횟수와 시간.
- 성공 기준: E6a 최적 고정 K보다 tps_eq 5% 이상 높음.
- 의존: E6a(최적 고정 K를 기준으로 삼음).
- tag: `graph_es_v1_`

---

## E7. 거부된 칸 되돌리기(rollback)와 attention (B②, B④, A③, A⑥)

**질문**: cache에 남는 거부된 칸(K=8에서 55%, K=4에서 38%)을 없애면 attention·cache 비용이 얼마나 줄어드는가? KV head 복사(`repeat_kv`)의 원인은 정말 2토큰 이상 forward인가?
**가설 H9**: attention GPU 시간 감소율 ≈ 버려진 칸 비율 × (attention 중 KV 읽기 비중).

### E7a. 원인 확인 (작고 싸게, 먼저)
| 변형 | 바꾸는 것 | 확인하려는 것 |
|---|---|---|
| R0 | 기준(static mask, draft 첫 forward 2토큰) | – |
| R0-split | draft 첫 forward [pend, cur]를 1토큰 forward 2번으로 나눔 | 2토큰 forward가 `repeat_kv` 복사를 부르는지 (복사 kernel이 사라지면 확정) |
| R0-gqa | `TRANSFORMERS_SDPA_FORCE_GQA=1`로 GQA 경로 강제 | mask가 있어도 GQA 경로가 쓰일 때 attention kernel·시간 변화 |
| R0-tightM | StaticCache 최대 길이를 실제 필요한 만큼으로 줄임(예: 640 → 실제 최대 길이 + 64) | attention이 최대 길이를 다 읽는 비용 |

- 측정: `forward_profile` 분해(특히 direct_copy, attention, cat), step_ms.
- 비용: 약 30분 (1.5B, B=1·64, K=4·8).
- tag: `graph_rb0_v1_`

### E7b. rollback 구현 비교
요청마다 "다음에 쓸 칸"을 따로 두고, 다음 step이 거부된 칸 위에 덮어쓴다. cache 길이가 요청마다 달라진다.

| 변형 | cache | attention | draft 첫 forward |
|---|---|---|---|
| R0 | StaticCache + mask (기준) | sdpa (mask) | 2토큰 |
| R1 | 요청별 쓰기 위치 cache(직접 구현, `index_put`) + 요청별 길이 mask | sdpa (mask, 길이가 짧아진 만큼만) | 2토큰 |
| R2 | R1 | FlashInfer batch decode(1토큰) / batch prefill-append(2토큰·K+1토큰), 요청별 길이 | 2토큰 |
| R3 | R1 | R2 | 전부 수락 시 d_K를 1토큰 forward로 처리 → 첫 forward도 1토큰 (B④) |

- 구현 메모: HF attention을 `AttentionInterface`로 바꿔 끼워 FlashInfer를 호출. 요청별 길이는 GPU 텐서로 넘겨 graph를 유지. FlashInfer는 이미 설치되어 있음(flash-attn 불필요).
- 정확성: loop check(fp32. FlashInfer가 fp32를 지원하지 않으면 bf16 check + R1과 토큰열 비교).
- 측정: step_ms, attention GPU 시간, cat/copy 시간, peak_mem, 평균 cache 길이(실제 vs 최대).
- 성공 기준: attention + cache GPU 시간 30% 이상 감소(R0 대비, K=8, B=64), step_ms 감소.
- 의존: E7a(원인 확인), §0.4.
- 비용: 구현 2–3일, 측정 약 2시간.
- tag: `graph_rb_v1_`

---

## E8. 메모리 (H10)

**질문**: logits를 바로 처리하는 S4는 FP32 확률 텐서가 없어 메모리를 얼마나 아끼고, 같은 GPU에서 B를 얼마나 더 키울 수 있는가?
(11/27 관찰: 7B·B=64·K=8에서 S4만 실행되고 Softmax 기반 두 전략은 OOM. 단, graph용 cache를 잡은 채 dynamic도 돌린 환경이었음)

| 변형 | 설명 |
|---|---|
| M-FI | Softmax + FlashInfer |
| M-S3 | Softmax + S3 |
| M-S4 | S4 |
| M-S4-onehot | S4 one-hot (n-gram draft, E12와 함께) |

- 조건: **변형마다 별도 프로세스**(다른 측정과 메모리를 섞지 않음), loop는 graph와 dynamic 각각. B ∈ {16, 32, 48, 64, 96, 128}, K ∈ {4, 8}, 1.5B·7B.
- 측정: peak_mem(prefill 제외, step만 / 전체 두 가지), OOM 여부, 실행 가능한 최대 B, 그때의 tokens/s.
- 분석: peak 차이를 이론값(q [B,K,V]·p [B,K+1,V] FP32 + softmax 임시)과 비교.
- 성공 기준: S4의 최대 실행 가능 B가 Softmax 기반보다 큼, peak 차이 ≈ 이론값 ±20%.
- 비용: B 탐색이라 조건당 짧음. 약 1.5시간.
- tag: `graph_mem_v1_`

---

## E11. draft 샘플링 fused kernel (A⑤, B⑤)

**질문**: draft 토큰을 logits에서 바로 뽑으면 얼마나 줄고, loop 전체에서 FP32 확률 텐서를 0개로 만들 수 있는가?

| 변형 | 샘플링 | draft logits 저장 |
|---|---|---|
| D0 | `torch.multinomial(softmax(logits.float()))` (기존 dynamic) | 복사 |
| D1 | Gumbel-max, PyTorch 연산 3개(exponential_, log, argmax) (현재 기준) | 복사 |
| D2 | Gumbel-max 전용 CUDA 커널: bf16 logits 한 번 읽기, 커널 안 Philox, block 단위 argmax | 복사 |
| D3 | D2 + LM head 출력을 `d_logits[:, k]` 버퍼에 바로 쓰기(복사 제거) | 직접 |

- 정확성: 커널 단위 분포 검사(고정 logits, 10만 회, TV), loop check.
- 측정: 커널 단위(draft 샘플링 한 번 시간, B × V), step 단위(draft 단계 GPU 시간, step_ms).
- 성공 기준: B=64에서 draft 샘플링 GPU 시간 2.4 ms → 0.5 ms 미만, step 2% 이상 감소.
- 비용: 커널 구현 1–2일, 측정 30분.
- tag: `graph_fs_v1_`

---

## E12. n-gram draft의 실제 decoding loop (새로 추가)

**질문**: draft 모델 forward가 없으면 검증 비중이 커져 S4 효과가 얼마나 커지는가? (예상: B=64에서 step 약 7% 감소, 지금 model draft는 3%)

| 변형 | draft | 검증 |
|---|---|---|
| N-FI | n-gram(prompt lookup, n ∈ {2, 3}, GPU에서 마지막 n토큰을 문맥과 비교) | Softmax + FlashInfer(one-hot q를 만들어 넘김) |
| N-S3 | 같음 | S3 one-hot |
| N-S4 | 같음 | S4 one-hot |
| N-greedy | 같음, T=0 | Greedy-Verify vs vLLM greedy |

- 구현 메모: n-gram 탐색을 GPU 텐서 연산(`unfold` + 비교 + 마지막 일치 위치)으로 고정 크기로 해서 graph 유지. 일치가 없으면 후보를 임의 토큰으로 채우고 수락률로 반영.
- 데이터: ShareGPT 외에 HumanEval·GSM8K(반복이 많아 n-gram 수락률이 높음).
- 측정: step_ms, 검증 비중, S4/FlashInfer step 배율, 수락 길이.
- 성공 기준: S4 step 단축이 model draft보다 2배 이상 큼.
- 비용: 구현 1일, 측정 1시간.
- tag: `graph_ng_v1_`

---

## E13. 작은 연산 합치기 (A④, 선택)

speculative decoding 전용은 아니지만 B=1에서 GPU의 약 27%라 효과가 큼.

| 변형 | 설명 |
|---|---|
| F0 | 없음 |
| F1 | decoder layer에 `torch.compile(mode="default")`(graph는 우리가 직접 잡으므로 cudagraph 모드는 끔) |
| F2 | RMSNorm + 잔차 더하기, SwiGLU를 Triton fused kernel로 교체(module patch) |

- 측정: 작은 연산 GPU 시간(profile), step_ms. compile 시간은 따로 기록.
- 성공 기준: B=1 GPU 시간 15% 이상 감소.
- tag: `graph_fuse_v1_`

---

## E14. 누적 ladder (최종 표)

위 실험에서 각 항목의 최선 변형을 정한 뒤, 같은 job에서 한 단계씩 쌓아 잰다.

| 단계 | 구성 |
|---|---|
| L0 | 기존 HF loop, K=8, Softmax + FlashInfer |
| L1 | + S4 |
| L2 | + step CUDA Graph (③) |
| L3 | + 최적 K (E6a) / 조기 종료 (E6b) |
| L4 | + rollback, FlashInfer attention (E7) |
| L5 | + fused draft 샘플링 (E11) |
| L6 | + 작은 연산 합치기 (E13, 했을 때만) |

- 측정: 단계별 step_ms, tps_eq, 검증 비중(그 단계에서 S4를 FlashInfer로 바꿨을 때의 차이도 같이), peak_mem.
- 반복: 세션 10회, bootstrap 95% CI.
- 결과: 보고서 T2, 발표의 마지막 결과 슬라이드.
- tag: `ladder_v1_`

---

## 1. 실행 순서와 job 묶음

GPU 대기가 길어서(11/27 기준 하루) 짧은 실험을 한 job에 묶는다.

| job | 포함 | 예상 GPU 시간 | 선행 조건 |
|---|---|---|---|
| J1 | §0.4 공통 작업 확인(smoke) + E7a + E8 | 약 2시간 | 공통 작업 코드 |
| J2 | E6a (graph·dynamic, 1.5B·7B) | 약 3시간 | – |
| J3 | E12 | 약 1시간 | n-gram 구현 |
| J4 | E6b | 약 1.5시간 | E6a 결과 |
| J5 | E7b | 약 2시간 | rollback 구현, E7a 결과 |
| J6 | E11 (+ E13 선택) | 약 1시간 | 커널 구현 |
| J7 | E14 ladder | 약 2시간 | 위 전부 |

발표(12/07) 전 목표: J1, J2, J3, (J4). 나머지는 보고서(12/13) 전.

## 2. 결과를 읽는 방법
- 각 실험은 **기준(base) 대비 배율**과 **조건별 최선 변형**을 표로 낸다.
- 변형 사이 차이가 세션 간 흔들림(min–max)보다 작으면 "차이 없음"으로 보고한다.
- 효과의 원인은 profile 분해(어떤 kernel 종류가 줄었는지)로 같이 제시한다.
