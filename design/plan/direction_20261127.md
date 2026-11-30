# 프로젝트 방향 수정 (2026-11-27)

> 요약: 검증 커널(S1–S4)은 커널 단위로 최대 약 10배 빨라졌지만, decoding step 전체에서는 B=64에서도 수 %만 줄었다.
> 그래서 범위를 **"검증 커널 최적화"에서 "speculative decoding loop 전체 최적화(검증 커널 + forward·loop 엔지니어링)"로 넓힌다.**
> 검증 커널은 핵심 기여로 그대로 두고, draft/target forward와 loop 구조의 낭비를 speculative decoding 구조에 맞춰 줄인다.
> 이 문서는 무엇을 바꾸는지(§3), 무엇을 어떤 기준으로 테스트하는지(§4)를 남긴다. 진행 상황은 PROGRESS.md §0·§6에 반영한다.

---

## 1. 왜 바꾸나: 오늘 확인한 사실

모든 수치는 RTX 3090, Qwen2.5 0.5B→1.5B, K=8, sdpa. HF transformers 실제 SD loop(`bench/decode_e2e.py`).

### 1.1 커널은 빨라졌는데 step은 거의 그대로
| | B=1 | B=64 | 출처 |
|---|---|---|---|
| 검증 커널 배율 (S4 vs Softmax + FlashInfer, 실제 workload geomean) | 4.4배 | 9.7배 | PROGRESS §5.7 |
| step 시간 단축 (S4, GPU kernel 기준) | 0.3% | 3.5% | `results/decode_e2e/e2e_v1_summary.csv` |
| step 시간 단축 (S1 / S2, GPU kernel 기준) | +0.05% / +0.06% | −0.4% / +0.02% | `results/decode_e2e/e2e_v1_s12_summary.csv` |

### 1.2 원인 세 가지
1. **S1–S3는 검증 단계의 일부(sampler)만 바꾼다.** 검증 단계 시간의 64%(B=1)–96%(B=64)가 앞의 softmax다(`results/overhead/b01/breakdown.csv`). softmax까지 없애는 S4만 step에 효과가 있다.
2. **검증 단계가 step의 작은 조각이다(Amdahl).** step GPU 시간 중 검증 비중은 B=1 0.4%, B=64 3.9%. 나머지는 draft(K=8번 순차 forward, B=1에서 80%)와 target forward다.
3. **HF eager loop는 CPU에 묶여 GPU가 대부분 쉰다.** B=1에서 wall 약 235 ms 중 GPU 계산 45 ms. step당 kernel 약 11,000개를 CPU가 하나씩 launch한다.

### 1.3 forward 안의 낭비 (`bench/forward_profile.py`, `results/forward_profile/b09_0.5b-1.5b_K8.txt`)
| 낭비 | B=1 | B=64 | 원인 |
|---|---|---|---|
| CPU launch 대기 | wall의 약 80% | wall의 약 55% | kernel을 하나씩 launch (draft forward 1회 약 1,200개) |
| KV cache 통째 복사 (`aten::cat`) | 2.5 ms | 9.8 ms | HF `DynamicCache`가 토큰을 붙일 때마다 cache 전체를 새로 복사 |
| KV head 6–7배 복사 (`repeat_kv`, 추정) | 작음 | 10.2 ms | mask가 있고 질의가 2토큰 이상이면 HF sdpa가 GQA head를 복사. 우리 loop는 draft 첫 forward 2토큰, target K+1토큰 |
| 작은 연산 따로 실행 (mul·add·RMSNorm·SiLU) | GPU의 약 27% | 약 15% | 연산마다 kernel 1개 |
| draft 샘플링 (FP32 변환 + softmax + multinomial) | 작음 | 약 2.4 ms + 복사 | logits에서 바로 뽑지 않음 |
| 버려지는 draft 후보 | K=8에서 61% (K=4에서 48%) | 같음 | 평균 수락 2.8–2.9개 |
| cache에 남는 거부된 칸 | K=8에서 55% | 같음 | mask로 가리기만 하고 되돌리지 않음 |
| 이론 최소와의 차이 | GPU 45 ms vs 약 12 ms | GPU 119 ms vs 약 15 ms 이상 | 위 항목들의 합 |

참고: K=4가 K=8보다 GPU 기준 처리량이 1.2–1.4배 높다(모든 B, 1.5B·7B).

---

## 2. 무엇을 바꾸나: 범위와 원칙

| | 이전 (제안서) | 이후 |
|---|---|---|
| 최적화 대상 | 검증 단계(logits → tokens) 커널 | 검증 커널 + **speculative decoding loop 전체**(draft·target forward, cache, step 구조) |
| 핵심 지표 | 검증 커널 시간(CUDA Graph), 기준선 대비 배율 | 위 지표 + **step 시간(wall), tokens/s, step 안의 검증 비중** |
| 기여의 성격 | 새 커널(S1–S4) | 새 커널 + speculative decoding 구조를 이용한 엔지니어링 |
| 실행 환경 | 커널 단독 측정 | HF transformers 기반 직접 작성 loop. vLLM 엔진 통합은 하지 않음(시간) |

원칙:
- **검증 커널(S1–S4)은 그대로 핵심 결과다.** 바꾸는 것은 "그 효과가 step에서 보이도록 주변을 고치는 일"과 "speculative decoding이라서 생기는 낭비를 줄이는 일"이다.
- **범용 기법(CUDA Graph, StaticCache) 자체를 기여로 주장하지 않는다.** 주장은 "speculative decoding step 전체(draft K회 + target + 검증 + 갱신)를 한 graph로 만들 수 있게 loop를 설계했다"와 "speculative decoding 고유의 낭비(버려지는 후보, 거부된 cache 칸, 전부 수락 시 구멍)를 줄였다"이다.
- **정확성(결과 분포 = target 분포)은 모든 변경에서 유지한다.** 바꿀 때마다 §4.0의 검사를 통과해야 한다.
- 각 변경은 **한 번에 하나씩** 넣고, 이전 단계 대비 효과를 따로 잰다(누적 효과와 개별 효과를 구분).

---

## 3. 변경 항목

| # | 변경 | speculative decoding 전용인 이유 | 상태 (11/27) | 파일 |
|---|---|---|---|---|
| ③ | **step 전체 CUDA Graph** (StaticCache + 직접 만든 4D mask + GPU 안 상태 갱신 + graph-safe 난수) | K가 정해지면 step 구조가 매번 같다. 수락 길이에 따른 갱신을 GPU 안에서 처리 | **완료(11/27)**: dynamic 대비 1.5B B=1 4.9배·B=64 1.8배, 7B B=1 3.6배·B=16 1.9배·B=64 1.23–1.32배 (PROGRESS §5.9) | `bench/decode_graph.py` |
| ① | **K 조정**: 고정 K 선택(데이터 있음) → batch 단위 조기 종료(draft 확신이 낮으면 멈춤) | 버려지는 후보 61%(K=8) | 데이터만 있음(K=4가 1.2–1.4배) | (예정) `bench/decode_graph.py` 옵션 |
| ② | **거부된 cache 칸 되돌리기(rollback)**: 요청별 쓰기 위치 + 요청별 길이를 받는 attention(FlashInfer batch decode/append, 이미 설치됨) | 거부된 칸 55%가 cache에 남고 attention이 매번 읽음 | 미착수 | (예정) |
| ④ | **전부 수락 시 draft cache 구멍 처리**: 2토큰 첫 forward 제거 또는 GQA 지원 attention | bonus 토큰 때문에 draft가 d_K를 처리하지 못한 상태가 됨 → 2토큰 forward → KV head 복사 | 미착수(②와 함께) | (예정) |
| ⑤ | **draft 샘플링 fused kernel**: bf16 logits에서 바로 Gumbel-max 샘플링, logits를 S4에 그대로 전달 → loop 전체에서 FP32 확률 텐서 0개 | draft 분포 q를 두 번 계산하지 않음 | Gumbel-max는 PyTorch 연산으로만 적용(③에 포함). 전용 커널 미착수 | (예정) `csrc/specsamp/` |
| ⑥ | 검증 forward 전용 attention(K+1토큰 append), LM head + S4 결합 | target은 요청마다 K+1토큰 | 보류(효과 작음, 난도 높음) | – |
| – | 작은 연산 합치기(RMSNorm, SwiGLU), 행렬곱 효율 | 범용 | 보류(speculative decoding 전용 아님). 시간이 남으면 `torch.compile` 비교만 | – |

순서와 일정:
1. ③ 결과 정리(11/28) → ① 고정 K 비교를 graph 모드에서 측정(11/28–29)
2. ② + ④ (11/29–12/03): FlashInfer attention API 확인부터
3. ⑤ (12/03–12/05, 시간이 되면): 보고서(12/13)용
4. 발표(12/07): ③, ①, (②) 결과로 "loop 최적화" 절 추가. 발표 구성안 `design/presentation/presentation_outline.md`의 S12 이후를 고친다.
5. 제안서의 남은 약속(Roofline, ablation)은 ② 이후 시간이 되는 만큼. 우선순위는 ③ > ① > ② > Roofline > ⑤ > ablation.

---

## 4. 테스트 계획

### 4.0 모든 변경에 공통: 정확성
| 검사 | 방법 | 통과 기준 |
|---|---|---|
| loop 정확성 | fp32 모델로 B=4·K=4·12 step 실행 후, 마지막 step의 target·draft logits를 cache 없이 전체 sequence를 다시 forward한 logits와 비교(`decode_graph check --fp32`, `decode_e2e check --fp32`). 일부 수락·전부 수락 step이 섞여야 함 | KL < 1e-6, argmax 일치, max\|Δlogit\| ≈ 0 |
| 모드 간 일치 | static과 graph가 같은 seed에서 같은 토큰열을 만드는지 | 확정 sequence 길이·토큰 동일 |
| 분포 (샘플러를 바꿀 때: ①의 조기 종료, ⑤) | 고정 logits에서 10만 회 이상 샘플 → target 분포와 TV 거리(`tests/` 방식) | 기존 테스트와 같은 허용 오차 |
| 커널 테스트 | `python -m pytest tests/ -q` | 155개 통과 유지 |

### 4.1 공통 측정 조건
- GPU: RTX 3090 (P2, 제외 노드 b24·b25·b30, `GPU_GUARD`로 GPU가 이미 쓰이고 있으면 중단)
- 모델: 0.5B→1.5B (주), 0.5B→7B (보조). ShareGPT 프롬프트 256토큰, T=1, 32 step, 세션 5회, 세션 안 순서 무작위
- B ∈ {1, 4, 16, 64}, K ∈ {4, 8} (①에서는 K ∈ {2, 3, 4, 6, 8})
- 지표:
  - **step 시간(wall)**, **tokens/s** (수락 길이는 같은 조건 모든 실행의 평균으로 맞춤: `tps_eq`)
  - 기준 대비 배율: `x_vs_dynamic`(기존 HF loop 대비), `x_vs_softmax_fi_same_mode`(같은 loop 안에서 S4 등 검증 전략의 효과)
  - GPU kernel 분해: `bench/forward_profile.py`로 변경 전후 비교(어느 kernel이 줄었는지 확인)
- 결과 위치: `results/decode_graph/<host>/<tag>runs.jsonl`, 요약 `results/decode_graph/<tag>summary.csv`

### 4.2 항목별 테스트

| # | 무엇을 비교 | tag (예정) | 성공 기준 | 함께 확인할 것 |
|---|---|---|---|---|
| ③ | dynamic / static / graph × 검증 전략 3개(Softmax + FlashInfer, Softmax + S3, S4) | `graph_v1_` (job 919131, **결과: 1.5B K=8 기준 충족 4.9배 / 1.8배, graph에서 S4 효과 1.019 → 1.03배**) | graph가 dynamic 대비 B=1 ≥ 4배, B=64 ≥ 1.8배 (smoke: 4.8배, 1.9배). graph에서 S4 효과가 dynamic보다 커짐(smoke B=64: 2.9% vs 1.9%) | 7B에서 OOM 여부, static이 dynamic보다 느려지는 조건(attention이 최대 길이를 읽는 비용) |
| ① 고정 K | graph 모드에서 K ∈ {2, 3, 4, 6, 8} | `graph_k_v1_` | B별 tokens/s 최고 K 결정. dynamic에서 본 "K=4 > K=8"이 graph에서도 유지되는지 | K별 수락 길이, 검증 비중 |
| ① 조기 종료 | 고정 K vs 임계값 τ ∈ {0.3, 0.5, 0.7}로 batch 전체 조기 종료 | `graph_es_v1_` | 최고 고정 K보다 tokens/s 높음 + §4.0 분포 검사 통과 | graph에서는 조기 종료가 분기(동적 제어)라 graph 여러 개(K별) 중 고르는 방식 필요 |
| ② + ④ | graph(StaticCache, mask) vs graph(rollback + 요청별 길이 attention) | `graph_rb_v1_` | attention + cache 관련 GPU 시간 ≥ 30% 감소, `repeat_kv` 복사 사라짐(profile), step 시간 감소 | 먼저 `repeat_kv` 추정을 profile로 확인(복사 kernel이 2토큰 이상 forward에서만 나오는지) |
| ⑤ | PyTorch Gumbel-max vs fused 커널, 커널 단위 + step | `graph_fs_v1_` | draft 샘플링 GPU 시간 감소(B=64 약 2.4 ms → 목표 < 0.5 ms), 분포 검사 통과 | S4가 draft logits를 그대로 받는지(FP32 q 없음) |

### 4.3 발표·보고서에 넣을 비교 (최종 표)
같은 조건(0.5B→1.5B, K=최적, B=1·64)에서 단계별 누적 효과:

| 단계 | step 시간 | tokens/s | 검증 비중 |
|---|---|---|---|
| 기존 HF loop + Softmax + FlashInfer | (측정값) | | |
| + S4 (검증 커널) | | | |
| + step CUDA Graph (③) | | | |
| + K 조정 (①) | | | |
| + rollback (②④) | | | |
| + fused draft 샘플링 (⑤) | | | |

메시지: 검증 커널만 바꾸면 수 %지만, loop를 함께 고치면 몇 배. loop가 빨라질수록 검증 커널(S4)의 몫도 커진다.

---

## 5. 오늘 함께 바뀐 것 (기록)
- 측정 GPU는 RTX 3090만(11/22 결정, 4090 제외). 문제 노드 b30 추가 제외(Slurm 밖 프로세스가 GPU 13 GB 점유).
- HF 모델·데이터셋 저장 위치는 `/shared/s3/lab07/myeongseopkim/huggingface`(HF_HOME), `~/.cache/huggingface`는 링크.
- e2e 측정에서 S1·S2까지 완료(`e2e_v1_s12_`). 이전 7B sdpa wall 이상값은 b01 노드 문제로 확인.
- flash-attn은 설치 권한 문제로 미설치. ②는 이미 설치된 FlashInfer의 attention으로 진행해 의존성을 피한다.

## 6. 위험과 대응
| 위험 | 대응 |
|---|---|
| GPU 대기열(11/27 기준 빈 GPU 0, 하루 대기) | job을 묶어서 제출, smoke는 짧게. 측정 조건은 §4.1을 기본으로 줄일 수 있게(1.5B·K=8 우선) |
| StaticCache는 attention이 최대 길이를 다 읽어 B·길이가 클수록 손해 | ②(rollback + 요청별 길이 attention)로 해결. ③ 결과에서 static < dynamic인 조건을 기록 |
| ②는 HF attention을 FlashInfer로 바꿔야 해 작업량이 큼 | 일정이 밀리면 ②는 보고서(12/13)로 미루고 발표는 ③·①로 |
| `repeat_kv` 원인은 추정 | ② 착수 전에 profile로 확인(§4.2) |
| 범위 확대로 제안서 약속(Roofline, ablation)이 밀림 | 발표에서 범위 변경과 이유(§1)를 명시. Roofline은 ② 이후 최소 범위로 |
