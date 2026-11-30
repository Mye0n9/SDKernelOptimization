# 연구 설계 (compact): exact speculative decoding의 검증 단계와 decoding loop

> 반학기 프로젝트 범위에 맞춘 설계. 연구 질문 3개, 가설 4개, 새 실험 job 3개.
> 기준 날짜 2026-11-30. 수치 근거는 PROGRESS.md §5와 `results/`. 범위 밖으로 미룬 실험은 `design/plan/experiments_loop_opt.md`(확장안).

## 0. 요약

exact speculative decoding의 검증 단계(logits → tokens)를 CUDA로 최적화했다. 검증 커널은 기존 구현 대비 작은 배치에서 5–6배, 큰 배치에서 약 10배 빨라졌지만, 실제 decoding loop에서는 검증이 step의 0.4–3.9%라 step 이득이 수 %에 그쳤다. speculative decoding의 step 구조를 이용한 loop 최적화(step 전체 CUDA Graph, K 선택)를 더해 처리량을 수 배 높이고, 검증 비중이 커지는 조건에서 검증 커널의 효과가 커지는지 확인한다.

## 1. 연구 질문

| RQ | 질문 |
|---|---|
| RQ1 | 검증 단계와 decoding step에서 시간은 어디로 가는가? |
| RQ2 | 정확성을 유지하며 검증 단계를 얼마나, 어떤 설계로 줄일 수 있는가? |
| RQ3 | 커널 이득은 step 이득으로 얼마나 이어지고, loop 최적화로 얼마나 되찾는가? |

일반성(합성 vs 실제 logits, draft 방식, 모델 크기, GPU 3종)은 각 RQ 안에서 견고성 확인으로 다룬다.

## 2. 가설 (4개)

| H | 가설 | 예측 | 기각 조건 | 상태 |
|---|---|---|---|---|
| **H1** (RQ1·2) | 검증 시간의 대부분은 sampling이 아니라 확률 텐서 생성이다. 그래서 작은 B에서는 SM 병렬도(행 분할, S3)가, 큰 B에서는 DRAM 바이트(softmax 제거, S4)가 승부를 가른다 | softmax 비중이 B와 함께 커짐. 최적 전략이 B=1 S3 → B=64 S4 | 비중이 B와 무관하거나, 한 전략이 전 구간 우세 | ✅ 지지: softmax 64% → 96%, S3 B=1 5.1배, S4 B=64 9.7배 (실제 workload 8개 geomean) |
| **H2** (RQ3) | 커널 이득이 step에 반영되는 폭은 검증 비중이 상한이다(Amdahl). HF loop에서는 CPU launch가 step을 지배해 그 비중이 작다 | S4 step 단축 ≤ 검증 비중. GPU가 일하는 시간 ≪ wall | 단축이 비중을 넘음 | ✅ 지지: 비중 0.4–3.9%, 단축 0.3–3.5%. B=1 wall 약 235 ms 중 GPU 45 ms |
| **H3** (RQ3) | speculative decoding step 구조를 이용한 loop 최적화(step 전체 CUDA Graph + K 선택)는 처리량을 수 배 높인다 | 기존 HF loop 대비 B=1 ≥ 4배, B=64 ≥ 1.5배 | B=1 < 2배 | ✅ 지지 (11/30): HF 공식 대비 B=1 tokens/s 4.4배, 전체 시간(128토큰) 3.76배. 우리 dynamic 대비 B=64 2.67배 [2.58, 2.73], 전체 시간 1.96배. 최적 K=2 |
| **H4** (RQ3) | 검증 비중이 커지는 조건(빠른 loop, draft 모델이 없는 n-gram draft)에서는 S4가 step을 의미 있게 줄인다 | n-gram draft·graph loop·B=64에서 S4 step 단축 ≥ 5% (지금 model draft 3%) | < 3% | ◐ 약하게 지지 (11/30): n-gram·graph·B=64에서 S4 step 단축 3.5% [3.3, 3.6] (K=8), B=16 4.2%. 기준 5% 미달, 기각 기준 3%는 넘음. 원인: ShareGPT n-gram 수락 0.01–0.15, graph loop target forward가 예상보다 무거움(StaticCache 최대 길이). Amdahl 예측과는 일치 |

## 3. 실험

### 3.1 완료 (E1–E5)
| E | 내용 | 가설 | 데이터 |
|---|---|---|---|
| E1 | 검증 단계 분해(softmax vs sampler, eager/graph/host) | H1 | `results/overhead/` (3 GPU) |
| E2 | 커널 비교, 합성 입력 | H1 | `results/percall/*_v2_*` (3 GPU) |
| E3 | 실제 Qwen logits, SD workload 12개(model / n-gram / greedy draft) | H1 | `results/qwen_logits/`, `results/spec_workloads/` |
| E4 | HF loop에서 step 단위 효과(S1–S4), forward profile | H2 | `results/decode_e2e/`, `results/forward_profile/` |
| E5 | step 전체 CUDA Graph (dynamic / static / graph) | H3 | `results/decode_graph/graph_v1_*` |

### 3.2 남은 실험 (job 3개)

공통 조건: RTX 3090, graph loop(`bench/decode_graph.py`), sdpa, ShareGPT 프롬프트 256토큰, T=1, 32 step, 세션 5회(J3은 10회), 같은 job 안에서 paired 비교, 실행 전 fp32 loop check.

**J1. K 선택 (H3), 약 2시간, 코드 수정 없음**
- 변형: K ∈ {2, 3, 4, 6, 8} × loop {dynamic, graph} × 검증 {Softmax + FlashInfer, S4}
- 조건: 1.5B, B ∈ {1, 4, 16, 64}. 7B는 B ∈ {1, 16}만
- 측정: tokens/s(수락 길이 공통 적용), step 시간, 평균 수락 길이. peak 메모리도 같이 기록(보조 결과)
- 분석: B별 최적 K. 수락률 α로 만든 기대 수락 길이 모델 `α(1−α^K)/(1−α)`의 예측과 비교
- 판단: graph + 최적 K가 기존 HF loop(K=8) 대비 B=1 ≥ 4배, B=64 ≥ 1.5배면 H3 지지

**J2. n-gram draft loop (H4), 약 1시간 + 구현 1일**
- 구현: draft 모델 대신 prompt lookup n-gram(n=2·3). 마지막 n토큰과 일치하는 문맥 위치를 GPU 텐서 연산으로 찾아 후보를 만든다(고정 크기라 graph 유지). draft가 결정적이라 검증은 one-hot 경로
- 변형: 검증 {Softmax + FlashInfer(one-hot q), S3 one-hot, S4 one-hot}
- 조건: ShareGPT·HumanEval, B ∈ {1, 4, 16, 64}, K ∈ {4, 8}
- 측정: step 시간, 검증 비중(graph 없이 같은 코드를 profile), S4/FlashInfer step 배율
- 판단: B=64에서 S4 step 단축 ≥ 5%면 H4 지지. Amdahl 예측(검증 비중 × (1 − 1/커널 배율))과 비교

**J3. 최종 누적 표 (H3·H4 확정), 약 1.5시간**
- 단계: L0 기존 HF loop(K=8, Softmax + FlashInfer) → L1 + S4 → L2 + step CUDA Graph → L3 + 최적 K(J1). 그리고 n-gram draft로 L2·L3 두 줄
- 조건: 1.5B, B ∈ {1, 64}, 세션 10회, bootstrap 95% CI
- 결과: 보고서·발표의 최종 표

### 3.3 정확성 (모든 job의 전제)
- 커널: FP64 reference와 토큰 대조, 분포 TV 검사(`pytest tests/`, 155개)
- loop: fp32에서 cache 없는 전체 forward와 logits 비교(KL < 1e-6), graph와 static의 토큰열 일치

## 4. 타당성 위협 (핵심만)
| 위협 | 대응 |
|---|---|
| 노드 간섭(Slurm 밖 프로세스, GPU 장치 문제) | `GPU_GUARD`, 제외 노드(b07, b12, b24, b25, b30), 같은 job 안 paired 비교 |
| HF 기반 loop는 serving 엔진과 다름 | "HF 기반 loop"로 명시. graph loop를 엔진에 가까운 조건으로만 제시 |
| 시스템 실험은 RTX 3090 한 종류 | 커널 결과는 3 GPU로 보완. 시스템 결론은 3090 한정이라고 명시 |
| 전략마다 수락 길이가 난수로 달라짐 | 수락 길이 공통 적용 tokens/s, 세션 반복 |

## 5. 결과물
- **기여**: (1) 검증 단계·step의 시간 분해, (2) 검증 커널 설계 4종과 조건별 승자, (3) 커널 → 시스템 연결(Amdahl)과 loop 최적화로 되찾은 처리량.
- **주장하지 않는 것**: CUDA Graph·StaticCache·online softmax·행 분할 자체의 새로움.
- **그림·표**: T1 전략별 배율, F1 배율 vs B, F2 검증 단계 분해, F3 step 분해, F4 Amdahl 예측 vs 실측, F5 K별 처리량, T2 최종 누적 표.
- **보고서 목차**: 서론 → 배경 → 시간 분해(RQ1) → 검증 커널(RQ2) → 커널에서 시스템으로(RQ3) → 한계와 향후 과제 → 결론.
- **향후 과제**(이번 범위 밖): batch 조기 종료, 거부된 cache 칸 되돌리기, fused draft 샘플링 커널, 작은 연산 합치기, Roofline·ablation, 엔진 통합, 트리 검증.

## 6. 일정
| 날짜 | 할 일 |
|---|---|
| 11/30 | J1 제출, J2 구현 |
| 12/01–12/02 | J2 측정, J3 제출 |
| 12/03–12/05 | 그림 F1–F5, 발표 자료 |
| 12/07 | 발표 |
| 12/08–12/13 | 보고서(필요하면 J3 재측정), 12/13 제출 |
