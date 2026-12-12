# Pre-method 검증 계획

## Exact speculative sampling에서 무엇이 실제 문제인지 확인하기

**작성일:** 2026-11-02  
**연결 제안서:** `Speculative_Sampling_Proposal.md`  
**상태:** 수행 전 검증 계획. 아래 성능 효과와 연구 가설은 아직 확인되지 않았다.

## 1. 먼저 검증할 주장

현재의 잠정 문제의식은 다음과 같다.

> 일부 검증·샘플링 구현은 실제 출력에 사용되지 않는 후보 위치의 보정 토큰까지 미리 계산한다. 이를 생략하면 메모리 접근과 연산을 줄일 수 있지만 GPU 병렬성과 실행 지연 측면에서 손해를 볼 수도 있다. 이 절충은 입력 크기와 수락 패턴에 따라 달라질 수 있다.

이 주장을 확정하려면 아래 네 가지를 확인해야 한다.

1. 선택한 baseline 경로에서 해당 계산이 실제로 수행되는가?
2. 그 계산이 측정 가능한 시간·메모리 비용을 만드는가?
3. 계산을 생략한 이득이 추가 실행·의존성 비용보다 큰 조건이 있는가?
4. 그 효과가 최신 GPU 구현과 실제 모델 입력에서도 남는가?

단순히 Wagner 코드보다 빠르다는 사실은 최신 구현에서 해결되지 않은 문제라는 증거가 아니다. 최신 baseline이 이미 동일한 생략을 수행한다면 연구 질문을 입력 조건별 비교·분석으로 바꾸거나 다른 병목을 선택한다.

## 2. 검증 범위와 용어 고정 — P0

검증 대상을 **표준 token-wise chain speculative sampling의 stochastic 경로**로 한정한다. Greedy, tree verification, block verification은 다른 실험군으로 구분한다. 특히 block verifier는 수락 규칙과 보정 분포가 달라 최초 거부에서 중단하는 방식과 그대로 섞어 비교할 수 없다.

| 항목 | 고정할 조건 |
|---|---|
| 하드웨어 | 실제 GPU 모델·SM 수·VRAM·L2 크기, 단일 GPU, 공유 사용 여부 |
| 소프트웨어 | OS·driver·CUDA·PyTorch·컴파일러·라이브러리 버전, 소스 commit SHA |
| Sampling | 초기 실험은 temperature=1, top-k/top-p 없음, FP32 분포 |
| 입력 | 후보는 반드시 해당 draft 분포 q에서 생성; p/q는 같은 prefix·위치·token ID 체계를 사용 |
| 포함 범위 | 수락 판정, 최초 거부 탐색, correction/bonus sampling, RNG·할당 포함 여부 |
| 측정 단위 | A: 확률 입력 sampler / B: logits부터 post-processing / C: 전체 decoding |

**산출물:** `environment.json`, `baseline_manifest.csv`, 측정 범위 표. GPU와 모델이 아직 정해지지 않았으므로 모델명·용량이나 메모리 요구를 확정 수치로 기입하지 않는다.

## 3. 실제 baseline 실행 경로 확인 — P1

최소 구성은 Wagner exact 코드와 최신 GPU baseline 하나이다. FlashInfer API가 우선 후보이며, eager 구조 분석이 필요하면 vLLM의 해당 sampler 경로를 독립적으로 확인한다. 전체 추론 서버를 모두 설치하는 것은 필수가 아니다.

| 코드에서 확인할 질문 | 필요한 증거 |
|---|---|
| 모든 후보 위치의 residual/보정 토큰을 미리 계산하는가? | 호출 순서, kernel grid, 후보별 실제 실행량 |
| 수락 판단에 전체 V 크기의 비율 행렬을 만드는가? | 중간 tensor shape, allocation·메모리 쓰기 |
| 거부 시 어느 위치의 p/q 행을 읽는가? | 선택 인덱스 생성과 sampler 입력 추적 |
| Greedy 경로에서 softmax가 생략되는가? | 실제 설정과 분기, 실행 trace |
| CPU 동기화가 hot path에 있는가? | `.item()`, device synchronize, CPU/GPU timeline |
| 확률 정규화·bonus·난수가 어느 단계에서 실행되는가? | sampler 바깥 호출까지 포함한 trace |

문서의 함수 이름만으로 판단하지 않고, 실제 호출된 backend와 dtype·shape·설정을 기록한다. 공식 `latest` 문서와 `main` 코드가 다르면 실험에 사용하는 commit을 기준으로 삼는다. 소스가 커널을 다른 파일로 옮겼다면 실제 정의 위치까지 추적한다.

**통과 조건:** baseline이 eager인지 lazy인지, 핵심 중간 행렬과 CPU 동기화가 존재하는지를 재현 가능한 trace로 설명할 수 있어야 한다. 이미 lazy인 최신 경로를 eager라고 가정하지 않는다.

## 4. 병목의 크기와 개선 상한 측정 — P2

실제 speculative decoding 실행이 가능하면 한 iteration을 drafting, target forward/LM head, 정규화·sampling, 결과 및 cache 처리로 계측한다. 실제 모델 실행이 어려우면 우선 sampler 벤치마크를 수행하되 전체 추론에서의 중요성은 미확인으로 남긴다.

관심 구간의 임계 경로 시간 비율을 f, 해당 구간의 가속을 s라고 할 때, 다른 단계가 동일한 단순 직렬 모델의 전체 speedup은 다음과 같다.

`S = 1 / ((1 - f) + f / s)`

예를 들어 f=0.05인 구간을 2배 가속하면 전체 가속은 약 1.026배이다. f=0.01이면 해당 구간을 완전히 없애도 약 1.010배가 상한이다. 이는 예시이며 실제 측정 결과가 아니다. 겹쳐 실행되는 단계의 kernel 시간 합을 wall time의 f로 사용하지 않는다.

Nsight Systems로 hot path의 실행·동기화·메모리 작업을 확인하고, Nsight Compute로 다음을 조사한다.

| 병목 가설 | 확인 지표와 해석 |
|---|---|
| 큰 중간 행렬의 메모리 비용 | DRAM read/write bytes, 임시 메모리 크기, 유효 대역폭 |
| 작은 입력의 실행 오버헤드 | launch 수, timeline 공백, 작은 B/V에서의 시간 하한 |
| 병렬성 부족 | 활성 block 수, SM 사용, achieved occupancy, B 증가 시 변화 |
| 큰 reduction의 비용 | reduction·동기화 시간, warp stall, tile 크기 변화 |
| Fusion의 부작용 | 레지스터 증가, spill, occupancy 감소와 실행 시간 변화 |

Roofline은 보조 분석으로 활용한다. 정수 비교·난수·특수 함수·실행 오버헤드를 포함한 sampler를 FLOP/s 하나로 평가하지 않는다. 성능 수치는 profiler를 끈 실행에서 측정한다.

**산출물:** 단계별 시간표와 trace, 관심 구간 비율 f 또는 미측정 상태, 병목을 지지·반박하는 GPU 지표. f가 작다면 전체 추론 가속을 핵심 목표로 삼지 않고 sampler 최적화라는 범위를 명시한다.

## 5. 반사실적 실험으로 불필요한 비용 확인 — P3

완성된 최적화 기법을 구현하기 전에 아래의 작은 실험으로 가설을 확인한다.

| 실험 | 비교 | 해석 시 주의 |
|---|---|---|
| 전체 후보 vs 선택 행만 처리 | 동일 sampler에서 보정 대상 행 수를 BK개에서 요청당 최대 1개로 제한 | 미리 주어진 거부 위치는 진단용 oracle이다. 최종 speedup에는 위치 탐색 비용을 포함해야 한다. |
| 보정 계산만 vs 전체 sampler | residual 계산·샘플링 시간과 전체 수락/bonus 처리 시간 비교 | 큰 부분 연산 개선이 전체 sampler 개선으로 이어지는지 확인한다. |
| 추가 실행 비용 | 최소 GPU 인덱스 생성 및 masked sampling kernel의 비용 측정 | 빈 kernel 비용을 실제 reduction 비용의 완전한 대용으로 쓰지 않는다. |
| 큰 중간 tensor 유무 | 비율·residual을 저장하는 경로와 필요한 값만 유지하는 경로 | 불필요한 저장을 eager에만 강제하지 않는다. 두 전략 모두 가능한 fusion을 적용한다. |

확률 입력에서 **보정 계산 부분**의 최악 workload는 eager에서 대략 O(BKV), lazy에서 최대 O(BV)이다. 수락 위치 조회에는 O(BK)가 추가된다. 이 비교는 target forward, logits 생성, 전체 softmax의 비용을 줄였다는 의미가 아니다. 전체 수락 시에는 correction이 없고 bonus sampling이 필요하다.

**통과 조건:** 제거 가능한 비용이 측정 오차보다 크고, 위치 탐색·추가 실행을 포함해도 이익이 남을 가능성이 있어야 한다. Oracle 결과는 정식 기법 결과와 분리하여 표시한다.

## 6. Eager/lazy 최소 구현으로 성능 전환 조건 확인 — P4

두 구현은 동일한 입력·정확성 기준을 사용한다. CPU에서 거부 위치를 읽지 않고 GPU에 유지한다. Lazy의 초기 구현은 B개 요청에 고정 grid를 띄우고 mask로 분기하여, CPU compaction이나 동적 크기 조회 없이 실행한다. Eager는 보정 가중치 계산·샘플링을 가능한 한 결합한다.

초기 screening은 B={1,16,64}, K={2,8}, V={32768,131072}의 12개 shape에서 수행한다. 차이가 나타나는 구간만 proposal의 전체 grid로 확장한다.

수락률은 독립 변수처럼 인위적으로 강제하지 않는다. 예를 들어 `q=(1-lambda)*p+lambda*r`로 p/q 유사도를 바꾸고, 후보를 실제 q에서 뽑아 수락률과 수락 길이를 기록한다. lambda는 수락률 그 자체가 아니다. 위치별 유사도가 다른 입력도 포함하여 동일 평균 수락률의 서로 다른 prefix 패턴을 비교한다. 강제로 만든 거부 위치는 진단 실험에만 사용한다.

### 측정 원칙

- JIT·컴파일·입력 준비와 충분한 warm-up을 측정 구간에서 제외한다.
- CUDA events로 측정하고, 독립 측정 세션을 5회 이상 수행한다. 반복 수는 타이머 분해능과 workload에 맞춰 고정한다.
- 동일 입력 묶음에서 두 전략을 번갈아 실행하고, 요청/seed를 묶은 paired 결과를 유지한다. 독립 입력·세션 단위의 변동을 보고한다.
- 매번 새 입력을 GPU에 전송하는 비용은 별도로 측정한다. GPU 상주 입력을 사용하되, 단일 tensor 반복으로 cache 효과만 측정하지 않도록 여러 입력 묶음도 사용한다.
- RNG와 버퍼 할당을 포함한 API 시간, 재사용 버퍼·사전 난수를 쓰는 kernel 진단 시간을 구분한다. 후자를 실제 API 시간으로 제시하지 않는다.
- CUDA Graph를 사용하는 비교는 양쪽에 동일하게 적용하고, 일반 실행과 별도 보고한다.
- Median/p95, paired speedup과 신뢰구간, DRAM bytes, kernel 수를 함께 기록한다. 작은 차이가 안정적인지 확인한다.

**산출물:** shape와 실제 수락 패턴별 latency 표, eager/lazy speedup 도표, 거부 위치 탐색 비용을 포함한 결과. 우위가 바뀌지 않으면 adaptive 선택을 억지로 추가하지 않는다.

## 7. 정확성 검증 — P5

성능상 이점보다 먼저 sampling 규칙 보존을 확인한다.

1. 작은 V와 문맥 길이의 FP64 참조를 준비한다. 전부 수락, 첫 후보 거부, 중간 거부, p=q, 극단적으로 작은 확률과 vocabulary tail을 포함한다.
2. 같은 수락용 uniform 난수에서 수락 길이를 비교한다. 보정 샘플링 변환도 같으면 같은 난수로 결과를 대조한다.
3. Gumbel/지수 난수 방식과 CDF 방식처럼 변환이 다르면 같은 seed의 token ID 일치를 요구하지 않는다. 분포 일치와 수치 오차를 평가한다.
4. 문맥 의존 p/q를 갖는 작은 vocabulary oracle에서 출력 token 및 다중 token의 joint distribution을 확인한다. 단순 비문맥 행렬의 주변 분포만 확인해서 전체 decoding 정확성을 주장하지 않는다.
5. 최소 10만 회 수준을 시작점으로 표본 수를 정하고, vocabulary 크기·최소 확률과 검정력에 맞춰 조정한다. Total variation 오차와 신뢰구간을 보고하며 chi-square 검정은 기대 빈도 조건을 만족할 때만 사용한다. 유의차가 없다는 사실 하나로 정확성을 증명하지 않는다.
6. Zero residual mass 등 수치 경계는 별도 사례로 조사한다. 임의 epsilon이나 sigmoid 치환으로 분포를 바꾸면서 exact라고 표시하지 않는다.

Draft q에서 확률이 0인 token을 후보로 강제하는 입력은 정상 sampling 사례가 아니므로 입력 견고성 검사와 분리한다. 난수 스트림을 변경하면 수락 결정과 보정 난수 사이에 의도하지 않은 의존성이 생기지 않는지도 확인한다.

**통과 조건:** 알고리즘의 분포 보존 근거와 구현 검증을 모두 갖춰야 한다. 실패하면 성능 비교에 앞서 수정한다.

## 8. 실제 입력과의 관련성 확인 — P6

확보 가능한 GPU에서 실행할 수 있는 draft/target 쌍을 선택한다. 동일 tokenizer라는 이름만 확인하지 않고 vocabulary 크기와 token ID 매핑도 확인한다.

- 동일 prefix와 draft 후보 경로를 기준으로 p/q와 후보 ID를 추출한다. Target을 후보 경로에 대해 teacher-forcing 평가하고 위치 정렬을 검사한다.
- Sampling 전처리·temperature를 동일하게 맞춘다. 후보 토큰·분포의 저장 시점, dtype과 정책을 기록한다.
- 여러 prompt에서 얻은 입력을 GPU에 재실행하여 합성 입력에서의 성능 경향이 유지되는지 확인한다. 재실행은 sampler의 현실적 입력 검사이며 end-to-end 성능 검증은 아니다.
- 가능하면 전체 decoding에서 f, 최종 tokens/s 및 time per output token을 별도 측정한다. 미리 정한 trace만으로 선택 규칙을 튜닝하고, 다른 prompt·shape로 검증한다.

실제 logits 수집이 불가능하면 그 한계를 명시하고 합성 microbenchmark 연구로 범위를 제한한다. 실제 효과가 확인되지 않은 상태에서 특정 모델의 병목이라고 단정하지 않는다.

## 9. 연구 방향 확정 기준

| 관찰 결과 | 결정 |
|---|---|
| 불필요한 eager 계산이 존재하고 lazy가 여러 인접 조건에서 안정적으로 유리 | Lazy 구현을 핵심 최적화로 유지하고 메모리 감소 원인을 분석한다. |
| 작은/큰 입력에서 우위가 바뀌고 선택 비용을 상쇄함 | B·K·V 기반 단순 선택 규칙을 추가한다. 수락 이력 활용은 필요할 때만 검토한다. |
| 최신 baseline이 이미 같은 lazy 처리를 하고 성능도 비슷함 | 해당 기법을 기존 방법으로 명시한다. 최신 구현의 shape별 차이와 tuning 분석으로 기여를 재정의한다. |
| Oracle만 빠르고 실제 lazy는 실행·의존성 비용으로 느림 | “생략하면 빨라진다”는 주장을 버리고, fusion이나 단일 전략의 block/tile 최적화를 검토한다. |
| 확률 정규화·행렬 저장이 sampler보다 지배적 | Logits 기반 log-sum-exp 및 후보 확률 조회의 작은 추가 실험을 먼저 수행한다. 핵심 범위 확장은 그 결과로 판단한다. |
| 전체 추론에서 f가 작지만 sampler 개선은 재현됨 | 전체 추론 가속 대신 sampler 수준의 정확성·성능 분석을 목표로 한다. |
| 모든 이점이 측정 변동 안에 있거나 정확성 실패 | 개선 주장을 보류한다. 재현·분석 결과를 정리하고 proposal의 목표·범위를 조정한다. |

진행 판단용 실용 기준은 사전에 고정한다. 예를 들어 speedup의 paired 신뢰구간이 1을 넘고 여러 인접 shape에서 반복되는지를 우선 본다. 5% 같은 최소 개선 폭을 쓰려면 장비의 변동과 과제 목표를 바탕으로 정한 내부 기준임을 명시한다. 특정 유리한 shape 하나만 골라 전체 성능 개선을 주장하지 않는다.

수락 이력을 활용하는 선택기는 현재 iteration의 결과를 미리 안다고 가정하지 않는다. B·K·V는 실행 전에 알려진 정보로 사용하고, 수락 이력은 과거 관찰만 사용한다. 선택·기록 비용도 측정한다.

## 10. 11월 7일까지 확보할 최소 증거 묶음

| 예정일 | 완료할 검증 | 최소 산출물 |
|---|---|---|
| 11/03 | P0–P1: 환경·경로 확인 | 버전/commit과 eager/lazy 분류 표 |
| 11/04 | P2: 초기 병목 측정 | 단계별 시간 및 trace; 전체 f는 측정 또는 미확인 표시 |
| 11/05 | P3–P4: 작은 진단·eager/lazy 구현 | Oracle와 실제 구현을 구분한 shape별 시간표 |
| 11/06 | P5: 정확성 및 P6 일부 | 수락 prefix·보정 분포 검증, 실제 입력 확보 여부 |
| 11/07 | 반복 측정과 방향 결정 | Go/범위 축소/가설 변경의 근거와 proposal 수정 |

시간이 부족하면 전체 grid와 실모델 엔진 연결을 줄이고, baseline 경로 확인·핵심 정확성·소규모 반복 측정부터 확보한다. 수행하지 못한 검증은 완료로 표시하지 않는다.

### 문제의식 확정 시 사용할 문장

> “[고정한 baseline/commit]의 [sampling 정책]에서 [입력 조건]일 때 [구체적 작업]이 [측정 지표]의 비용을 유발했다. [최적화]를 적용하면 [범위가 동일한 측정 구간]에서 [재현된 효과]가 관찰되었으며, [불리한 조건]에서는 [의존성/실행 비용]으로 이점이 사라졌다. 본 프로젝트는 이 성능 전환 조건을 분석하고 정확성을 보존하는 CUDA 구현을 평가한다.”

대괄호는 실제 검증 결과로만 채운다. 측정 전에는 “불필요한 보정 연산이 병목이다”가 아니라 “그 가능성을 검증한다”로 기술한다.

## 참고자료와 적용 범위

1. Leviathan et al., ICML 2023. 기본 exact chain sampling과 수락·보정 규칙. https://proceedings.mlr.press/v202/leviathan23a.html
2. Wagner et al., EMNLP 2024. Exact GPU 최적화와 별도의 sigmoid 근사. https://aclanthology.org/2024.emnlp-main.370/ · https://github.com/dwgnr/optimized-speculative-sampling
3. FlashInfer chain sampling API. 확률 입력의 fused GPU 비교 기준. https://docs.flashinfer.ai/generated/flashinfer.sampling.chain_speculative_sampling.html
4. vLLM rejection sampler. 실제 호출 backend·선계산 여부는 실험 commit에서 다시 확인. https://github.com/vllm-project/vllm/blob/main/vllm/v1/sample/rejection_sampler.py
5. NVIDIA Nsight Compute Profiling Guide. 지표·메모리·Roofline 분석. https://docs.nvidia.com/nsight-compute/ProfilingGuide/
6. SGLang block verification PR #42297. 표준 token-wise 방법과 다른 알고리즘·최적화가 존재함을 확인하는 자료. 핵심 비교 실험에 섞지 않는다. https://github.com/sgl-project/sglang/pull/42297
7. Ruiz et al., FlashSampling, arXiv:2603.15854, 2026. 일반 categorical sampling의 LM-head fusion 사례이며 speculative residual sampling에 바로 적용된다는 뜻은 아니다. https://arxiv.org/abs/2603.15854

공식 문서·코드 조사 기준일: 2026-11-02. 위 자료는 방향 설정의 근거이며, 현재 문서에는 실제 GPU 실험 결과가 포함되어 있지 않다.
