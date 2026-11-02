# Project Proposal

## Workload-Aware CUDA Optimization of Exact Speculative Sampling

**정확한 Speculative Sampling의 보정 계산 전략 비교 및 입력 조건별 CUDA 최적화**  
Computing for Data Science 2 · Fall 2026 · 작성일: 2026-11-02

### 1. 문제 정의와 연구 목표

Speculative decoding은 draft 모델이 제안한 후보 토큰을 target 모델이 병렬 평가하여 생성 지연을 줄인다[1]. 본 프로젝트는 target forward 이후 수행되는 **수락·거부 판단과 보정 토큰 샘플링**을 CUDA로 구현하고, 연산량·메모리 접근량·GPU 병렬성 사이의 절충을 분석한다. 기존 추천 주제 중 「1. Roofline Performance Modeling for CUDA Kernels」에 가장 직접적으로 연결된다.

Wagner 등의 exact 최적화[2]를 출발점으로 삼되, 최신 구현의 전용 GPU 커널[3,4]을 비교 기준에 포함한다. 특히 모든 후보 위치의 보정 토큰을 미리 구하는 **병렬 선계산(eager)**과, 최초 거부 위치를 판별한 뒤 해당 위치만 처리하는 **필요 시 계산(lazy)**을 비교한다. 후자는 계산을 줄이지만 실행 의존성과 추가 커널 비용을 만들 수 있다. 따라서 어느 전략이 유리한지는 입력 크기와 수락 패턴에 따라 측정으로 판단한다.

**연구 질문:** batch 크기 B, 후보 길이 K, vocabulary 크기 V와 수락 패턴에 따라 eager/lazy의 성능이 어떻게 달라지며, 입력 조건에 맞춘 CUDA 작업 분배와 전략 선택으로 검증·샘플링 지연을 줄일 수 있는가?

### 2. CUDA로 병렬화할 알고리즘과 범위

기본 token-wise chain speculative sampling[1]을 대상으로 한다. 입력은 후보 ID `[B,K]`, draft 분포 q `[B,K,V]`, target 분포 p `[B,K+1,V]`이다. 후보 x_i는 q_i에서 샘플링하고 `min(1, p_i(x_i)/q_i(x_i))`의 확률로 수락한다. 최초 거부 이전의 prefix를 확정하고, 거부 위치에서는 `max(p_i(v)-q_i(v),0)`에 비례하는 분포에서 보정 토큰을 생성한다. 모두 수락하면 마지막 target 분포에서 bonus token을 뽑는다.

단일 NVIDIA GPU, CUDA C++ 및 PyTorch extension을 사용한다. 기본 실험은 FP32 확률 입력과 temperature=1의 전체 vocabulary sampling으로 제한한다. target forward, draft 학습, tree/block verification과 근사 분포는 핵심 범위에 포함하지 않는다. 실제 모델 logits 재실행은 현실적인 입력에서의 검증에 사용하며, logits 정규화와 전체 추론 시간은 별도 측정한다.

### 3. 병렬화·최적화 전략

| 전략 | 구현 계획과 검증할 효과 |
|---|---|
| 기준 구현 | PyTorch 정확성 참조와 Wagner exact 코드를 확보하고, FlashInfer 또는 vLLM의 동일 sampling 경로를 비교한다. Eager/lazy를 동등한 최적화 수준으로 구현한다. |
| Eager | `(요청, 후보 위치)`를 block에 분배하고 vocabulary 연산을 병렬 수행한다. 보정 가중치 계산과 샘플링을 결합하여 큰 중간 행렬 저장을 줄인다. |
| Lazy | 후보 확률을 조회하여 최초 거부 위치를 GPU에서 결정한다. 이후 고정 크기 GPU grid에서 요청별로 필요한 보정/bonus sampling만 수행한다. CPU 결과 조회 없이 처리한다. |
| 조건별 최적화 | 연속 메모리 접근, warp reduction, block 크기와 vocabulary tile 크기를 비교한다. B·K·V를 이용한 간단한 선택 규칙을 별도 검증 workload에서 평가한다. |

가설은 **사용되지 않는 보정 계산을 줄이는 이점과 병렬성을 유지하는 이점 사이에 성능 우위가 바뀌는 구간이 존재한다**는 것이다. 유효한 최적화가 확인되면 결합하고, 회귀하는 조건도 보고한다. Lazy는 일부 기존 구현에도 있으므로 아이디어의 최초 제안이나 모든 최신 구현에 대한 우월성을 주장하지 않는다. Logits에서 전체 확률 행렬 저장을 줄이는 최적화는 핵심 결과를 확보한 뒤의 선택적 확장이다.

### 4. 검증·평가 계획과 기대 산출물

구현 전 pre-method 단계에서 실제 실행 경로, 병목, 비교 범위와 실현 가능한 개선 여지를 확인한다. 세부 절차는 별도 문서 `Pre_Method_Validation.md`에 정리한다. 기능·성능 평가를 중심으로 다음 실험을 수행한다.

- **Workload:** B={1,4,16,64}, K={2,4,8,16}, V={32768,65536,131072}. 합성 입력에서 p/q 유사도와 위치별 차이를 바꾸고 실제 수락 길이를 기록한다. 확보 가능한 소형 모델 쌍의 동일 prefix에서 추출한 분포로 주요 결과를 재확인한다.
- **정확성:** FP64 참조로 수락 prefix, 보정 분포, 출력 인덱스를 확인한다. 동일 난수·동일 sampling 변환에서 결과를 대조하고, 구현별 난수 변환이 다르면 소규모 문맥 의존 모델의 출력 분포를 통계적으로 검증한다.
- **성능:** warm-up 이후 CUDA events로 median/p95와 paired speedup을 측정한다. 확률 입력 sampler, logits 정규화 포함 post-processing, 가능한 경우 전체 decoding을 구분한다. Nsight Systems/Compute로 실행 수, DRAM 트래픽, occupancy, 레지스터 사용과 병목을 분석한다[5].
- **공정성·재현성:** RNG·메모리 할당·bonus sampling·정규화의 포함 범위를 맞추고 버전·commit·GPU·빌드 옵션을 고정한다. 최적화별 ablation과 미사용 workload에서의 선택 규칙 성능을 제시한다.

기대 산출물은 정확한 CUDA sampler, 재현 가능한 벤치마크, eager/lazy의 성능 전환 조건, 프로파일링에 근거한 분석이다. 최신 커널 대비 개선 여부는 실험 결과로 판단한다. 전체 엔진 연결이 어려우면 sampler 수준의 효과로 결론을 제한한다. 코드에는 빌드·실행 예제와 실험 설정을 제공한다.

### 5. 작업 계획

1인 수행을 가정한다. 아래 날짜는 한국 시간 기준의 완료 예정일이다.

| 완료일 | 작업과 산출물 |
|---|---|
| 11/04 | GPU·코드 경로 고정, baseline 실행, 초기 병목 프로파일 |
| 11/07 | pre-method 검증, eager/lazy 소규모 비교, 핵심 연구 질문 확정 |
| 11/08 | 검증 결과를 반영한 최종 proposal 제출, 23:59 마감 |
| 11/15 | eager/lazy CUDA 구현과 정확성 검사 확보 |
| 11/22 | block/tile 및 메모리 최적화, 성능 전환 조건 분석 |
| 11/29 | 기존 GPU 구현 비교, 실모델 분포 재실행, ablation |
| 12/04 → 12/07 | 결과·코드 정리 및 영어 5분 발표 준비 → 최종 발표 |
| 12/13 | 본문 7쪽 이내 최종 보고서와 재현 코드 제출 |

### 6. 참고문헌

[1] Y. Leviathan, M. Kalman, and Y. Matias. **Fast Inference from Transformers via Speculative Decoding.** ICML, 2023. https://proceedings.mlr.press/v202/leviathan23a.html

[2] D. Wagner et al. **Optimized Speculative Sampling for GPU Hardware Accelerators.** EMNLP, 2024. https://aclanthology.org/2024.emnlp-main.370/ · [공개 코드](https://github.com/dwgnr/optimized-speculative-sampling)

[3] FlashInfer. **chain_speculative_sampling**, 공식 API 문서. https://docs.flashinfer.ai/generated/flashinfer.sampling.chain_speculative_sampling.html

[4] vLLM. **Rejection sampler**, 공개 구현. https://github.com/vllm-project/vllm/blob/main/vllm/v1/sample/rejection_sampler.py

[5] NVIDIA. **Nsight Compute Profiling Guide.** https://docs.nvidia.com/nsight-compute/ProfilingGuide/

공식 문서·코드 확인일: 2026-11-02. 실제 실험에서는 사용한 release와 commit SHA를 별도로 기록한다. 본 문서는 실험 계획이며 성능 개선을 사전 측정한 결과가 아니다. Markdown은 렌더링에 따라 분량이 달라지므로 제출본은 수업의 2쪽 제한에 맞춰 조판한다.
