# Project Proposal

## Roofline-Guided CUDA Optimization of Exact Speculative Sampling

**정확한 Speculative Sampling 검증 커널의 단계적 CUDA 최적화와 Roofline 분석: Eager에서 Multi-Block Lazy까지**  
Computing for Data Science 2 · Fall 2026 · 제출일: 2026-11-08

### 1. 문제 정의와 목표

Speculative decoding은 작은 draft 모델이 제안한 후보 토큰 K개를 큰 target 모델이 한 번에 평가해 생성 지연을 줄인다[1]. 본 프로젝트는 target forward 이후의 **수락 판정과 보정 토큰 샘플링(verification sampler)**을 CUDA로 구현하고 단계적으로 최적화한다. Wagner 등의 exact GPU 커널[2]을 재현해 출발점으로 삼고, FlashInfer[3]와 vLLM[4]을 비교 대상으로 둔다. 추천 주제 1(Roofline Performance Modeling)에 해당한다.

이 sampler는 연산량이 매우 적고 vocabulary 크기 V(3만~15만)의 확률 행을 읽는 **memory-bound 커널**이다. 따라서 성능은 (i) 읽는 바이트 수와 (ii) 그 바이트를 읽는 병렬성으로 정해진다. 사전 분석(A6000, profiler trace)에서 기존 구현은 이 둘 중 하나씩을 놓치고 있었다.

- **Wagner[2]:** K개 위치 전부에 대해 V 크기의 비율·residual 행렬을 메모리에 쓴다. 커널 32개와 CPU 동기화 3회가 있고, batch 1만 올바르게 처리한다.
- **vLLM[4] (eager):** 모든 위치의 보정 토큰을 미리 뽑아 필요한 양의 약 K배를 읽는다.
- **FlashInfer[3] (lazy):** 거부된 행 하나만 읽지만 요청당 block 1개(grid=B)를 쓴다. 그래서 작은 B에서는 GPU 대부분이 쉰다.

**연구 질문:** 같은 최적화 수준에서 eager(병렬성↑, 바이트 ×K), lazy(바이트↓, 병렬성↓), multi-block lazy(바이트↓, 병렬성↑)의 성능은 batch B, 후보 길이 K, vocabulary V, 수락 패턴에 따라 어떻게 달라지는가? 각 최적화는 Roofline 상의 위치를 어떻게 바꾸는가?

### 2. 병렬화할 알고리즘

표준 token-wise chain speculative sampling[1]을 다룬다.

- **입력:** 후보 ID `[B,K]`, draft 분포 q `[B,K,V]`, target 분포 p `[B,K+1,V]`. FP32 확률 입력이며 temperature=1, 전체 vocabulary sampling이다.
- **수락:** 후보 x_i를 i=0부터 확률 `min(1, p_i(x_i)/q_i(x_i))`로 수락한다.
- **보정:** 최초 거부 위치 j에서 `max(p_j − q_j, 0)`에 비례하는 분포로 보정 토큰을 뽑는다. 이 단계는 V 전체에 대한 reduction과 prefix-sum 탐색이 필요하다.
- **bonus:** 모두 수락하면 p_K에서 bonus 토큰을 뽑는다.

출력 분포는 target 분포와 정확히 같아야 한다(exact). target forward, tree/block verification, 근사 sampling은 범위에서 제외한다.

### 3. 병렬화·최적화 전략

| 단계 | 구현 | 기대 효과와 측정 |
|---|---|---|
| S0 재현 | PyTorch FP64 참조, Wagner exact 커널 | 정확성 기준과 base code 성능 |
| S1 Fused eager | grid `[B,K]`, 위치마다 block 1개. residual 합·샘플링을 한 커널로 결합해 `[B,K,V]` 중간 행렬과 CPU 동기화 제거 | 커널 수·바이트 감소, batch 지원 |
| S2 Lazy | 수락 판정 → 거부 행(또는 bonus 행)만 처리. 거부 위치는 GPU에 유지하고 고정 grid로 실행 | 읽는 바이트를 1/K 수준으로 감소 |
| S3 Multi-block lazy | 거부 행 하나를 G개 block이 나눠 읽음: 블록별 부분합 → 구간 선택 → 구간 내 탐색 | 작은 B에서 병렬성 회복 |
| 공통 최적화 | 128-bit vectorized load, warp-shuffle reduction, block/tile 크기 tuning, 2-pass 데이터의 L2 재사용 | 단계별 ablation으로 효과 분리 |
| 선택 규칙 | B·K·V로 S1/S2/S3 중 하나를 고르는 간단한 규칙 | 학습에 쓰지 않은 shape에서 평가 |

FlashInfer의 top-k 커널은 이미 한 행을 여러 CTA로 처리한다. 따라서 multi-block 기법 자체의 새로움은 주장하지 않는다. 이를 speculative sampling의 lazy 경로에 적용했을 때 **어떤 조건에서 이득인지**를 보이는 것이 목표다.

### 4. 평가 계획

- **정확성:** FP64 참조로 수락 길이와 출력 구조를 대조한다. 작은 V에서 10만 회 이상 샘플링해 출력 분포(첫 토큰 = p₀, 수락률 = 1−TV(p₀,q₀), 조건부 분포)를 total variation과 신뢰구간으로 검정한다. 현재 참조 구현과 세 baseline 래퍼는 첫 토큰 분포·수락률 검정을 통과했다.
- **성능:** B∈{1,4,16,64}, K∈{2,4,8}, V∈{32768, 131072, 151936}의 대표 shape. 합성 입력 `q=(1−λ)p+λr`로 p/q 유사도를 바꾸고, 후보는 실제로 q에서 뽑아 실측 수락 길이를 기록한다. warm-up 후 CUDA events, 독립 세션 5회 이상, 전략 순서 무작위, median/p95와 paired speedup 신뢰구간을 보고한다.
- **비교:** base code(Wagner, PyTorch 참조) 대비 speedup과 기존 GPU 구현(FlashInfer, vLLM 이식본) 대비 우열을 함께 제시한다. 열세인 구간도 원인과 함께 보고한다.
- **분석:** Nsight Compute로 DRAM throughput, occupancy, register/spill을 수집해 단계별 Roofline 위치를 그린다. 카운터 권한이 없으면 측정 시간과 계산한 바이트의 분석적 Roofline과 block 수 sweep으로 대체한다.
- **환경·확장:** 단일 GPU(주 장비 RTX A6000, 가능하면 Blackwell RTX PRO 6000), CUDA 12.8, PyTorch 2.8 extension. 선택 확장으로 Qwen2.5-0.5B→1.5B의 실제 분포 재실행과 전체 decoding 중 sampler 비율을 측정한다.

**기대 산출물:** 정확한 CUDA sampler(S1–S3), ablation과 Roofline 분석, B·K·V별 최적 전략 지도, 재현 가능한 벤치마크 코드.

### 5. 작업 계획

1인 수행. 날짜는 한국 시간 기준 완료 예정일이다. 환경 구축, FP64 참조, 측정 도구, baseline 래퍼와 실행 경로 분석은 완료했다.

| 완료일 | 작업과 산출물 |
|---|---|
| 11/15 | S1 fused eager, S2 lazy 구현과 정확성 테스트. Wagner·PyTorch 대비 1차 speedup |
| 11/22 | 공통 최적화 ablation, S3 multi-block lazy, Nsight Compute 수집과 Roofline |
| 11/29 | FlashInfer·vLLM 비교, 전략 지도와 선택 규칙. (선택) 실제 모델 분포 재실행 |
| 12/04 → 12/07 | 결과 정리와 영어 5분 발표 자료 → 최종 발표 |
| 12/13 | 최종 보고서(본문 7쪽 이내)와 재현 코드 제출 |

### 6. 참고문헌

[1] Y. Leviathan, M. Kalman, Y. Matias. Fast Inference from Transformers via Speculative Decoding. ICML 2023.  
[2] D. Wagner et al. Optimized Speculative Sampling for GPU Hardware Accelerators. EMNLP 2024. github.com/dwgnr/optimized-speculative-sampling  
[3] FlashInfer, chain_speculative_sampling (v0.7.2.post1). docs.flashinfer.ai  
[4] vLLM, v1 rejection sampler (vllm/v1/sample/rejection_sampler.py). github.com/vllm-project/vllm  
[5] S. Williams, A. Waterman, D. Patterson. Roofline: An Insightful Visual Performance Model for Multicore Architectures. CACM 2009.  
[6] NVIDIA. Nsight Compute Profiling Guide. docs.nvidia.com/nsight-compute
