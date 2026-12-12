# P1 결과: baseline 실제 실행 경로

**작성일:** 2026-11-02  
**연결 문서:** `pre_analysis.md` §3, `results/baseline_manifest.csv`  
**실행:** n02, RTX A6000 (sm_86, 84 SM, L2 6 MiB), driver 550.127.05, torch 2.8.0+cu128, Slurm job 283193  
**원시 자료:** `results/p1/n02/{summary,kernels}.csv`, trace `results/traces/p1/n02/*.json` (git 제외)

> 아래 시간은 **profiler를 켠 상태의 CUPTI kernel 시간**(5회 평균, λ=0.5 합성 입력)이다.
> 실행 경로를 설명하기 위한 값이며, 성능 비교 결과로 인용하지 않는다(pre_analysis §4).

## 1. 결론

| Baseline | 버전 | 보정 계산 전략 | kernel 수/호출 | Host 동기화 | Batch |
|---|---|---|---|---|---|
| Wagner exact | `823428f` | **Eager.** K개 위치 × V 전체의 비율 p/q와 residual을 `[B,K,V]` 버퍼 2개에 기록 | 32 | 있음 (sync 3회, DtoH 1회) | **B=1만 올바름** |
| FlashInfer | v0.7.2.post1 | **Lazy + 단일 fused kernel.** 수락 판정 후 최초 거부 행(또는 bonus 행) 하나만 V를 읽음 | 1 (+출력 초기화 2) | 없음 | 임의 B |
| vLLM v1 | `5689c27` | **Eager.** 모든 (요청, 위치)의 보정 토큰을 수락 판정 전에 샘플링. bonus도 항상 샘플링 | 9 | 없음 | 임의 B (ragged) |

- pre_analysis §1의 "보정 토큰을 미리 계산하는 구현"은 **Wagner와 vLLM에 실제로 존재**한다.
- 그러나 **최신 fused baseline인 FlashInfer는 이미 lazy**다. 따라서 §9 결정표의 셋째 행("최신 baseline이 이미 같은 lazy 처리")에 해당한다. "lazy가 새로운 최적화"라는 주장은 쓸 수 없다.
- FlashInfer의 lazy는 **요청당 block 1개(grid=[B])**로 V 전체를 처리한다. 작은 B에서 GPU 대부분이 노는 구조라 새 병목 후보가 된다(§4).

## 2. pre_analysis §3 질문별 증거

| 질문 | Wagner | FlashInfer | vLLM |
|---|---|---|---|
| 모든 후보 위치의 residual/보정 토큰을 미리 계산하는가? | 예. `sampling_kernel` grid `[B,K]`가 K행 모두 residual을 `p_prime_full`에 기록 (`.cu:49-50`). 샘플링 자체는 선택된 행 하나만 `torch::multinomial` (`:128-132`) | 아니오. 수락 루프에서 `pos`를 정한 뒤 그 행만 읽음 (`sampling.cuh` ChainSpeculativeSampling) | 예. `sample_recovered_tokens_kernel` grid `[B,K]` (`rejection_sampler.py:544`, 커널 `:1071`) |
| 수락 판단에 전체 V 크기의 비율 행렬을 만드는가? | 예. `probability_ratio_full [B,K,V]`를 쓰고 후보 BK개만 gather (`:49`, `:116`) | 아니오. 후보 확률 2개만 load | 아니오. 후보 확률만 load (`:896` 커널) |
| 거부 시 어느 위치의 p/q 행을 읽는가? | `n_matches` 행. 단 `.item()`으로 CPU가 위치를 읽은 뒤 선택 | `pos` 행 (GPU 내부). 전부 수락이면 target K행만 | 모든 행을 미리 처리하고, 거부 위치의 결과만 사용 |
| Greedy에서 softmax를 생략하는가? | 해당 없음 (항상 softmax) | 해당 없음 (확률 입력 API) | 예. all-greedy면 `target_probs` 계산 생략 (`:500-501`) |
| CPU 동기화가 hot path에 있는가? | 예. `cudaDeviceSynchronize()` (`:107`), `.item<int>()` (`:119`) | 없음 | `rejection_sample` 안에는 없음 |
| 정규화·bonus·난수는 어디서 실행되는가? | softmax 2회가 함수 안 (`:93-94`, 단위 B). 난수 `rand_like`, `multinomial` | kernel 안 Philox. 정규화는 residual 합을 block reduce | target softmax `:501`(단위 B). uniform `[B*K]`, Exp(1) 노이즈 `[B,V]` 2개(보정·bonus). bonus는 main Sampler(`:168`) |

## 3. Trace 수치 (profiler on, n02)

| Sampler | B | K | V | 주요 kernel (grid) | GPU μs/호출 | 추가 메모리 |
|---|---|---|---|---|---|---|
| Wagner | 1 | 4 | 32768 | `sampling_kernel` [1,4] 71 μs + softmax·reduce 등 31개 | 169 | 2.4 MiB |
| Wagner | 1 | 4 | 131072 | `sampling_kernel` [1,4] 303 μs + 기타 | 465 | 9.5 MiB |
| FlashInfer | 1 | 4 | 32768 | `ChainSpeculativeSampling` [1] 17 μs | 19 | 0 |
| FlashInfer | 1 | 4 | 131072 | `ChainSpeculativeSampling` [1] 57 μs | 60 | 0 |
| FlashInfer | 16 | 4 | 131072 | `ChainSpeculativeSampling` [16] 94 μs | 97 | 0 |
| FlashInfer | 64 | 8 | 131072 | `ChainSpeculativeSampling` [64] 165 μs | 168 | 0 |
| vLLM | 1 | 4 | 131072 | recovered [1,4] 55 μs + 노이즈·argmax | 79 | 1.5 MiB |
| vLLM | 16 | 4 | 131072 | recovered [16,4] 120 μs + 노이즈 ≈ 86 μs | 229 | 24 MiB |
| vLLM | 64 | 8 | 131072 | recovered [64,8] 885 μs + 노이즈 ≈ 350 μs + argmax 66 μs | 1308 | 96 MiB |

래퍼가 만드는 비용(입력 layout 변환, log 변환)은 `prepare` 단계로 분리해 측정 구간 밖에 두었다. 처음 trace에서는 이 비용이 섞여 vLLM 추가 메모리가 최대 352 MiB로 보였다.

## 4. 해석

**메모리 읽기량 추정** (V=131072, FP32 한 행 = 512 KiB):

- **vLLM (B=64, K=8):** 보정 kernel이 p/q의 BK행 전체(약 512 MiB)를 읽는다. 885 μs면 약 600 GB/s로, A6000 최대 대역폭(약 768 GB/s)에 가까운 **메모리 bound**이다. 필요한 양의 약 K배를 읽으므로 eager 낭비가 그대로 시간으로 나타난다. Exp(1) 노이즈 `[B,V]` 생성 비용(약 350 μs)도 보정 kernel의 40% 수준으로 작지 않다.
- **FlashInfer (B=64):** 요청당 최대 2행 × 2 pass를 읽는다(2번째 pass는 조기 종료). 165 μs면 대략 수백 GB/s 수준이다.
- **FlashInfer (B=1):** 읽는 양은 2 MiB 이하인데 57 μs가 걸린다. 1 block이 84 SM 중 하나만 쓰는 **지연/병렬성 bound**로 보인다. 이 해석은 ncu의 SM 사용률·대역폭 지표로 확인해야 한다(P2).

**연구 질문에 대한 함의:**

1. "eager vs lazy"는 기존 구현 사이에 이미 존재하는 차이다(vLLM eager, FlashInfer lazy). 비교 자체는 의미가 있지만 lazy의 최초 제안을 주장할 수 없다(proposal §3과 일치).
2. 새 기여 후보는 **lazy 경로의 small-B 병렬성**이다. 거부 행 하나의 V-reduction과 샘플링을 여러 block에 나누는 방식(split-V)이 B가 작을 때 지연을 줄이는지 확인할 가치가 있다. 반대로 B가 크면 grid=[B]로도 GPU가 차므로 이점이 사라질 수 있다. 이는 proposal의 "입력 조건별 성능 전환" 질문을 **eager/lazy 축에서 단일 block/다중 block 축으로 옮기는 것**이다.
3. eager 쪽에서는 보정 kernel만이 아니라 **난수 노이즈 생성**도 큰 비용이다. 공정한 비교를 하려면 RNG 포함 여부를 분리해 측정해야 한다(pre_analysis §6).

## 5. 통과 조건 점검

| 조건 | 상태 |
|---|---|
| baseline이 eager인지 lazy인지 재현 가능한 trace로 설명 | 충족. 위 표 + `results/p1/n02/kernels.csv`, `bench/p1_trace.py` |
| 핵심 중간 행렬 존재 여부 | 충족. Wagner `[B,K,V]` 2개. FlashInfer 없음. vLLM은 노이즈 `[B,V]` 2개 |
| CPU 동기화 존재 여부 | 충족. Wagner만 있음 |
| 이미 lazy인 경로를 eager로 가정하지 않음 | 충족. FlashInfer는 lazy로 분류 |
| 래퍼가 올바른 분포를 내는지 | 충족. `tests/test_baselines.py` 4/4 통과 (첫 토큰 분포 = p₀, 수락률 = 1−TV) |

## 6. 한계

- profiler-on 단일 실행 수치이며, 분산·신뢰구간이 없다. 성능 비교는 P2/P4에서 `bench/harness.py`로 다시 측정한다.
- A6000(n02)만 확인했다. n03(Blackwell)은 GPU가 비지 않아 미확인이다.
- vLLM은 전체 엔진이 아니라 고정 commit의 Triton 커널 이식본이다. target softmax(단위 B)는 제외했다.
- FlashInfer 실험 기준은 설치본 v0.7.2.post1이다. main(`49bee64`)은 첫 pass reduction이 이미 더 최적화돼 있어 결과가 다를 수 있다.
- λ=0.5 하나만 썼고, 실제 수락 길이 분포는 기록하지 않았다. 수락 패턴별 차이는 P4에서 다룬다.
- nsys가 없어 `torch.profiler`(CUPTI activity)로 대체했다. ncu 카운터는 권한 제한(`RmProfilingAdminOnly: 1`)으로 아직 수집하지 못했다.

## 7. P2로 넘길 항목

1. FlashInfer B=1~16에서 SM 사용률·DRAM 대역폭 확인 (ncu 권한 필요, 없으면 B별 시간 곡선으로 대체)
2. B·V별 FlashInfer / vLLM 시간 곡선을 profiler-off로 측정 (`run_paired`)
3. 단위 B(softmax 포함) 비용이 sampler 대비 얼마인지 측정 → 관심 구간 비율 f의 기초 자료
