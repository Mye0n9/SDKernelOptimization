# SDKernelOptimization

Exact chain speculative sampling 검증 단계(logits → tokens)의 CUDA 최적화.
draft 후보 K개를 target 분포로 수락/거부하고 보정·bonus 토큰을 뽑는 sampler를, 기존 구현(FlashInfer, vLLM)보다
빠르게 만드는 것이 목표다. 설계와 배경은 [design/proposal/proposal_final.md](design/proposal/proposal_final.md).
진행 상황, 결과, 새 서버로 옮기는 방법은 [PROGRESS.md](PROGRESS.md)에 정리한다.

## 기법 (키워드 이름)

| 키워드 | 내부 id | 핵심 |
|---|---|---|
| Baseline | s0 | FlashInfer, vLLM (logits 입력이면 PyTorch softmax를 앞에 붙임) |
| Fused-Eager | s1 | 커널 1개, (요청, 위치)마다 block 1개. 모든 위치의 보정 분포를 미리 계산 |
| Lazy | s2 | warp ballot으로 첫 거부 위치 j를 찾고 그 행만 읽음. 요청당 block 1개 |
| Split-Lazy | s3 | Lazy + 거부 행을 G개 block이 나눠 읽음 (2단계 scan, last-block 병합) |
| Logits-Fused | s4 | logits에서 바로: 구간별 online softmax → LSE 병합 → log-domain 수락 → lazy 샘플링. 확률 텐서 없음 |
| *(one-hot)* | `*_onehot` | draft가 결정적(n-gram, prompt lookup)일 때 q 텐서 없이 동작 (draft 행을 읽지 않음) |
| Greedy-Verify | greedy | temperature 0 검증: 행별 argmax를 G개 구간으로 나눠 계산, 첫 불일치에서 보정 |

결과 파일의 strategy 값은 내부 id를 쓰고, 표시할 때 `specsamp.names.label()`로 바꾼다.
Python API는 두 이름 모두 제공한다 (`kernels.split_lazy` = `kernels.s3_multiblock`).

## 구조

```
csrc/specsamp/        CUDA 커널 (kernels.cu, common.cuh)
specsamp/             Python API(kernels.py), FP64 reference, 기존 구현 래퍼, vLLM sampler 이식본
bench/                측정: percall(합성 입력), qwen_logits(실제 Qwen logits), spec_workloads(여러 SD 방식),
                      overhead(host/GPU 분해), cross_gpu(GPU 간 비교), *.sh(Slurm 제출)
tests/                정확성 (FP64 reference와 token 단위 대조, 분포 검사)
figures/              그림 소스(src)와 결과(out). bash figures/make_all.sh
results/              측정 결과 (csv/jsonl, 노드별 폴더)
design/               제안서, 사전 분석, 환경 설정 문서
```

## 환경

```bash
conda env create -f env/environment.yml      # 환경 이름: specsamp (CUDA 12.8, PyTorch 2.8)
source env/activate.sh                       # CUDA_HOME, TORCH_CUDA_ARCH_LIST(8.6;12.0), 노드별 빌드 캐시
bash env/fetch_third_party.sh                # Wagner 비교 대상 소스 (tests/test_baselines.py에 필요)
python -c "from specsamp import kernels; kernels.ext()"   # CUDA 확장 JIT 빌드 (처음 한 번 수 분)
```

FlashInfer는 [results/baseline_manifest.csv](results/baseline_manifest.csv)의 버전을 쓴다(env/environment.yml 참고).
모델과 데이터셋은 Hugging Face 캐시에 있으면 그것을, 없으면 내려받는다.

## 실행

정확성:

```bash
python -m pytest tests/ -q
```

측정 (Slurm). GPU 종류 이름 `RTX3090` / `RTX4090`(현재 클러스터), `A6000` / `PRO6000`(이전).
partition·gres·제외 노드·CPU·메모리는 [env/cluster.sh](env/cluster.sh) 한곳에서 정한다. 현재 클러스터 전체 재측정은 `bash bench/rerun_all.sh submit`:

```bash
bash bench/pipeline.sh <RTX3090|RTX4090|A6000|PRO6000> <tag>          # 합성 입력: 정확성 + 오버헤드 분해 + compare + sweep
bash bench/qwen_pipeline.sh <tag> RTX3090 RTX4090       # 실제 Qwen2.5 logits (0.5B→1.5B, 0.5B→7B)
bash bench/spec_pipeline.sh <tag> RTX3090 RTX4090       # 여러 speculative decoding workload (아래)
```

결과 정리:

```bash
python -m bench.percall merge --tag <tag> --kind {compare,sweep}
python -m bench.cross_gpu A6000=<tag> PRO6000=<tag>
python -m bench.qwen_logits report A6000=a6000_v2_ PRO6000=pro6000_v2_ --tag qwen_v1_
python -m bench.spec_workloads report RTX3090 RTX4090 --tag <tag>   # host 폴더는 GPU 이름으로 자동
bash figures/make_all.sh
```

## Speculative decoding workload (bench/spec_workloads.py)

workload = (데이터셋, draft 방식, temperature). `python -m bench.spec_workloads list`로 기본 목록을 본다.

| draft 방식 | 검증 입력 | 측정 구성 |
|---|---|---|
| `model-<pair>` 독립 draft 모델 (Qwen2.5 0.5B/1.5B/7B, SmolLM2 135M/1.7B) | dense (cand, d, t) | 기존 구현 vs Fused-Eager / Lazy / Split-Lazy / Logits-Fused |
| `ngram-<target>` prompt lookup decoding | one-hot (cand, t) | + 우리 커널의 one-hot 경로, vLLM NO_DRAFT_PROBS 경로 |
| T = 0 (greedy) | target logits | vLLM greedy vs Greedy-Verify |
| `external` (DFlash, EAGLE 등) | 직접 만든 파일 | `--external <name>=<path>` (형식은 모듈 docstring) |

데이터셋: ShareGPT(대화), HumanEval(코드), GSM8K(수학). temperature T > 0이면 logits를 1/T배 해서 저장한다.

## 측정 방법 요약

- 시간: CUDA Graph replay(= GPU 시간), 호출 단위 CUDA event, L2 cold(호출 전 flush) / warm 둘 다, 세션 5회,
  세션 안 전략 순서 무작위, 기준 대비 배율은 paired bootstrap 95% CI.
- 정확성: 같은 uniform을 넣은 FP64 reference와 token 단위 대조(CDF 경계 반올림 차이만 허용),
  커널 내부 Philox는 분포 검사.
