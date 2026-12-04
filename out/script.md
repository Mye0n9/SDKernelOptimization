# 5분 발표 대본: Speculative Decoding 검증과 decoding loop 최적화 (RTX 3090)

발표 길이는 약 5분이고, 본 슬라이드는 8장입니다(5번과 6번이 40초로 늘어 전체는 약 5분 15초). 그림은 `slides/`에 있고, 질문 대비 그림은 `backup/`에 있습니다.
괄호 안의 시간은 슬라이드별 목표 시간입니다. 숫자는 모두 RTX 3090, Qwen2.5에서 잰 값입니다. 출처는 `README.md`에 있습니다.

---

## 0. 제목 (10초)
> 안녕하세요. 저희는 speculative decoding의 검증 단계와 decoding loop 전체를 GPU에서 빠르게 만드는 작업을 했습니다.
> 출력 분포는 바꾸지 않는 exact 방식을 유지합니다.

---

## 1. Speculative decoding 소개 (40초) · `slides/01_sd_overview`
> Speculative decoding은 작은 draft 모델이 토큰 K개를 먼저 추측하고, 큰 target 모델이 이를 한 번의 forward로 확인하는 방법입니다.
> 검증 단계에서는 앞에서부터 확률 비 p/q로 수락할지 정합니다. 처음 거부된 자리에서는 max(p−q, 0) 분포로 보정 토큰을 뽑습니다.
> 이렇게 하면 결과 분포가 target 모델과 정확히 같습니다.
> 그림의 예에서는 target forward 한 번으로 토큰 3개를 얻습니다. 속도 이득은 target forward 횟수가 줄어드는 데서 나옵니다.
> 저희는 이 과정 중 세 번째인 검증과, 이 과정을 반복하는 loop 전체를 다룹니다.

## 2. Related works (45초) · `slides/02_related_work`
> 검증 커널은 이미 여러 구현이 있습니다. 같은 3090, 같은 입력으로 공개 코드를 직접 다시 쟀습니다.
> HF와 Wagner는 exact이지만 batch 1 전용이고, 내부에서 CPU와 동기화하기 때문에 CUDA Graph에 넣을 수 없습니다.
> FlashInfer는 FP32 확률 텐서를 입력으로 받습니다.
> 최신 연구인 SonicSampler는 빠르지만 상위 128개 후보만 남기므로, 전체 vocab 샘플링에서는 exact가 아닙니다. ShareGPT 기준으로 평균 4.2%의 확률 질량을 버립니다.
> 저희 S4는 다섯 조건을 모두 만족하는 유일한 구현입니다. exact이고, logits를 바로 받고, CUDA Graph에 들어가고, batch를 지원합니다.
> step 전체를 CUDA Graph로 잡는 방식(TensorRT-LLM)과 K 선택(SmartSpec 등)은 기존 아이디어이고, 저희는 이를 HF 연구 loop에 적용했습니다.

## 3. Method ①: 문제 (35초) · `slides/03_method_problem`
> 기존 HF 방식 loop를 프로파일링했습니다. K=8, batch 1에서 step 하나가 180 ms인데, GPU가 실제로 계산하는 시간은 47 ms뿐입니다.
> 나머지 74%는 GPU가 CPU를 기다리는 시간입니다. 토큰 하나를 만드는 데 kernel을 약 1,500개씩 하나하나 launch하기 때문입니다.
> 순차적인 부분은 세 군데입니다. step loop 자체, softmax 결과를 메모리에 썼다가 다시 읽는 검증, 그리고 K=8로 추측한 draft의 65%가 버려지는 낭비입니다.

## 4. Method ②: 세 가지 개선 (50초) · `slides/04_method_three_fixes`
> 첫째, step 전체를 CUDA Graph 하나로 잡았습니다. 수락 길이 계산과 cache 갱신까지 모두 GPU 안에서 처리해서 CPU 동기화를 0번으로 만들었습니다. step이 180 ms에서 41 ms로, 4.4배 줄었습니다.
> 둘째, Logits-Fused 검증 커널 S4입니다. logits를 받아 chunk 단위 online softmax로 바로 수락 여부를 판정합니다. 확률 텐서는 메모리에 쓰지 않습니다.
> batch 64에서 검증 시간이 4.47 ms에서 0.45 ms로 9.9배 줄었고, 추가 메모리는 1 GiB에서 0이 되었습니다.
> 셋째, K를 8에서 2로 줄였습니다. 수락되는 토큰 수는 조금 줄지만 draft forward가 크게 줄어 처리량이 1.6배 올랐습니다.

## 5. 결과 ①: 검증 커널, 기존 방법 전체와 비교 (40초) · `slides/05_result_kernel_vs_baselines`
> 비교한 모든 검증 구현을 같은 GPU와 같은 입력으로 다시 쟀습니다. 각 방법의 공식 코드를 썼습니다.
> 왼쪽은 batch 크기별 검증 시간입니다. 파란 선이 S4이고, 모든 batch에서 가장 아래에 있습니다.
> 오른쪽은 S4가 각 방법보다 몇 배 빠른지입니다.
> softmax + FlashInfer보다 batch 1에서 5.6배, batch 64에서 9.9배 빠릅니다.
> exact가 아닌 SonicSampler보다도 2.4–4.6배 빠릅니다.
> batch 1만 지원하는 HF 구현보다는 6.4배, Wagner보다는 17배 빠릅니다.
> 특히 Wagner와 HF는 내부에서 CPU와 동기화하기 때문에 CUDA Graph에 아예 들어갈 수 없습니다.

## 6. 결과 ②: 전체 decoding latency, 기존 방법과 비교 (40초) · `slides/06_result_end_to_end_vs_baselines`
> 이번에는 요청 하나가 토큰 128개를 만드는 전체 시간입니다. 서로 다른 프롬프트로 10번 재서 세션끼리 짝지어 비교했습니다.
> 왼쪽 세 막대는 Wagner 논문과 같은 방식입니다. HF generate는 그대로 두고 검증 함수만 Wagner 또는 S4로 바꿨습니다. 결과는 0.97배와 0.96배로, 커널만 바꿔서는 전체 시간이 거의 변하지 않습니다.
> 오른쪽 세 막대는 저희 loop입니다. step 전체 CUDA Graph와 K=2를 적용하면, 검증으로 FlashInfer, SonicSampler, S4 중 무엇을 써도 3.3–3.5배가 됩니다. S4가 가장 빨라 HF 대비 3.46배, 1.01초입니다.
> batch 64에서도 Graph 없는 기존 loop 대비 2.07배이고, 같은 loop의 FlashInfer와 Sonic보다 조금 빠릅니다.
> 즉 전체 시간 이득의 대부분은 loop 구조에서 나오고, S4는 그 위에서 exact를 지키며 가장 빠른 선택입니다.

## 7. Ablation (35초) · `slides/07_ablation`
> 세 가지를 하나씩 켜 보았습니다. batch 1에서는 CUDA Graph가 3.8배로 가장 크고, K 선택이 1.8배, S4가 1.05배입니다.
> batch 64에서는 K 선택이 1.9배로 가장 큽니다.
> S4는 검증 시간을 5–10배 줄이지만, 검증이 step 시간에서 차지하는 비중이 작아 전체 시간으로는 몇 %입니다.
> 셋을 모두 켜면 batch 1에서 6.5배, batch 64에서 2.0배입니다.

## 8. Conclusion + Limitations (40초) · `slides/08_conclusion_limitations`
> 정리하면, S4는 exact이면서 현재 비교한 커널 중 가장 빠르고 메모리를 추가로 쓰지 않습니다. 전체 decoding 시간은 HF 공식 대비 3.5–3.6배 빨라졌습니다(독립 측정 두 번).
> 한계도 분명합니다.
> 첫째, 같은 CUDA Graph로 최적화한 target 단독 decoding과 비교하면 SD 자체가 이득인 경우는 7B target, batch 1뿐이었습니다(1.5배). 1.5B target이나 batch 64에서는 target 단독이 더 빨랐습니다.
> 둘째, 커널 이득은 전체 시간에서는 몇 % 이하로 줄어듭니다.
> 셋째, 실제 서빙 엔진이 아닌 HF 기반 loop에서 GPU 한 종류로, chain 검증만 쟀습니다.
> 다음 단계는 vLLM 같은 엔진에 통합하고 tree 검증으로 확장하는 것입니다. 감사합니다.

---

## 예상 질문과 답 (backup 그림)

| 질문 | 답 | 그림 |
|---|---|---|
| SD를 안 쓰는 것보다 빠른가? | 같은 CUDA Graph로 최적화한 target 단독 대비, 0.5B→7B batch 1에서 1.51 ± 0.11배 빠릅니다(10번 모두). 0.5B→1.5B는 0.91배, batch 64는 0.30–0.48배로 손해입니다. draft가 target 대비 크거나 batch가 이미 GPU를 채우면 SD 이득이 사라집니다. | `backup/B01` |
| 더 큰 draft(1.5B)를 쓰면? | 7B target에서 1.5B draft는 수락 토큰이 10–15% 많지만 draft 비용이 약 3배라 모든 K에서 0.5B보다 느렸습니다(최적 1.31배 vs 1.51배, target 단독 대비). batch 32에서는 두 draft 모두 target 단독보다 느리고(0.59 / 0.51배), 1.5B→7B는 batch 64에서 24 GB에 들어가지 않습니다. | `backup/B14` |
| SonicSampler가 더 빠르지 않나? | 공식 코드를 같은 입력, 같은 timer로 돌렸을 때 S4가 2.4–4.6배 빨랐습니다(노이즈 재생성 포함). 단, 3090은 Sonic의 공식 지원 GPU가 아닙니다(sm90 표 차용, PDL 끔). Sonic은 상위 128개로 잘라서 exact가 아니고, 수락 길이도 짧습니다. 같은 loop에서 전체 시간은 S4가 평균 2–10% 빨랐지만 편차 범위 안입니다. | `backup/B02`, `B01` |
| Wagner와 무엇이 다른가? | Wagner는 exact이지만 확률 입력이 필요하고, batch 1 전용에 내부 동기화가 있어 CUDA Graph를 쓸 수 없습니다. 3090에서 S4가 15–18배 빨랐습니다. 이 조건에서는 Wagner가 HF 기준 구현보다도 느렸습니다(GPU 510 vs 193 µs). 수락 길이는 통계적으로 같습니다. | `backup/B03` |
| Wagner 논문은 HF 대비 1.2–10.9% 개선을 보고했는데? | 같은 방식(HF generate에 검증만 교체)으로 3090에서 쟀을 때 HF 대비 0.97 ± 0.10배로 개선이 없었습니다. S4를 같은 자리에 넣어도 0.96 ± 0.11배입니다. HF loop에서는 GPU가 대부분 CPU를 기다리기 때문에 검증 커널 차이가 드러나지 않습니다. 논문은 A100과 다른 모델로 쟀으므로 ‘논문이 틀렸다’가 아니라 ‘우리 조건에서는 재현되지 않았다’로 말합니다. | `slides/06` |
| 커널이 10배 빠른데 전체는 왜 몇 %인가? | step에서 검증이 차지하는 비중이 작기 때문입니다(Amdahl). 같은 loop에서 검증만 바꾸면 Wagner, HF, FlashInfer와 전체 시간 차이가 통계적으로 없습니다. 전체 이득은 CUDA Graph와 K 선택에서 나옵니다. | `backup/B01`, `B06` |
| 결과가 데이터에 따라 달라지나? | ShareGPT 3.6배, HumanEval 3.7배, GSM8K 3.9배(batch 1)로 비슷합니다. 최적 K도 세 데이터셋 모두 2–3입니다. | `backup/B04`, `B05` |
| 측정이 안정적인가? | 서로 다른 프롬프트로 10번 반복했습니다. 저희 방법의 변동계수(CV)는 batch 1에서 7%, batch 64에서 2%이고, HF는 9%입니다. 배율은 같은 세션끼리 짝지어 계산했습니다. | `backup/B07`, `B08` |
| CUDA Graph는 새로운 기법인가? | 아닙니다. TensorRT-LLM, µSmith가 이미 사용합니다. 저희 기여는 연구에서 가장 많이 쓰는 HF 경로에 batch>1, 동기화 0으로 적용하고, 그 손실(GPU 74% 대기)을 정량화한 것입니다. | `slides/03` |
| S1–S4 네 전략은 batch에 따라 어떻게 다른가? | workload 8개 기하평균 기준입니다. S3(Split-Lazy)는 작은 batch에서 FlashInfer 대비 약 5배 빠릅니다. S4는 batch가 커질수록 이득이 커져 B=1 4.4배, B=64 9.7배입니다. S1(Fused-Eager)은 큰 batch에서 오히려 느립니다. | `backup/B12` |
| 왜 softmax를 없애야 하나? | 검증 시간의 64–96%가 softmax와 FP32 확률 텐서를 메모리에 쓰고 읽는 데 듭니다. S4는 이 텐서를 만들지 않아 DRAM 트래픽이 3,575 MiB에서 371 MiB로 줄고 추가 메모리가 0입니다. | `backup/B09`, `B10`, `B11` |
| exact임을 어떻게 확인했나? | 같은 난수를 쓸 때 FP64 참조 구현과 토큰이 일치하는지 테스트했습니다(테스트 155개 통과). loop 정확성은 fp32에서 KL < 1e-7입니다. Wagner(exact)와 수락 길이가 통계적으로 같습니다(ShareGPT 2.905 vs 2.896, SE 0.062). | – |

## 말하지 않을 것
- "vLLM이나 실제 서빙 엔진보다 빠르다"는 말하지 않습니다. 엔진 전체는 재지 않았습니다.
- "CUDA Graph를 새로 제안했다"고 말하지 않습니다.
- 논문에 보고된 배율(Sonic 16배, Wagner 6–13%)과 저희 배율을 직접 비교하지 않습니다. 기준, 하드웨어, 측정 범위가 다릅니다.
- `f6_ladder`의 8.0배는 저희 dynamic loop 대비 값이라 쓰지 않습니다.
- HF 대비 배율은 독립 측정 두 번(3.63배, 3.46배)을 묶어 ‘3.5–3.6배’로 말합니다. 06 슬라이드 그림에는 3.46배, 07 슬라이드와 요약 표에는 3.6배로 나옵니다.
