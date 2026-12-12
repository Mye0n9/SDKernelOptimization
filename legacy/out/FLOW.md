# 발표 흐름 (12/07, 약 5분, 본 슬라이드 9장)

발표는 6개 절로 진행합니다: 배경 → 공백 → 목적 → 방법 → 결과 → 의의.
각 절은 앞 절의 질문에 답하고, 다음 절로 넘어가는 한 문장으로 끝납니다.
대본은 `script.md`, 숫자 출처는 `README.md`에 있습니다.

| 절 | 질문 | 한 줄 답 | 슬라이드 | 시간 |
|---|---|---|---|---|
| 1. 연구 배경 | 왜 중요한가? | LLM 생성은 토큰을 하나씩 만들어 느리다. Speculative decoding(SD)은 출력 분포를 바꾸지 않고 target forward 횟수를 줄이는 대표 방법이다. 주요 서빙 엔진(vLLM, SGLang, TensorRT-LLM)이 지원하고, 검증은 매 step 실행된다. | 01 | 35초 |
| 2. 연구 공백 | 기존 연구의 한계는? | ① 커널: exact, logits 입력, CUDA Graph, batch를 모두 만족하는 검증 구현이 없다. ② loop: HF 기준 step 180 ms 중 GPU는 47 ms만 일하고(74% 대기), K=8이면 draft의 65%를 버린다. | 02, 03 | 70초 |
| 3. 연구 목적 | 무엇을 해결하려는가? | 출력 분포를 바꾸지 않고, 시간이 실제로 쓰이는 검증과 loop를 빠르게 한다. 문제 3개를 방법 3개에 하나씩 대응시킨다: 확률 메모리 왕복 → S4, CPU launch(GPU 74% 대기) → step CUDA Graph, draft 65% 낭비 → tokens/s 기준 K. | 04 | 20초 |
| 4. 연구 방법 | 어떻게 연구했는가? | ① step 전체 CUDA Graph(CPU 동기화 0), ② logits에서 바로 검증하는 S4 커널(확률 텐서 없음), ③ tokens/s 기준 K 선택. 공개 코드 4종(HF, Wagner, FlashInfer, SonicSampler)을 같은 GPU, 같은 입력으로 다시 재서 비교한다. | 05 | 45초 |
| 5. 핵심 결과 | 무엇을 발견했는가? | 커널: S4가 비교한 모든 구현보다 2.4–18배 빠르다. 전체 시간: HF 대비 3.5–3.6배(batch 1), 기존 loop 대비 2.0배(batch 64). 하지만 HF에 커널만 바꾸면 개선이 없다(0.96–0.97배). 이득은 loop 구조 3.8배 > K 1.8배 > 커널 1.05배 순이다. | 06, 07, 08 | 110초 |
| 6. 연구 의의 | 어떤 가치를 가지는가? | exact 검증 구현 중 가장 빠르고 추가 메모리가 0이다. "커널보다 loop를 먼저 고쳐야 한다"는 것을 수치로 보였다. 한계: SD 자체의 이득은 7B target, batch 1에서만 있다(1.51배). batch 32 이상에서는 target 단독이 더 빠르다. | 09 | 40초 |

합계는 약 5분 20초입니다. 시간이 부족하면 03 슬라이드를 25초로 줄이고, 08 슬라이드는 "loop > K > 커널" 한 문장만 말합니다.

## 절 사이 연결 문장
- 1 → 2: "그런데 실제로 이 검증과 loop를 재 보면, 기존 구현에는 두 가지 빈틈이 있습니다."
- 2 → 3: "그래서 저희는 세 가지 빈틈을 각각 하나의 목표로 바꿨습니다."
- 3 → 4: "목표마다 방법을 하나씩 만들었습니다."
- 4 → 5: "이제 각 방법이 기존 구현보다 얼마나 빠른지, 같은 GPU에서 다시 잰 결과입니다."
- 5 → 6: "정리하면, 이 결과가 가지는 의미와 보여주지 못하는 것은 다음과 같습니다."

## 슬라이드와 그림 원본

| # | 절 | 파일 (`slides/`) | 원본 (`figures/out/`) |
|---|---|---|---|
| 01 | 배경 | `01_background_sd_overview` | `c1130_c1_sd_overview` |
| 02 | 공백 ① 커널 | `02_gap_related_work` | `c1130_c4_related` |
| 03 | 공백 ② loop | `03_gap_loop_bottlenecks` | `c1130_c2_sequential_parts` |
| 04 | 목적 | `04_objective` | `c1130_c5_objective` |
| 05 | 방법 | `05_method_three_fixes` | `c1130_c3_three_fixes` |
| 06 | 결과 ① 검증 커널 | `06_result_kernel_vs_baselines` | `r1130_f19_kernel_vs_all` |
| 07 | 결과 ② 전체 시간 | `07_result_end_to_end_vs_baselines` | `r1130_f20_e2e_vs_all` |
| 08 | 결과 ③ ablation | `08_result_ablation` | `r1130_f9_ablation_e2e` |
| 09 | 의의 (기여, 한계, 다음 단계) | `09_significance` | `c1130_c6_significance` |
