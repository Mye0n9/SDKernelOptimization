# 최종 발표 자료 (12/07 발표)

이 폴더에는 5분 발표에 쓸 그림, 대본, 숫자 출처를 모아 두었습니다. 내용은 12/04 측정까지 반영했습니다.
그림의 원본 생성 코드는 아래 두 파일입니다.
- `figures/src/fig_concepts_1130.py`: 개념도 c1–c6
- `figures/src/fig_results_1130.py`: 결과 그림 f1–f22

이 폴더의 그림은 `figures/out/`에서 복사한 것입니다. 그림을 다시 만들면 여기에도 다시 복사해야 합니다.

| 파일 | 내용 |
|---|---|
| `FLOW.md` | 발표 흐름 (배경 → 공백 → 목적 → 방법 → 결과 → 의의), 절별 한 줄 답, 연결 문장 |
| `script.md` | 슬라이드별 대본(약 5분 20초), 예상 질문과 답, 말하지 않을 것 |
| `slides/01–09_*.png/pdf` | 본 슬라이드 그림 9장 |
| `backup/B01–B16_*.png/pdf` | 질문 대비 그림 |

## 발표 흐름과 그림

| # | 절 | 그림 | 원본 |
|---|---|---|---|
| 01 | 1. 연구 배경: speculative decoding과 검증 | `slides/01_background_sd_overview` | `c1130_c1_sd_overview` |
| 02 | 2. 연구 공백 ①: 검증 커널 (네 조건을 모두 만족하는 구현 없음) | `slides/02_gap_related_work` | `c1130_c4_related` |
| 03 | 2. 연구 공백 ②: loop (GPU 74% 대기, draft 65% 낭비) | `slides/03_gap_loop_bottlenecks` | `c1130_c2_sequential_parts` |
| 04 | 3. 연구 목적: 한 줄 목표 + 문제 3개 → 방법 3개 (S4, step CUDA Graph, K 선택) | `slides/04_objective` | `c1130_c5_objective` |
| 05 | 4. 연구 방법: step CUDA Graph, S4, K 선택 | `slides/05_method_three_fixes` | `c1130_c3_three_fixes` |
| 06 | 5. 핵심 결과 ①: 검증 커널 (FlashInfer, SonicSampler, Wagner, HF와 비교) | `slides/06_result_kernel_vs_baselines` | `r1130_f19_kernel_vs_all` |
| 07 | 5. 핵심 결과 ②: 전체 decoding 시간 (HF, HF+Wagner, HF+S4, 우리 loop + FlashInfer/Sonic/S4) | `slides/07_result_end_to_end_vs_baselines` | `r1130_f20_e2e_vs_all` |
| 08 | 5. 핵심 결과 ③: ablation (loop > K > 커널) | `slides/08_result_ablation` | `r1130_f9_ablation_e2e` |
| 09 | 6. 연구 의의: 기여, 한계, 다음 단계 | `slides/09_significance` | `c1130_c6_significance` |

| backup | 내용 | 원본 |
|---|---|---|
| B01 | SD를 안 쓰는 target 단독 decoding 대비 (1.5B·7B × B=1·64), 검증만 바꿨을 때 전체 시간 | `r1130_f17_vs_ar` |
| B02 | SonicSampler 공식 코드 대비 검증 시간, top-128 절단으로 버려지는 확률 질량 | `r1130_f15_sonic` |
| B03 | Wagner 공식 코드 대비 GPU 시간 분해와 데이터셋별 지연 | `r1130_f16_wagner` |
| B04 | 데이터셋별 개선 폭 (ShareGPT, HumanEval, GSM8K) | `r1130_f13_datasets` |
| B05 | K 선택 (K=2–8 전체 시간) | `r1130_f14_kselect` |
| B06 | ablation 파트별 시간 (draft, target, 검증, update, GPU 대기) | `r1130_f10_ablation_parts` |
| B07 | ablation 세션 10개 분포 | `r1130_f11_ablation_consistency` |
| B08 | 전체 방법 세션 10개 분포 | `r1130_f12_e2e_consistency` |
| B09 | 검증 시간 분해 (softmax 비중 64–96%) | `r1130_f2_verify_breakdown` |
| B10 | Nsight Compute: SM 활성 비율, DRAM 트래픽 | `r1130_f3_ncu` |
| B11 | 검증 단계 추가 메모리 | `r1130_f8_memory` |
| B12 | S1–S4 전략별 커널 배율 (workload 8개 기하평균) | `r1130_f1_kernel_speedup` |
| B13 | 전체 시간: HF, 우리 loop K=8/K=2 (초 단위) | `r1130_f7_e2e_time` |
| B14 | 7B target에서 draft 0.5B vs 1.5B: K별·batch별 target 단독 대비 배율 | `r1130_f21_draft_size` |
| B15 | 결과 요약 표 (커널, 전체 시간, ablation, 한계) | `r1130_f18_summary` |
| B16 | 같은 Graph loop·같은 K에서 검증만 교체한 step 구성: 검증 5–10배 ↓, step 0–2.6% ↓ | `r1130_f22_verify_swap` |

## 핵심 숫자와 출처
조건은 모두 같습니다: RTX 3090, Qwen2.5, T=1, 전체 vocab(V=151,936), exact 검증.
전체 시간은 ShareGPT 데이터, 요청당 128토큰, 서로 다른 프롬프트로 10번 잰 평균 ± 표준편차입니다.
배율은 같은 세션끼리 짝지어 계산했습니다.
PROGRESS 절 번호는 저장소 루트의 `PROGRESS.md` 기준입니다.

| 항목 | 값 | 출처 (results/ · PROGRESS) |
|---|---|---|
| 검증 커널 S4 vs softmax+FlashInfer (workload 8개 기하평균) | B=1 4.4배, B=64 9.7배 | `spec_workloads/` · §5.7 |
| 같은 조건 (ShareGPT 덤프, CUDA Graph timer) | B=1 5.6배 (184 → 33 µs), B=64 9.9배 (4437 → 447 µs) | `sonic_compare/b04/ours.csv` · §5.14 |
| vs HF `_speculative_sampling` (B=1, GPU 시간) | 6.4배 (193 → 30 µs) | `wagner_compare/b16/` · §5.15 |
| vs SonicSampler (노이즈 재생성 포함) | 2.4–4.6배 (B=1–64), Sonic은 확률 질량 평균 4.2%를 버림 | `sonic_compare/b04/` · §5.14 |
| vs Wagner et al. 2024 (B=1) | 지연 15–18배, GPU 시간 17–19배 (05 슬라이드: ShareGPT GPU 시간 17.2배), 수락 길이는 통계적으로 같음 | `wagner_compare/b16/` · §5.15 |
| 기존 loop step (B=1, K=8) | 180 ms 중 GPU 47 ms (74% 대기), CUDA Graph 적용 후 41 ms (4.4배) | `framework_gaps/b28/x6_ablation_parts_n10.csv` · §5.12 |
| 검증 (B=64, K=8, loop 안) | 4.47 → 0.45 ms, DRAM 3,575 → 371 MiB, 추가 메모리 0.96 GiB → 0 | 같은 파일 (시간), Nsight Compute (DRAM, 그림 B10) · §5.12 |
| 전체 시간 B=1 vs HF assisted generation | 3.65 ± 0.26 s → 1.01 ± 0.07 s = 3.6 ± 0.4배 (최소 3.3배) | `framework_gaps/b28/x5_e2e_n10_summary.csv` · §5.12 |
| 전체 시간 B=1, 검증만 교체 (HF generate 안) | HF+Wagner 0.97 ± 0.10배, HF+S4 0.96 ± 0.11배 (HF 3.51 s 대비, 개선 없음) | `framework_gaps/b06/x9_hfswap_n10*` · §5.17 |
| 전체 시간 B=1, 우리 loop (Graph, K=2) + 검증 | FlashInfer 3.31배, Sonic 3.38배 (환산), S4 3.46 ± 0.18배 (HF 대비, 같은 job) | `b06/x9_hfswap`, `b04/x9_sonic` · §5.17 |
| 전체 시간 B=64, 우리 loop + 검증 | FlashInfer 2.02배, Sonic 2.03배 (환산), S4 2.07 ± 0.19배 (기존 loop 대비) | 같은 파일 · §5.17 |
| 전체 시간 B=64 vs 기존 loop | 15.17 s → 7.45 s = 2.0 ± 0.2배 | 같은 파일 |
| 데이터셋 (B=1 / B=64) | HumanEval 3.7 / 1.8배, GSM8K 3.9 / 1.9배 | `framework_gaps/b09/data_*/` · §5.13 |
| Ablation 단독 효과 (B=1 / B=64, 기존 loop 대비) | Graph 3.77 / 1.36배, K=2 1.77 / 1.94배, S4 1.05 / 1.04배, 셋 모두 6.52 / 2.04배 | `framework_gaps/b28/x6_ablation_e2e_n10_summary.csv` · §5.11–5.12 |
| 한계: target 단독 decoding (CUDA Graph) 대비 | 1.5B 0.91배 / 0.30배, 7B 1.51 ± 0.11배 / 0.48배 (B=1 / B=64) | `framework_gaps/b16`, `b26`, `b27/x9_baselines*` · §5.16 |
| draft 크기 (7B target, target 단독 대비) | B=1 최적: 0.5B K=4 1.51 ± 0.11배, 1.5B K=2 1.31 ± 0.11배 · B=32: 0.59 / 0.51배 · B=64: 0.45배 / OOM | `framework_gaps/*/x9_pair7b_*` · §5.18 |
| 검증만 교체한 step (Graph loop, FI → S4) | B=1: K=2 1.0% (95% CI −0.9–2.8%), K=8 0.0% · B=64: K=2 1.6% (1.4–1.9%), K=8 2.6% (2.2–3.0%) | `framework_gaps/b28/x6_ablation_parts_n10.csv` · §5.12 |
| 한계: 같은 loop에서 검증만 교체 | Wagner, HF, FlashInfer 0.98–1.02 (차이 없음), Sonic 1.02–1.10 (편차 안) | `framework_gaps/b16`, `b04/x9_*` · §5.16 |

## 숫자 사용 규칙
- HF 대비 배율은 독립 측정 두 번을 묶어 ‘3.5–3.6배’로 말합니다: `x5_e2e_n10` 3.63 ± 0.30배, `x9_hfswap_n10` 3.46 ± 0.18배.
- Sonic의 전체 시간 배율은 환산값입니다(Sonic 전용 환경 job에서 세션별로 짝지은 S4/Sonic 비율 × 이 job의 S4 배율).
- 논문에 보고된 배율과 직접 비교하지 않습니다. 같은 조건에서 다시 잰 값만 씁니다.
- 커널 배율을 말할 때는 기준(softmax+FlashInfer)과 B를 함께 말합니다.
