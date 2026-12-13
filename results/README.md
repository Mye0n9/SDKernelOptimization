# Results

Naming: the method was called "S4" during development. In these CSVs the label `s4` was renamed to `logit-fused` (e.g. `graph-K2-S4` → `graph-K2-logit-fused`) and the kernel name `s4_logits_kernel` in the Nsight Compute files to `logit_fused_verify_kernel`; the numbers are unchanged. Files cited from older commits still use the old labels.

Folder names are host names. All GPUs are RTX 3090. Files written by the current `bench/` scripts appear as
`results/<experiment>/<host>/...`.

The files listed below come from earlier runs of the previous project code. The measurement method is the same:
same inputs, timer, decoding loop, and verifier calls. Rows unrelated to logit-fused verification were removed. That code and the full
original results are in git history: commit `2427154` (paths below are relative to that commit, e.g.
`git show 2427154:results/sonic_compare/b09/ours.csv`).

## kernel/: per-call verification time and exactness

| File | Content | Source (commit 2427154) |
|---|---|---|
| `b09/kernel_fi_logit-fused.csv` | Softmax + FlashInfer vs logit-fused verification, B ∈ {1,4,16,64}, K = 8, 3 datasets | `results/sonic_compare/b09/ours.csv` (`bench.sonic_compare ours`) |
| `b28/kernel.csv`, `b26657a94cef/kernel.csv` | Softmax + FlashInfer vs vLLM main vs logit-fused verification, same inputs; two machines | `results/vllm_main_compare/b26657a94cef/`; b28 is at commit f8f5a2b, `legacy/results/vllm_main_compare/b28/` (`bench.vllm_main_compare bench`) |
| `b28/exact.csv`, `b26657a94cef/exact.csv` | vLLM main distribution test (V = 64, K = 2, n = 200k) | same |

- `ms` is the median time per call, from 20 calls captured in one CUDA Graph.
- `mean_accept` is the mean accepted count over 64 random seeds on the same inputs.

## memory/: extra GPU memory and DRAM traffic per call

| File | Content | Source (commit 2427154) |
|---|---|---|
| `b19/x3_verify_memory.csv` | Extra peak memory beyond input logits, B = 1–256, K ∈ {4, 8} | `results/framework_gaps/b19/` (`bench.framework_gaps mem`) |
| `b19/x2_ncu_summary.csv` | Nsight Compute: DRAM read/write, SM activity, grid size; B ∈ {1,4,64}, K = 8 | same (`bench.framework_gaps ncu`) |

The Nsight Compute times are measured at base clock, so they are longer than the CUDA Graph times in `kernel/`.

## e2e/: end-to-end decoding time

| File | Content | Source (commit 2427154) |
|---|---|---|
| `b06/x9_hfswap_n10*.csv` | Rows `graph-K2-FI` and `graph-K2-logit-fused`, B ∈ {1, 64}, 10 sessions, 128 tokens | `results/framework_gaps/b06/` (`bench.framework_gaps ablation --cfgset hfswap --n 10`) |
| `b26657a94cef/x9_vllmmain_n10_*` | FI, vLLM main and logit-fused verification, K ∈ {2, 8}, B ∈ {1, 64}, 10 sessions | commit f8f5a2b, `legacy/results/framework_gaps/b26657a94cef/` (`--cfgset vllmmain`) |

About these files:
- **`b06`:** also contains HF `generate` rows (B = 1) and a dynamic-loop baseline (B = 64). These are not part of this
  repository.
- **`b26657a94cef`:** rebuilt from the run log. The original CSV stayed on that machine.

Numbers quoted in the top-level README:
- **Paired change, logit-fused verification vs FI, K = 2:** computed from `b06/x9_hfswap_n10.csv` by pairing the same session.
  - B = 1: −4.2 ± 10.4%, p = 0.19
  - B = 64: −2.1 ± 3.6%, p = 0.09
- **Verification share of a step:** from `e2e/b28/x6_ablation_parts_n10.csv` (per-part GPU time of one step in the
  graph loop, n = 10; copied from `results/framework_gaps/b28/` at commit 2427154).

## Added 2026-12-12 (b26, final defaults unless noted)

| File | What | Command |
|---|---|---|
| `kernel/b26/kernel.csv`, `kernel/b26/kernel_0.5b-7b.csv`, `kernel/b26/exact.csv` | FI vs vLLM main vs logit-fused verification (auto tile rule + multi-block correction), 0.5B → 1.5B and 0.5B → 7B | `python -m bench.kernel exact`, `time [--pair 0.5b-7b]` |
| `sweep/b26/sweep.csv` | Logit-fused verification block × G × vec sweep (single-block correction) | `python -m bench.sweep time` |
| `sweep/b26/resample.csv` | single-block vs multi-block correction, G′ × resample block | `python -m bench.sweep resample` |
| `sweep/b26/ncu.csv`, `ncu_raw/` | Nsight Compute counters, B ∈ {1,4,16,64} (single-block correction) | `python -m bench.sweep ncu` |
| `memory/b26/memory.csv` | extra peak memory incl. vLLM main | `python -m bench.memory` |
| `e2e/b26/e2e_0.5b-7b*.csv` | 0.5B → 7B end-to-end, B ∈ {1,32}, K ∈ {2,4}, 10 sessions (single-block logit-fused verification) | `python -m bench.e2e --pair 0.5b-7b --Bs 1 32 --Ks 2 4` |
| `e2e/b26/e2e_smoke*.csv` | 2-session smoke test of the new loop code | `python -m bench.e2e --sessions 2 --suffix _smoke` |
| `e2e/b28/x6_ablation_e2e_n10*.csv`, `e2e/b28/x6_ablation_parts_n10.csv` | Loop ablation: HF assisted generation, eager vs CUDA Graph loop, K ∈ {2, 8}, FI vs logit-fused verification, B ∈ {1, 64}; per-part step time | commit 2427154, `results/framework_gaps/b28/` (`bench.framework_gaps ablation`) |
| `figures/fig{1,2,3,4}_*.{pdf,png}` | Report figures: tile sweep, verification time, step breakdown, end-to-end loop ablation | `python -m bench.figures` (needs matplotlib only) |
