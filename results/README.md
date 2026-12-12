# Results

Folder names are host names. All GPUs are RTX 3090. Files written by the current `bench/` scripts appear as
`results/<experiment>/<host>/...`.

The files listed below come from earlier runs of the code now in `legacy/bench/`. The measurement method is the same:
same inputs, timer, decoding loop, and verifier calls. Rows unrelated to S4 were removed; the full originals are in
`legacy/results/`.

## kernel/: per-call verification time and exactness

| File | Content | Legacy source |
|---|---|---|
| `b09/kernel_fi_s4.csv` | Softmax + FlashInfer vs S4, B ∈ {1,4,16,64}, K = 8, 3 datasets | `legacy/results/sonic_compare/b09/ours.csv` (`bench.sonic_compare ours`) |
| `b28/kernel.csv`, `b26657a94cef/kernel.csv` | Softmax + FlashInfer vs vLLM main vs S4, same inputs; two machines | `legacy/results/vllm_main_compare/*/` (`bench.vllm_main_compare bench`) |
| `b28/exact.csv`, `b26657a94cef/exact.csv` | vLLM main distribution test (V = 64, K = 2, n = 200k) | same |

- `ms` is the median time per call, from 20 calls captured in one CUDA Graph.
- `mean_accept` is the mean accepted count over 64 random seeds on the same inputs.

## memory/: extra GPU memory and DRAM traffic per call

| File | Content | Legacy source |
|---|---|---|
| `b19/x3_verify_memory.csv` | Extra peak memory beyond input logits, B = 1–256, K ∈ {4, 8} | `legacy/results/framework_gaps/b19/` (`bench.framework_gaps mem`) |
| `b19/x2_ncu_summary.csv` | Nsight Compute: DRAM read/write, SM activity, grid size; B ∈ {1,4,64}, K = 8 | same (`bench.framework_gaps ncu`) |

The Nsight Compute times are measured at base clock, so they are longer than the CUDA Graph times in `kernel/`.

## e2e/: end-to-end decoding time

| File | Content | Legacy source |
|---|---|---|
| `b06/x9_hfswap_n10*.csv` | Rows `graph-K2-FI` and `graph-K2-S4`, B ∈ {1, 64}, 10 sessions, 128 tokens | `legacy/results/framework_gaps/b06/` (`bench.framework_gaps ablation --cfgset hfswap --n 10`) |
| `b26657a94cef/x9_vllmmain_n10_*` | FI, vLLM main and S4, K ∈ {2, 8}, B ∈ {1, 64}, 10 sessions | `legacy/results/framework_gaps/b26657a94cef/` (`--cfgset vllmmain`) |

About these files:
- **`b06`:** also contains HF `generate` rows (B = 1) and a dynamic-loop baseline (B = 64). These are not part of this
  repository.
- **`b26657a94cef`:** rebuilt from the run log. The original CSV stayed on that machine.

Numbers quoted in the top-level README:
- **Paired change, S4 vs FI, K = 2:** computed from `b06/x9_hfswap_n10.csv` by pairing the same session.
  - B = 1: −4.2 ± 10.4%, p = 0.19
  - B = 64: −2.1 ± 3.6%, p = 0.09
- **Verification share of a step:** from `legacy/results/framework_gaps/b28/x6_ablation_parts_n10.csv`.

## Added 2026-12-12 (b26, final defaults unless noted)

| File | What | Command |
|---|---|---|
| `kernel/b26/kernel.csv`, `kernel/b26/kernel_0.5b-7b.csv`, `kernel/b26/exact.csv` | FI vs vLLM main vs S4 (auto tile rule + multi-block correction), 0.5B → 1.5B and 0.5B → 7B | `python -m bench.kernel exact`, `time [--pair 0.5b-7b]` |
| `sweep/b26/sweep.csv` | S4 block × G × vec sweep (single-block correction) | `python -m bench.sweep time` |
| `sweep/b26/resample.csv` | single-block vs multi-block correction, G′ × resample block | `python -m bench.sweep resample` |
| `sweep/b26/ncu.csv`, `ncu_raw/` | Nsight Compute counters, B ∈ {1,4,16,64} (single-block correction) | `python -m bench.sweep ncu` |
| `memory/b26/memory.csv` | extra peak memory incl. vLLM main | `python -m bench.memory` |
| `e2e/b26/e2e_0.5b-7b*.csv` | 0.5B → 7B end-to-end, B ∈ {1,32}, K ∈ {2,4}, 10 sessions (single-block S4) | `python -m bench.e2e --pair 0.5b-7b --Bs 1 32 --Ks 2 4` |
| `e2e/b26/e2e_smoke*.csv` | 2-session smoke test of the new loop code | `python -m bench.e2e --sessions 2 --suffix _smoke` |
