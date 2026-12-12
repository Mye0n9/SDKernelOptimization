# legacy/

Earlier material from the project. It is archived here as it was and is not maintained.
The top-level repository contains only the S4 kernel and its comparison with Softmax + FlashInfer and vLLM main.

| Path | Content |
|---|---|
| `csrc/specsamp/`, `specsamp/` | All kernels: S1 Fused-Eager, S2 Lazy, S3 Split-Lazy, S4, greedy verification, one-hot draft variants; vLLM v1 port |
| `bench/` | All measurements: synthetic inputs, workloads, overhead breakdown, CUDA Graph decoding loop and K selection, ablation, Wagner / SonicSampler / HF comparisons |
| `tests/` | Tests for all kernels and baselines |
| `results/` | All raw results, one folder per host |
| `figures/`, `out/` | Figure sources and outputs; presentation package (slides, script, flow) |
| `design/`, `PROGRESS.md`, `README_project.md` | Proposal, pre-analysis, plans, progress log, the earlier project README |
| `env/` | Cluster-specific environment and Slurm helpers |

The code here imports itself as `bench.*` and `specsamp.*`. It also expects its data under `legacy/data/`, which does
not exist. To run it, use the commit before the reorganization:

```bash
git checkout 9c719f6
```
