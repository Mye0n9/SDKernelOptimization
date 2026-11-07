# Project Proposal

## When Does Verification Matter? CUDA Optimization of Exact Speculative Sampling Across Batch Scales

Computing for Data Science 2 · Fall 2026 · Submitted 2026-11-08

### 1. Algorithm to Parallelize

**Background.** Speculative decoding lets a small draft model propose K candidate tokens that a large target model verifies in one forward pass [1]. After that pass, a **verification sampler** decides which candidates to keep. This project parallelizes and optimizes that sampler in CUDA.

**Algorithm (token-wise chain speculative sampling [1]).** Inputs are candidate IDs `[B,K]`, draft probabilities q `[B,K,V]`, and target probabilities p `[B,K+1,V]` for B requests and vocabulary size V (30K–150K). For each request:

1. **Accept** candidate x_i, starting at i = 0, with probability `min(1, p_i(x_i)/q_i(x_i))`; stop at the first rejection j.
2. **Correct:** sample a token at j from the distribution proportional to `max(p_j − q_j, 0)`. This needs a reduction over all V entries followed by a prefix-sum search.
3. **Bonus:** if all K candidates are accepted, sample one more token from p_K.

The output must follow the target distribution exactly. I use FP32 probabilities, temperature 1, and full-vocabulary sampling. Tree/block verification and approximate sampling are out of scope.

**Why it is worth optimizing.** The sampler does almost no arithmetic but streams V-sized rows, so it is **memory-bound**. Its cost grows with B·K·V, while the target forward pass is dominated by weight reads that are shared across the batch. My hypothesis is that the sampler's share of each decoding step is negligible at B = 1 but becomes significant at serving scale (large B and K). There, the choice of verification strategy matters. Preliminary profiler traces on an RTX A6000 (B = 64, K = 8, V = 131072) support this. vLLM's eager sampler took about 1.3 ms per step, versus about 0.17 ms for FlashInfer's lazy kernel. These numbers come from profiled runs, not final benchmarks.

### 2. Parallelization and Optimization Strategy

**Existing implementations and their gaps** (from code reading and traces):

- **Wagner et al. [2]:** writes V-sized ratio and residual matrices for all K positions, launches 32 kernels with 3 CPU synchronizations per call, and is correct only for B = 1.
- **vLLM [4] (eager):** samples a correction token for every (request, position) before acceptance is known. It reads about K× the needed bytes and generates `[B,V]` random noise twice.
- **FlashInfer [3] (lazy):** reads only the rejected row in one fused kernel, but uses one thread block per request. Most SMs are idle at small B.

**Core goal: verification cost at serving scale.** I will first measure the sampler's share of a decoding step over B ∈ {1, 4, 16, 64}, K ∈ {2, 4, 8}, and V up to 151936 (Qwen2.5 vocabulary). The target forward pass of Qwen2.5-1.5B is measured at the same B·(K+1) token counts. The resulting map shows **where verification is worth optimizing**. I then build kernels that close the gap between eager and lazy designs at the same optimization level and report both sampler time and step-time savings in that region.

**Kernel stages:**

| Stage | Parallelization | Purpose |
|---|---|---|
| S0 Reproduce | PyTorch FP64 reference; Wagner exact kernel | Correctness oracle; base code |
| S1 Fused eager | Grid `[B,K]`, one block per position; residual reduction and sampling fused; no `[B,K,V]` intermediates or CPU syncs | Maximum parallelism, K× bytes |
| S2 Lazy | Warp-parallel acceptance test, then only the rejected/bonus row per request; rejection index kept on GPU, fixed grid | Minimum bytes; target for large B·K |
| S3 Multi-block lazy | G blocks split one row: partial sums → segment selection → search in segment | Restores parallelism when B is small |
| Common optimizations | 128-bit vectorized loads, warp-shuffle reductions, block/tile tuning, L2 reuse between the two passes, in-kernel Philox RNG | Isolated by ablation |
| Selection rule | Choose S1/S2/S3 from B, K, V | Evaluated on held-out shapes |

**Analysis.** Each stage is placed on a Roofline using Nsight Compute (DRAM throughput, occupancy, register/spill) [5, 6]. Without counter access, I use an analytical Roofline built from measured time and computed bytes, plus a block-count sweep. The eager-vs-lazy crossover is predicted from a simple bytes-and-parallelism model and checked against measurements.

**Correctness and evaluation.** Acceptance lengths and output layout are checked against the FP64 reference. Output distributions are tested with at least 100K samples using total-variation distance and confidence intervals. The reference and the three baseline wrappers already pass first-token and acceptance-rate tests. Timing uses CUDA events after warm-up, at least 5 sessions with randomized order, and median/p95 with paired-speedup confidence intervals. I report speedups over the base code (Wagner, PyTorch) and wins and losses against FlashInfer and a vLLM port, including where my kernels lose. Inputs are synthetic (`q = (1−λ)p + λr`, candidates drawn from q) and real distributions from Qwen2.5-0.5B→1.5B. Hardware is an RTX A6000, with a Blackwell RTX PRO 6000 if available; software is CUDA 12.8 with PyTorch 2.8 extensions.

**Scope fallback.** If the sampler stays below about 2% of step time in every measured setting, I will report the project as sampler-level optimization and Roofline analysis and state that limit explicitly.

### 3. Tasks and Tentative Completion Dates

Already done: environment, FP64 reference, timing harness, baseline wrappers, and execution-path analysis.

| Date | Task |
|---|---|
| 11/12 | Sampler-share map: target forward vs sampler time over B·K·V |
| 11/16 | S1 fused eager and S2 lazy with correctness tests; first speedups over Wagner and PyTorch |
| 11/23 | Common-optimization ablation, S3 multi-block lazy, Nsight Compute profiling and Roofline |
| 11/29 | Comparison with FlashInfer and vLLM; strategy map and selection rule; step-time savings with real Qwen distributions |
| 12/04 → 12/07 | Results and 5-minute English talk → final presentation |
| 12/13 | Final report (≤ 7 pages) and reproducible code |

### 4. References

[1] Y. Leviathan, M. Kalman, Y. Matias. Fast Inference from Transformers via Speculative Decoding. ICML 2023.  
[2] D. Wagner et al. Optimized Speculative Sampling for GPU Hardware Accelerators. EMNLP 2024. github.com/dwgnr/optimized-speculative-sampling  
[3] FlashInfer, chain_speculative_sampling (v0.7.2.post1). docs.flashinfer.ai  
[4] vLLM, v1 rejection sampler (vllm/v1/sample/rejection_sampler.py). github.com/vllm-project/vllm  
[5] S. Williams, A. Waterman, D. Patterson. Roofline: An Insightful Visual Performance Model for Multicore Architectures. CACM 2009.  
[6] NVIDIA. Nsight Compute Profiling Guide. docs.nvidia.com/nsight-compute
