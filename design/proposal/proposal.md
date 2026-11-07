# Project Proposal

## Roofline-Guided CUDA Optimization of Exact Speculative Sampling

**Staged CUDA optimization and Roofline analysis of the speculative-sampling verification kernel: from eager to multi-block lazy**  
Computing for Data Science 2 · Fall 2026 · Submitted 2026-11-08

### 1. Problem and Goal

Speculative decoding reduces generation latency by letting a small draft model propose K candidate tokens that a large target model verifies in a single forward pass [1]. This project implements and progressively optimizes, in CUDA, the step that follows the target forward pass: **acceptance testing and correction-token sampling (the verification sampler)**. I reproduce the exact GPU kernel of Wagner et al. [2] as the starting point and use FlashInfer [3] and vLLM [4] as comparison points. The project falls under suggested topic 1 (Roofline Performance Modeling).

The sampler does very little arithmetic but reads probability rows of vocabulary size V (30K–150K), so it is a **memory-bound kernel**. Its performance therefore depends on (i) how many bytes it reads and (ii) how much parallelism it uses to read them. A preliminary analysis (A6000, profiler traces) showed that each existing implementation gives up one of the two:

- **Wagner [2]:** writes V-sized ratio and residual matrices for all K positions to memory. Each call launches 32 kernels with 3 CPU synchronizations, and the code is correct only for batch size 1.
- **vLLM [4] (eager):** samples a correction token for every position in advance, reading about K× more data than needed.
- **FlashInfer [3] (lazy):** reads only the rejected row, but uses one thread block per request (grid = B), so most of the GPU sits idle at small batch sizes.

**Research question:** At the same level of optimization, how do eager (more parallelism, K× bytes), lazy (fewer bytes, less parallelism), and multi-block lazy (fewer bytes, more parallelism) perform as batch size B, draft length K, vocabulary size V, and the acceptance pattern vary? How does each optimization move the kernel on the Roofline?

### 2. Algorithm to Parallelize

I target standard token-wise chain speculative sampling [1].

- **Input:** candidate IDs `[B,K]`, draft distribution q `[B,K,V]`, target distribution p `[B,K+1,V]`; FP32 probabilities, temperature 1, full-vocabulary sampling.
- **Acceptance:** starting at i = 0, accept candidate x_i with probability `min(1, p_i(x_i)/q_i(x_i))`.
- **Correction:** at the first rejected position j, sample a token from the distribution proportional to `max(p_j − q_j, 0)`. This requires a reduction over all V entries and a prefix-sum search.
- **Bonus:** if every candidate is accepted, sample a bonus token from p_K.

The output distribution must equal the target distribution exactly. The target forward pass, tree/block verification, and approximate sampling are out of scope.

### 3. Parallelization and Optimization Strategy

| Stage | Implementation | Expected effect and measurement |
|---|---|---|
| S0 Reproduce | PyTorch FP64 reference; Wagner exact kernel | Correctness oracle and base-code performance |
| S1 Fused eager | Grid `[B,K]`, one block per position; residual sum and sampling fused into one kernel, removing the `[B,K,V]` intermediates and CPU syncs | Fewer kernels and bytes; batch support |
| S2 Lazy | Acceptance test → process only the rejected (or bonus) row; the rejection index stays on the GPU and a fixed grid is launched | Bytes read cut to roughly 1/K |
| S3 Multi-block lazy | G blocks split the single rejected row: per-block partial sums → segment selection → search within the segment | Restores parallelism at small B |
| Common optimizations | 128-bit vectorized loads, warp-shuffle reductions, block/tile size tuning, L2 reuse across the two passes | Effects isolated by stage-wise ablation |
| Selection rule | Simple rule choosing S1/S2/S3 from B, K, V | Evaluated on shapes not used to build it |

FlashInfer's top-k kernel already processes one row with multiple CTAs, so I do not claim the multi-block technique itself as novel. The goal is to show **under which conditions** it pays off when applied to the lazy path of speculative sampling.

### 4. Evaluation Plan

- **Correctness:** compare acceptance lengths and output layout against the FP64 reference. At small V, draw at least 100K samples and test the output distribution (first token = p₀, acceptance rate = 1 − TV(p₀, q₀), conditional distributions) using total-variation distance with confidence intervals. The reference and the three baseline wrappers already pass the first-token and acceptance-rate tests.
- **Performance:** representative shapes with B ∈ {1, 4, 16, 64}, K ∈ {2, 4, 8}, V ∈ {32768, 131072, 151936}. Synthetic inputs `q = (1−λ)p + λr` vary p/q similarity; candidates are actually drawn from q and realized acceptance lengths are recorded. Timing uses CUDA events after warm-up, at least 5 independent sessions, randomized strategy order, and reports median/p95 and paired speedups with confidence intervals.
- **Comparison:** speedup over the base code (Wagner, PyTorch reference) together with wins and losses against existing GPU implementations (FlashInfer, a vLLM port). Regions where my kernels lose are reported with their causes.
- **Analysis:** Nsight Compute DRAM throughput, occupancy, and register/spill metrics place each stage on the Roofline. If counter access is unavailable, I fall back to an analytical Roofline from measured time and computed bytes, plus a block-count sweep.
- **Setup and extensions:** single GPU (primarily RTX A6000; Blackwell RTX PRO 6000 if available), CUDA 12.8, PyTorch 2.8 extensions. Optional extensions: re-run with real distributions from Qwen2.5-0.5B→1.5B and measure the sampler's share of end-to-end decoding time.

**Deliverables:** exact CUDA samplers (S1–S3), ablation and Roofline analysis, a map of the best strategy over B·K·V, and reproducible benchmark code.

### 5. Work Plan

Single-person project; dates are planned completion dates (KST). Environment setup, the FP64 reference, the timing harness, the baseline wrappers, and the execution-path analysis are already done.

| Date | Tasks and outputs |
|---|---|
| 11/15 | S1 fused eager and S2 lazy with correctness tests; first speedup over Wagner and PyTorch |
| 11/22 | Common-optimization ablation, S3 multi-block lazy, Nsight Compute profiling and Roofline |
| 11/29 | Comparison with FlashInfer and vLLM, strategy map and selection rule; (optional) real-model distributions |
| 12/04 → 12/07 | Results and 5-minute English talk → final presentation |
| 12/13 | Final report (≤ 7 pages of main text) and reproducible code |

### 6. References

[1] Y. Leviathan, M. Kalman, Y. Matias. Fast Inference from Transformers via Speculative Decoding. ICML 2023.  
[2] D. Wagner et al. Optimized Speculative Sampling for GPU Hardware Accelerators. EMNLP 2024. github.com/dwgnr/optimized-speculative-sampling  
[3] FlashInfer, chain_speculative_sampling (v0.7.2.post1). docs.flashinfer.ai  
[4] vLLM, v1 rejection sampler (vllm/v1/sample/rejection_sampler.py). github.com/vllm-project/vllm  
[5] S. Williams, A. Waterman, D. Patterson. Roofline: An Insightful Visual Performance Model for Multicore Architectures. CACM 2009.  
[6] NVIDIA. Nsight Compute Profiling Guide. docs.nvidia.com/nsight-compute
