# Project Proposal

## Where Does Verification Time Go? CUDA Optimization of Exact Speculative Sampling from Logits to Tokens

Computing for Data Science 2 · Fall 2026 · MyeongSeop Kim

### 1. Algorithm to Parallelize

**Background.** Speculative decoding lets a small draft model propose K candidate tokens that a large target model verifies in one forward pass [1]. The **verification stage** then turns the target and draft logits into the final tokens. This project parallelizes and optimizes that whole stage in CUDA: logits → probabilities → acceptance → correction.

**Algorithm (token-wise chain speculative sampling [1]).** Inputs are candidate IDs `[B,K]`, draft logits `[B,K,V]`, and target logits `[B,K+1,V]` for B requests and vocabulary size V (30K–150K). Normalizing the logits gives draft probabilities q and target probabilities p. For each request:

1. **Accept** candidate x_i, starting at i = 0, with probability `min(1, p_i(x_i)/q_i(x_i))`; stop at the first rejection j.
2. **Correct:** sample a token at j from the distribution proportional to `max(p_j − q_j, 0)`. This needs a reduction over all V entries followed by a prefix-sum search.
3. **Bonus:** if all K candidates are accepted, sample one more token from p_K.

The output must follow the target distribution exactly. I use temperature 1 and full-vocabulary sampling. Tree/block verification and approximate sampling are out of scope.

**Measured motivation.** I measured one decoding step with Qwen2.5-0.5B → Qwen2.5-1.5B on an RTX PRO 6000 Blackwell (HF transformers, KV cache length 512, V = 151936, CUDA events, no profiler).

- At B = 64, K = 8, the FP32 softmax that builds the probability tensors took **2.38 ms**. The sampler that follows took 0.52 ms in vLLM's eager design and 0.10 ms in FlashInfer's lazy design.
- The sampler alone was below 0.5% of step time in every setting (B ≤ 64, K ≤ 8). Softmax plus sampler reached 2.4%.
- These shares are lower bounds. The HF loop is launch-bound: a 1-token forward of the 0.5B draft takes 10.7 ms, about 20× its weight-read time. Engines with CUDA Graphs have much shorter steps.

Two conclusions follow. First, most verification time goes into **materializing probabilities**, not into sampling. Second, at serving scale the eager-vs-lazy choice still makes a 5× difference in sampler time.

### 2. Parallelization and Optimization Strategy

**Existing implementations and their gaps** (from code reading and traces):

- **Wagner et al. [2]:** writes V-sized ratio and residual matrices for all K positions, launches 32 kernels with 3 CPU synchronizations per call, and is correct only for B = 1.
- **vLLM [4] (eager):** materializes FP32 target probabilities, then samples a correction token for every (request, position) before acceptance is known. It reads about K× the needed bytes and generates `[B,V]` random noise twice.
- **FlashInfer [3] (lazy):** reads only the rejected row in one fused kernel, but it requires precomputed probabilities and uses one thread block per request, which leaves most SMs idle at small B.

**Kernel stages.** S1–S3 take probabilities as input and form the backbone. S4 extends the scope to logits and is the core improvement target.

| Stage | Parallelization | Purpose |
|---|---|---|
| S0 Reproduce | PyTorch FP64 reference; Wagner exact kernel; PyTorch softmax + sampler pipeline | Correctness oracle; base code |
| S1 Fused eager | Grid `[B,K]`, one block per position; residual reduction and sampling fused; no `[B,K,V]` intermediates or CPU syncs | Maximum parallelism, K× bytes |
| S2 Lazy | Warp-parallel acceptance test, then only the rejected/bonus row per request; rejection index kept on GPU | Minimum bytes at large B·K |
| S3 Multi-block lazy | G blocks split one row: partial sums → segment selection → search in segment | Restores parallelism at small B |
| **S4 Logits-fused verification** | Pass 1: one streaming read of all BF16 logit rows computes per-row max and log-sum-exp with an online softmax [7], so no probability tensor is written. Pass 2: candidate probabilities are computed from logits for the acceptance test. Pass 3: only the rejected/bonus row is reread, and `max(p−q, 0)` is computed on the fly for the lazy (or multi-block) correction | Removes FP32 probability materialization; reads BF16 logits about once |
| Common optimizations | 128-bit vectorized loads, warp-shuffle reductions, block/tile tuning, L2 reuse, in-kernel Philox RNG | Isolated by ablation |

FlashInfer's top-k kernel already splits one row across CTAs, and FlashSampling [8] fuses sampling into the LM head for ordinary decoding. I therefore do not claim multi-block or fusion as new techniques. The contribution is applying them to exact **speculative** verification, where two distributions, the acceptance chain, and the residual distribution must be handled together.

**Analysis.** Each stage is placed on a Roofline using Nsight Compute (DRAM throughput, occupancy, register/spill) [5, 6]. Without counter access, I use an analytical Roofline built from measured time and computed bytes, plus a block-count sweep. A bytes-and-parallelism model predicts which stage wins for each (B, K, V), and measurements check the prediction.

**Correctness and evaluation.** Acceptance lengths and outputs are checked against the FP64 reference. Output distributions are tested with at least 100K samples using total-variation distance and confidence intervals. The reference and the three baseline wrappers already pass first-token and acceptance-rate tests. Timing uses CUDA events after warm-up, at least 5 sessions with randomized order, and median/p95 with paired-speedup confidence intervals. I report:

- verification time from logits to tokens: S4 versus "PyTorch softmax + FlashInfer/vLLM" and versus S1–S3;
- sampler-only speedups over the base code (Wagner, PyTorch);
- step-time savings in the Qwen loop, both as measured and with a CUDA-Graph forward that removes launch overhead.

Inputs are synthetic (`q = (1−λ)p + λr`, candidates drawn from q) and real Qwen2.5 logits. Hardware is an RTX PRO 6000 Blackwell and an RTX A6000; software is CUDA 12.8 with PyTorch 2.8 extensions.

**Fallback.** If S4 is not finished or not correct, the deliverable is S1–S3 with the Roofline analysis, and the measured verification breakdown is the motivation.

### 3. Tasks and Tentative Completion Dates

Already done: environment, FP64 reference, timing harness, baseline wrappers, execution-path analysis, and the first verification-share measurement.

| Date | Task |
|---|---|
| 11/12 | Share map with a CUDA-Graph forward and on the A6000; real Qwen logits dumped |
| 11/16 | S1 fused eager and S2 lazy with correctness tests; speedups over Wagner and PyTorch |
| 11/23 | S4 logits-fused verification (lazy correction) with correctness tests |
| 11/29 | S3 multi-block, common-optimization ablation, Nsight Compute and Roofline; comparison with FlashInfer/vLLM; step-time savings |
| 12/04 → 12/07 | Results and 5-minute English talk → final presentation |
| 12/13 | Final report (≤ 7 pages) and reproducible code |

### 4. References

[1] Y. Leviathan, M. Kalman, Y. Matias. Fast Inference from Transformers via Speculative Decoding. ICML 2023.  
[2] D. Wagner et al. Optimized Speculative Sampling for GPU Hardware Accelerators. EMNLP 2024. github.com/dwgnr/optimized-speculative-sampling  
[3] FlashInfer, chain_speculative_sampling (v0.7.2.post1). docs.flashinfer.ai  
[4] vLLM, v1 rejection sampler (vllm/v1/sample/rejection_sampler.py). github.com/vllm-project/vllm  
[5] S. Williams, A. Waterman, D. Patterson. Roofline: An Insightful Visual Performance Model for Multicore Architectures. CACM 2009.  
[6] NVIDIA. Nsight Compute Profiling Guide. docs.nvidia.com/nsight-compute  
[7] M. Milakov, N. Gimelshein. Online Normalizer Calculation for Softmax. arXiv:1805.02867, 2018.  
[8] Ruiz et al. FlashSampling. arXiv:2603.15854, 2026.
