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

**Measured motivation.** Verification has two parts: a **softmax** that turns `B·(2K+1)` logit rows into FP32 probability tensors, and a **sampler** that runs steps 1–3 on those tensors. I timed both, together with the model forward passes, in one decoding step of Qwen2.5-0.5B (draft) → Qwen2.5-1.5B (target). Setup: RTX PRO 6000 Blackwell, HF transformers, KV cache length 512, V = 151936, CUDA events, no profiler.

| B (K = 8) | Target forward | Softmax | Sampler: FlashInfer (lazy) | Sampler: vLLM (eager) |
|---|---|---|---|---|
| 1 | 15.2 ms | 0.10 ms | 0.07 ms | 0.10 ms |
| 16 | 15.5 ms | 0.32 ms | 0.09 ms | 0.16 ms |
| 64 | 28.4 ms | **2.38 ms** | 0.10 ms | 0.52 ms |

Three observations motivate the project.

1. **Verification cost scales differently from the model.** From B = 1 to 64, the target forward grows only 1.9× because every request shares the same weight reads. The softmax grows 25× because its work is proportional to B·K·V. Verification therefore becomes relatively more expensive exactly at serving scale.
2. **Most of that cost is materializing probabilities, not sampling.** At B = 64 the softmax is 23× the FlashInfer sampler and 4.6× the vLLM sampler. It reads about 0.33 GB of BF16 logits and writes 0.66 GB of FP32 probabilities, which the sampler then reads again. Even at the 1.9 TB/s that a simple streaming kernel reaches on this GPU, this traffic needs about 0.5 ms. The measured 2.38 ms corresponds to only about 0.4 TB/s. A kernel that verifies directly from logits only needs to read the logits once (about 0.17 ms at that rate). Today's sampler-only optimizations cannot capture this gap.
3. **The sampler design still matters at scale.** At B = 64 the eager vLLM sampler is 5× slower than the lazy FlashInfer one because it processes all K positions. At small B, FlashInfer's time barely changes from B = 1 to 16, which suggests that it is limited by parallelism rather than bytes.

In this HF loop, softmax plus sampler is at most 2.4% of the step, and the sampler alone stays below 0.5%. These shares are lower bounds: the loop is launch-bound (a 1-token forward of the 0.5B draft takes 10.7 ms, about 20× its weight-read time), and engines with CUDA Graphs run much shorter steps. Measuring the shares under such an optimized forward is part of the evaluation.

### 2. Parallelization and Optimization Strategy

**Existing implementations and their gaps** (from code reading and traces):

- **Wagner et al. [2]:** writes V-sized ratio and residual matrices for all K positions, launches 32 kernels with 3 CPU synchronizations per call, and is correct only for B = 1.
- **vLLM [4] (eager):** materializes FP32 target probabilities, then samples a correction token for every (request, position) before acceptance is known. It reads about K× the needed bytes and generates `[B,V]` random noise twice.
- **FlashInfer [3] (lazy):** reads only the rejected row in one fused kernel, but it requires precomputed probabilities and uses one thread block per request, which leaves most SMs idle at small B.

**Kernel stages.** S0 is the base code; S1–S3 take probabilities as input; S4 starts from logits and is the core target.

| Stage | Idea |
|---|---|
| S0 Baseline | FP64 reference, Wagner kernel, PyTorch softmax + sampler |
| S1 Fused eager | One block per (request, position); no intermediates or CPU syncs |
| S2 Lazy | Acceptance test first, then process only the rejected/bonus row |
| S3 Multi-block lazy | Split that row across G blocks to use idle SMs at small B |
| **S4 Logits-fused** | Online-softmax [7] log-sum-exp from BF16 logits, then acceptance and lazy correction computed from logits on the fly; no FP32 probability tensor |

All stages share vectorized loads, warp-shuffle reductions, and block-size tuning; their effects are measured by ablation.

FlashInfer's top-k kernel already splits one row across CTAs, and FlashSampling [8] fuses sampling into the LM head for ordinary decoding. I therefore do not claim multi-block or fusion as new techniques. The contribution is applying them to exact **speculative** verification, where two distributions, the acceptance chain, and the residual distribution must be handled together.

**Analysis.** Each stage is placed on a Roofline using Nsight Compute (DRAM throughput, occupancy, register/spill) [5, 6]. Without counter access, I use an analytical Roofline built from measured time and computed bytes, plus a block-count sweep. A bytes-and-parallelism model predicts which stage wins for each (B, K, V), and measurements check the prediction.

**Correctness and evaluation.** Outputs are checked against the FP64 reference, and output distributions are tested statistically (≥ 100K samples, total-variation distance). Timing uses CUDA events with repeated sessions and paired-speedup confidence intervals. I compare logits-to-tokens time against PyTorch softmax + FlashInfer/vLLM, and report step-time savings in the Qwen loop. Inputs are synthetic and real Qwen2.5 logits; hardware is an RTX PRO 6000 Blackwell and an RTX A6000 (CUDA 12.8, PyTorch 2.8).

**Fallback.** If S4 is not finished or not correct, the deliverable is S1–S3 with the Roofline analysis, and the measured verification breakdown is the motivation.

### 3. Tasks and Tentative Completion Dates

Done: environment, FP64 reference, baseline wrappers, first time measurement.

| Date | Task |
|---|---|
| 11/16 | S1, S2 with correctness tests |
| 11/23 | S4 logits-fused verification |
| 11/29 | S3, ablation, Roofline, baseline comparison |
| 12/07 | Final presentation |
| 12/13 | Final report and code |

### 4. References

[1] Y. Leviathan, M. Kalman, Y. Matias. Fast Inference from Transformers via Speculative Decoding. ICML 2023.  
[2] D. Wagner et al. Optimized Speculative Sampling for GPU Hardware Accelerators. EMNLP 2024. github.com/dwgnr/optimized-speculative-sampling  
[3] FlashInfer, chain_speculative_sampling (v0.7.2.post1). docs.flashinfer.ai  
[4] vLLM, v1 rejection sampler (vllm/v1/sample/rejection_sampler.py). github.com/vllm-project/vllm  
[5] S. Williams, A. Waterman, D. Patterson. Roofline: An Insightful Visual Performance Model for Multicore Architectures. CACM 2009.  
[6] NVIDIA. Nsight Compute Profiling Guide. docs.nvidia.com/nsight-compute  
[7] M. Milakov, N. Gimelshein. Online Normalizer Calculation for Softmax. arXiv:1805.02867, 2018.  
[8] Ruiz et al. FlashSampling. arXiv:2603.15854, 2026.
