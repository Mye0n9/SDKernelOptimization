# Logit-Fused Verification for Exact Speculative Decoding

A CUDA kernel for the verification step of exact (chain) speculative decoding. It reads draft and target **logits** directly,
decides acceptance, and samples the correction or bonus token in **two small kernel launches**. It never builds FP32 probability tensors.

The output distribution is the same as standard speculative sampling (Leviathan et al., 2023): accept candidate `x` if
`u < p(x)/q(x)`, otherwise sample from `max(p − q, 0)`.

## How it works

`kernels/logit_fused_verification/logit_fused_verification.cu`. The main kernel has grid = B × (2K+1) rows × G tiles per row:

1. **Online softmax per tile.** Each block reads one tile of one logit row and writes its partial `(max, Σexp)`.
   For small B, G splits each row so that the grid fills the GPU (B = 1 on RTX 3090: 17 rows × 4 tiles = 68 blocks; tiles stay ≥ 32K elements, chosen by the tile sweep in `bench/sweep.py`).
2. **Merge and accept.** The last block of each request merges the partials into the row LSE (Milakov & Gimelshein, 2018).
   It then tests acceptance in log space, `u < exp(log p(x) − log q(x))`, using one warp ballot for the K positions.
3. **Lazy correction.** Only at the first rejected position, `max(p − q, 0)` is recomputed from logits and the token is
   drawn by inverse-CDF sampling. If every candidate is accepted, the bonus token is drawn from `p_K` instead.
   By default a second kernel splits the row into G′ chunks: G′ blocks sum their chunk's weight, and the last block picks
   the chunk and scans only inside it (`resample_split`, auto: B·G′ ≈ 4 × #SM). `resample_split=0` keeps the original
   single-block version (one launch, two passes over the row with early exit).

Properties:
- No CPU synchronization, so the kernel can be captured in a CUDA Graph.
- Random numbers come from in-kernel Philox, or from explicit uniforms when comparing against the FP64 reference.

## Results (RTX 3090, Qwen2.5-0.5B → 1.5B, V = 151,936, K = 8)

### Verification time per call

| B | Softmax + FlashInfer | vLLM main | Logit-fused verification |
|---|---|---|---|
| 1 | 175–185 µs | 15.1–21.8 µs | 13.1–14.6 µs |
| 4 | 328–334 µs | 45.8–46.6 µs | 38.6–40.4 µs |
| 16 | 1,143–1,152 µs | 131.5–135.6 µs | 120.5–121.9 µs |
| 64 | 4,420–4,435 µs | 471.5–482.6 µs | 428.5–433.0 µs |

- Inputs are real logits from 3 datasets (ranges). Each call is timed by CUDA Graph replay (`results/kernel/b26/kernel.csv`).
- Logit-fused verification is 8–14× faster than softmax + FlashInfer and 8–49% faster than vLLM main (logits-based, Triton) at every B.
  The 0.5B → 7B pair gives the same picture (`results/kernel/b26/kernel_0.5b-7b.csv`).
- Tuning (`bench/sweep.py`, `results/sweep/b26/`): block 1024, 16-byte loads, and tiles of at least 32K elements.
  Together with the multi-block correction, this cut B = 1 from 33 µs to 13 µs.
  Before these changes, vLLM main was up to 2.1× faster at B = 1.

### Exactness

- **Against the FP64 reference:** logit-fused verification matches token for token (`tests/test_logit_fused_verification.py`).
- **Distribution test:** with V = 64 and n = 200k, the first-token TV distance and χ² stay within sampling noise, and the
  mean accepted count matches theory. This holds for both logit-fused verification and vLLM main (`results/kernel/*/exact.csv`).

### Extra GPU memory per verification call (B = 64, K = 8)

| | Extra memory | DRAM read + write (Nsight Compute) |
|---|---|---|
| Softmax + FlashInfer | 965 MiB | 2,315 + 1,259 MiB |
| vLLM main | 0.37 MiB | 333 + 5 MiB |
| Logit-fused verification | 0.01 MiB | 354–369 + 2 MiB |

Input logits are 315 MiB in both cases.

### End-to-end decoding time

Setup: 128 new tokens per request, prefill included, whole-step CUDA Graph loop, K = 2, 10 sessions.

| | B = 1 | B = 64 |
|---|---|---|
| Softmax + FlashInfer | 1.066 s | 7.420 s |
| Logit-fused verification | 1.012 s | 7.260 s |

- The paired per-session change is −4.2% at B = 1 (95% CI −11.7% to +3.2%) and −2.1% at B = 64 (95% CI −4.6% to +0.5%).
- Both intervals include zero. With FlashInfer, verification is only 1–3% of a decoding step (draft and target forwards take the rest), so a 10× faster kernel barely moves the total.
- A rerun with all three verifiers on another RTX 3090 gives the same picture (`results/e2e/b26657a94cef`), and so does the 0.5B → 7B pair (`results/e2e/b26/e2e_0.5b-7b_summary.csv`).
- These runs used the single-block version of logit-fused verification. The final version saves another 10–20 µs per call at B = 1, under 0.1% of a step.

Sources for every number: [results/README.md](results/README.md).

## Repository layout

```
kernels/logit_fused_verification/       CUDA source: verify_kernel.cuh (kernel 1: LSE, acceptance), resample_kernel.cuh
                                        (kernel 2: multi-block correction), inverse_cdf.cuh, primitives.cuh, and
                                        logit_fused_verification.cu (input checks, tiling, launches, Python binding)
specverify/logit_fused_verification.py  Python API: logit_fused_verify(cand, draft_logits, target_logits), JIT build
specverify/reference.py                 FP64 reference sampler (correctness oracle)
specverify/vllm_main/                   vLLM main rejection sampler, vendored from vllm-project/vllm @ b338d20 (Apache-2.0)
bench/common.py                         the three verifiers, timer, dump loader
bench/dump.py                           real logits inputs (Qwen2.5-0.5B draft; 1.5B or 7B target; ShareGPT, HumanEval, GSM8K)
bench/kernel.py                         exactness test and per-call kernel time
bench/memory.py                         extra peak GPU memory per call
bench/sweep.py                          tile/block/vector sweep, correction split sweep, Nsight Compute counters
bench/example.py                        example run on one batch: reference check and time of the three verifiers
bench/figures.py                        report figures from the result CSVs (matplotlib)
bench/decoder.py                        speculative decoding loop captured as one CUDA Graph per step (HF transformers, StaticCache)
bench/e2e.py                            end-to-end decoding time with each verifier in that loop
bench/run_all.sh                        run everything
tests/test_logit_fused_verification.py  logit-fused verification vs FP64 reference, Philox distribution test
results/                                measurements behind the numbers above (see results/README.md)
```

## Usage

```bash
conda env create -f env/environment.yml        # CUDA 12.8, PyTorch 2.8, transformers 5.23, FlashInfer 0.7.2
source env/activate.sh                         # TORCH_CUDA_ARCH_LIST defaults to 8.6 (RTX 3090); set it for other GPUs
python -m pytest tests -q                      # builds the extension on first use (a few minutes)
python -m bench.example                        # one synthetic batch (no download): reference check + time per call
bash bench/run_all.sh                          # full reproduction, about 1 h on an RTX 3090
```

Using the kernel directly:

```python
from specverify.logit_fused_verification import logit_fused_verify
# cand [B,K] int64 sampled from softmax(draft_logits); draft_logits [B,K,V], target_logits [B,K+1,V] (bf16 or fp32, T = 1)
out, accepted = logit_fused_verify(cand, draft_logits, target_logits, seed=0, offset=0)
# out [B,K+1]: accepted candidates, then the correction/bonus token, then -1
```

Models and datasets are downloaded from the Hugging Face Hub on first use. Set `HF_HOME` to choose the cache location.
`bench.dump` writes about 330 MB per dataset to `data/spec_workloads/`.

## References

- Y. Leviathan, M. Kalman, Y. Matias. Fast Inference from Transformers via Speculative Decoding. ICML 2023.
- M. Milakov, N. Gimelshein. Online Normalizer Calculation for Softmax. arXiv:1805.02867, 2018.
- FlashInfer `chain_speculative_sampling` v0.7.2.post1 (baseline).
- vLLM, Model Runner V2 rejection sampler, commit b338d20 (comparison).
