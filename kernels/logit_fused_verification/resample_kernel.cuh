// Kernel 2: multi-block correction sampling. Runs after logit_fused_verify_kernel with defer = true.
//
// For request b with j = acc_len[b] accepted candidates, the weight row is w = max(p_j - q_j, 0),
// or p_K for the bonus token (j == K). w is computed on the fly from the logits and the LSEs of kernel 1.
// The row is split into G chunks; grid is 1-D with G * B blocks, block (b, g) handles chunk g.
//
//   step 1  every block: sum of w over its chunk -> partial_sum[b, g]  (the row is read once, by G SMs)
//   step 2  last block of request b: scan the G chunk sums, pick the chunk that contains u * total
//   step 3  same block: scan only that chunk to find the token
//
// The result follows the same rule as the single-block sampler (first i with cdf[i] > u * total);
// only the FP32 summation order differs.
#pragma once

#include "verify_kernel.cuh"

namespace specsamp {

template <typename T>
struct ResampleArgs {
  // inputs
  const int64_t* cand;  // [B,K]
  const T* d;           // [B,K,V] draft logits (nullptr for one-hot drafts)
  const T* t;           // [B,K+1,V] target logits
  const float* lse;     // [B,R] row LSEs from kernel 1
  const int* acc_len;   // [B] from kernel 1
  Uniforms U;
  int K;
  int64_t V;
  // chunking of the weight row
  int G;          // chunks per row (G <= BLOCK, guaranteed by the host)
  int64_t chunk;  // chunk length (multiple of VEC)
  // workspace
  float* partial_sum;  // [B,G]
  unsigned* counter;   // [B] zero on entry, reset to zero on exit
  // output: writes out[b, acc_len[b]]
  int64_t* out;  // [B,K+1]

  __device__ const T* target_row(int64_t b, int i) const { return t + (b * (K + 1) + i) * V; }
  __device__ const T* draft_row(int64_t b, int i) const { return d + (b * K + i) * V; }
};

struct ResampleSmem {
  SampleSmem sm;
  int g_star;              // chosen chunk
  float target_in_chunk;   // u * total minus the sum of the chunks before g_star
  bool is_last;
};

// Step 2: chunk g* whose inclusive sum first exceeds target (thread g holds chunk sum s and inclusive sum incl).
// Sets sh.g_star and sh.target_in_chunk and returns g*. If rounding means no chunk exceeds target, falls back to
// the last chunk with a positive sum and targets its end. Returns -1 if no chunk is positive.
template <int BLOCK>
__device__ int pick_chunk(float s, float incl, float target, int G, ResampleSmem& sh) {
  const int tid = threadIdx.x;
  if (tid == 0) sh.g_star = BLOCK;
  __syncthreads();
  if (tid < G && incl > target) atomicMin(&sh.g_star, tid);
  __syncthreads();
  if (sh.g_star == BLOCK) {  // not found: last chunk with a positive sum, up to its end
    __syncthreads();
    if (tid == 0) sh.g_star = -1;
    __syncthreads();
    if (tid < G && s > 0.f) atomicMax(&sh.g_star, tid);
    __syncthreads();
    if (tid == sh.g_star) sh.target_in_chunk = s;
  } else if (tid == sh.g_star) {
    sh.target_in_chunk = target - (incl - s);
  }
  __syncthreads();
  return sh.g_star;
}

// Steps 1-3 for request b. wr: residual weights (used when j < K), wp: target probabilities.
template <int BLOCK, int VEC, typename T, class WR, class WP>
__device__ void resample_request(const ResampleArgs<T>& a, int64_t b, int g, int j, const WR& wr, const WP& wp,
                                 ResampleSmem& sh) {
  const int K = a.K, G = a.G;
  const int64_t V = a.V;

  // ---- step 1: sum of this block's chunk
  const int64_t lo = (int64_t)g * a.chunk, hi = min(V, lo + a.chunk);
  const float part = j < K ? row_total_range<BLOCK, VEC>(wr, lo, hi, sh.sm) : row_total_range<BLOCK, VEC>(wp, lo, hi, sh.sm);
  if (!publish_and_check_last(&a.partial_sum[b * G + g], part, &a.counter[b], (unsigned)G, sh.is_last)) return;
  __threadfence();

  // ---- step 2: pick the chunk (thread i holds chunk i)
  const float u = a.U.sample(b);
  const float s = (int)threadIdx.x < G ? __ldcg(&a.partial_sum[b * G + threadIdx.x]) : 0.f;
  float total;
  const float incl = block_incl_scan<BLOCK>(s, sh.sm.red, &total);
  int64_t tok;
  if (!(total > 0.f)) {
    // Zero residual mass (p_j == q_j up to rounding): sample from p_j like the reference. Rare, so one block.
    tok = sample_prob<BLOCK, VEC>(wp, V, u, sh.sm);
  } else {
    const int gs = pick_chunk<BLOCK>(s, incl, u * total, G, sh);
    if (gs < 0) {
      tok = V - 1;  // total > 0 but no positive chunk: impossible in exact arithmetic; keeps the index in range
    } else {
      // ---- step 3: scan only the chosen chunk
      const int64_t glo = (int64_t)gs * a.chunk, ghi = min(V, glo + a.chunk);
      const long long r = j < K ? row_sample_range<BLOCK, VEC>(wr, glo, ghi, sh.target_in_chunk, sh.sm)
                                : row_sample_range<BLOCK, VEC>(wp, glo, ghi, sh.target_in_chunk, sh.sm);
      tok = r >= 0 ? r : V - 1;
    }
  }
  if (threadIdx.x == 0) {
    a.out[b * (K + 1) + j] = tok;
    a.counter[b] = 0;
  }
}

template <int BLOCK, int VEC, typename T, bool ONEHOT>
__global__ void __launch_bounds__(BLOCK) logit_fused_resample_kernel(ResampleArgs<T> a) {
  __shared__ ResampleSmem sh;
  const int K = a.K;
  const int g = blockIdx.x % a.G;
  const int64_t b = blockIdx.x / a.G;  // 1-D grid: gridDim.y is limited to 65535, too small for large B
  const int R = rows_per_request<ONEHOT>(K);
  const int j = a.acc_len[b];
  const T* trow = a.target_row(b, j);
  const float lse_t = a.lse[b * R + j];
  const TargetProbWeight<T, VEC> wp{trow, lse_t};

  // For the bonus token (j == K) the residual functor is unused; build it from a valid row (0) and index -1.
  const int jr = j < K ? j : 0;
  if constexpr (ONEHOT) {
    resample_request<BLOCK, VEC>(a, b, g, j, ResidualOneHotWeight<T, VEC>{trow, lse_t, j < K ? a.cand[b * K + j] : -1},
                                 wp, sh);
  } else {
    resample_request<BLOCK, VEC>(a, b, g, j, ResidualWeight<T, VEC>{trow, a.draft_row(b, jr), lse_t, a.lse[b * R + K + 1 + jr]},
                                 wp, sh);
  }
}

}  // namespace specsamp
