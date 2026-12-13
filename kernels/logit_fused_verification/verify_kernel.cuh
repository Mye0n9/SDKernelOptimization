// Kernel 1: verification. Computes each row's LSE with tiled online softmax, finds the first rejected
// candidate in the log domain, and (unless deferred) samples the correction or bonus token with one block.
//
// Rows per request: R = 2K+1 (K+1 target rows, then K draft rows), or R = K+1 for one-hot drafts.
// Grid: 1-D, B * R * G blocks. Block (b, r, g) handles tile g of row r of request b.
//
//   phase 1  every block: (max, sum-exp) of its tile -> partial_ms[b, r, g]
//   phase 2  last block of request b: merge the G tiles of each row -> LSE per row
//   phase 3  same block, one warp: accept candidate i iff u_i < exp(log p(x_i) - log q(x_i)); j = first rejection
//   phase 4  same block: correction token from max(p_j - q_j, 0), or bonus token from p_K if j == K
//            With defer = true, phase 4 is skipped and resample_kernel.cuh samples the token with many blocks.
//
// No FP32 probability tensor is written. DRAM reads: every row once, plus the rejected/bonus row 2-4 times.
#pragma once

#include "inverse_cdf.cuh"

namespace specsamp {

constexpr int kMaxK = 32;  // one warp decides the acceptance chain

template <bool ONEHOT>
__host__ __device__ __forceinline__ int rows_per_request(int K) {
  return ONEHOT ? K + 1 : 2 * K + 1;
}

template <typename T>
struct VerifyArgs {
  // inputs
  const int64_t* cand;  // [B,K] candidates sampled from q
  const T* d;           // [B,K,V] draft logits (nullptr for one-hot drafts)
  const T* t;           // [B,K+1,V] target logits
  Uniforms U;
  int K;
  int64_t V;
  // tiling of each row
  int G;          // tiles per row
  int64_t chunk;  // tile length (multiple of VEC)
  // workspace
  float2* partial_ms;  // [B,R,G] (max, sum-exp) per tile
  unsigned* counter;   // [B] finished blocks per request, zero on entry, reset to zero on exit
  // outputs
  int64_t* out;  // [B,K+1]
  int* acc_len;  // [B]
  float* lse;    // [B,R] or nullptr
  bool defer;    // skip phase 4 (the resample kernel samples the token)

  __device__ const T* target_row(int64_t b, int i) const { return t + (b * (K + 1) + i) * V; }
  __device__ const T* draft_row(int64_t b, int i) const { return d + (b * K + i) * V; }
};

// Phase 1: (max, sum-exp) of row[lo, hi), merged over the block.
template <int BLOCK, int VEC, typename T>
__device__ void tile_max_sumexp(const T* row, int64_t lo, int64_t hi, float& m, float& s, float2* smem) {
  m = -INFINITY, s = 0.f;
  for (int64_t i = lo + (int64_t)threadIdx.x * VEC; i < hi; i += (int64_t)BLOCK * VEC) {
    float x[VEC];
    load_vec<T, VEC>(row + i, x);
    float mx = x[0];
#pragma unroll
    for (int k = 1; k < VEC; ++k) mx = fmaxf(mx, x[k]);
    const float mn = fmaxf(m, mx);
    if (mn == -INFINITY) continue;
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < VEC; ++k) acc += __expf(x[k] - mn);
    s = s * __expf(m - mn) + acc;
    m = mn;
  }
  block_ms<BLOCK>(m, s, smem);
}

// Phase 2: LSE of each of the R rows from its G tiles. partial = partial_ms + b * R * G.
template <int BLOCK>
__device__ void merge_tiles_to_lse(const float2* partial, int R, int G, float* s_lse, float* lse_out) {
  for (int rr = threadIdx.x; rr < R; rr += BLOCK) {
    float mm = -INFINITY, ss = 0.f;
    for (int gg = 0; gg < G; ++gg) {
      const float2 v = __ldcg(&partial[rr * G + gg]);
      ms_combine(mm, ss, v.x, v.y);
    }
    s_lse[rr] = mm + __logf(ss);
    if (lse_out) lse_out[rr] = s_lse[rr];
  }
}

// Phase 3: number of accepted candidates j (index of the first rejection, K if none). Run by warp 0.
template <typename T, bool ONEHOT>
__device__ int count_accepted(const VerifyArgs<T>& a, int64_t b, const float* s_lse) {
  const int lane = threadIdx.x;
  const int K = a.K;
  bool rej = false;
  if (lane < K) {
    const int64_t x = a.cand[b * K + lane];
    const float lp = to_f(a.target_row(b, lane)[x]) - s_lse[lane];
    const float lq = ONEHOT ? 0.f : to_f(a.draft_row(b, lane)[x]) - s_lse[K + 1 + lane];
    rej = !(a.U.accept(b, lane) < expf(lp - lq));
  }
  const unsigned msk = __ballot_sync(kFull, rej);
  return msk ? __ffs(msk) - 1 : K;
}

// Phase 4: correction token (j < K) or bonus token (j == K), with one block.
template <int BLOCK, int VEC, typename T, bool ONEHOT>
__device__ int64_t sample_new_token(const VerifyArgs<T>& a, int64_t b, int j, const float* s_lse, SampleSmem& sm) {
  const int K = a.K;
  const float u = a.U.sample(b);
  const T* trow = a.target_row(b, j);
  const TargetProbWeight<T, VEC> wp{trow, s_lse[j]};
  if (j == K) return sample_prob<BLOCK, VEC>(wp, a.V, u, sm);
  if constexpr (ONEHOT) {
    return sample_residual<BLOCK, VEC>(ResidualOneHotWeight<T, VEC>{trow, s_lse[j], a.cand[b * K + j]}, wp, a.V, u, sm);
  } else {
    return sample_residual<BLOCK, VEC>(ResidualWeight<T, VEC>{trow, a.draft_row(b, j), s_lse[j], s_lse[K + 1 + j]},
                                       wp, a.V, u, sm);
  }
}

template <int BLOCK, int VEC, typename T, bool ONEHOT>
__global__ void __launch_bounds__(BLOCK) logit_fused_verify_kernel(VerifyArgs<T> a) {
  __shared__ SampleSmem sm;
  __shared__ float2 ms_smem[kWarp];
  __shared__ float s_lse[2 * kMaxK + 1];
  __shared__ bool is_last;
  __shared__ int s_j;

  const int K = a.K, G = a.G;
  const int R = rows_per_request<ONEHOT>(K);
  const int g = blockIdx.x % G;
  const int r = (blockIdx.x / G) % R;
  const int64_t b = blockIdx.x / ((int64_t)G * R);
  const T* row = r <= K ? a.target_row(b, r) : a.draft_row(b, r - K - 1);

  // ---- phase 1: (max, sum-exp) of this block's tile
  const int64_t lo = (int64_t)g * a.chunk, hi = min(a.V, lo + a.chunk);
  float m, s;
  tile_max_sumexp<BLOCK, VEC>(row, lo, hi, m, s, ms_smem);
  if (!publish_and_check_last(&a.partial_ms[(b * R + r) * G + g], make_float2(m, s), &a.counter[b],
                              (unsigned)(R * G), is_last))
    return;
  __threadfence();

  // ---- phase 2: LSE per row (only the last block of request b gets here)
  merge_tiles_to_lse<BLOCK>(a.partial_ms + b * R * G, R, G, s_lse, a.lse ? a.lse + b * R : nullptr);
  __syncthreads();

  // ---- phase 3: first rejection
  if (threadIdx.x < kWarp) {
    const int j = count_accepted<T, ONEHOT>(a, b, s_lse);
    if (threadIdx.x == 0) s_j = j;
  }
  __syncthreads();
  const int j = s_j;

  // ---- phase 4: correction or bonus token
  int64_t tok = -1;  // with defer, the resample kernel fills out[b, j] later
  if (!a.defer) tok = sample_new_token<BLOCK, VEC, T, ONEHOT>(a, b, j, s_lse, sm);
  if (threadIdx.x == 0) {
    write_output(a.cand, b, K, j, tok, a.out, a.acc_len);
    a.counter[b] = 0;
  }
}

}  // namespace specsamp
