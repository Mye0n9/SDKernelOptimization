// Inverse-CDF sampling from one vocabulary row whose weights are computed on the fly from logits.
//
// Rule (same as specverify/reference.py inverse_cdf_sample): with target = u * total,
// pick the first index i whose running sum of weights exceeds target.
//
// A weight functor W fills w[0..VEC) for indices i..i+VEC (i is a multiple of VEC, i + VEC <= V).
// No probability vector is stored: every pass re-reads the logits.
#pragma once

#include "primitives.cuh"

namespace specsamp {

// ============================================================================ weight functors

// p(v) = exp(t(v) - LSE_t): target probability (bonus token, or fallback when the residual is zero).
template <typename T, int VEC>
struct TargetProbWeight {
  const T* t;
  float lse;
  __device__ __forceinline__ void operator()(int64_t i, float (&w)[VEC]) const {
    load_vec<T, VEC>(t + i, w);
#pragma unroll
    for (int k = 0; k < VEC; ++k) w[k] = __expf(w[k] - lse);
  }
};

// max(p(v) - q(v), 0) with p = softmax(t), q = softmax(d): residual after a rejection.
template <typename T, int VEC>
struct ResidualWeight {
  const T* t;
  const T* d;
  float lse_t, lse_d;
  __device__ __forceinline__ void operator()(int64_t i, float (&w)[VEC]) const {
    float b[VEC];
    load_vec<T, VEC>(t + i, w);
    load_vec<T, VEC>(d + i, b);
#pragma unroll
    for (int k = 0; k < VEC; ++k) w[k] = fmaxf(__expf(w[k] - lse_t) - __expf(b[k] - lse_d), 0.f);
  }
};

// One-hot draft (n-gram, prompt lookup, greedy draft): q = e_x, so max(p - e_x, 0) is p with p(x) set to 0.
// The draft row is never read.
template <typename T, int VEC>
struct ResidualOneHotWeight {
  const T* t;
  float lse_t;
  int64_t x;
  __device__ __forceinline__ void operator()(int64_t i, float (&w)[VEC]) const {
    load_vec<T, VEC>(t + i, w);
#pragma unroll
    for (int k = 0; k < VEC; ++k) w[k] = (i + k == x) ? 0.f : __expf(w[k] - lse_t);
  }
};

// ============================================================================ row passes

struct SampleSmem {
  float red[kWarp];
  int first;
  long long result;
};

// Sum of weights over [lo, hi). lo is a multiple of VEC; hi is V or a multiple of VEC.
template <int BLOCK, int VEC, class W>
__device__ float row_total_range(const W& w, int64_t lo, int64_t hi, SampleSmem& sm) {
  float local = 0.f;
  for (int64_t i = lo + (int64_t)threadIdx.x * VEC; i < hi; i += (int64_t)BLOCK * VEC) {
    float x[VEC];
    w(i, x);
#pragma unroll
    for (int k = 0; k < VEC; ++k) local += x[k];
  }
  return block_sum<BLOCK>(local, sm.red);
}

template <int BLOCK, int VEC, class W>
__device__ float row_total(const W& w, int64_t V, SampleSmem& sm) {
  return row_total_range<BLOCK, VEC>(w, 0, V, sm);
}

// First index in [lo, hi) whose running sum (from lo) exceeds target; same value in every thread.
// Walks the range in steps of BLOCK*VEC elements with a block scan and stops at the step that crosses target.
// If rounding means target is never crossed: the last index with weight > 0 in the range, or -1 if there is none.
template <int BLOCK, int VEC, class W>
__device__ long long row_sample_range(const W& w, int64_t lo, int64_t hi, float target, SampleSmem& sm) {
  float running = 0.f;
  long long last_pos = -1;
  for (int64_t base = lo; base < hi; base += (int64_t)BLOCK * VEC) {
    const int64_t i0 = base + (int64_t)threadIdx.x * VEC;
    float x[VEC];
    if (i0 < hi) {
      w(i0, x);
    } else {
#pragma unroll
      for (int k = 0; k < VEC; ++k) x[k] = 0.f;
    }
    float local = 0.f;
#pragma unroll
    for (int k = 0; k < VEC; ++k) {
      local += x[k];
      if (x[k] > 0.f) last_pos = i0 + k;
    }
    float step_total;
    const float incl = block_incl_scan<BLOCK>(local, sm.red, &step_total);
    if (running + step_total > target) {  // same decision in every thread
      // The first thread whose inclusive sum crosses target owns the answer.
      if (threadIdx.x == 0) sm.first = BLOCK;
      __syncthreads();
      if (running + incl > target) atomicMin(&sm.first, (int)threadIdx.x);
      __syncthreads();
      if ((int)threadIdx.x == sm.first) {
        float acc = running + (incl - local);
        long long pick = -1;
#pragma unroll
        for (int k = 0; k < VEC; ++k) {
          if (x[k] > 0.f) {
            pick = i0 + k;
            acc += x[k];
            if (acc > target) break;
          }
        }
        sm.result = pick;
      }
      __syncthreads();
      const long long r = sm.result;
      if (r >= 0) return r;
      break;
    }
    running += step_total;
  }
  // Fallback: last index with weight > 0 in the range.
  __syncthreads();
  if (threadIdx.x == 0) sm.result = -1;
  __syncthreads();
  if (last_pos >= 0) atomicMax(&sm.result, last_pos);
  __syncthreads();
  const long long r = sm.result;
  __syncthreads();  // everyone reads sm.result before the next call overwrites it
  return r;
}

// Inverse-CDF sample over the whole row. All-zero row -> V - 1 (the reference clamps the same way).
template <int BLOCK, int VEC, class W>
__device__ int64_t row_sample(const W& w, int64_t V, float total, float u, SampleSmem& sm) {
  const long long r = row_sample_range<BLOCK, VEC>(w, 0, V, u * total, sm);
  return r >= 0 ? r : V - 1;
}

// ============================================================================ single-block samplers

// Correction token after a rejection: two passes over the row (total, then scan).
// If the residual mass is zero (p == q up to rounding), sample from p instead, as the reference does.
template <int BLOCK, int VEC, class WR, class WP>
__device__ int64_t sample_residual(const WR& wr, const WP& wp, int64_t V, float u, SampleSmem& sm) {
  const float tot = row_total<BLOCK, VEC>(wr, V, sm);
  if (tot > 0.f) return row_sample<BLOCK, VEC>(wr, V, tot, u, sm);
  return row_sample<BLOCK, VEC>(wp, V, row_total<BLOCK, VEC>(wp, V, sm), u, sm);
}

// Bonus token after all candidates are accepted: sample from p.
template <int BLOCK, int VEC, class WP>
__device__ int64_t sample_prob(const WP& wp, int64_t V, float u, SampleSmem& sm) {
  return row_sample<BLOCK, VEC>(wp, V, row_total<BLOCK, VEC>(wp, V, sm), u, sm);
}

}  // namespace specsamp
