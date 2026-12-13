// Device building blocks shared by both kernels:
//   - warp/block reductions and an inclusive block scan
//   - online-softmax (max, sum-exp) merging
//   - 16-byte vectorized loads (fp32: 4 values, bf16: 8 values)
//   - random numbers: given uniform tensors (for exact comparison) or in-kernel Philox
//   - writing one request's output row
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <curand_kernel.h>

#include <cstdint>

namespace specsamp {

constexpr int kWarp = 32;
constexpr unsigned kFull = 0xffffffffu;
// Philox numbers one call consumes per request: accept slots 0..31, sample slot 32.
// Consecutive calls must advance `offset` by kOffsetStride.
constexpr int kSampleSlot = 32;
constexpr uint64_t kOffsetStride = 64;

// ============================================================================ reductions

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
  for (int o = kWarp / 2; o > 0; o >>= 1) x += __shfl_xor_sync(kFull, x, o);
  return x;
}

// Sum over the block, returned to every thread. smem needs kWarp floats.
template <int BLOCK>
__device__ __forceinline__ float block_sum(float x, float* smem) {
  constexpr int NW = BLOCK / kWarp;
  const int lane = threadIdx.x % kWarp, wid = threadIdx.x / kWarp;
  x = warp_sum(x);
  __syncthreads();  // the previous call must finish reading smem before we overwrite it
  if (lane == 0) smem[wid] = x;
  __syncthreads();
  if (wid == 0) {
    x = lane < NW ? smem[lane] : 0.f;
    x = warp_sum(x);
    if (lane == 0) smem[0] = x;
  }
  __syncthreads();
  return smem[0];
}

// Merge two (max, sum-exp) pairs: online softmax [Milakov & Gimelshein 2018].
__device__ __forceinline__ void ms_combine(float& m, float& s, float m2, float s2) {
  const float mn = fmaxf(m, m2);
  if (mn == -INFINITY) return;  // both empty
  s = s * __expf(m - mn) + s2 * __expf(m2 - mn);
  m = mn;
}

// Merge (max, sum-exp) over the block, returned to every thread. smem needs kWarp float2.
template <int BLOCK>
__device__ __forceinline__ void block_ms(float& m, float& s, float2* smem) {
  constexpr int NW = BLOCK / kWarp;
  const int lane = threadIdx.x % kWarp, wid = threadIdx.x / kWarp;
#pragma unroll
  for (int o = kWarp / 2; o > 0; o >>= 1) {
    const float m2 = __shfl_xor_sync(kFull, m, o), s2 = __shfl_xor_sync(kFull, s, o);
    ms_combine(m, s, m2, s2);
  }
  __syncthreads();
  if (lane == 0) smem[wid] = make_float2(m, s);
  __syncthreads();
  if (wid == 0) {
    float2 v = lane < NW ? smem[lane] : make_float2(-INFINITY, 0.f);
    m = v.x, s = v.y;
#pragma unroll
    for (int o = kWarp / 2; o > 0; o >>= 1) {
      const float m2 = __shfl_xor_sync(kFull, m, o), s2 = __shfl_xor_sync(kFull, s, o);
      ms_combine(m, s, m2, s2);
    }
    if (lane == 0) smem[0] = make_float2(m, s);
  }
  __syncthreads();
  m = smem[0].x, s = smem[0].y;
}

// Inclusive scan over the block. Writes the block total to *total (same value in every thread).
template <int BLOCK>
__device__ __forceinline__ float block_incl_scan(float x, float* smem, float* total) {
  constexpr int NW = BLOCK / kWarp;
  const int lane = threadIdx.x % kWarp, wid = threadIdx.x / kWarp;
#pragma unroll
  for (int o = 1; o < kWarp; o <<= 1) {
    const float y = __shfl_up_sync(kFull, x, o);
    if (lane >= o) x += y;
  }
  __syncthreads();
  if (lane == kWarp - 1) smem[wid] = x;
  __syncthreads();
  if (wid == 0) {
    float w = lane < NW ? smem[lane] : 0.f;
#pragma unroll
    for (int o = 1; o < kWarp; o <<= 1) {
      const float y = __shfl_up_sync(kFull, w, o);
      if (lane >= o) w += y;
    }
    if (lane < NW) smem[lane] = w;
  }
  __syncthreads();
  *total = smem[NW - 1];
  return x + (wid > 0 ? smem[wid - 1] : 0.f);
}

// ============================================================================ loads

template <typename T>
__device__ __forceinline__ float to_f(T x);
template <>
__device__ __forceinline__ float to_f<float>(float x) { return x; }
template <>
__device__ __forceinline__ float to_f<__nv_bfloat16>(__nv_bfloat16 x) { return __bfloat162float(x); }

// Load VEC consecutive values as float. VEC > 1 only when the host guarantees 16-byte alignment (V % VEC == 0).
template <typename T, int VEC>
__device__ __forceinline__ void load_vec(const T* __restrict__ ptr, float (&o)[VEC]) {
  if constexpr (VEC == 1) {
    o[0] = to_f(ptr[0]);
  } else if constexpr (sizeof(T) == 4 && VEC == 4) {
    const float4 v = __ldg(reinterpret_cast<const float4*>(ptr));
    o[0] = v.x, o[1] = v.y, o[2] = v.z, o[3] = v.w;
  } else if constexpr (sizeof(T) == 2 && VEC == 8) {
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(ptr));
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 f = __bfloat1622float2(h[k]);
      o[2 * k] = f.x, o[2 * k + 1] = f.y;
    }
  } else {
#pragma unroll
    for (int k = 0; k < VEC; ++k) o[k] = to_f(ptr[k]);
  }
}

// ============================================================================ random numbers

struct Uniforms {
  const float* u_accept;  // [B,K], or nullptr to use Philox
  const float* u_sample;  // [B],   or nullptr to use Philox
  uint64_t seed, offset;
  int K;

  __device__ __forceinline__ static float philox(uint64_t seed, uint64_t offset, int64_t b, int slot) {
    curandStatePhilox4_32_10_t st;
    curand_init(seed, (unsigned long long)b, offset + slot, &st);  // subsequence = request index
    return 1.f - curand_uniform(&st);                               // (0,1] -> [0,1)
  }
  // Uniform for the acceptance test of candidate i of request b.
  __device__ __forceinline__ float accept(int64_t b, int i) const {
    return u_accept ? u_accept[b * K + i] : philox(seed, offset, b, i);
  }
  // Uniform for sampling the correction or bonus token of request b.
  __device__ __forceinline__ float sample(int64_t b) const {
    return u_sample ? u_sample[b] : philox(seed, offset, b, kSampleSlot);
  }
};

// ============================================================================ output

// Fill out[b, :] given j accepted candidates and the new token: cand[0..j), tok, then -1. Called by one thread.
__device__ __forceinline__ void write_output(const int64_t* cand, int64_t b, int K, int j, int64_t tok,
                                             int64_t* out, int* acc_len) {
  int64_t* o = out + b * (K + 1);
  for (int i = 0; i <= K; ++i) o[i] = i < j ? cand[b * K + i] : (i == j ? tok : -1);
  acc_len[b] = j;
}

// Last-block pattern: thread 0 publishes this block's partial result and counts the finished blocks of the request.
// Returns true in every thread of the block that finishes last (out of n_blocks).
template <typename P>
__device__ __forceinline__ bool publish_and_check_last(P* slot, P value, unsigned* counter, unsigned n_blocks,
                                                       bool& is_last) {
  if (threadIdx.x == 0) {
    *slot = value;
    __threadfence();
    is_last = atomicAdd(counter, 1u) == n_blocks - 1;
  }
  __syncthreads();
  return is_last;
}

}  // namespace specsamp
