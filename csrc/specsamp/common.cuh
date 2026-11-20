// S1/S2/S4 공통 device 유틸리티.
//
// - warp-shuffle 기반 block reduction / inclusive scan
// - 16-byte vectorized load (fp32: 4개, bf16: 8개)
// - 행 하나에 대한 weight functor (확률, residual, logits에서 즉석 계산하는 확률/residual)
// - inverse-CDF 샘플링: reference.inverse_cdf_sample과 같은 규칙
//   (target = u * total, cdf[i] > target 인 최초 i)
// - 난수: 외부 uniform 텐서(정확성 대조용) 또는 커널 내부 Philox
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <curand_kernel.h>

#include <cstdint>

namespace specsamp {

constexpr int kWarp = 32;
constexpr unsigned kFull = 0xffffffffu;
// 한 호출이 요청마다 소비하는 Philox 수: accept 0..31, sample 32. 호출 간 offset 간격.
constexpr int kSampleSlot = 32;
constexpr uint64_t kOffsetStride = 64;

// ---------------------------------------------------------------- reductions

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
  for (int o = kWarp / 2; o > 0; o >>= 1) x += __shfl_xor_sync(kFull, x, o);
  return x;
}

// 모든 thread에 block 합을 돌려준다. smem은 kWarp개 이상.
template <int BLOCK>
__device__ __forceinline__ float block_sum(float x, float* smem) {
  constexpr int NW = BLOCK / kWarp;
  const int lane = threadIdx.x % kWarp, wid = threadIdx.x / kWarp;
  x = warp_sum(x);
  __syncthreads();  // 직전 호출의 smem 읽기가 끝난 뒤 덮어쓴다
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

// (max, sum-exp) 쌍의 결합. online softmax [Milakov & Gimelshein 2018].
__device__ __forceinline__ void ms_combine(float& m, float& s, float m2, float s2) {
  const float mn = fmaxf(m, m2);
  if (mn == -INFINITY) return;  // 둘 다 비어 있음
  s = s * __expf(m - mn) + s2 * __expf(m2 - mn);
  m = mn;
}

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

// block inclusive scan. *total에 block 합을 돌려준다(모든 thread 동일 값).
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

// ---------------------------------------------------------------- loads

template <typename T>
__device__ __forceinline__ float to_f(T x);
template <>
__device__ __forceinline__ float to_f<float>(float x) { return x; }
template <>
__device__ __forceinline__ float to_f<__nv_bfloat16>(__nv_bfloat16 x) { return __bfloat162float(x); }

// 16-byte 정렬을 host가 보장할 때만 VEC > 1 을 쓴다 (V % VEC == 0).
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

// ---------------------------------------------------------------- weight functors
// operator()(i, w): i는 VEC의 배수이고 i + VEC <= V.

template <typename T, int VEC>
struct ProbW {  // p(v)
  const T* p;
  __device__ __forceinline__ void operator()(int64_t i, float (&w)[VEC]) const { load_vec<T, VEC>(p + i, w); }
};

template <typename T, int VEC>
struct ResidW {  // max(p(v) - q(v), 0)
  const T* p;
  const T* q;
  __device__ __forceinline__ void operator()(int64_t i, float (&w)[VEC]) const {
    float b[VEC];
    load_vec<T, VEC>(p + i, w);
    load_vec<T, VEC>(q + i, b);
#pragma unroll
    for (int k = 0; k < VEC; ++k) w[k] = fmaxf(w[k] - b[k], 0.f);
  }
};

template <typename T, int VEC>
struct LogitProbW {  // exp(t(v) - LSE_t)
  const T* t;
  float lse;
  __device__ __forceinline__ void operator()(int64_t i, float (&w)[VEC]) const {
    load_vec<T, VEC>(t + i, w);
#pragma unroll
    for (int k = 0; k < VEC; ++k) w[k] = __expf(w[k] - lse);
  }
};

template <typename T, int VEC>
struct LogitResidW {  // max(exp(t(v) - LSE_t) - exp(d(v) - LSE_d), 0)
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

// one-hot draft (n-gram / prompt lookup / greedy draft): q = e_x 이므로 residual max(p - e_x, 0)은
// x 자리만 0이고 나머지는 p 그대로다 (p(x) <= 1). q 행을 읽지 않는다.
template <typename T, int VEC>
struct ResidOneHotW {
  const T* p;
  int64_t x;
  __device__ __forceinline__ void operator()(int64_t i, float (&w)[VEC]) const {
    load_vec<T, VEC>(p + i, w);
#pragma unroll
    for (int k = 0; k < VEC; ++k)
      if (i + k == x) w[k] = 0.f;
  }
};

template <typename T, int VEC>
struct LogitResidOneHotW {  // exp(t(v) - LSE_t), v != x
  const T* t;
  float lse_t;
  int64_t x;
  __device__ __forceinline__ void operator()(int64_t i, float (&w)[VEC]) const {
    load_vec<T, VEC>(t + i, w);
#pragma unroll
    for (int k = 0; k < VEC; ++k) w[k] = (i + k == x) ? 0.f : __expf(w[k] - lse_t);
  }
};

// ---------------------------------------------------------------- draft 표현 (확률 입력 커널의 policy)
// DenseDraft: q [B,K,V]를 읽는다. OneHotDraft: q(x) = 1, residual은 p에서 x만 뺀다.
template <typename T, int VEC>
struct DenseDraft {
  const T* q;
  __device__ __forceinline__ float prob(int64_t b, int K, int i, int64_t V, int64_t x) const {
    return to_f(q[(b * K + i) * V + x]);
  }
  __device__ __forceinline__ ResidW<T, VEC> resid(const T* prow, int64_t b, int K, int j, int64_t V,
                                                  int64_t /*x*/) const {
    return {prow, q + (b * K + j) * V};
  }
};

template <typename T, int VEC>
struct OneHotDraft {
  __device__ __forceinline__ float prob(int64_t, int, int, int64_t, int64_t) const { return 1.f; }
  __device__ __forceinline__ ResidOneHotW<T, VEC> resid(const T* prow, int64_t, int, int, int64_t,
                                                        int64_t x) const {
    return {prow, x};
  }
};

// ---------------------------------------------------------------- argmax (greedy 검증)
// (값, index) 쌍의 비교: 큰 값, 같으면 작은 index (torch.argmax와 같은 첫 최댓값 규칙). NaN은 무시.
__device__ __forceinline__ void argmax_combine(float& v, long long& i, float v2, long long i2) {
  if (i2 < 0) return;
  if (i < 0 || v2 > v || (v2 == v && i2 < i)) v = v2, i = i2;
}

template <int BLOCK>
__device__ __forceinline__ void block_argmax(float& v, long long& i, float* sv, long long* si) {
  constexpr int NW = BLOCK / kWarp;
  const int lane = threadIdx.x % kWarp, wid = threadIdx.x / kWarp;
#pragma unroll
  for (int o = kWarp / 2; o > 0; o >>= 1) {
    const float v2 = __shfl_xor_sync(kFull, v, o);
    const long long i2 = __shfl_xor_sync(kFull, i, o);
    argmax_combine(v, i, v2, i2);
  }
  __syncthreads();
  if (lane == 0) sv[wid] = v, si[wid] = i;
  __syncthreads();
  if (wid == 0) {
    v = lane < NW ? sv[lane] : -INFINITY;
    i = lane < NW ? si[lane] : -1;
#pragma unroll
    for (int o = kWarp / 2; o > 0; o >>= 1) {
      const float v2 = __shfl_xor_sync(kFull, v, o);
      const long long i2 = __shfl_xor_sync(kFull, i, o);
      argmax_combine(v, i, v2, i2);
    }
    if (lane == 0) sv[0] = v, si[0] = i;
  }
  __syncthreads();
  v = sv[0], i = si[0];
}

// ---------------------------------------------------------------- row sampling

struct SampleSmem {
  float red[kWarp];
  int first;
  long long result;
};

// [lo, hi) 구간 weight 합. lo는 VEC 배수, hi는 V 또는 VEC 배수.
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

// [lo, hi) 구간 inverse-CDF 샘플링: 구간 안 누적합이 target을 넘는 최초 index. 모든 thread에 같은 값.
// sub-chunk(BLOCK*VEC 원소) 단위로 block scan을 하고, target을 넘는 sub-chunk에서 멈춘다(조기 종료).
// 반올림 때문에 끝까지 못 찾으면 구간 안 weight > 0 인 마지막 index, 그것도 없으면 -1.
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
    float chunk_total;
    const float incl = block_incl_scan<BLOCK>(local, sm.red, &chunk_total);
    if (running + chunk_total > target) {  // block 전체에서 같은 판정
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
    running += chunk_total;
  }
  // fallback: 구간 안 weight > 0 인 마지막 index
  __syncthreads();
  if (threadIdx.x == 0) sm.result = -1;
  __syncthreads();
  if (last_pos >= 0) atomicMax(&sm.result, last_pos);
  __syncthreads();
  const long long r = sm.result;
  __syncthreads();  // 다음 호출이 sm.result를 덮기 전에 모두 읽는다
  return r;
}

// 행 전체 inverse-CDF 샘플링 (reference.inverse_cdf_sample과 같은 규칙). 전부 0이면 V-1(reference의 clamp).
template <int BLOCK, int VEC, class W>
__device__ int64_t row_sample(const W& w, int64_t V, float total, float u, SampleSmem& sm) {
  const long long r = row_sample_range<BLOCK, VEC>(w, 0, V, u * total, sm);
  return r >= 0 ? r : V - 1;
}

// ---------------------------------------------------------------- RNG

struct Uniforms {
  const float* u_accept;  // [B,K] 또는 nullptr
  const float* u_sample;  // [B] 또는 nullptr
  uint64_t seed, offset;
  int K;

  __device__ __forceinline__ static float philox(uint64_t seed, uint64_t offset, int64_t b, int slot) {
    curandStatePhilox4_32_10_t st;
    curand_init(seed, (unsigned long long)b, offset + slot, &st);
    return 1.f - curand_uniform(&st);  // (0,1] -> [0,1)
  }
  __device__ __forceinline__ float accept(int64_t b, int i) const {
    return u_accept ? u_accept[b * K + i] : philox(seed, offset, b, i);
  }
  __device__ __forceinline__ float sample(int64_t b) const {
    return u_sample ? u_sample[b] : philox(seed, offset, b, kSampleSlot);
  }
};

// 거부 위치 j에서 residual 샘플링. residual mass가 0이면(수치 경계) p_j에서 뽑는다(reference와 같음).
template <int BLOCK, int VEC, class WR, class WP>
__device__ int64_t sample_residual(const WR& wr, const WP& wp, int64_t V, float u, SampleSmem& sm) {
  const float tot = row_total<BLOCK, VEC>(wr, V, sm);
  if (tot > 0.f) return row_sample<BLOCK, VEC>(wr, V, tot, u, sm);
  return row_sample<BLOCK, VEC>(wp, V, row_total<BLOCK, VEC>(wp, V, sm), u, sm);
}

template <int BLOCK, int VEC, class WP>
__device__ int64_t sample_prob(const WP& wp, int64_t V, float u, SampleSmem& sm) {
  return row_sample<BLOCK, VEC>(wp, V, row_total<BLOCK, VEC>(wp, V, sm), u, sm);
}

// 수락 길이 j를 받아 out[b, :]을 채운다 (thread 하나가 호출).
__device__ __forceinline__ void write_output(const int64_t* cand, int64_t b, int K, int j, int64_t tok,
                                            int64_t* out, int* acc_len) {
  int64_t* o = out + b * (K + 1);
  for (int i = 0; i <= K; ++i) o[i] = i < j ? cand[b * K + i] : (i == j ? tok : -1);
  acc_len[b] = j;
}

}  // namespace specsamp
