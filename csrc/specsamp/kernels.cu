// Fused-Eager(S1), Lazy(S2), Split-Lazy(S3), Logits-Fused(S4) chain speculative sampling + greedy 검증.
//
// 공통 입출력
//   cand      [B,K]    int64  q에서 샘플링된 후보
//   S1/S2/S3: q [B,K,V], p [B,K+1,V]  확률 (fp32 또는 bf16)
//   S4:       d [B,K,V], t [B,K+1,V]  logits (bf16 또는 fp32), temperature 1
//   one-hot draft(n-gram, prompt lookup, greedy draft): q / d 없이 호출한다(None). q = e_{cand}로 보고
//     수락 확률 p(x), residual = p에서 x만 0. draft 행을 읽지 않는다 (DenseDraft / OneHotDraft policy).
//   greedy 검증 (T=0): t [B,K+1,V] (logits 또는 확률)의 행별 argmax와 후보를 비교한다.
//   out       [B,K+1]  int64  확정 토큰, 사용하지 않는 자리는 -1
//   acc_len   [B]      int32  수락된 후보 수
// 난수: u_accept [B,K], u_sample [B] (fp32)가 주어지면 그대로 쓰고, 아니면 커널 내부 Philox(seed, offset).
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

#include "common.cuh"

namespace specsamp {

constexpr int kMaxK = 32;  // warp 하나로 수락 chain을 판정한다

// ============================================================== S1 fused eager
// grid (K+1, B). block (i, b)는 위치 i의 보정 토큰(i<K) 또는 bonus 토큰(i=K)을 미리 뽑는다.
// 각 요청에서 마지막으로 끝난 block이 수락 길이를 정하고 출력한다(추가 kernel, CPU 동기화 없음).
template <int BLOCK, int VEC, typename T, class D>
__global__ void __launch_bounds__(BLOCK) s1_eager_kernel(const int64_t* __restrict__ cand, D dq,
                                                         const T* __restrict__ p, Uniforms U, int K, int64_t V,
                                                         int64_t* ws_tok, int* ws_acc, unsigned* counter,
                                                         int64_t* out, int* acc_len) {
  __shared__ SampleSmem sm;
  __shared__ bool is_last;
  const int i = blockIdx.x;
  const int64_t b = blockIdx.y;
  const float u = U.sample(b);
  const T* prow = p + (b * (K + 1) + i) * V;

  int64_t tok;
  if (i < K) {
    const int64_t x = cand[b * K + i];
    tok = sample_residual<BLOCK, VEC>(dq.resid(prow, b, K, i, V, x), ProbW<T, VEC>{prow}, V, u, sm);
    if (threadIdx.x == 0) ws_acc[b * K + i] = U.accept(b, i) * dq.prob(b, K, i, V, x) < to_f(prow[x]);
  } else {
    tok = sample_prob<BLOCK, VEC>(ProbW<T, VEC>{prow}, V, u, sm);
  }

  if (threadIdx.x == 0) {
    ws_tok[b * (K + 1) + i] = tok;
    __threadfence();
    is_last = atomicAdd(&counter[b], 1u) == (unsigned)K;
  }
  __syncthreads();
  if (is_last && threadIdx.x == 0) {
    __threadfence();
    int j = K;
    for (int k = 0; k < K; ++k)
      if (!__ldcg(&ws_acc[b * K + k])) { j = k; break; }
    write_output(cand, b, K, j, __ldcg(&ws_tok[b * (K + 1) + j]), out, acc_len);
    counter[b] = 0;  // 다음 호출을 위해 재설정
  }
}

// ============================================================== S2 lazy
// grid (B). 수락 판정을 먼저 하고, 거부 행(또는 bonus 행) 하나만 읽는다.
template <int BLOCK, int VEC, typename T, class D>
__global__ void __launch_bounds__(BLOCK) s2_lazy_kernel(const int64_t* __restrict__ cand, D dq,
                                                        const T* __restrict__ p, Uniforms U, int K, int64_t V,
                                                        int64_t* out, int* acc_len) {
  __shared__ SampleSmem sm;
  __shared__ int s_j;
  const int64_t b = blockIdx.x;
  if (threadIdx.x < kWarp) {
    const int lane = threadIdx.x;
    bool rej = false;
    if (lane < K) {
      const int64_t x = cand[b * K + lane];
      const float qx = dq.prob(b, K, lane, V, x);
      const float px = to_f(p[(b * (K + 1) + lane) * V + x]);
      rej = !(U.accept(b, lane) * qx < px);
    }
    const unsigned m = __ballot_sync(kFull, rej);
    if (lane == 0) s_j = m ? __ffs(m) - 1 : K;
  }
  __syncthreads();
  const int j = s_j;
  const float u = U.sample(b);
  const T* prow = p + (b * (K + 1) + j) * V;
  int64_t tok;
  if (j < K) {
    tok = sample_residual<BLOCK, VEC>(dq.resid(prow, b, K, j, V, cand[b * K + j]), ProbW<T, VEC>{prow}, V, u, sm);
  } else {
    tok = sample_prob<BLOCK, VEC>(ProbW<T, VEC>{prow}, V, u, sm);
  }
  if (threadIdx.x == 0) write_output(cand, b, K, j, tok, out, acc_len);
}

// ============================================================== S3 multi-block lazy
// grid (G, B). 요청 b의 거부 행(또는 bonus 행)을 G개 구간으로 나눠 G개 block이 처리한다.
// 1) 모든 block이 수락 chain을 다시 판정한다(K개 scalar load, S2와 같은 판정이라 결과도 같다).
// 2) block g는 구간 g의 weight 합을 workspace에 쓴다 → 행 전체를 G개 SM이 병렬로 한 번 읽는다.
// 3) 요청 b의 마지막 block이 G개 부분합을 block scan해 u·total이 들어가는 구간 g*를 찾고,
//    g* 구간만 scan한다(행의 1/G). S2는 같은 일을 block 하나로 행 전체 reduce + scan 했다.
template <int BLOCK, int VEC, typename T, class D>
__global__ void __launch_bounds__(BLOCK) s3_multiblock_kernel(const int64_t* __restrict__ cand,
                                                              D dq, const T* __restrict__ p,
                                                              Uniforms U, int K, int64_t V, int G, int64_t chunk,
                                                              float* ws_sum, unsigned* counter, int64_t* out,
                                                              int* acc_len) {
  __shared__ SampleSmem sm;
  __shared__ int s_j, s_g;
  __shared__ float s_target;
  __shared__ bool is_last;
  const int g = blockIdx.x;
  const int64_t b = blockIdx.y;

  // ---- 1) 수락 판정
  if (threadIdx.x < kWarp) {
    const int lane = threadIdx.x;
    bool rej = false;
    if (lane < K) {
      const int64_t x = cand[b * K + lane];
      const float qx = dq.prob(b, K, lane, V, x);
      const float px = to_f(p[(b * (K + 1) + lane) * V + x]);
      rej = !(U.accept(b, lane) * qx < px);
    }
    const unsigned m = __ballot_sync(kFull, rej);
    if (lane == 0) s_j = m ? __ffs(m) - 1 : K;
  }
  __syncthreads();
  const int j = s_j;
  const T* prow = p + (b * (K + 1) + j) * V;
  // j == K(bonus)이면 wr은 쓰지 않는다. 범위 안의 행(0)과 index -1로 만들어 둔다.
  const auto wr = dq.resid(prow, b, K, j < K ? j : 0, V, j < K ? cand[b * K + j] : -1);
  const ProbW<T, VEC> wp{prow};

  // ---- 2) 구간 부분합
  const int64_t lo = (int64_t)g * chunk, hi = min(V, lo + chunk);
  const float part = j < K ? row_total_range<BLOCK, VEC>(wr, lo, hi, sm) : row_total_range<BLOCK, VEC>(wp, lo, hi, sm);
  if (threadIdx.x == 0) {
    ws_sum[b * G + g] = part;
    __threadfence();
    is_last = atomicAdd(&counter[b], 1u) == (unsigned)(G - 1);
  }
  __syncthreads();
  if (!is_last) return;
  __threadfence();

  // ---- 3) 구간 선택: G개 부분합의 block scan (G <= BLOCK, host가 보장)
  const float u = U.sample(b);
  const float s = (int)threadIdx.x < G ? __ldcg(&ws_sum[b * G + threadIdx.x]) : 0.f;
  float total;
  const float incl = block_incl_scan<BLOCK>(s, sm.red, &total);
  int64_t tok;
  if (!(total > 0.f)) {
    // residual mass 0 (p_j == q_j 수치 경계): reference처럼 p_j 전체에서 뽑는다. 드문 경로라 block 하나로 처리.
    tok = sample_prob<BLOCK, VEC>(wp, V, u, sm);
  } else {
    const float target = u * total;
    if (threadIdx.x == 0) s_g = BLOCK;
    __syncthreads();
    if ((int)threadIdx.x < G && incl > target) atomicMin(&s_g, (int)threadIdx.x);
    __syncthreads();
    if (s_g == BLOCK) {  // 반올림으로 못 찾음: 합이 양수인 마지막 구간의 끝
      __syncthreads();
      if (threadIdx.x == 0) s_g = -1;
      __syncthreads();
      if ((int)threadIdx.x < G && s > 0.f) atomicMax(&s_g, (int)threadIdx.x);
      __syncthreads();
      if ((int)threadIdx.x == s_g) s_target = s;  // 구간 끝까지 → 구간의 마지막 양수 index
    } else if ((int)threadIdx.x == s_g) {
      s_target = target - (incl - s);  // 구간 안에서의 target
    }
    __syncthreads();
    if (s_g < 0) {
      tok = V - 1;  // total > 0 인데 양수 구간이 없음: 수치적으로 불가능하지만 범위 밖 접근을 막는다
    } else {
      const int64_t glo = (int64_t)s_g * chunk, ghi = min(V, glo + chunk);
      const long long r = j < K ? row_sample_range<BLOCK, VEC>(wr, glo, ghi, s_target, sm)
                                : row_sample_range<BLOCK, VEC>(wp, glo, ghi, s_target, sm);
      tok = r >= 0 ? r : V - 1;
    }
  }
  if (threadIdx.x == 0) {
    write_output(cand, b, K, j, tok, out, acc_len);
    counter[b] = 0;
  }
}

// ============================================================== S4 logits-fused
// 1D grid B * R * G, R = 2K+1 (target 행 K+1개, draft 행 K개), G = 행당 분할 수.
// ONEHOT: draft logits가 없다(R = K+1). log q(x) = 0, residual = p_j에서 x_j만 0.
// 1) 각 block이 한 행의 V/G 구간에서 online softmax (max, sum-exp) 부분값을 workspace에 쓴다.
// 2) 요청 b의 R*G개 block 중 마지막 block이 부분값을 합쳐 LSE를 만들고,
//    log-domain 수락 판정 → 거부 행(또는 bonus 행)에서 확률을 즉석 계산해 lazy 샘플링한다.
// FP32 확률 텐서는 만들지 않는다. 읽는 양: 모든 행 1회 + 거부/bonus 행 2~4회(reduce, scan).
template <int BLOCK, int VEC, typename T, bool ONEHOT>
__global__ void __launch_bounds__(BLOCK) s4_logits_kernel(const int64_t* __restrict__ cand, const T* __restrict__ d,
                                                          const T* __restrict__ t, Uniforms U, int K, int64_t V,
                                                          int G, int64_t chunk, float2* ws_ms, unsigned* counter,
                                                          int64_t* out, int* acc_len, float* lse_out) {
  __shared__ SampleSmem sm;
  __shared__ float2 ms_smem[kWarp];
  __shared__ float s_lse[2 * kMaxK + 1];
  __shared__ bool is_last;
  __shared__ int s_j;
  const int R = ONEHOT ? K + 1 : 2 * K + 1;
  const int g = blockIdx.x % G;
  const int r = (blockIdx.x / G) % R;
  const int64_t b = blockIdx.x / ((int64_t)G * R);
  const T* row = r <= K ? t + (b * (K + 1) + r) * V : d + (b * K + (r - K - 1)) * V;

  // ---- phase 1: 부분 (max, sum-exp)
  const int64_t lo = (int64_t)g * chunk, hi = min(V, lo + chunk);
  float m = -INFINITY, s = 0.f;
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
  block_ms<BLOCK>(m, s, ms_smem);
  if (threadIdx.x == 0) {
    ws_ms[(b * R + r) * G + g] = make_float2(m, s);
    __threadfence();
    is_last = atomicAdd(&counter[b], 1u) == (unsigned)(R * G - 1);
  }
  __syncthreads();
  if (!is_last) return;
  __threadfence();

  // ---- phase 2: LSE 합치기
  for (int rr = threadIdx.x; rr < R; rr += BLOCK) {
    float mm = -INFINITY, ss = 0.f;
    for (int gg = 0; gg < G; ++gg) {
      const float2 v = __ldcg(&ws_ms[(b * R + rr) * G + gg]);
      ms_combine(mm, ss, v.x, v.y);
    }
    s_lse[rr] = mm + __logf(ss);
    if (lse_out) lse_out[b * R + rr] = s_lse[rr];
  }
  __syncthreads();

  // ---- phase 3: 수락 판정 (log-domain): u < exp(log p(x) - log q(x))
  if (threadIdx.x < kWarp) {
    const int lane = threadIdx.x;
    bool rej = false;
    if (lane < K) {
      const int64_t x = cand[b * K + lane];
      const float lp = to_f(t[(b * (K + 1) + lane) * V + x]) - s_lse[lane];
      const float lq = ONEHOT ? 0.f : to_f(d[(b * K + lane) * V + x]) - s_lse[K + 1 + lane];
      rej = !(U.accept(b, lane) < expf(lp - lq));
    }
    const unsigned msk = __ballot_sync(kFull, rej);
    if (lane == 0) s_j = msk ? __ffs(msk) - 1 : K;
  }
  __syncthreads();

  // ---- phase 4: lazy 보정/bonus 샘플링 (확률 즉석 계산)
  const int j = s_j;
  const float u = U.sample(b);
  const T* trow = t + (b * (K + 1) + j) * V;
  const LogitProbW<T, VEC> wp{trow, s_lse[j]};
  int64_t tok;
  if (j < K) {
    if constexpr (ONEHOT) {
      tok = sample_residual<BLOCK, VEC>(LogitResidOneHotW<T, VEC>{trow, s_lse[j], cand[b * K + j]}, wp, V, u, sm);
    } else {
      tok = sample_residual<BLOCK, VEC>(
          LogitResidW<T, VEC>{trow, d + (b * K + j) * V, s_lse[j], s_lse[K + 1 + j]}, wp, V, u, sm);
    }
  } else {
    tok = sample_prob<BLOCK, VEC>(wp, V, u, sm);
  }
  if (threadIdx.x == 0) {
    write_output(cand, b, K, j, tok, out, acc_len);
    counter[b] = 0;
  }
}

// ============================================================== greedy 검증 (temperature 0)
// 1D grid B * (K+1) * G. block은 target 행 r의 구간 g에서 (최댓값, index)를 구해 workspace에 쓴다.
// 요청 b의 마지막 block이 행마다 G개를 합쳐 argmax를 만들고, 후보와 처음 다른 위치 j에서
// argmax_j를 보정 토큰으로 쓴다(전부 같으면 argmax_K가 bonus). 수락 판정에 행 전체 argmax가 필요하므로
// 모든 행을 읽는다(eager가 필수). G로 행을 나눠 작은 B에서도 SM을 채운다(Split 패턴).
template <int BLOCK, int VEC, typename T>
__global__ void __launch_bounds__(BLOCK) greedy_kernel(const int64_t* __restrict__ cand, const T* __restrict__ t,
                                                       int K, int64_t V, int G, int64_t chunk, float* ws_val,
                                                       long long* ws_idx, unsigned* counter, int64_t* out,
                                                       int* acc_len) {
  __shared__ float sv[kWarp];
  __shared__ long long si[kWarp];
  __shared__ long long s_arg[kMaxK + 1];
  __shared__ bool is_last;
  const int R = K + 1;
  const int g = blockIdx.x % G;
  const int r = (blockIdx.x / G) % R;
  const int64_t b = blockIdx.x / ((int64_t)G * R);
  const T* row = t + (b * R + r) * V;

  const int64_t lo = (int64_t)g * chunk, hi = min(V, lo + chunk);
  float v = -INFINITY;
  long long idx = -1;
  for (int64_t i = lo + (int64_t)threadIdx.x * VEC; i < hi; i += (int64_t)BLOCK * VEC) {
    float x[VEC];
    load_vec<T, VEC>(row + i, x);
#pragma unroll
    for (int k = 0; k < VEC; ++k)
      if (idx < 0 || x[k] > v) v = x[k], idx = i + k;  // 같은 thread 안에서는 index가 증가하므로 첫 최댓값 유지
  }
  block_argmax<BLOCK>(v, idx, sv, si);
  if (threadIdx.x == 0) {
    ws_val[(b * R + r) * G + g] = v;
    ws_idx[(b * R + r) * G + g] = idx;
    __threadfence();
    is_last = atomicAdd(&counter[b], 1u) == (unsigned)(R * G - 1);
  }
  __syncthreads();
  if (!is_last) return;
  __threadfence();
  for (int rr = threadIdx.x; rr < R; rr += BLOCK) {
    float bv = -INFINITY;
    long long bi = -1;
    for (int gg = 0; gg < G; ++gg)
      argmax_combine(bv, bi, __ldcg(&ws_val[(b * R + rr) * G + gg]), __ldcg(&ws_idx[(b * R + rr) * G + gg]));
    s_arg[rr] = bi < 0 ? 0 : bi;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    int j = K;
    for (int k = 0; k < K; ++k)
      if (cand[b * K + k] != s_arg[k]) { j = k; break; }
    write_output(cand, b, K, j, s_arg[j], out, acc_len);
    counter[b] = 0;
  }
}

// ============================================================== host

namespace {

// q가 없으면(one-hot draft) p만 검사한다.
void check_common(const torch::Tensor& cand, const c10::optional<torch::Tensor>& q, const torch::Tensor& p) {
  TORCH_CHECK(cand.is_cuda() && p.is_cuda(), "inputs must be CUDA tensors");
  TORCH_CHECK(cand.dtype() == torch::kInt64, "cand_ids must be int64");
  TORCH_CHECK(cand.dim() == 2 && p.dim() == 3, "expected cand [B,K], p [B,K+1,V]");
  TORCH_CHECK(cand.is_contiguous() && p.is_contiguous(), "inputs must be contiguous");
  TORCH_CHECK(p.dtype() == torch::kFloat32 || p.dtype() == torch::kBFloat16, "dtype must be float32 or bfloat16");
  const auto B = cand.size(0), K = cand.size(1), V = p.size(2);
  TORCH_CHECK(K >= 1 && K <= kMaxK, "1 <= K <= 32 required");
  TORCH_CHECK(p.size(0) == B && p.size(1) == K + 1, "p shape mismatch");
  if (q.has_value()) {
    TORCH_CHECK(q->is_cuda() && q->dim() == 3 && q->is_contiguous(), "q must be a contiguous CUDA [B,K,V] tensor");
    TORCH_CHECK(q->dtype() == p.dtype(), "q and p must share dtype");
    TORCH_CHECK(q->size(0) == B && q->size(1) == K && q->size(2) == V, "q shape mismatch");
  }
}

Uniforms make_uniforms(const c10::optional<torch::Tensor>& ua, const c10::optional<torch::Tensor>& us, int64_t B,
                       int K, int64_t seed, int64_t offset) {
  Uniforms U{nullptr, nullptr, (uint64_t)seed, (uint64_t)offset, K};
  TORCH_CHECK(ua.has_value() == us.has_value(), "give both u_accept and u_sample, or neither");
  if (ua.has_value()) {
    TORCH_CHECK(ua->is_cuda() && ua->dtype() == torch::kFloat32 && ua->is_contiguous() && ua->numel() == B * K,
                "u_accept must be contiguous float32 CUDA [B,K]");
    TORCH_CHECK(us->is_cuda() && us->dtype() == torch::kFloat32 && us->is_contiguous() && us->numel() == B,
                "u_sample must be contiguous float32 CUDA [B]");
    U.u_accept = ua->data_ptr<float>();
    U.u_sample = us->data_ptr<float>();
  }
  return U;
}

void check_counter(const torch::Tensor& c, int64_t B) {
  TORCH_CHECK(c.is_cuda() && c.dtype() == torch::kInt32 && c.is_contiguous() && c.numel() >= B,
              "counter must be a zero-initialized int32 CUDA tensor with >= B entries");
}

template <typename T, int VEC>
const T* opt_ptr(const c10::optional<torch::Tensor>& x) {
  return x.has_value() ? reinterpret_cast<const T*>(x->data_ptr()) : nullptr;
}

// 16-byte vector 폭. V가 나누어떨어지지 않으면 scalar(1).
int vec_width(const torch::Tensor& x, bool vec) {
  const int w = 16 / (int)x.element_size();
  return (vec && x.size(2) % w == 0) ? w : 1;
}

}  // namespace

// BLOCK ∈ {128,256,512,1024} × VEC ∈ {full,1} × dtype 디스패치
#define SS_DISPATCH_BLOCK(block, ...)                         \
  switch (block) {                                            \
    case 128: { constexpr int BLOCK = 128; __VA_ARGS__; break; } \
    case 256: { constexpr int BLOCK = 256; __VA_ARGS__; break; } \
    case 512: { constexpr int BLOCK = 512; __VA_ARGS__; break; } \
    case 1024: { constexpr int BLOCK = 1024; __VA_ARGS__; break; } \
    default: TORCH_CHECK(false, "block must be one of 128, 256, 512, 1024"); \
  }

#define SS_DISPATCH_TYPE_VEC(tensor, vecw, ...)                                         \
  if ((tensor).dtype() == torch::kFloat32) {                                            \
    using T = float;                                                                    \
    if (vecw == 4) { constexpr int VEC = 4; __VA_ARGS__; }                              \
    else { constexpr int VEC = 1; __VA_ARGS__; }                                        \
  } else {                                                                              \
    using T = __nv_bfloat16;                                                            \
    if (vecw == 8) { constexpr int VEC = 8; __VA_ARGS__; }                              \
    else { constexpr int VEC = 1; __VA_ARGS__; }                                        \
  }

// draft policy: q가 있으면 DenseDraft, 없으면 OneHotDraft. 본문에서 D와 dq를 쓴다.
#define SS_DISPATCH_DRAFT(q, ...)                                       \
  if ((q).has_value()) {                                                \
    using D = DenseDraft<T, VEC>;                                       \
    const D dq{reinterpret_cast<const T*>((q)->data_ptr())};            \
    __VA_ARGS__;                                                        \
  } else {                                                              \
    using D = OneHotDraft<T, VEC>;                                      \
    const D dq{};                                                       \
    __VA_ARGS__;                                                        \
  }

std::vector<torch::Tensor> s1_eager(torch::Tensor cand, c10::optional<torch::Tensor> q, torch::Tensor p,
                                    c10::optional<torch::Tensor> u_accept, c10::optional<torch::Tensor> u_sample,
                                    int64_t seed, int64_t offset, torch::Tensor counter, int64_t block, bool vec) {
  check_common(cand, q, p);
  const int64_t B = cand.size(0), V = p.size(2);
  const int K = cand.size(1);
  check_counter(counter, B);
  const Uniforms U = make_uniforms(u_accept, u_sample, B, K, seed, offset);
  auto out = torch::empty({B, K + 1}, cand.options());
  auto acc_len = torch::empty({B}, cand.options().dtype(torch::kInt32));
  auto ws_tok = torch::empty({B, K + 1}, cand.options());
  auto ws_acc = torch::empty({B, K}, cand.options().dtype(torch::kInt32));
  const int vw = vec_width(p, vec);
  auto stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid(K + 1, B);
  SS_DISPATCH_BLOCK(block, SS_DISPATCH_TYPE_VEC(p, vw, SS_DISPATCH_DRAFT(q,
      s1_eager_kernel<BLOCK, VEC, T, D><<<grid, BLOCK, 0, stream>>>(
          cand.data_ptr<int64_t>(), dq,
          reinterpret_cast<const T*>(p.data_ptr()), U, K, V, ws_tok.data_ptr<int64_t>(),
          ws_acc.data_ptr<int>(), reinterpret_cast<unsigned*>(counter.data_ptr<int>()),
          out.data_ptr<int64_t>(), acc_len.data_ptr<int>()))));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out, acc_len};
}

std::vector<torch::Tensor> s2_lazy(torch::Tensor cand, c10::optional<torch::Tensor> q, torch::Tensor p,
                                   c10::optional<torch::Tensor> u_accept, c10::optional<torch::Tensor> u_sample,
                                   int64_t seed, int64_t offset, int64_t block, bool vec) {
  check_common(cand, q, p);
  const int64_t B = cand.size(0), V = p.size(2);
  const int K = cand.size(1);
  const Uniforms U = make_uniforms(u_accept, u_sample, B, K, seed, offset);
  auto out = torch::empty({B, K + 1}, cand.options());
  auto acc_len = torch::empty({B}, cand.options().dtype(torch::kInt32));
  const int vw = vec_width(p, vec);
  auto stream = at::cuda::getCurrentCUDAStream();
  SS_DISPATCH_BLOCK(block, SS_DISPATCH_TYPE_VEC(p, vw, SS_DISPATCH_DRAFT(q,
      s2_lazy_kernel<BLOCK, VEC, T, D><<<B, BLOCK, 0, stream>>>(
          cand.data_ptr<int64_t>(), dq,
          reinterpret_cast<const T*>(p.data_ptr()), U, K, V, out.data_ptr<int64_t>(), acc_len.data_ptr<int>()))));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out, acc_len};
}

std::vector<torch::Tensor> s3_multiblock(torch::Tensor cand, c10::optional<torch::Tensor> q, torch::Tensor p,
                                         c10::optional<torch::Tensor> u_accept, c10::optional<torch::Tensor> u_sample,
                                         int64_t seed, int64_t offset, torch::Tensor counter, int64_t block, bool vec,
                                         int64_t G) {
  check_common(cand, q, p);
  const int64_t B = cand.size(0), V = p.size(2);
  const int K = cand.size(1);
  check_counter(counter, B);
  const Uniforms U = make_uniforms(u_accept, u_sample, B, K, seed, offset);
  const int vw = vec_width(p, vec);
  // 구간 길이는 VEC 배수. G는 block 크기(구간 선택 scan 폭)와 V/VEC를 넘지 않는다.
  G = std::max<int64_t>(1, std::min<int64_t>({G, V / vw, block}));
  int64_t chunk = (V + G - 1) / G;
  chunk = (chunk + vw - 1) / vw * vw;
  G = (V + chunk - 1) / chunk;
  TORCH_CHECK(B <= 65535, "B must be <= 65535 (gridDim.y)");
  auto out = torch::empty({B, K + 1}, cand.options());
  auto acc_len = torch::empty({B}, cand.options().dtype(torch::kInt32));
  auto ws = torch::empty({B * G}, p.options().dtype(torch::kFloat32));
  auto stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid((unsigned)G, (unsigned)B);
  SS_DISPATCH_BLOCK(block, SS_DISPATCH_TYPE_VEC(p, vw, SS_DISPATCH_DRAFT(q,
      s3_multiblock_kernel<BLOCK, VEC, T, D><<<grid, BLOCK, 0, stream>>>(
          cand.data_ptr<int64_t>(), dq,
          reinterpret_cast<const T*>(p.data_ptr()), U, K, V, (int)G, chunk, ws.data_ptr<float>(),
          reinterpret_cast<unsigned*>(counter.data_ptr<int>()), out.data_ptr<int64_t>(), acc_len.data_ptr<int>()))));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out, acc_len};
}

std::vector<torch::Tensor> s4_logits(torch::Tensor cand, c10::optional<torch::Tensor> d, torch::Tensor t,
                                     c10::optional<torch::Tensor> u_accept, c10::optional<torch::Tensor> u_sample,
                                     int64_t seed, int64_t offset, torch::Tensor counter, int64_t block, bool vec,
                                     int64_t G, bool return_lse) {
  check_common(cand, d, t);
  const int64_t B = cand.size(0), V = t.size(2);
  const int K = cand.size(1);
  const bool onehot = !d.has_value();
  const int R = onehot ? K + 1 : 2 * K + 1;
  check_counter(counter, B);
  const Uniforms U = make_uniforms(u_accept, u_sample, B, K, seed, offset);
  const int vw = vec_width(t, vec);
  // chunk는 VEC 배수. G가 V/VEC보다 크면 줄인다.
  G = std::max<int64_t>(1, std::min<int64_t>(G, V / vw));
  int64_t chunk = (V + G - 1) / G;
  chunk = (chunk + vw - 1) / vw * vw;
  G = (V + chunk - 1) / chunk;
  TORCH_CHECK(B * R * G < (1ll << 31), "grid too large");
  auto out = torch::empty({B, K + 1}, cand.options());
  auto acc_len = torch::empty({B}, cand.options().dtype(torch::kInt32));
  auto ws = torch::empty({B * R * G * 2}, t.options().dtype(torch::kFloat32));
  auto lse = return_lse ? torch::empty({B, R}, t.options().dtype(torch::kFloat32)) : torch::Tensor();
  auto stream = at::cuda::getCurrentCUDAStream();
#define SS_LAUNCH_S4(ONEHOT)                                                                                   \
  s4_logits_kernel<BLOCK, VEC, T, ONEHOT><<<(unsigned)(B * R * G), BLOCK, 0, stream>>>(                       \
      cand.data_ptr<int64_t>(), opt_ptr<T, VEC>(d), reinterpret_cast<const T*>(t.data_ptr()), U, K, V, (int)G, \
      chunk, reinterpret_cast<float2*>(ws.data_ptr<float>()), reinterpret_cast<unsigned*>(counter.data_ptr<int>()), \
      out.data_ptr<int64_t>(), acc_len.data_ptr<int>(), return_lse ? lse.data_ptr<float>() : nullptr)
  SS_DISPATCH_BLOCK(block, SS_DISPATCH_TYPE_VEC(t, vw,
      if (onehot) { SS_LAUNCH_S4(true); } else { SS_LAUNCH_S4(false); }));
#undef SS_LAUNCH_S4
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (return_lse) return {out, acc_len, lse};
  return {out, acc_len};
}

std::vector<torch::Tensor> greedy_verify(torch::Tensor cand, torch::Tensor t, torch::Tensor counter, int64_t block,
                                         bool vec, int64_t G) {
  check_common(cand, c10::nullopt, t);
  const int64_t B = cand.size(0), V = t.size(2);
  const int K = cand.size(1);
  const int R = K + 1;
  check_counter(counter, B);
  const int vw = vec_width(t, vec);
  G = std::max<int64_t>(1, std::min<int64_t>(G, V / vw));
  int64_t chunk = (V + G - 1) / G;
  chunk = (chunk + vw - 1) / vw * vw;
  G = (V + chunk - 1) / chunk;
  TORCH_CHECK(B * R * G < (1ll << 31), "grid too large");
  auto out = torch::empty({B, K + 1}, cand.options());
  auto acc_len = torch::empty({B}, cand.options().dtype(torch::kInt32));
  auto ws_val = torch::empty({B * R * G}, t.options().dtype(torch::kFloat32));
  auto ws_idx = torch::empty({B * R * G}, cand.options());
  auto stream = at::cuda::getCurrentCUDAStream();
  SS_DISPATCH_BLOCK(block, SS_DISPATCH_TYPE_VEC(t, vw,
      greedy_kernel<BLOCK, VEC, T><<<(unsigned)(B * R * G), BLOCK, 0, stream>>>(
          cand.data_ptr<int64_t>(), reinterpret_cast<const T*>(t.data_ptr()), K, V, (int)G, chunk,
          ws_val.data_ptr<float>(), reinterpret_cast<long long*>(ws_idx.data_ptr<int64_t>()),
          reinterpret_cast<unsigned*>(counter.data_ptr<int>()), out.data_ptr<int64_t>(), acc_len.data_ptr<int>())));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out, acc_len};
}

}  // namespace specsamp

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("s1_eager", &specsamp::s1_eager, "S1 fused eager chain speculative sampling");
  m.def("s2_lazy", &specsamp::s2_lazy, "S2 lazy chain speculative sampling");
  m.def("s3_multiblock", &specsamp::s3_multiblock, "S3 multi-block lazy chain speculative sampling");
  m.def("s4_logits", &specsamp::s4_logits, "S4 logits-fused chain speculative sampling");
  m.def("greedy_verify", &specsamp::greedy_verify, "greedy (temperature 0) chain verification");
  m.def("offset_stride", []() { return (int64_t)specsamp::kOffsetStride; });
}
