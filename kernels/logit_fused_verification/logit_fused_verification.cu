// Logit-Fused Verification: exact chain speculative sampling directly from logits, without probability tensors.
//
// Files
//   primitives.cuh       reductions, online softmax merge, vector loads, RNG, output row
//   inverse_cdf.cuh      weight functors (p, max(p - q, 0) from logits) and inverse-CDF row sampling
//   verify_kernel.cuh    kernel 1: tiled LSE, acceptance, single-block correction
//   resample_kernel.cuh  kernel 2: multi-block correction (optional)
//   this file            input checks, tiling, kernel launches, Python binding
//
// Inputs and outputs
//   cand      [B,K]     int64  candidates sampled from the draft distribution q
//   d         [B,K,V]   draft logits (bf16 or fp32), temperature 1; absent for one-hot drafts (q = e_cand)
//   t         [B,K+1,V] target logits (same dtype as d)
//   out       [B,K+1]   int64  accepted candidates, then the correction or bonus token, then -1
//   acc_len   [B]       int32  number of accepted candidates
// Random numbers: u_accept [B,K] and u_sample [B] (fp32) if given (exact comparison), otherwise in-kernel
// Philox(seed, offset).
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

#include <type_traits>

#include "resample_kernel.cuh"

namespace specsamp {

namespace {

// ============================================================================ input checks

// q = d (optional, absent for one-hot drafts), p = t.
void check_inputs(const torch::Tensor& cand, const c10::optional<torch::Tensor>& q, const torch::Tensor& p) {
  TORCH_CHECK(cand.is_cuda() && p.is_cuda(), "inputs must be CUDA tensors");
  TORCH_CHECK(cand.dtype() == torch::kInt64, "cand_ids must be int64");
  TORCH_CHECK(cand.dim() == 2 && p.dim() == 3, "expected cand [B,K], t [B,K+1,V]");
  TORCH_CHECK(cand.is_contiguous() && p.is_contiguous(), "inputs must be contiguous");
  TORCH_CHECK(p.dtype() == torch::kFloat32 || p.dtype() == torch::kBFloat16, "dtype must be float32 or bfloat16");
  const auto B = cand.size(0), K = cand.size(1), V = p.size(2);
  TORCH_CHECK(K >= 1 && K <= kMaxK, "1 <= K <= 32 required");
  TORCH_CHECK(p.size(0) == B && p.size(1) == K + 1, "t shape mismatch");
  if (q.has_value()) {
    TORCH_CHECK(q->is_cuda() && q->dim() == 3 && q->is_contiguous(), "d must be a contiguous CUDA [B,K,V] tensor");
    TORCH_CHECK(q->dtype() == p.dtype(), "d and t must share dtype");
    TORCH_CHECK(q->size(0) == B && q->size(1) == K && q->size(2) == V, "d shape mismatch");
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

template <typename T>
const T* data_or_null(const c10::optional<torch::Tensor>& x) {
  return x.has_value() ? reinterpret_cast<const T*>(x->data_ptr()) : nullptr;
}

template <typename T>
const T* data(const torch::Tensor& x) {
  return reinterpret_cast<const T*>(x.data_ptr());
}

unsigned* counter_ptr(const torch::Tensor& c) { return reinterpret_cast<unsigned*>(c.data_ptr<int>()); }

// ============================================================================ tiling

// Elements per 16-byte vector load, or 1 (scalar loads) if V is not a multiple of it.
int vec_width(const torch::Tensor& x, bool vec) {
  const int w = 16 / (int)x.element_size();
  return (vec && x.size(2) % w == 0) ? w : 1;
}

struct RowTiling {
  int64_t G;      // number of tiles actually used
  int64_t chunk;  // tile length, a multiple of the vector width
};

// Split a row of V elements into about `requested` tiles whose length is a multiple of vw.
RowTiling tile_row(int64_t V, int64_t requested, int vw) {
  const int64_t G = std::max<int64_t>(1, std::min<int64_t>(requested, V / vw));
  int64_t chunk = (V + G - 1) / G;
  chunk = (chunk + vw - 1) / vw * vw;
  return {(V + chunk - 1) / chunk, chunk};
}

// ============================================================================ template dispatch

template <typename T_, int VEC_>
struct TypeVec {
  using T = T_;
  static constexpr int VEC = VEC_;
};

// Calls f(block_tag, type_vec_tag, onehot_tag) with compile-time BLOCK ∈ {128, 256, 512, 1024},
// (T, VEC) ∈ {(float, 4 or 1), (bf16, 8 or 1)}, and ONEHOT ∈ {true, false}.
template <class F>
void dispatch(int64_t block, const torch::Tensor& x, int vw, bool onehot, F&& f) {
  auto with_onehot = [&](auto blk, auto tv) {
    if (onehot) f(blk, tv, std::true_type{});
    else f(blk, tv, std::false_type{});
  };
  auto with_type_vec = [&](auto blk) {
    if (x.dtype() == torch::kFloat32) {
      if (vw == 4) with_onehot(blk, TypeVec<float, 4>{});
      else with_onehot(blk, TypeVec<float, 1>{});
    } else {
      if (vw == 8) with_onehot(blk, TypeVec<__nv_bfloat16, 8>{});
      else with_onehot(blk, TypeVec<__nv_bfloat16, 1>{});
    }
  };
  switch (block) {
    case 128: with_type_vec(std::integral_constant<int, 128>{}); break;
    case 256: with_type_vec(std::integral_constant<int, 256>{}); break;
    case 512: with_type_vec(std::integral_constant<int, 512>{}); break;
    case 1024: with_type_vec(std::integral_constant<int, 1024>{}); break;
    default: TORCH_CHECK(false, "block must be one of 128, 256, 512, 1024");
  }
}

}  // namespace

// ============================================================================ entry point

// G: tiles per row for the LSE pass (kernel 1). resample_G: chunks for the correction (kernel 2); 0 = single block
// inside kernel 1. counter / counter2: zero-initialized per-request counters for kernel 1 / kernel 2.
std::vector<torch::Tensor> logit_fused_verify(torch::Tensor cand, c10::optional<torch::Tensor> d, torch::Tensor t,
                                              c10::optional<torch::Tensor> u_accept,
                                              c10::optional<torch::Tensor> u_sample, int64_t seed, int64_t offset,
                                              torch::Tensor counter, int64_t block, bool vec, int64_t G,
                                              bool return_lse, int64_t resample_G, int64_t resample_block,
                                              c10::optional<torch::Tensor> counter2) {
  check_inputs(cand, d, t);
  const int64_t B = cand.size(0), V = t.size(2);
  check_counter(counter, B);
  const int K = cand.size(1);
  const bool onehot = !d.has_value();
  const int R = onehot ? rows_per_request<true>(K) : rows_per_request<false>(K);
  const Uniforms U = make_uniforms(u_accept, u_sample, B, K, seed, offset);
  const int vw = vec_width(t, vec);
  const bool split = resample_G > 0;  // sample the correction token with kernel 2

  const RowTiling tiles = tile_row(V, G, vw);
  TORCH_CHECK(B * R * tiles.G < (1ll << 31), "grid too large");

  auto out = torch::empty({B, K + 1}, cand.options());
  auto acc_len = torch::empty({B}, cand.options().dtype(torch::kInt32));
  auto partial_ms = torch::empty({B * R * tiles.G * 2}, t.options().dtype(torch::kFloat32));
  auto lse = (return_lse || split) ? torch::empty({B, R}, t.options().dtype(torch::kFloat32)) : torch::Tensor();
  auto stream = at::cuda::getCurrentCUDAStream();

  // ---- kernel 1: LSE, acceptance, and (unless split) the correction or bonus token
  dispatch(block, t, vw, onehot, [&](auto blk, auto tv, auto oh) {
    using T = typename decltype(tv)::T;
    constexpr int BLOCK = decltype(blk)::value, VEC = decltype(tv)::VEC;
    constexpr bool ONEHOT = decltype(oh)::value;
    VerifyArgs<T> a{cand.data_ptr<int64_t>(), data_or_null<T>(d), data<T>(t), U, K, V,
                    (int)tiles.G, tiles.chunk, reinterpret_cast<float2*>(partial_ms.data_ptr<float>()),
                    counter_ptr(counter), out.data_ptr<int64_t>(), acc_len.data_ptr<int>(),
                    lse.defined() ? lse.data_ptr<float>() : nullptr, split};
    logit_fused_verify_kernel<BLOCK, VEC, T, ONEHOT><<<(unsigned)(B * R * tiles.G), BLOCK, 0, stream>>>(a);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  // ---- kernel 2 (optional): correction or bonus token with resample_G blocks per request
  if (split) {
    TORCH_CHECK(counter2.has_value(), "counter2 is required when resample_G > 0");
    check_counter(*counter2, B);
    // G' cannot exceed the block size (the chunk-pick scan has one thread per chunk).
    const RowTiling chunks = tile_row(V, std::min(resample_G, resample_block), vw);
    auto partial_sum = torch::empty({B * chunks.G}, t.options().dtype(torch::kFloat32));
    dispatch(resample_block, t, vw, onehot, [&](auto blk, auto tv, auto oh) {
      using T = typename decltype(tv)::T;
      constexpr int BLOCK = decltype(blk)::value, VEC = decltype(tv)::VEC;
      constexpr bool ONEHOT = decltype(oh)::value;
      ResampleArgs<T> a{cand.data_ptr<int64_t>(), data_or_null<T>(d), data<T>(t), lse.data_ptr<float>(),
                        acc_len.data_ptr<int>(), U, K, V, (int)chunks.G, chunks.chunk,
                        partial_sum.data_ptr<float>(), counter_ptr(*counter2), out.data_ptr<int64_t>()};
      logit_fused_resample_kernel<BLOCK, VEC, T, ONEHOT><<<(unsigned)(chunks.G * B), BLOCK, 0, stream>>>(a);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if (return_lse) return {out, acc_len, lse};
  return {out, acc_len};
}

}  // namespace specsamp

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("logit_fused_verify", &specsamp::logit_fused_verify, "Logit-Fused Verification: exact chain speculative sampling");
  m.def("offset_stride", []() { return (int64_t)specsamp::kOffsetStride; });
}
