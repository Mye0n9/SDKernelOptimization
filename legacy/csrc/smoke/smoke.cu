// 환경 확인용 최소 CUDA extension: out = a + b
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>

__global__ void add_kernel(const float* a, const float* b, float* out, int64_t n) {
  int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (i < n) out[i] = a[i] + b[i];
}

torch::Tensor add(torch::Tensor a, torch::Tensor b) {
  TORCH_CHECK(a.is_cuda() && b.is_cuda(), "inputs must be CUDA tensors");
  TORCH_CHECK(a.dtype() == torch::kFloat32 && b.dtype() == torch::kFloat32, "inputs must be float32");
  auto a_c = a.contiguous(), b_c = b.contiguous();
  auto out = torch::empty_like(a_c);
  int64_t n = a_c.numel();
  int threads = 256;
  int blocks = (int)((n + threads - 1) / threads);
  add_kernel<<<blocks, threads>>>(a_c.data_ptr<float>(), b_c.data_ptr<float>(), out.data_ptr<float>(), n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("add", &add, "a + b (smoke test)"); }
