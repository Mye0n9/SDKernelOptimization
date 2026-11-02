"""환경 동작 확인: GPU 인식, PyTorch 연산, CUDA extension 빌드·실행, CUDA events 측정."""
import os
import socket
import subprocess
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

ROOT = Path(__file__).resolve().parents[1]


def main():
    print(f"host: {socket.gethostname()}")
    print(f"torch: {torch.__version__}  cuda runtime: {torch.version.cuda}")
    nvcc = subprocess.run(["nvcc", "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-1]
    print(f"nvcc: {nvcc}  CUDA_HOME={os.environ.get('CUDA_HOME')}")
    print(f"TORCH_CUDA_ARCH_LIST={os.environ.get('TORCH_CUDA_ARCH_LIST')}")
    assert torch.cuda.is_available(), "torch.cuda.is_available() is False"

    props = torch.cuda.get_device_properties(0)
    print(f"gpu: {props.name}  cc={props.major}.{props.minor}  SMs={props.multi_processor_count}  "
          f"mem={props.total_memory / 2**30:.1f} GiB  L2={getattr(props, 'L2_cache_size', 0) / 2**20:.0f} MiB")

    x = torch.randn(4096, 4096, device="cuda")
    torch.testing.assert_close((x @ x.T).diagonal(), (x * x).sum(1), rtol=1e-3, atol=1e-2)
    print("torch matmul: ok")

    ext = load(name="specsamp_smoke", sources=[str(ROOT / "csrc/smoke/smoke.cu")],
               extra_cuda_cflags=["-O3", "-lineinfo"], verbose=False)
    a = torch.randn(1 << 24, device="cuda")
    b = torch.randn_like(a)
    torch.testing.assert_close(ext.add(a, b), a + b)
    print("cuda extension build + run: ok")

    for _ in range(10):
        ext.add(a, b)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(100):
        ext.add(a, b)
    end.record()
    torch.cuda.synchronize()
    ms = start.elapsed_time(end) / 100
    print(f"add kernel: {ms:.3f} ms/iter, effective bandwidth {3 * a.numel() * 4 / ms / 1e6:.0f} GB/s")
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
