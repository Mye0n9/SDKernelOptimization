"""검증 한 번이 입력 logits 외에 추가로 잡는 GPU 메모리 (peak).

  python -m bench.memory    → results/memory/<host>/memory.csv

방법: 한 번 먼저 실행해 JIT 컴파일·첫 호출 작업 공간을 제외하고, memory_allocated()를 기준으로 잡은 뒤
peak 기록을 초기화하고 한 번 더 실행한다. extra = max_memory_allocated() - 기준.
PyTorch allocator를 거친 할당만 잡힌다(세 구현 모두 중간 텐서를 torch로 만든다). nvidia-smi 값과는 다르다.
입력: 무작위 bf16 logits, V = 151936. fp32_probs_theory = softmax 방식이 만드는 FP32 q [B,K,V] + p [B,K+1,V].
"""
from __future__ import annotations

import torch

from bench.common import RES, VERIFIERS, host, kernel_call, write

V = 151936
BS = (1, 4, 16, 64, 128, 256)
KS = (4, 8)


def logits_inputs(B, K, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    d = (torch.randn(B, K, V, generator=g, device="cuda") * 2).bfloat16()
    t = (torch.randn(B, K + 1, V, generator=g, device="cuda") * 2).bfloat16()
    cand = torch.randint(0, V, (B, K), generator=g, device="cuda")
    return cand, d, t


@torch.inference_mode()
def main():
    rows = []
    for K in KS:
        for B in BS:
            for impl in VERIFIERS:
                torch.cuda.empty_cache()
                cand, d, t = logits_inputs(B, K)
                try:
                    call = kernel_call(impl, cand, d, t)
                    call()
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                    base = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    out = call()
                    torch.cuda.synchronize()
                    extra, oom = torch.cuda.max_memory_allocated() - base, False
                    del out
                except torch.OutOfMemoryError:
                    extra, oom = float("nan"), True
                rows.append({"impl": impl, "B": B, "K": K, "V": V, "extra_peak_mib": extra / 2**20,
                             "input_logits_mib": (d.numel() + t.numel()) * 2 / 2**20,
                             "fp32_probs_theory_mib": 4 * B * (2 * K + 1) * V / 2**20, "oom": oom,
                             "host": host(), "gpu": torch.cuda.get_device_name(0)})
                print(f"K={K} B={B:<3d} {impl:20s} extra {rows[-1]['extra_peak_mib']:9.3f} MiB "
                      f"(input logits {rows[-1]['input_logits_mib']:.1f} MiB)", flush=True)
                del cand, d, t
    write(RES / "memory" / host() / "memory.csv", rows)


if __name__ == "__main__":
    main()
