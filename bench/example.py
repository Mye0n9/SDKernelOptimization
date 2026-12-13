"""Small example run: verify one batch, check it against the FP64 reference, and time the three verifiers.

  python -m bench.example                       # synthetic logits (no download): B = 4, K = 8, V = 151,936
  python -m bench.example --B 64                # another batch size
  python -m bench.example --dataset sharegpt    # real Qwen2.5 logits from bench.dump (data/spec_workloads/)

Prints the output tokens of the first requests, whether they match the reference sampler token for token
(same uniforms), and the time per call of softmax + FlashInfer, vLLM main and logit-fused verification.
"""
from __future__ import annotations

import argparse

import torch

from bench.common import gtime, kernel_call, load, rows_for, workload
from specverify.logit_fused_verification import logit_fused_verify
from specverify.reference import reference_chain_sampling


def synthetic(B: int, K: int, V: int, seed: int = 0):
    """Draft logits d, target logits t = d + noise (bf16), and candidates sampled from softmax(d)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    base = torch.randn(B, K + 1, V, device="cuda", generator=g) * 3
    t = base.bfloat16()
    d = (base[:, :K] + torch.randn(B, K, V, device="cuda", generator=g)).bfloat16()
    q = torch.softmax(d.float(), -1)
    cand = torch.multinomial(q.reshape(B * K, V), 1, generator=g).reshape(B, K)
    return cand, d, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=4)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--V", type=int, default=151936, help="synthetic inputs only")
    ap.add_argument("--dataset", choices=["sharegpt", "humaneval", "gsm8k"], help="use a bench.dump input")
    ap.add_argument("--pair", default="0.5b-1.5b")
    a = ap.parse_args()

    if a.dataset:
        cand, d, t = load(workload(a.dataset, a.pair), a.K)
        r = rows_for(cand.shape[0], a.B)
        cand, d, t = cand[r].contiguous(), d[r].contiguous(), t[r].contiguous()
        src = f"{a.dataset} ({a.pair})"
    else:
        cand, d, t = synthetic(a.B, a.K, a.V)
        src = "synthetic"
    B, K, V = cand.shape[0], cand.shape[1], t.shape[-1]
    print(f"input: {src}, B = {B}, K = {K}, V = {V:,}, {torch.cuda.get_device_name()}")

    # 1) one call with explicit uniforms, compared with the FP64 reference
    g = torch.Generator(device="cuda").manual_seed(1)
    ua = torch.rand(B, K, device="cuda", generator=g)
    us = torch.rand(B, device="cuda", generator=g)
    out, acc = logit_fused_verify(cand, d, t, ua, us)
    ref = reference_chain_sampling(cand, torch.softmax(d.double(), -1), torch.softmax(t.double(), -1),
                                   ua.double(), us.double())
    same = (out == ref.out_tokens).all(dim=1)
    for b in range(min(B, 4)):
        print(f"  request {b}: accepted {int(acc[b])}/{K}, tokens {out[b].tolist()}")
    print(f"matches FP64 reference: {int(same.sum())}/{B} requests, mean accepted {acc.float().mean():.2f}")

    # 2) time per call (CUDA Graph replay, median)
    print("time per call:")
    for name, label in (("softmax+flashinfer", "softmax + FlashInfer"), ("vllm-main", "vLLM main"),
                        ("logit-fused", "logit-fused verification")):
        print(f"  {label:26s} {gtime(kernel_call(name, cand, d, t)) * 1e3:9.1f} us")


if __name__ == "__main__":
    main()
