"""vLLM main(Model Runner V2) logits 기반 rejection sampler와 S4 비교 (RTX 3090).

vLLM 코드: specsamp/vllm_main/ (vllm-project/vllm @ b338d20, 2026-12-06, rejection_sample 수정 없이 발췌).
vLLM 설정은 기본값: draft logits 캐시(head dtype = bf16), target logits는 모델 출력 그대로(T=1이면 FP32 복사 없음),
FP32 Gumbel(use_fp64=False), block verification·FLy·watermark·synthetic 끔.

  python -m bench.vllm_main_compare exact   # 출력 분포가 target과 같은지 (작은 V, 요청 20만 개)
  python -m bench.vllm_main_compare bench   # sonic_compare와 같은 dump·같은 timer(gtime)로 B ∈ {1,4,16,64}, K=8
  python -m bench.vllm_main_compare report

bench 측정 항목(같은 job, 같은 GPU):
  vllm-main        rejection_sample 한 번 (bf16 target·draft logits 입력, 커널 4개)
  s4               우리 Logits-Fused (같은 입력)
  softmax+flashinfer  기준
수락 길이: vLLM은 num_sampled - 1, S4는 수락 개수. 같은 입력, seed 64세트 평균.
"""
from __future__ import annotations

import argparse
import csv
import socket
from pathlib import Path

import torch

from bench.sonic_compare import BS, K, N_ACC, gtime, load, rows_for, write

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "vllm_main_compare"
WORKLOADS = ["sharegpt__model-qwen0.5b-1.5b__T1", "humaneval__model-qwen0.5b-1.5b__T1", "gsm8k__model-qwen0.5b-1.5b__T1"]


class VllmMain:
    """rejection_sample 호출에 필요한 고정 버퍼. 요청 i의 logits 행 = i*(K+1) .. i*(K+1)+K."""

    def __init__(self, cand: torch.Tensor, d: torch.Tensor, t: torch.Tensor, seed0: int = 0):
        from specsamp.vllm_main.draft_logits import DraftLogitsCache
        B, k = cand.shape
        V = t.shape[-1]
        dev = t.device
        self.k = k
        self.target = t.reshape(B * (k + 1), V).contiguous()
        self.cache = DraftLogitsCache(d.contiguous())
        ds = torch.zeros(B, k + 1, dtype=torch.int64, device=dev)
        ds[:, 1:] = cand  # vLLM 규칙: draft 토큰 i는 draft_sampled[start + i + 1]
        self.draft_sampled = ds.flatten()
        self.cu = torch.arange(0, B * (k + 1) + 1, k + 1, dtype=torch.int32, device=dev)
        self.pos = torch.arange(B * (k + 1), dtype=torch.int64, device=dev)
        self.idx = torch.arange(B, dtype=torch.int32, device=dev)
        self.eidx = self.idx.repeat_interleave(k + 1)
        self.elpos = torch.arange(k + 1, dtype=torch.int32, device=dev).repeat(B)
        self.temp = torch.ones(B, dtype=torch.float32, device=dev)
        self.seed = torch.arange(seed0, seed0 + B, dtype=torch.int64, device=dev)

    def __call__(self):
        from specsamp.vllm_main.rejection_sampler_utils import rejection_sample
        return rejection_sample(self.target, self.cache, self.draft_sampled, self.cu, self.pos, self.idx, self.eidx,
                                self.elpos, self.temp, self.seed, self.k)


@torch.inference_mode()
def exact(n=200_000, V=64, k=2):
    """V=64, K=2 고정 logits. 요청 n개가 서로 다른 seed로 draft 토큰을 q에서 뽑고 vLLM이 검증.
    exact이면 첫 출력 토큰의 분포 = target 첫 행 p0, 두 번째 = 첫 토큰이 x일 때 p1 (여기선 위치 독립이라 p1 주변분포)."""
    g = torch.Generator(device="cuda").manual_seed(0)
    t1 = (torch.randn(k + 1, V, device="cuda", generator=g) * 2).bfloat16()
    d1 = (t1[:k].float() + torch.randn(k, V, device="cuda", generator=g)).bfloat16()
    q = torch.softmax(d1.float(), -1)
    cand = torch.stack([torch.multinomial(q[i], n, replacement=True, generator=g) for i in range(k)], 1)
    vm = VllmMain(cand, d1.expand(n, k, V), t1.expand(n, k + 1, V), seed0=12345)
    sampled, num = vm()
    first = sampled[:, 0]
    emp = torch.bincount(first, minlength=V).float() / n
    p0 = torch.softmax(t1[0].float(), -1)
    tv = 0.5 * (emp - p0).abs().sum().item()
    # 같은 n의 다항 표본에서 기대되는 TV ≈ 0.5·Σ sqrt(2 p(1-p)/(π n))
    tv_noise = 0.5 * torch.sqrt(2 * p0 * (1 - p0) / (torch.pi * n)).sum().item()
    chi = (((emp - p0) * n) ** 2 / (p0 * n).clamp_min(1e-9))[p0 * n > 5].sum().item()
    dof = int((p0 * n > 5).sum().item()) - 1
    acc = (num.float() - 1).mean().item()
    # 이론 수락 기대값: 위치 i 수락 확률 = Σ_x min(p_i, q_i)
    a = [torch.minimum(torch.softmax(t1[i].float(), -1), q[i]).sum().item() for i in range(k)]
    exp_acc = a[0] + a[0] * a[1]
    print(f"vLLM main exact check: n={n}, V={V}, K={k}")
    print(f"  first token TV={tv:.4f} (sampling noise ~{tv_noise:.4f}), chi2={chi:.1f} dof={dof}")
    print(f"  mean accepted={acc:.4f} (theory {exact_acc_str(exp_acc)})")
    host = socket.gethostname().split(".")[0]
    write(RES / host / "exact.csv", [{"n": n, "V": V, "K": k, "tv": tv, "tv_noise": tv_noise, "chi2": chi, "dof": dof,
                                      "mean_accept": acc, "theory_accept": exp_acc, "host": host,
                                      "gpu": torch.cuda.get_device_name(0)}])


def exact_acc_str(x):
    return f"{x:.4f}"


@torch.inference_mode()
def bench():
    from bench.graphable import FIXED
    from specsamp import kernels
    kernels.ext()
    host = socket.gethostname().split(".")[0]
    gpu = torch.cuda.get_device_name(0)
    rows = []
    for name in WORKLOADS:
        cand, d, t = load(name)
        n = cand.shape[0]
        for B in BS:
            idx = rows_for(n, B)
            c, dd, tt = cand[idx].contiguous(), d[idx].contiguous(), t[idx].contiguous()
            vm = VllmMain(c, dd, tt)
            fns = {"softmax+flashinfer": FIXED["B"]["softmax+flashinfer"](c, dd, tt),
                   "s4": FIXED["B"]["s4"](c, dd, tt),
                   "vllm-main": vm}
            acc_s4 = torch.stack([kernels.s4_logits(c, dd, tt, seed=5000 + s, offset=0)[1].float()
                                  for s in range(N_ACC)]).mean().item()
            accs = []
            for s in range(N_ACC):
                vm.seed.copy_(torch.arange(B, device="cuda") + 1000 * (s + 1))
                accs.append((vm()[1].float() - 1).mean())
            acc_vm = torch.stack(accs).mean().item()
            vm.seed.copy_(torch.arange(B, device="cuda"))
            for strat, fn in fns.items():
                ms = gtime(fn)
                ma = {"s4": acc_s4, "vllm-main": acc_vm}.get(strat, float("nan"))
                rows.append({"workload": name, "B": B, "K": K, "strategy": strat, "ms": ms, "mean_accept": ma,
                             "host": host, "gpu": gpu})
                print(f"{name:38s} B={B:<3d} {strat:20s} {ms * 1e3:9.1f} us  acc={ma:.3f}", flush=True)
            del fns, vm
            torch.cuda.empty_cache()
        del cand, d, t
        torch.cuda.empty_cache()
    write(RES / host / "kernel.csv", rows)


def report():
    for f in sorted(RES.glob("*/kernel.csv")):
        rs = list(csv.DictReader(f.open()))
        tab = {(r["workload"], int(r["B"]), r["strategy"]): r for r in rs}
        print(f"== {f.parent.name}")
        for name in WORKLOADS:
            for B in BS:
                s4, vm, fi = (tab.get((name, B, s)) for s in ("s4", "vllm-main", "softmax+flashinfer"))
                if not (s4 and vm and fi):
                    continue
                a, b, c = float(s4["ms"]), float(vm["ms"]), float(fi["ms"])
                print(f"  {name:38s} B={B:<3d} FI {c * 1e3:7.1f}  vLLM-main {b * 1e3:7.1f}  S4 {a * 1e3:7.1f} us  "
                      f"vLLM/S4 x{b / a:.2f}  FI/vLLM x{c / b:.2f}  acc S4 {float(s4['mean_accept']):.3f} "
                      f"vLLM {float(vm['mean_accept']):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["exact", "bench", "report"])
    a = ap.parse_args()
    {"exact": exact, "bench": bench, "report": report}[a.mode]()


if __name__ == "__main__":
    main()
