"""검증 커널 단독 비교: Softmax + FlashInfer vs vLLM main vs logit-fused verification (같은 입력, 같은 timer).

  python -m bench.kernel exact    # 출력 분포가 target과 같은지 (작은 V, 요청 20만 개) → results/kernel/<host>/exact.csv
  python -m bench.kernel time     # 실제 Qwen logits dump, B ∈ {1,4,16,64}, K=8 → results/kernel/<host>/kernel.csv
  python -m bench.kernel time --pair 0.5b-7b    # target 7B dump → kernel_0.5b-7b.csv
  python -m bench.kernel report

time: 호출 20번을 CUDA Graph 하나로 잡아 replay한 호출당 시간의 median(CPU launch 비용 제외, L2 warm).
      입력 logits는 bf16, V = 151936. 수락 길이는 같은 입력에서 seed 64세트 평균(vLLM은 num_sampled - 1).
exact: V=64, K=2 고정 logits에서 요청 n개를 서로 다른 난수로 검증. exact이면 첫 출력 토큰 분포 = target 첫 행 p0,
       평균 수락 개수 = a0 + a0·a1 (a_i = Σ_x min(p_i, q_i)).
"""
from __future__ import annotations

import argparse
import csv

import torch

from bench.common import PAIRS, RES, VERIFIERS, VllmMain, gtime, host, kernel_call, load, rows_for, workloads, write

K = 8
BS = (1, 4, 16, 64)
N_ACC = 64
OUT = RES / "kernel"


def _verify_once(impl: str, cand, d, t, seed: int):
    """(out [n,K+1], accepted [n]) — 요청마다 서로 다른 난수."""
    if impl == "vllm-main":
        vm = VllmMain(*cand.shape, seed0=seed)
        sampled, num = vm(cand, d, t)
        return sampled, num.long() - 1
    from specverify.logit_fused_verification import logit_fused_verify
    out, acc = logit_fused_verify(cand, d, t, seed=seed, offset=0)  # Philox subsequence = 요청 번호
    return out, acc.long()


@torch.inference_mode()
def exact(n=200_000, V=64, k=2):
    g = torch.Generator(device="cuda").manual_seed(0)
    t1 = (torch.randn(k + 1, V, device="cuda", generator=g) * 2).bfloat16()
    d1 = (t1[:k].float() + torch.randn(k, V, device="cuda", generator=g)).bfloat16()
    q = torch.softmax(d1.float(), -1)
    cand = torch.stack([torch.multinomial(q[i], n, replacement=True, generator=g) for i in range(k)], 1)
    d, t = d1.expand(n, k, V).contiguous(), t1.expand(n, k + 1, V).contiguous()
    p0 = torch.softmax(t1[0].float(), -1)
    a = [torch.minimum(torch.softmax(t1[i].float(), -1), q[i]).sum().item() for i in range(k)]
    theory = a[0] + a[0] * a[1]
    tv_noise = 0.5 * torch.sqrt(2 * p0 * (1 - p0) / (torch.pi * n)).sum().item()  # 같은 n 다항 표본의 기대 TV
    rows = []
    for impl in ("vllm-main", "logit-fused"):
        out, acc = _verify_once(impl, cand, d, t, seed=12345)
        emp = torch.bincount(out[:, 0], minlength=V).float() / n
        tv = 0.5 * (emp - p0).abs().sum().item()
        ok = p0 * n > 5
        chi = (((emp - p0) * n) ** 2 / (p0 * n).clamp_min(1e-9))[ok].sum().item()
        rows.append({"impl": impl, "n": n, "V": V, "K": k, "tv": tv, "tv_noise": tv_noise, "chi2": chi,
                     "dof": int(ok.sum().item()) - 1, "mean_accept": acc.float().mean().item(), "theory_accept": theory,
                     "host": host(), "gpu": torch.cuda.get_device_name(0)})
        r = rows[-1]
        print(f"{impl:10s} first-token TV={r['tv']:.4f} (noise ~{tv_noise:.4f}) chi2={r['chi2']:.1f} dof={r['dof']} "
              f"mean accepted={r['mean_accept']:.4f} (theory {theory:.4f})", flush=True)
    write(OUT / host() / "exact.csv", rows)


@torch.inference_mode()
def time_all(pair: str = "0.5b-1.5b"):
    from specverify.logit_fused_verification import ext
    ext()
    rows = []
    for name in workloads(pair):
        cand, d, t = load(name, K)
        for B in BS:
            idx = rows_for(cand.shape[0], B)
            c, dd, tt = cand[idx].contiguous(), d[idx].contiguous(), t[idx].contiguous()
            acc = {impl: torch.stack([_verify_once(impl, c, dd, tt, seed=1000 * (s + 1))[1].float().mean()
                                      for s in range(N_ACC)]).mean().item() for impl in ("vllm-main", "logit-fused")}
            for impl in VERIFIERS:
                ms = gtime(kernel_call(impl, c, dd, tt))
                ma = acc.get(impl, float("nan"))
                rows.append({"workload": name, "B": B, "K": K, "impl": impl, "ms": ms, "mean_accept": ma,
                             "host": host(), "gpu": torch.cuda.get_device_name(0)})
                print(f"{name:38s} B={B:<3d} {impl:20s} {ms * 1e3:9.1f} us  acc={ma:.3f}", flush=True)
            torch.cuda.empty_cache()
        del cand, d, t
        torch.cuda.empty_cache()
    write(OUT / host() / ("kernel.csv" if pair == "0.5b-1.5b" else f"kernel_{pair}.csv"), rows)


def report():
    for f in sorted(OUT.glob("*/kernel*.csv")):
        rs = list(csv.DictReader(f.open()))
        # 이전 실행(results/README.md)의 파일은 열 이름이 strategy다
        tab = {(r["workload"], int(r["B"]), r.get("impl") or r["strategy"]): float(r["ms"]) for r in rs}
        print(f"== {f.parent.name}/{f.name} (us per call)")
        for name in dict.fromkeys(r["workload"] for r in rs):
            for B in BS:
                fi, vm, lf = (tab.get((name, B, i)) for i in VERIFIERS)
                if None in (fi, vm, lf):
                    continue
                print(f"  {name.split('__')[0]:10s} B={B:<3d} FI {fi * 1e3:7.1f}  vLLM {vm * 1e3:6.1f}  LF {lf * 1e3:6.1f}  "
                      f"FI/LF x{fi / lf:5.2f}  vLLM/LF x{vm / lf:4.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["exact", "time", "report"])
    ap.add_argument("--pair", default="0.5b-1.5b", choices=list(PAIRS))
    a = ap.parse_args()
    if a.mode == "time":
        time_all(a.pair)
    else:
        {"exact": exact, "report": report}[a.mode]()


if __name__ == "__main__":
    main()
