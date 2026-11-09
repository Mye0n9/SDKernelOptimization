"""S1/S2/S4 단독 측정과 hyperparameter sweep (proposal_final §2 평가).

모드
- compare: 측정 단위 A(FP32 확률 → token): s1, s2, flashinfer, vllm
           측정 단위 B(BF16 logits → token): s4, softmax+flashinfer, softmax+vllm
- sweep:   S1/S2/S4의 block 크기, vectorized load, S4 lse_split(G)

모든 측정은 bench.harness.run_paired(세션 5회, 세션 안 순서 무작위)이고, 입력 묶음 4개(seed 다름)를
순환한다. 측정 블록 하나가 약 2 ms가 되도록 iters를 조건마다 정한다.

입력 묶음 수: 기본 4개. --min-bytes를 주면 묶음 전체 크기가 그 이상이 되도록 조건마다 늘린다
(작은 B에서 입력이 L2에 상주해 DRAM이 아닌 L2 시간을 재는 것을 막는다. n03 L2 = 128 MiB).

Usage: python -m bench.stages {compare,sweep} [--out results/stages] [--quick] [--min-bytes N] [--tag T]
"""
from __future__ import annotations

import argparse
import csv
import itertools
import math
import socket
from pathlib import Path

import torch

from bench.harness import paired_speedup, run_paired, summarize, time_cuda, write_jsonl
from specsamp import kernels
from specsamp.baselines import LOGIT_SAMPLERS, SAMPLERS
from specsamp.inputs import make_spec_inputs

ROOT = Path(__file__).resolve().parents[1]
N_SETS = 4  # 최소 묶음 수
MAX_SETS = 512
MIN_BYTES = 0  # main()에서 --min-bytes로 설정
TAG = ""


def n_sets(B, K, V, elem_bytes):
    per = (2 * K + 1) * B * V * elem_bytes
    return int(min(MAX_SETS, max(N_SETS, math.ceil(MIN_BYTES / per))))
QWEN_V = 151936


def prob_sets(B, K, V, lam):
    return [make_spec_inputs(B, K, V, lam=lam, seed=s) for s in range(n_sets(B, K, V, 4))]


def logit_sets(B, K, V, noise):
    """target ~ N(0, 2²), draft = target + N(0, noise²) (BF16). 후보는 softmax(draft)에서."""
    out = []
    for s in range(n_sets(B, K, V, 2)):
        g = torch.Generator(device="cuda").manual_seed(s)
        t = torch.randn(B, K + 1, V, generator=g, device="cuda") * 2.0
        d = (t[:, :K] + torch.randn(B, K, V, generator=g, device="cuda") * noise).bfloat16()
        t = t.bfloat16()
        cand = torch.multinomial(torch.softmax(d.float(), -1).reshape(B * K, V), 1,
                                 generator=g).reshape(B, K)
        out.append((cand, d, t))
    return out


def make_strategies(prepares: dict, sets) -> dict:
    strategies = {}
    for name, prep in prepares.items():
        runs = [prep(*args) for args in sets]
        g = torch.Generator(device="cuda").manual_seed(0)
        # 반복 번호 대신 전략별 카운터로 순환한다. time_cuda는 매번 i=0부터 부르므로,
        # i를 쓰면 iters < 묶음 수일 때 앞쪽 묶음만 재사용되어 L2 상주 효과가 남는다.
        strategies[name] = (lambda runs, g, c: lambda i: runs[next(c) % len(runs)](g))(
            runs, g, itertools.count())
    return strategies


def calibrate_iters(strategies, target_ms=2.0) -> int:
    worst = 0.0
    for fn in strategies.values():
        for i in range(3):
            fn(i)
        worst = max(worst, time_cuda(fn, 5))
    return int(min(500, max(10, math.ceil(target_ms / max(worst, 1e-3)))))


def mean_accept(sets, unit):
    """S2/S4(같은 표준 알고리즘)로 실측한 평균 수락 길이와 전부 수락 비율."""
    lens = []
    for args in sets:
        fn = kernels.s2_lazy if unit == "A" else kernels.s4_logits
        lens.append(fn(*args, seed=123)[1].float())
    n = torch.cat(lens)
    K = sets[0][0].shape[1]
    return n.mean().item(), (n == K).float().mean().item()


def _nbytes(args):
    return sum(t.numel() * t.element_size() for t in args if torch.is_tensor(t))


def measure(cond: dict, strategies: dict, sets, unit: str, out_dir: Path, tag: str, base: str):
    iters = calibrate_iters(strategies)
    rows = run_paired(strategies, iters=iters, sessions=5, warmup=10)
    acc, all_acc = mean_accept(sets, unit)
    cond = {**cond, "n_sets": len(sets), "set_bytes_total": sum(_nbytes(a) for a in sets)}
    write_jsonl(out_dir / f"{tag}.jsonl", rows, unit=unit, mean_accept=acc, all_accept=all_acc, **cond)
    summ = summarize(rows)
    lines = []
    for name, s in summ.items():
        sp = paired_speedup(rows, base=base, new=name) if name != base else None
        lines.append({**cond, "unit": unit, "strategy": name, "median_ms": s["median_ms"], "p95_ms": s["p95_ms"],
                      "speedup": sp["median_speedup"] if sp else 1.0,
                      "ci_low": sp["ci_low"] if sp else 1.0, "ci_high": sp["ci_high"] if sp else 1.0,
                      "base": base, "iters": iters, "mean_accept": acc, "all_accept": all_acc})
    for ln in lines:
        print(f"{tag} {cond} {ln['strategy']:>20s} {ln['median_ms'] * 1e3:9.1f} us  "
              f"x{ln['speedup']:.2f} [{ln['ci_low']:.2f},{ln['ci_high']:.2f}] acc={acc:.2f}", flush=True)
    return lines


def write_csv(path: Path, lines: list[dict]):
    if not lines:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for ln in lines for k in ln)))
        w.writeheader()
        w.writerows(lines)


def compare(out_dir: Path, quick: bool):
    Bs = [1, 16, 64] if quick else [1, 4, 16, 64]
    Ks = [8] if quick else [4, 8]
    Vs = [QWEN_V] if quick else [32000, QWEN_V]
    lines = []
    prob_names = ["flashinfer", "vllm", "s1", "s2"]
    logit_names = ["softmax+flashinfer", "softmax+vllm", "s4"]
    for B, K, V in itertools.product(Bs, Ks, Vs):
        cond = {"B": B, "K": K, "V": V, "lam": 0.5}
        sets = prob_sets(B, K, V, 0.5)
        args = [(x.cand_ids, x.q, x.p) for x in sets]
        lines += measure(cond, make_strategies({n: SAMPLERS[n] for n in prob_names}, args), args, "A",
                         out_dir, TAG + "compare", base="flashinfer")
        del sets, args
        cond = {"B": B, "K": K, "V": V, "noise": 1.0}
        sets = logit_sets(B, K, V, 1.0)
        lines += measure(cond, make_strategies({n: LOGIT_SAMPLERS[n] for n in logit_names}, sets), sets, "B",
                         out_dir, TAG + "compare", base="softmax+flashinfer")
        del sets
        torch.cuda.empty_cache()
    write_csv(out_dir / f"{TAG}compare_summary.csv", lines)


def sweep(out_dir: Path, quick: bool):
    Bs = [1, 16, 64]
    K, V = 8, QWEN_V
    blocks = [128, 256, 512, 1024]
    lines = []
    for B in Bs:
        sets = prob_sets(B, K, V, 0.5)
        args = [(x.cand_ids, x.q, x.p) for x in sets]
        for stage, fn in [("s1", kernels.s1_eager), ("s2", kernels.s2_lazy)]:
            preps = {f"{stage}/b{bl}/v{int(v)}": kernels._prepare(fn, block=bl, vec=v)
                     for bl in blocks for v in (True, False)}
            lines += measure({"B": B, "K": K, "V": V, "lam": 0.5, "stage": stage},
                             make_strategies(preps, args), args, "A", out_dir, TAG + "sweep",
                             base=f"{stage}/b{kernels.DEFAULT_BLOCK[stage]}/v1")
        del sets, args
        sets = logit_sets(B, K, V, 1.0)
        auto = kernels.auto_lse_split(B, K, V, "cuda")
        Gs = sorted({1, 2, 4, 8, 16, 32, auto})
        preps = {f"s4/b{bl}/G{G}": kernels._prepare(kernels.s4_logits, block=bl, lse_split=G)
                 for bl in blocks for G in Gs}
        preps["s4/b512/G{}/v0".format(auto)] = kernels._prepare(kernels.s4_logits, vec=False, lse_split=auto)
        lines += measure({"B": B, "K": K, "V": V, "noise": 1.0, "stage": "s4", "auto_G": auto},
                         make_strategies(preps, sets), sets, "B", out_dir, TAG + "sweep",
                         base=f"s4/b{kernels.DEFAULT_BLOCK['s4']}/G{auto}")
        del sets
        torch.cuda.empty_cache()
    write_csv(out_dir / f"{TAG}sweep_summary.csv", lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["compare", "sweep"])
    ap.add_argument("--out", default=str(ROOT / "results" / "stages"))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--min-bytes", type=float, default=0, help="입력 묶음 전체 최소 크기 (bytes)")
    ap.add_argument("--tag", default="", help="결과 파일 이름 접두어 (예: l2flush_)")
    a = ap.parse_args()
    global MIN_BYTES, TAG
    MIN_BYTES, TAG = a.min_bytes, a.tag
    out_dir = Path(a.out) / socket.gethostname().split(".")[0]
    out_dir.mkdir(parents=True, exist_ok=True)
    kernels.ext()
    (compare if a.mode == "compare" else sweep)(out_dir, a.quick)


if __name__ == "__main__":
    main()
