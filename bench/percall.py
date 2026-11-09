"""고정 입력 + CUDA Graph + 호출 단위 시간 측정. L2 cold(명시적 flush)와 warm을 함께 잰다.

이전 방식(입력 묶음 수백 개 순환)의 문제
- 묶음 전체 크기로 수를 정하면 lazy 커널(S2/S3)이 실제로 읽는 행들은 L2에 남는다.
- 읽는 양 기준으로 늘리면 수 GB를 순환하게 되어 TLB miss가 시간을 부풀린다
  (4090, B=1: S2 103 μs 순환 대 25 μs flush). 실제 decoding은 같은 logits buffer를 재사용하므로 대표성이 없다.

이 방식
- 조건마다 입력 한 묶음(고정 buffer). 전략마다 seed가 다른 graph N_SEEDS개를 순환해 난수 u와 거부 위치를 바꾼다.
- cold: 호출마다 직전에 flush buffer(L2의 4배, 최소 64 MiB)를 0으로 써서 L2를 비운 뒤
  (Triton do_bench와 같은 방식) 그 호출만 잰다.
  flush가 남긴 dirty line의 write-back이 측정 구간에 일부 섞일 수 있다(보수적 방향).
- warm: flush 없이 같은 호출을 잰다. 작은 B에서 logits가 LM head 직후 L2에 있는 실제 상황에 가깝다.
- 세션 5회, 세션 안 전략 순서 무작위. 세션 값 = 호출 N_CALLS개의 median. 배율은 같은 L2 조건의 기준선과 paired 비교.

모드
- compare: 측정 단위 A(확률) flashinfer, vllm, s1, s2, s3 / 단위 B(logits) softmax+flashinfer, softmax+vllm, s4
- sweep:    S1/S2 block × vec, S3 block × G, S4 block × G (GPU별 최적 설정 확인용)
- sweep_s3: S3의 G(row_split) × block, 기준선 s2

Usage: python -m bench.percall {compare,sweep,sweep_s3,merge} [--shard i/n] [--tag T] [--out results/percall]
       python -m bench.percall merge --tag T --kind {compare,sweep,sweep_s3}
"""
from __future__ import annotations

import argparse
import itertools
import random
import socket
from pathlib import Path

import numpy as np
import torch

import bench.stages as st
from bench.graphable import FIXED, capture
from bench.harness import paired_speedup, summarize, write_jsonl
from specsamp import kernels
from specsamp.inputs import make_spec_inputs

ROOT = Path(__file__).resolve().parents[1]
N_SEEDS = 8
N_CALLS = 100
SESSIONS = 5


def flush_bytes() -> int:
    """L2의 4배, 최소 64 MiB (A6000 L2 6 MiB → 64 MiB, PRO 6000 L2 128 MiB → 512 MiB)."""
    l2 = torch.cuda.get_device_properties(torch.cuda.current_device()).L2_cache_size
    return max(64 * 2**20, 4 * l2)


class Timer:
    def __init__(self):
        self.flush_bytes = flush_bytes()
        self.flush = torch.empty(self.flush_bytes // 4, dtype=torch.float32, device="cuda")
        self.ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                   for _ in range(N_CALLS)]

    def __call__(self, replays, cold: bool) -> float:
        """replays를 순환하며 N_CALLS회 호출한 시간의 median (ms)."""
        for i in range(3):
            replays[i % len(replays)]()
        for i, (s, e) in enumerate(self.ev):
            if cold:
                self.flush.zero_()
            s.record()
            replays[i % len(replays)]()
            e.record()
        torch.cuda.synchronize()
        return float(np.median([s.elapsed_time(e) for s, e in self.ev]))


def graphs_for(prep, args):
    calls = [prep(*args, seed=1000 + k) for k in range(N_SEEDS)]
    replays, err = capture(calls)
    if replays is None:
        raise RuntimeError(err)
    return replays


def measure(timer: Timer, cond: dict, strategies: dict, base: str, out_dir: Path, tag: str, unit: str,
            accept: tuple[float, float]) -> list[dict]:
    rng = random.Random(0)
    rows = []
    for s in range(SESSIONS):
        order = [(n, c) for n in strategies for c in ("cold", "warm")]
        rng.shuffle(order)
        for k, (name, l2) in enumerate(order):
            rows.append({"session": s, "order": k, "strategy": f"{l2}:{name}",
                         "ms": timer(strategies[name], l2 == "cold")})
    write_jsonl(out_dir / f"{tag}.jsonl", rows, unit=unit, mean_accept=accept[0], all_accept=accept[1],
                flush_bytes=timer.flush_bytes, n_calls=N_CALLS, n_seeds=N_SEEDS, **cond)
    summ = summarize(rows)
    lines = []
    for name, sm in summ.items():
        l2 = name.split(":")[0]
        b = f"{l2}:{base}"
        sp = paired_speedup(rows, base=b, new=name) if name != b else None
        lines.append({**cond, "unit": unit, "l2": l2, "strategy": name.split(":", 1)[1],
                      "median_ms": sm["median_ms"], "p95_ms": sm["p95_ms"],
                      "speedup": sp["median_speedup"] if sp else 1.0, "ci_low": sp["ci_low"] if sp else 1.0,
                      "ci_high": sp["ci_high"] if sp else 1.0, "base": b,
                      "mean_accept": accept[0], "all_accept": accept[1]})
    for ln in sorted(lines, key=lambda r: (r["l2"], r["strategy"])):
        print(f"{tag} {cond} {ln['l2']:>4} {ln['strategy']:>22s} {ln['median_ms'] * 1e3:9.1f} us  "
              f"x{ln['speedup']:.2f} [{ln['ci_low']:.2f},{ln['ci_high']:.2f}] acc={accept[0]:.2f}", flush=True)
    return lines


def accept_stats(unit, args):
    fn = kernels.s2_lazy if unit == "A" else kernels.s4_logits
    n = torch.cat([fn(*args, seed=1000 + k)[1].float() for k in range(N_SEEDS)])
    K = args[0].shape[1]
    return n.mean().item(), (n == K).float().mean().item()


def logit_inputs(B, K, V, noise=1.0, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    t = torch.randn(B, K + 1, V, generator=g, device="cuda") * 2.0
    d = (t[:, :K] + torch.randn(B, K, V, generator=g, device="cuda") * noise).bfloat16()
    cand = torch.multinomial(torch.softmax(d.float(), -1).reshape(B * K, V), 1, generator=g).reshape(B, K)
    return cand, d, t.bfloat16()


def compare(out_dir, tag, shard):
    timer = Timer()
    lines = []
    conds = list(itertools.product([1, 4, 16, 64], [4, 8], [32000, st.QWEN_V]))
    for (B, K, V), anchor in st.shard_conditions(conds, shard):
        x = make_spec_inputs(B, K, V, lam=0.5, seed=0)
        args = (x.cand_ids, x.q, x.p)
        strat = {n: graphs_for(FIXED["A"][n], args) for n in FIXED["A"]}
        lines += measure(timer, {"B": B, "K": K, "V": V, "lam": 0.5, "anchor": anchor}, strat, "flashinfer",
                         out_dir, tag + "compare", "A", accept_stats("A", args))
        del x, args, strat
        torch.cuda.empty_cache()
        args = logit_inputs(B, K, V)
        strat = {n: graphs_for(FIXED["B"][n], args) for n in FIXED["B"]}
        lines += measure(timer, {"B": B, "K": K, "V": V, "noise": 1.0, "anchor": anchor}, strat,
                         "softmax+flashinfer", out_dir, tag + "compare", "B", accept_stats("B", args))
        del args, strat
        torch.cuda.empty_cache()
    st.write_csv(out_dir / f"{tag}compare_summary.csv", lines)


def sweep_s3(out_dir, tag, shard):
    timer = Timer()
    lines = []
    conds = list(itertools.product([1, 4, 16, 64], [8], [32000, st.QWEN_V]))
    for (B, K, V), anchor in st.shard_conditions(conds, shard) if shard else [(c, False) for c in conds]:
        x = make_spec_inputs(B, K, V, lam=0.5, seed=0)
        args = (x.cand_ids, x.q, x.p)
        strat = {"s2": graphs_for(FIXED["A"]["s2"], args)}
        for bl, G in itertools.product([256, 512, 1024], [1, 2, 4, 8, 16, 32, 64, 128, 256]):
            if G > bl or G > V // 8:
                continue
            prep = (lambda bl, G: lambda c, q, p, seed=0: lambda: kernels.s3_multiblock(
                c, q, p, seed=seed, block=bl, row_split=G)[0])(bl, G)
            strat[f"s3/b{bl}/G{G}"] = graphs_for(prep, args)
        auto = kernels.auto_row_split(B, V, "cuda")
        lines += measure(timer, {"B": B, "K": K, "V": V, "lam": 0.5, "anchor": anchor, "auto_G": auto}, strat,
                         "s2", out_dir, tag + "sweep_s3", "A", accept_stats("A", args))
        del x, args, strat
        torch.cuda.empty_cache()
    st.write_csv(out_dir / f"{tag}sweep_s3_summary.csv", lines)


def _mk(fn, **kw):
    """graphable.FIXED 형식의 prepare: (args..., seed) -> 인자 없는 호출."""
    return lambda a, b, c, seed=0: lambda: fn(a, b, c, seed=seed, offset=0, **kw)[0]


BLOCKS = [128, 256, 512, 1024]


def sweep(out_dir, tag, shard):
    """S1/S2(block × vec), S3(block × G), S4(block × G, vec off 1개)를 cold/warm으로 잰다.

    기준선은 각 단위의 현재 기본 설정(A: s2 기본, B: s4 기본). 다른 GPU에서 최적 설정이
    달라지는지 보는 것이 목적이므로, 조건마다 SM 수 기반 자동 G도 함께 기록한다.
    """
    timer = Timer()
    lines = []
    conds = list(itertools.product([1, 4, 16, 64], [8], [32000, st.QWEN_V]))
    for (B, K, V), anchor in st.shard_conditions(conds, shard):
        x = make_spec_inputs(B, K, V, lam=0.5, seed=0)
        args = (x.cand_ids, x.q, x.p)
        strat = {}
        for bl, vec in itertools.product(BLOCKS, (True, False)):
            strat[f"s1/b{bl}/v{int(vec)}"] = graphs_for(_mk(kernels.s1_eager, block=bl, vec=vec), args)
            strat[f"s2/b{bl}/v{int(vec)}"] = graphs_for(_mk(kernels.s2_lazy, block=bl, vec=vec), args)
        for bl, G in itertools.product([256, 512, 1024], [1, 2, 4, 8, 16, 32, 64, 128, 256]):
            if G <= bl and G <= V // 256:
                strat[f"s3/b{bl}/G{G}"] = graphs_for(_mk(kernels.s3_multiblock, block=bl, row_split=G), args)
        auto3 = kernels.auto_row_split(B, V, "cuda")
        strat[f"s3/default/G{auto3}"] = graphs_for(FIXED["A"]["s3"], args)
        lines += measure(timer, {"B": B, "K": K, "V": V, "lam": 0.5, "anchor": anchor, "auto_G": auto3}, strat,
                         f"s2/b{kernels.DEFAULT_BLOCK['s2']}/v1", out_dir, tag + "sweep", "A",
                         accept_stats("A", args))
        del x, args, strat
        torch.cuda.empty_cache()

        args = logit_inputs(B, K, V)
        auto4 = kernels.auto_lse_split(B, K, V, "cuda")
        strat = {}
        for bl, G in itertools.product(BLOCKS, sorted({1, 2, 4, 8, 16, 32, auto4})):
            strat[f"s4/b{bl}/G{G}"] = graphs_for(_mk(kernels.s4_logits, block=bl, lse_split=G), args)
        strat[f"s4/b{kernels.DEFAULT_BLOCK['s4']}/G{auto4}/v0"] = graphs_for(
            _mk(kernels.s4_logits, vec=False, lse_split=auto4), args)
        lines += measure(timer, {"B": B, "K": K, "V": V, "noise": 1.0, "anchor": anchor, "auto_G": auto4}, strat,
                         f"s4/b{kernels.DEFAULT_BLOCK['s4']}/G{auto4}", out_dir, tag + "sweep", "B",
                         accept_stats("B", args))
        del args, strat
        torch.cuda.empty_cache()
    st.write_csv(out_dir / f"{tag}sweep_summary.csv", lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["compare", "sweep", "sweep_s3", "merge"])
    ap.add_argument("--out", default=str(ROOT / "results" / "percall"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--shard", default=None, help="'i/n'")
    ap.add_argument("--kind", default="compare", choices=["compare", "sweep", "sweep_s3"], help="merge 대상")
    a = ap.parse_args()
    if a.mode == "merge":
        return st.merge(Path(a.out), a.tag, a.kind)
    shard = tuple(map(int, a.shard.split("/"))) if a.shard else None
    tag = a.tag + (f"shard{shard[0]}of{shard[1]}_" if shard else "")
    out_dir = Path(a.out) / socket.gethostname().split(".")[0]
    out_dir.mkdir(parents=True, exist_ok=True)
    kernels.ext()
    {"compare": compare, "sweep": sweep, "sweep_s3": sweep_s3}[a.mode](out_dir, tag, shard)


if __name__ == "__main__":
    main()
