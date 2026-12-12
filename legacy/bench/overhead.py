"""호출 1회의 시간 분해: host 제출 / GPU kernel / kernel 사이 공백 / RNG 처리 (결론 2·3 검증).

전략마다 같은 입력(L2보다 큰 묶음 순환)으로 다음을 잰다.
- eager_us      : 기존 측정과 같은 호출(generator 사용), CUDA events, back-to-back
- fixed_us      : seed/offset을 고정 정수로 넘긴 호출 → generator 상태 처리 비용 제거
- graph_us      : fixed 호출을 CUDA Graph로 capture해 replay → CPU launch 비용 제거
- host_us       : fixed 호출을 동기화 없이 연속 제출할 때 CPU 시간/호출
- kernel_us     : CUPTI(torch.profiler)로 잰 GPU kernel 시간 합/호출, kernels = kernel 수/호출
해석: eager ≈ host > graph 이면 CPU 제출이 시간을 정한다. graph − kernel = kernel 사이 공백.

Usage: python -m bench.overhead [--out results/overhead] [--min-bytes 536870912]
"""
from __future__ import annotations

import argparse
import csv
import json
import socket
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

import bench.stages as st
from bench.harness import run_meta
from bench.p1_trace import short_kernel_name
from specsamp import kernels
from specsamp.baselines import LOGIT_SAMPLERS, SAMPLERS
from bench.graphable import FIXED, capture

ROOT = Path(__file__).resolve().parents[1]
REPEAT = 200  # 시간 측정 호출 수
PROFILE_CALLS = 20

EAGER = {"A": SAMPLERS, "B": LOGIT_SAMPLERS}


# ------------------------------------------------------------ 측정

def events_us(calls) -> float:
    """calls(list of no-arg)를 REPEAT회 순환 실행한 평균 μs."""
    for c in calls[:4]:
        c()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for i in range(REPEAT):
        calls[i % len(calls)]()
    e.record()
    e.synchronize()
    return s.elapsed_time(e) * 1e3 / REPEAT


def host_us(calls) -> float:
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(REPEAT):
        calls[i % len(calls)]()
    t1 = time.perf_counter()
    torch.cuda.synchronize()
    return (t1 - t0) * 1e6 / REPEAT


def kernel_profile(calls):
    for c in calls[:3]:
        c()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for i in range(PROFILE_CALLS):
            calls[i % len(calls)]()
        torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "t.json"
        prof.export_chrome_trace(str(path))
        events = json.loads(path.read_text())["traceEvents"]
    per = defaultdict(lambda: [0, 0.0])
    api = defaultdict(int)
    for e in events:
        if e.get("cat") == "kernel":
            k = per[short_kernel_name(e.get("name", ""))]
            k[0] += 1
            k[1] += e.get("dur", 0.0)
        elif e.get("cat") == "cuda_runtime":
            api[e.get("name", "")] += 1
        elif e.get("cat") == "gpu_memset":
            per["[memset]"][0] += 1
            per["[memset]"][1] += e.get("dur", 0.0)
    n = PROFILE_CALLS
    kern = {k: {"calls": v[0] / n, "us": v[1] / n} for k, v in per.items()}
    syncs = sum(v for k, v in api.items() if "Synchronize" in k) - 1  # 마지막 동기화는 측정 도구
    return kern, syncs / n


def run_condition(unit, B, K, V, writer, kern_rows):
    sets = st.prob_sets(B, K, V, 0.5) if unit == "A" else st.logit_sets(B, K, V, 1.0)
    args = [(x.cand_ids, x.q, x.p) for x in sets] if unit == "A" else sets
    for name, fixed_prep in FIXED[unit].items():
        g = torch.Generator(device="cuda").manual_seed(0)
        eager_runs = [EAGER[unit][name](*a) for a in args]
        eager = [(lambda r: lambda: r(g))(r) for r in eager_runs]
        fixed = [fixed_prep(*a) for a in args]
        row = {"unit": unit, "B": B, "K": K, "V": V, "strategy": name, "n_sets": len(args)}
        row["eager_us"] = events_us(eager)
        row["fixed_us"] = events_us(fixed)
        row["host_us"] = host_us(fixed)
        row["eager_host_us"] = host_us(eager)
        kern, syncs = kernel_profile(fixed)
        row["kernel_us"] = sum(v["us"] for v in kern.values())
        row["kernels"] = sum(v["calls"] for v in kern.values())
        row["host_syncs"] = syncs
        graphs, err = capture(fixed, share_pool=False)
        row["graph_us"] = events_us(graphs) if graphs else float("nan")
        row["graph_error"] = err
        del graphs
        writer.writerow(row)
        print(f"{unit} B={B:<2} K={K} V={V:<6} {name:>19s} eager={row['eager_us']:7.1f} fixed={row['fixed_us']:7.1f} "
              f"graph={row['graph_us']:7.1f} kernel={row['kernel_us']:7.1f} (n={row['kernels']:.0f}) "
              f"host={row['host_us']:6.1f}/{row['eager_host_us']:6.1f} syncs={syncs:.0f} {err}", flush=True)
        for k, v in kern.items():
            kern_rows.append({"unit": unit, "B": B, "K": K, "V": V, "strategy": name, "kernel": k, **v})
        del eager_runs, eager, fixed
    del sets, args
    torch.cuda.empty_cache()


FIELDS = ["unit", "B", "K", "V", "strategy", "n_sets", "eager_us", "fixed_us", "graph_us", "kernel_us", "kernels",
          "host_us", "eager_host_us", "host_syncs", "graph_error"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "overhead"))
    ap.add_argument("--min-bytes", type=float, default=512 * 2**20)
    a = ap.parse_args()
    st.MIN_BYTES = a.min_bytes
    out = Path(a.out) / socket.gethostname().split(".")[0]
    out.mkdir(parents=True, exist_ok=True)
    kernels.ext()
    kern_rows = []
    with (out / "breakdown.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for unit in ("A", "B"):
            for V in (32000, st.QWEN_V):
                for B in (1, 4, 16, 64):
                    run_condition(unit, B, 8, V, w, kern_rows)
                    f.flush()
    with (out / "kernels.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(kern_rows[0]))
        w.writeheader()
        w.writerows(kern_rows)
    (out / "meta.json").write_text(json.dumps({**run_meta(), "min_bytes": a.min_bytes, "repeat": REPEAT}, indent=2))


if __name__ == "__main__":
    main()
