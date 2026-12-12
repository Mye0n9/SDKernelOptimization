"""P1: baseline별 실제 실행 경로를 trace로 기록한다 (pre_analysis §3).

각 sampler를 shape마다 실행하며 torch.profiler(CUPTI)로 다음을 수집한다.
- 호출 1회당 실행된 GPU kernel 이름, grid/block, 시간
- CPU 동기화(cudaDeviceSynchronize/cudaStreamSynchronize)와 device→host 복사(.item() 등)
- 호출 1회의 추가 메모리 peak (중간 tensor 크기의 근거)

Usage: python bench/p1_trace.py [--out results/p1]
"""
from __future__ import annotations

import argparse
import csv
import json
import socket
from collections import defaultdict
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

from bench.harness import run_meta
from specsamp.baselines import SAMPLERS
from specsamp.inputs import make_spec_inputs

ROOT = Path(__file__).resolve().parents[1]
SHAPES = [(1, 4, 32768), (1, 4, 131072), (16, 4, 131072), (64, 8, 131072)]
SYNC_APIS = ("cudaDeviceSynchronize", "cudaStreamSynchronize", "cudaEventSynchronize")
PROFILE_ITERS = 5


def short_kernel_name(name: str) -> str:
    """템플릿 인자를 지운 kernel 이름."""
    base = name.split("(")[0]
    if "<" in base:
        base = base.split("<")[0]
    return base.replace("void ", "").strip()


def peak_extra_bytes(fn) -> int:
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - base


def trace_one(name: str, shape, trace_dir: Path):
    B, K, V = shape
    x = make_spec_inputs(B, K, V, lam=0.5, seed=0)
    g = torch.Generator(device="cuda").manual_seed(0)
    run = SAMPLERS[name](x.cand_ids, x.q, x.p)  # layout 변환은 측정 밖
    call = lambda: run(g)

    for _ in range(3):  # JIT/compile/autotune 제외
        call()
    torch.cuda.synchronize()
    extra = peak_extra_bytes(call)

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(PROFILE_ITERS):
            call()
        torch.cuda.synchronize()
    trace_path = trace_dir / f"{name}_B{B}_K{K}_V{V}.json"
    prof.export_chrome_trace(str(trace_path))

    events = json.loads(trace_path.read_text())["traceEvents"]
    kernels = defaultdict(lambda: {"count": 0, "dur_us": 0.0, "grid": None, "block": None})
    syncs = dtoh = 0
    for e in events:
        cat, ename = e.get("cat"), e.get("name", "")
        if cat == "kernel":
            k = kernels[short_kernel_name(ename)]
            k["count"] += 1
            k["dur_us"] += e.get("dur", 0.0)
            k["grid"], k["block"] = e["args"].get("grid"), e["args"].get("block")
        elif cat == "cuda_runtime" and ename in SYNC_APIS:
            syncs += 1
        elif cat == "gpu_memcpy" and "DtoH" in ename:
            dtoh += 1
    # 마지막 torch.cuda.synchronize()는 측정 도구 자신의 동기화이므로 뺀다.
    syncs -= 1

    kernel_rows = [{"sampler": name, "B": B, "K": K, "V": V, "kernel": kn,
                    "calls_per_iter": v["count"] / PROFILE_ITERS,
                    "us_per_iter": v["dur_us"] / PROFILE_ITERS,
                    "grid": v["grid"], "block": v["block"]} for kn, v in kernels.items()]
    summary = {"sampler": name, "B": B, "K": K, "V": V,
               "kernels_per_iter": sum(v["count"] for v in kernels.values()) / PROFILE_ITERS,
               "gpu_us_per_iter": sum(v["dur_us"] for v in kernels.values()) / PROFILE_ITERS,
               "host_syncs_per_iter": syncs / PROFILE_ITERS,
               "dtoh_copies_per_iter": dtoh / PROFILE_ITERS,
               "peak_extra_MiB": extra / 2**20,
               "qp_input_MiB": (x.q.numel() + x.p.numel()) * 4 / 2**20}
    return summary, kernel_rows


def write_csv(path: Path, rows: list[dict]):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "p1")
    args = ap.parse_args()
    host = socket.gethostname()
    out_dir = args.out / host
    trace_dir = ROOT / "results" / "traces" / "p1" / host
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_dir.mkdir(parents=True, exist_ok=True)

    summaries, kernel_rows = [], []
    for name in ["wagner", "flashinfer", "vllm", "reference"]:
        for shape in SHAPES:
            if name == "wagner" and shape[0] != 1:
                continue
            s, k = trace_one(name, shape, trace_dir)
            summaries.append(s)
            kernel_rows += k
            print(f"{name:10s} B={shape[0]:<3d} K={shape[1]} V={shape[2]:<6d} "
                  f"kernels={s['kernels_per_iter']:.0f} gpu={s['gpu_us_per_iter']:.1f}us "
                  f"syncs={s['host_syncs_per_iter']:.0f} dtoh={s['dtoh_copies_per_iter']:.0f} "
                  f"extra={s['peak_extra_MiB']:.1f}MiB (q+p {s['qp_input_MiB']:.0f}MiB)", flush=True)

    write_csv(out_dir / "summary.csv", summaries)
    write_csv(out_dir / "kernels.csv", kernel_rows)
    (out_dir / "meta.json").write_text(json.dumps(run_meta(), indent=2) + "\n")
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
