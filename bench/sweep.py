"""Logit-Fused Verification tile 설정 sweep과 하드웨어 지표 (실제 Qwen logits, K=8, V=151936).

  python -m bench.sweep time    → results/sweep/<host>/sweep.csv
  python -m bench.sweep ncu     → results/sweep/<host>/ncu.csv   (Nsight Compute, 같은 입력)
  python -m bench.sweep resample → results/sweep/<host>/resample.csv  (보정 샘플링 block 분할 G')
  python -m bench.sweep report

설정 (Logit-Fused Verification 커널 하나의 launch 인자)
  block  블록당 thread 수 {128, 256, 512, 1024}. phase 1(행 tile의 max·sum-exp)과 phase 4(보정 샘플링) 모두에 쓰인다
  G      행 하나를 나누는 tile 수 {1, 2, 4, 8, 16, 32}. tile 크기 = V/G. grid = B × (2K+1) × G 블록.
         auto = SM 수 × 2 / (B × 17) (specverify.logit_fused_verification.auto_lse_split, RTX 3090 B=1이면 9)
  vec    16-byte vector load(bf16 8개) 여부
time: bench.common.gtime (CUDA Graph replay, 호출당 median). 세 데이터셋 평균을 함께 기록한다.
ncu: B ∈ {1,4,16,64}에서 기본 설정(block 1024, auto G, vec)과 sweep 최적 설정, 그리고 비교용 FI·vLLM main.
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import subprocess
import sys
import time

import torch

from bench.common import RES, ROOT, WORKLOADS, gtime, host, kernel_call, load, rows_for, write

K = 8
BS = (1, 4, 16, 64)
BLOCKS = (128, 256, 512, 1024)
GS = (1, 2, 4, 8, 16, 32)
OUT = RES / "sweep"
NCU_METRICS = ["gpu__time_duration.sum", "launch__grid_size", "launch__block_size", "launch__registers_per_thread",
               "launch__occupancy_limit_registers", "sm__warps_active.avg.pct_of_peak_sustained_active",
               "sm__cycles_active.avg.pct_of_peak_sustained_elapsed",
               "sm__throughput.avg.pct_of_peak_sustained_elapsed",
               "dram__throughput.avg.pct_of_peak_sustained_elapsed",
               "dram__bytes_read.sum", "dram__bytes_write.sum", "lts__t_sector_hit_rate.pct"]


def logit_fused_call(c, d, t, block, G, vec, RS=0, rblock=256):
    from specverify.logit_fused_verification import logit_fused_verify
    return lambda: logit_fused_verify(c, d, t, seed=0, offset=0, block=block, vec=vec, lse_split=G,
                             resample_split=RS, resample_block=rblock)[0]


RS_GS = (0, 4, 8, 16, 32, 64, 128)  # 0 = 단일 block (원래 단일 block 버전)
RS_BLOCKS = (128, 256, 512, 1024)


@torch.inference_mode()
def time_resample():
    """보정 샘플링 분할: phase 1-3은 기본(b1024, auto G, vec)으로 고정하고 G' × resample_block만 바꾼다."""
    from specverify.logit_fused_verification import auto_resample_split, ext
    ext()
    rows = []
    for name in WORKLOADS:
        cand, d, t = load(name, K)
        V = t.shape[-1]
        for B in BS:
            idx = rows_for(cand.shape[0], B)
            c, dd, tt = cand[idx].contiguous(), d[idx].contiguous(), t[idx].contiguous()
            for rblock in RS_BLOCKS:
                auto = auto_resample_split(B, "cuda", block=rblock, V=V)
                for RS in sorted(set(RS_GS) | {auto}):
                    if RS > rblock:
                        continue
                    ms = gtime(logit_fused_call(c, dd, tt, 1024, None, True, RS, rblock))
                    rows.append({"workload": name, "B": B, "K": K, "resample_block": rblock, "resample_G": RS,
                                 "auto_RS": auto, "ms": ms, "host": host(), "gpu": torch.cuda.get_device_name(0)})
            base = next(r["ms"] for r in rows if r["workload"] == name and r["B"] == B and r["resample_G"] == 0)
            bst = min(r["ms"] for r in rows if r["workload"] == name and r["B"] == B)
            print(f"{name.split('__')[0]:10s} B={B:<3d} single {base * 1e3:7.1f} us  best split {bst * 1e3:7.1f} us",
                  flush=True)
        del cand, d, t
        torch.cuda.empty_cache()
    write(OUT / host() / "resample.csv", rows)


def report_resample():
    for f in sorted(OUT.glob("*/resample.csv")):
        rows = list(csv.DictReader(open(f)))
        print(f"== {f.parent.name}: 보정 샘플링 분할 (us)")
        for name in sorted({r["workload"] for r in rows}):
            for B in BS:
                rs = [r for r in rows if r["workload"] == name and int(r["B"]) == B]
                if not rs:
                    continue
                single = float(next(r["ms"] for r in rs if int(r["resample_G"]) == 0))
                auto = [r for r in rs if int(r["resample_block"]) == 256 and int(r["resample_G"]) == int(r["auto_RS"])]
                b = min(rs, key=lambda r: float(r["ms"]))
                a = float(auto[0]["ms"]) if auto else float("nan")
                print(f"  {name.split('__')[0]:10s} B={B:<3d} single {single * 1e3:7.1f}  auto(b256,G'={auto[0]['auto_RS'] if auto else '?'}) "
                      f"{a * 1e3:7.1f}  best b{b['resample_block']},G'={b['resample_G']} {float(b['ms']) * 1e3:7.1f}  "
                      f"single/auto x{single / a:.2f}")


@torch.inference_mode()
def time_all():
    from specverify.logit_fused_verification import auto_lse_split, ext
    ext()
    rows = []
    for name in WORKLOADS:
        cand, d, t = load(name, K)
        V = t.shape[-1]
        for B in BS:
            idx = rows_for(cand.shape[0], B)
            c, dd, tt = cand[idx].contiguous(), d[idx].contiguous(), t[idx].contiguous()
            auto = auto_lse_split(B, K, V, "cuda")
            for block in BLOCKS:
                for vec in (True, False):
                    for G in sorted(set(GS) | {auto}):
                        ms = gtime(logit_fused_call(c, dd, tt, block, G, vec))
                        rows.append({"workload": name, "B": B, "K": K, "block": block, "G": G, "vec": vec,
                                     "tile": -(-V // G), "grid": B * (2 * K + 1) * G, "auto_G": auto, "ms": ms,
                                     "host": host(), "gpu": torch.cuda.get_device_name(0)})
                print(f"{name.split('__')[0]:10s} B={B:<3d} block={block:<4d} best so far "
                      f"{min(r['ms'] for r in rows if r['workload'] == name and r['B'] == B) * 1e3:7.1f} us", flush=True)
        del cand, d, t
        torch.cuda.empty_cache()
    write(OUT / host() / "sweep.csv", rows)


def best_configs(path):
    """B별로 세 데이터셋 평균 시간이 가장 짧은 (block, G, vec)."""
    acc = {}
    for r in csv.DictReader(open(path)):
        key = (int(r["B"]), int(r["block"]), int(r["G"]), r["vec"] == "True")
        acc.setdefault(key, []).append(float(r["ms"]))
    best = {}
    for (B, block, G, vec), v in acc.items():
        m = sum(v) / len(v)
        if B not in best or m < best[B][1]:
            best[B] = ((block, G, vec), m)
    return {B: cfg for B, (cfg, _) in best.items()}, acc


@torch.inference_mode()
def ncu_driver(impl, B, block, G, vec):
    """ncu가 감싸서 실행: warmup 3회 후 cudaProfilerStart~Stop 사이에서 한 번 호출 (ShareGPT dump)."""
    cand, d, t = load(WORKLOADS[0], K)
    idx = rows_for(cand.shape[0], B)
    c, dd, tt = cand[idx].contiguous(), d[idx].contiguous(), t[idx].contiguous()
    call = logit_fused_call(c, dd, tt, block, G or None, vec) if impl == "logit-fused" else kernel_call(impl, c, dd, tt)
    for _ in range(3):
        call()
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    call()
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()


def ncu_all():
    from specverify.logit_fused_verification import ext
    ext()
    best, _ = best_configs(OUT / host() / "sweep.csv")
    ncu_bin = os.environ.get("NCU", "ncu")
    cases = []
    for B in BS:
        cases += [("softmax+flashinfer", B, 0, 0, True, "baseline"), ("vllm-main", B, 0, 0, True, "baseline"),
                  ("logit-fused", B, 1024, 0, True, "default")]
        if best[B] != (1024, 0, True):
            cases.append(("logit-fused", B, *best[B], "best"))
    rows = []
    for impl, B, block, G, vec, kind in cases:
        log = OUT / host() / "ncu_raw" / f"{impl.replace('+', '_')}_B{B}_b{block}_G{G}_v{int(vec)}.csv"
        log.parent.mkdir(parents=True, exist_ok=True)
        cmd = [ncu_bin, "--profile-from-start", "off", "--csv", "--log-file", str(log), "--metrics", ",".join(NCU_METRICS),
               sys.executable, "-m", "bench.sweep", "driver", "--impl", impl, "--B", str(B), "--block", str(block),
               "--G", str(G), "--vec", str(int(vec))]
        t0 = time.time()
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        if p.returncode != 0 or not log.exists():
            print(f"ncu 실패 {impl} B={B}: {p.stderr[-800:]}", flush=True)
            continue
        txt = log.read_text()
        per = {}
        for r in csv.DictReader(io.StringIO(txt[txt.find('"ID"'):])):
            per.setdefault(r["ID"], {"kernel": r["Kernel Name"][:60]})[r["Metric Name"]] = r["Metric Value"].replace(",", "")

        def num(v):
            try:
                return float(v)
            except (TypeError, ValueError):
                return float("nan")
        ks = list(per.values())
        dur = sum(num(k.get("gpu__time_duration.sum")) for k in ks)
        wavg = lambda m: sum(num(k.get(m)) * num(k.get("gpu__time_duration.sum")) for k in ks) / dur  # noqa: E731
        main = max(ks, key=lambda k: num(k.get("gpu__time_duration.sum")))
        rows.append({"impl": impl, "config": kind, "B": B, "block": block or main.get("launch__block_size"),
                     "G": G if impl == "logit-fused" else "", "vec": vec, "kernels": len(ks), "time_us": dur / 1e3,
                     "grid": main.get("launch__grid_size"), "regs_per_thread": main.get("launch__registers_per_thread"),
                     "achieved_occupancy_pct": wavg("sm__warps_active.avg.pct_of_peak_sustained_active"),
                     "sm_active_pct": wavg("sm__cycles_active.avg.pct_of_peak_sustained_elapsed"),
                     "sm_throughput_pct": wavg("sm__throughput.avg.pct_of_peak_sustained_elapsed"),
                     "dram_throughput_pct": wavg("dram__throughput.avg.pct_of_peak_sustained_elapsed"),
                     "l2_hit_pct": wavg("lts__t_sector_hit_rate.pct"),
                     "dram_read_mib": sum(num(k.get("dram__bytes_read.sum")) for k in ks) / 2**20,
                     "dram_write_mib": sum(num(k.get("dram__bytes_write.sum")) for k in ks) / 2**20,
                     "host": host()})
        r = rows[-1]
        print(f"ncu {impl:18s} {kind:8s} B={B:<3d} time={r['time_us']:8.1f}us grid={r['grid']} "
              f"occ={r['achieved_occupancy_pct']:5.1f}% SM active={r['sm_active_pct']:5.1f}% "
              f"DRAM={r['dram_throughput_pct']:5.1f}% read={r['dram_read_mib']:7.1f}MiB ({time.time() - t0:.0f}s)", flush=True)
    if rows:
        write(OUT / host() / "ncu.csv", rows)


def report():
    report_resample()
    for f in sorted(OUT.glob("*/sweep.csv")):
        best, acc = best_configs(f)
        print(f"== {f.parent.name}: 세 데이터셋 평균 (us)")
        for B in BS:
            auto = next(int(r["auto_G"]) for r in csv.DictReader(open(f)) if int(r["B"]) == B)
            dflt = sum(acc[(B, 1024, auto, True)]) / 3
            b = best[B]
            bm = sum(acc[(B, *b)]) / 3
            g1 = sum(acc[(B, 1024, 1, True)]) / 3
            novec = sum(acc[(B, 1024, auto, False)]) / 3
            print(f"  B={B:<3d} default(b1024,G={auto},vec) {dflt * 1e3:7.1f}  best b{b[0]},G={b[1]},vec={b[2]} "
                  f"{bm * 1e3:7.1f} (default/best x{dflt / bm:.2f})  G=1 {g1 * 1e3:7.1f}  no-vec {novec * 1e3:7.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["time", "resample", "ncu", "report", "driver"])
    ap.add_argument("--impl", default="logit-fused")
    ap.add_argument("--B", type=int, default=1)
    ap.add_argument("--block", type=int, default=1024)
    ap.add_argument("--G", type=int, default=0, help="0 = auto")
    ap.add_argument("--vec", type=int, default=1)
    a = ap.parse_args()
    if a.mode == "driver":
        ncu_driver(a.impl, a.B, a.block, a.G, bool(a.vec))
    else:
        {"time": time_all, "resample": time_resample, "ncu": ncu_all, "report": report}[a.mode]()


if __name__ == "__main__":
    main()
