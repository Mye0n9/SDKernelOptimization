"""SonicSampler(arXiv 2607.20475, github.com/tachyontrails/sonic-sampler @cf51dd8) 검증 커널과 우리 커널 비교 (RTX 3090).

두 구현은 Python·torch·Triton 버전이 달라(SonicSampler: Python ≥3.12, Triton ≥3.5.1) 서로 다른 환경에서 따로 잰다.
같은 입력(data/spec_workloads의 실제 logits dump, K=8, V=151936, T=1)과 같은 timing 코드(gtime)를 쓴다.

  우리 환경:  python -m bench.sonic_compare ours
  Sonic 환경: $SONIC_ENV/bin/python -m bench.sonic_compare sonic   (sonic-sampler 설치된 환경)
  보고:       python -m bench.sonic_compare report

측정 (B ∈ {1,4,16,64}):
  ours:  softmax+flashinfer (logits 입력, 기준), s4 (logits 입력), flashinfer (확률 입력, softmax 제외)
  sonic: kernel  = UnshardedFusedMultistep 호출 하나 (target logits + draft 확률 [B,K,V] 입력; 확률은 미리 계산)
         +draft_softmax = draft 확률 계산(softmax)까지 포함 → s4와 입력 조건이 같음
         noise_refresh  = step마다 필요한 target Gumbel [B,K+1,V] bf16 + uniform [B,K+1] 다시 채우기 (엔진 몫)
  one-hot(n-gram) workload: sonic은 STOCHASTIC_VERIFY_GREEDY_DRAFT(0x800), draft 확률 없음.
SonicSampler는 3090(sm_86)용 dispatch 표가 없어 arch=90 표를 빌리고 PDL(Hopper 전용)을 끈다.

정확성 관련 기록:
  - SonicSampler는 target 확률을 상위 MAX_K=128개 후보 안에서만 다시 정규화한다(ops/multistep.py:215) → T=1 전체 vocab
    샘플링에서는 상위 128개 밖의 확률을 버린다. dump마다 행별로 버려지는 확률 질량을 잰다(trunc_mass).
  - 수락 판정 uniform과 Gumbel이 bf16.
  - 같은 입력에서 두 구현의 평균 수락 길이를 비교한다(무작위 64세트).
"""
from __future__ import annotations

import argparse
import csv
import socket
import statistics
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "spec_workloads"
RES = ROOT / "results" / "sonic_compare"
K = 8
BS = (1, 4, 16, 64)
WORKLOADS = [("sharegpt__model-qwen0.5b-1.5b__T1", "dense"), ("humaneval__model-qwen0.5b-1.5b__T1", "dense"),
             ("gsm8k__model-qwen0.5b-1.5b__T1", "dense"), ("sharegpt__ngram-qwen1.5b__T1", "onehot")]
N_ACC = 64  # 수락 길이 비교용 무작위 세트 수


def load(name):
    z = torch.load(DATA / f"{name}.pt")
    cand = z["cand"][:, :K].contiguous().cuda()
    t = z["t"][:, :K + 1].contiguous().cuda()
    d = z["d"][:, :K].contiguous().cuda() if z.get("d") is not None else None
    return cand, d, t


def rows_for(n, B):
    """요청 N개 중 B개. B가 N보다 크면 순환."""
    return torch.arange(B, device="cuda") % n


def gtime(fn, iters=20, reps=30):
    """호출 iters번을 CUDA Graph 하나로 잡아 replay. L2 warm. 호출당 ms의 median."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(iters):
            fn()
    g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) / iters)
    del g
    return statistics.median(ts)


def write(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}", flush=True)


def gpu_name():
    return torch.cuda.get_device_name(0)


# ----------------------------------------------------------------------------- ours
@torch.inference_mode()
def ours():
    from bench.graphable import FIXED, FIXED_ONEHOT
    from specsamp import kernels
    kernels.ext()
    host = socket.gethostname().split(".")[0]
    rows = []
    for name, kind in WORKLOADS:
        cand, d, t = load(name)
        n, V = cand.shape[0], t.shape[-1]
        # 정확성 참고: 상위 128개 밖 target 확률 질량 (T=1, 위치별)
        p = torch.softmax(t.float(), -1)
        top = p.topk(128, dim=-1).values.sum(-1)
        tm = (1 - top).flatten()
        rows.append({"impl": "stats", "workload": name, "kind": kind, "B": 0, "strategy": "trunc_mass_top128",
                     "ms": float("nan"), "mean_accept": float("nan"),
                     "extra": f"mean={tm.mean():.4g};p50={tm.median():.4g};p99={tm.quantile(0.99):.4g};max={tm.max():.4g};"
                              f"frac>1e-3={(tm > 1e-3).float().mean():.3f};frac>1e-2={(tm > 1e-2).float().mean():.3f}",
                     "host": host, "gpu": gpu_name()})
        print(rows[-1], flush=True)
        del p
        for B in BS:
            idx = rows_for(n, B)
            c, tt = cand[idx], t[idx]
            if kind == "dense":
                dd = d[idx]
                q, pp = torch.softmax(dd.float(), -1), torch.softmax(tt.float(), -1)
                fns = {"softmax+flashinfer": FIXED["B"]["softmax+flashinfer"](c, dd, tt),
                       "s4": FIXED["B"]["s4"](c, dd, tt),
                       "flashinfer(prob input)": FIXED["A"]["flashinfer"](c, q, pp),
                       "s3(prob input)": FIXED["A"]["s3"](c, q, pp)}
                acc = lambda s: kernels.s4_logits(c, dd, tt, seed=5000 + s, offset=0)[1]  # noqa: E731
            else:
                pp = torch.softmax(tt.float(), -1)
                fns = {"softmax+flashinfer": FIXED_ONEHOT["B"]["softmax+flashinfer"](c, tt),
                       "s4": FIXED_ONEHOT["B"]["s4_onehot"](c, tt),
                       "flashinfer(prob input)": FIXED_ONEHOT["A"]["flashinfer"](c, pp),
                       "s3(prob input)": FIXED_ONEHOT["A"]["s3_onehot"](c, pp)}
                acc = lambda s: kernels.s4_logits_onehot(c, tt, seed=5000 + s, offset=0)[1]  # noqa: E731
            ma = torch.stack([acc(s).float() for s in range(N_ACC)]).mean().item()
            for strat, fn in fns.items():
                ms = gtime(fn)
                rows.append({"impl": "ours", "workload": name, "kind": kind, "B": B, "strategy": strat, "ms": ms,
                             "mean_accept": ma if strat == "s4" else float("nan"), "extra": "", "host": host, "gpu": gpu_name()})
                print(f"ours  {name:38s} B={B:<3d} {strat:24s} {ms * 1e3:9.1f} us  acc={ma:.3f}", flush=True)
            del fns
            torch.cuda.empty_cache()
        del cand, d, t
        torch.cuda.empty_cache()
    write(RES / host / "ours.csv", rows)


# ----------------------------------------------------------------------------- sonic
@torch.inference_mode()
def sonic():
    import sonic_sampler
    from sonic_sampler.core import SamplingBuffers
    from sonic_sampler.core.flags import Flags, Indicator
    from sonic_sampler.interface import UnshardedFusedMultistep
    host = socket.gethostname().split(".")[0]
    ver = getattr(sonic_sampler, "__version__", "?")
    rows = []
    for name, kind in WORKLOADS:
        cand, d, t = load(name)
        n, V = cand.shape[0], t.shape[-1]
        for B in BS:
            idx = rows_for(n, B)
            c, tt = cand[idx], t[idx]
            tokens = torch.zeros(B, K + 1, dtype=torch.int32, device="cuda")
            tokens[:, :K] = c.to(torch.int32)
            buffers = SamplingBuffers.default(size=B, timesteps=K + 1, vocab_size=V, device=torch.device("cuda"))
            if kind == "onehot":
                with torch.device("cuda"):  # Flags는 현재 기본 device에 packed 텐서를 만든다(SamplingBuffers.default와 같게)
                    buffers.flags = Flags.from_values(size=B, timesteps=K + 1,
                                                      target=Indicator.STOCHASTIC_VERIFY_GREEDY_DRAFT,
                                                      draft=Indicator.GREEDY)
                probs = None
            else:
                dd = d[idx]
                probs = torch.softmax(dd.float(), -1).to(torch.bfloat16)  # Sonic 규약: draft 확률은 logits dtype(bf16)
            flags_val = int(buffers.flags.target[0])
            with torch.device("cuda"):  # scratchpad·values·indices를 현재 기본 device에 만든다(기본 CPU면 Triton 오류)
                verifier = UnshardedFusedMultistep.initialize(vocab_size=V, lookahead=K, batch_size=B, pdl=False,
                                                              arch=90, max_top_logprobs=0)
            w = buffers.weights
            gum, uni = w.gumbel.target, w.uniform

            def refresh():
                gum.exponential_(1.0).log_()  # resolve_gumbel과 같은 형태: log(Exp(1)) = -Gumbel
                uni.uniform_(torch.finfo(torch.bfloat16).tiny, 1.0)

            def run():
                return verifier(tt, tokens, buffers, probabilities=probs)

            def run_with_softmax():
                pr = torch.softmax(dd.float(), -1).to(torch.bfloat16)
                return verifier(tt, tokens, buffers, probabilities=pr)

            # 수락 길이 (무작위 N_ACC 세트)
            acc = []
            for s in range(N_ACC):
                torch.manual_seed(5000 + s)
                refresh()
                acc.append(run().offsets.float().flatten())
            ma = torch.cat(acc).mean().item()
            meas = {"sonic kernel": run, "noise refresh": refresh}
            if kind == "dense":
                meas["sonic +draft softmax"] = run_with_softmax
            for strat, fn in meas.items():
                ms = gtime(fn)
                rows.append({"impl": "sonic", "workload": name, "kind": kind, "B": B, "strategy": strat, "ms": ms,
                             "mean_accept": ma if strat == "sonic kernel" else float("nan"),
                             "extra": f"version={ver};indicator=0x{flags_val:x};block_n={verifier.block_n};pdl=False;arch_table=90",
                             "host": host, "gpu": gpu_name()})
                print(f"sonic {name:38s} B={B:<3d} {strat:24s} {ms * 1e3:9.1f} us  acc={ma:.3f}  indicator=0x{flags_val:x}",
                      flush=True)
            del verifier, buffers, meas
            torch.cuda.empty_cache()
        del cand, d, t
        torch.cuda.empty_cache()
    write(RES / host / "sonic.csv", rows)


# ----------------------------------------------------------------------------- report
def report():
    for host_dir in sorted(RES.glob("*")):
        rs = []
        for f in ("ours.csv", "sonic.csv"):
            if (host_dir / f).exists():
                rs += list(csv.DictReader((host_dir / f).open()))
        if not rs:
            continue
        print(f"== {host_dir.name}")
        for r in rs:
            if r["impl"] == "stats":
                print(f"  {r['workload']:38s} top-128 밖 확률 질량: {r['extra']}")
        tab = {}
        for r in rs:
            if r["impl"] != "stats":
                tab[(r["workload"], int(r["B"]), r["strategy"])] = (float(r["ms"]), r["mean_accept"])
        for name, kind in WORKLOADS:
            for B in BS:
                base = tab.get((name, B, "softmax+flashinfer"), (float("nan"),))[0]
                line = []
                for s in ("softmax+flashinfer", "flashinfer(prob input)", "s3(prob input)", "s4", "sonic kernel",
                          "sonic +draft softmax",
                          "noise refresh"):
                    if (name, B, s) in tab:
                        ms = tab[(name, B, s)][0]
                        line.append(f"{s}={ms * 1e3:.1f}us(x{base / ms:.2f})")
                accs = {s: tab[(name, B, s)][1] for s in ("s4", "sonic kernel") if (name, B, s) in tab}
                print(f"  {name:38s} B={B:<3d} " + "  ".join(line) + f"  acc={accs}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["ours", "sonic", "report"])
    a = ap.parse_args()
    {"ours": ours, "sonic": sonic, "report": report}[a.mode]()


if __name__ == "__main__":
    main()
