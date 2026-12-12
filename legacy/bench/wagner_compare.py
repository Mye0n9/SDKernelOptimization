"""Wagner et al. 2024 (arXiv 2406.11016, github.com/dwgnr/optimized-speculative-sampling @823428f) exact 커널과 비교 (B=1).

Wagner 구현(speculative_sampling_fp32.cu)의 특징 — 그대로 호출한다:
  - fp32 logits 입력, 함수 안에서 torch::softmax(target, draft) → 확률 텐서 생성
  - (batch, 위치)당 block 1개가 vocab 전체의 p/q 비율과 잔차 p'를 모든 위치에서 계산해 [B,K,V] 텐서 2개에 씀(eager)
  - 수락 개수를 batch 전체에서 합침(B=1 전용), cudaDeviceSynchronize + .item() → CUDA Graph 불가
그래서 B=1만, 호출마다 동기화하는 지연(latency)으로 잰다. 같은 방식으로 우리 S4·softmax+FlashInfer·HF 기준도 잰다.
GPU kernel 시간은 profiler로 따로 분해한다(Wagner: softmax / sampling_kernel / 나머지).

  python -m bench.wagner_compare run      (specsamp 환경, GPU)
  python -m bench.wagner_compare report
"""
from __future__ import annotations

import argparse
import csv
import os
import socket
import statistics
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "spec_workloads"
RES = ROOT / "results" / "wagner_compare"
WAGNER = Path(os.environ.get("WAGNER_SRC", "/shared/s3/lab07/myeongseopkim/ext/wagner-oss"))
K = 8
N_REQ = 64      # 요청(위치 묶음) 수 — 호출마다 다른 요청을 돌아가며 쓴다
N_CALL = 300    # 지연 측정 호출 수
N_ACC = 32      # 수락 길이 비교: 요청마다 무작위 세트 수
WORKLOADS = ["sharegpt__model-qwen0.5b-1.5b__T1", "humaneval__model-qwen0.5b-1.5b__T1", "gsm8k__model-qwen0.5b-1.5b__T1"]


def build_wagner():
    from torch.utils.cpp_extension import load
    bdir = Path(os.environ.get("WAGNER_BUILD", "/shared/s3/lab07/myeongseopkim/ext/wagner_build")) / \
        f"torch{torch.__version__.split('+')[0]}_{torch.cuda.get_device_capability()[0]}{torch.cuda.get_device_capability()[1]}"
    bdir.mkdir(parents=True, exist_ok=True)
    return load(name="wagner_ss_fp32", sources=[str(WAGNER / "main.cpp"), str(WAGNER / "speculative_sampling_fp32.cu")],
                build_directory=str(bdir), extra_cuda_cflags=["-O3"], verbose=False)


def hf_sampler():
    try:
        from transformers.generation.utils import _speculative_sampling
        return _speculative_sampling
    except Exception as ex:  # 버전에 따라 없음
        print(f"HF _speculative_sampling 없음: {ex}", flush=True)
        return None


def latency(fn, args_list):
    """호출마다 동기화한 지연의 median(ms). 앞 20회는 warmup."""
    for a in args_list[:20]:
        fn(*a)
    torch.cuda.synchronize()
    ts = []
    for i in range(N_CALL):
        a = args_list[i % len(args_list)]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn(*a)
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts)


def kernel_breakdown(fn, args_list, n=40):
    """profiler로 호출당 GPU kernel 시간(ms)을 이름별로 합산."""
    from torch.profiler import ProfilerActivity, profile
    for a in args_list[:5]:
        fn(*a)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for i in range(n):
            fn(*args_list[i % len(args_list)])
        torch.cuda.synchronize()
    out = {}
    for e in prof.key_averages():
        t = getattr(e, "device_time_total", None) or getattr(e, "cuda_time_total", 0)
        if t and e.device_type == torch.autograd.DeviceType.CUDA:
            name = e.key
            cat = ("sampling_kernel" if "sampling_kernel" in name else "softmax" if "softmax" in name.lower()
                   else "other")
            out[cat] = out.get(cat, 0.0) + t / 1e3 / n
    return out


@torch.inference_mode()
def run():
    from bench.graphable import FIXED
    from bench.sonic_compare import gtime
    from specsamp import kernels
    kernels.ext()
    W = build_wagner()
    hf = hf_sampler()
    host = socket.gethostname().split(".")[0]
    rows = []
    for name in WORKLOADS:
        z = torch.load(DATA / f"{name}.pt")
        cand = z["cand"][:N_REQ, :K].contiguous().cuda()
        d = z["d"][:N_REQ, :K].contiguous().cuda()             # bf16 draft logits (T=1)
        t = z["t"][:N_REQ, :K + 1].contiguous().cuda()         # bf16 target logits
        V = t.shape[-1]
        # 요청별 입력 (B=1). Wagner·HF는 fp32 logits를 받는다(HF generate도 logits를 fp32로 올림) → 변환은 측정 밖.
        ids = [torch.cat([torch.zeros(1, 4, dtype=torch.long, device="cuda"), cand[i:i + 1]], 1) for i in range(N_REQ)]
        d32 = [d[i:i + 1].float().contiguous() for i in range(N_REQ)]
        t32 = [t[i:i + 1].float().contiguous() for i in range(N_REQ)]
        wag_args = [(ids[i], d32[i], K, t32[i], False, K) for i in range(N_REQ)]
        s4_args = [(cand[i:i + 1], d[i:i + 1], t[i:i + 1]) for i in range(N_REQ)]

        def wagner(i_ids, dl, k, tl, eos, mm):
            return W.sampling_cuda(i_ids, dl, k, tl, eos, mm)

        def s4(c, dd, tt):
            return kernels.s4_logits(c, dd, tt, seed=1, offset=0)

        fi = {i: FIXED["B"]["softmax+flashinfer"](*s4_args[i]) for i in range(N_REQ)}
        impls = {"wagner exact (fp32)": (wagner, wag_args),
                 "s4": (s4, s4_args),
                 "softmax+flashinfer": (lambda i: fi[i](), [(i,) for i in range(N_REQ)])}
        if hf is not None:
            def hf_call(i_ids, dl, k, tl, eos, mm):
                return hf(i_ids, dl, k, tl)  # transformers v5: 5번째 인자는 assistant_ensemble_weight → 넘기면 항상 수락
            impls["hf _speculative_sampling"] = (hf_call, wag_args)
        for impl, (fn, al) in impls.items():
            ms = latency(fn, al)
            kb = kernel_breakdown(fn, al)
            rows.append({"workload": name, "impl": impl, "B": 1, "K": K, "V": V, "timing": "latency (sync per call)",
                         "ms": ms, **{f"gpu_{k}_ms": v for k, v in kb.items()},
                         "gpu_total_ms": sum(kb.values()), "host": host, "gpu": torch.cuda.get_device_name(0)})
            print(f"{name:38s} {impl:26s} latency {ms * 1e3:8.1f} us  gpu {sum(kb.values()) * 1e3:7.1f} us  {kb}", flush=True)
        # S4는 CUDA Graph replay 시간도 (Wagner는 내부 동기화 때문에 graph 불가)
        ms = gtime(lambda: s4(*s4_args[0]))
        rows.append({"workload": name, "impl": "s4", "B": 1, "K": K, "V": V, "timing": "cuda graph replay", "ms": ms,
                     "gpu_total_ms": float("nan"), "host": host, "gpu": torch.cuda.get_device_name(0)})
        print(f"{name:38s} {'s4 (graph replay)':26s} {ms * 1e3:8.1f} us", flush=True)
        # 수락 길이 비교 (같은 요청, 무작위 N_ACC 세트)
        acc = {"wagner": [], "s4": []}
        for i in range(N_REQ):
            for s in range(N_ACC):
                torch.manual_seed(1000 * i + s)
                acc["wagner"].append(W.sampling_cuda(*wag_args[i])[1])
                acc["s4"].append(int(kernels.s4_logits(*s4_args[i], seed=7000 + 97 * i + s, offset=0)[1].item()))
        for k, v in acc.items():
            m = statistics.mean(v)
            sd = statistics.pstdev(v) / len(v) ** 0.5
            rows.append({"workload": name, "impl": f"accept:{k}", "B": 1, "K": K, "V": V, "timing": "mean accepted",
                         "ms": float("nan"), "gpu_total_ms": float("nan"), "mean_accept": m, "se": sd,
                         "host": host, "gpu": torch.cuda.get_device_name(0)})
            print(f"{name:38s} accept {k:8s} {m:.3f} ± {sd:.3f} (SE, n={len(v)})", flush=True)
        del z, cand, d, t, d32, t32, fi
        torch.cuda.empty_cache()
    keys = sorted({k for r in rows for k in r})
    out = RES / host / "wagner_compare.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}", flush=True)


def report():
    for f in sorted(RES.glob("*/wagner_compare.csv")):
        print(f"== {f}")
        for r in csv.DictReader(f.open()):
            print({k: v for k, v in r.items() if v not in ("", "nan")})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "report"])
    a = ap.parse_args()
    {"run": run, "report": report}[a.mode]()


if __name__ == "__main__":
    main()
