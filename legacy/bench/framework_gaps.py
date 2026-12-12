"""기존 프레임워크의 한계를 직접 보이는 실험 X1–X3 (발표 구성안 §0.5의 G2·G3·G5 보강).

X1 hf   : HF transformers 공식 assisted generation(`generate(assistant_model=...)`)을 같은 조건에서 잰다.
          - tokens/s (B=1, K=8 고정: num_assistant_tokens=8, schedule constant, confidence threshold 0)
          - 생성 토큰당 CPU–GPU 동기화 수(aten::_local_scalar_dense = .item()/bool 분기, cudaStreamSynchronize 등)와
            kernel launch 수. 같은 지표를 우리 dynamic loop(decode_e2e)와 graph loop(decode_graph)에서도 잰다.
          - B=2에서 실제로 거부되는지(에러 메시지 기록)
X2 ncu  : 검증 커널을 Nsight Compute로 잰다(SM 활성 비율, SM·DRAM throughput, DRAM 읽기 바이트, grid).
          driver 모드를 ncu가 감싸 실행한다(--profile-from-start off + cudaProfilerStart/Stop으로 한 번만 잼).
X5 e2e  : 전체 decoding 시간: 요청마다 prompt 처리부터 새 토큰 N=128개까지의 wall 시간. HF 공식 vs 우리 loop들(B=1, 64).
X3 mem  : 검증 호출 한 번의 추가 peak 메모리(입력 logits 제외)를 전략별·B별로 잰다. 이론값 FP32 q·p = 4·B·(2K+1)·V 바이트.

Usage:
  python -m bench.framework_gaps mem [--out results/framework_gaps]
  python -m bench.framework_gaps ncu            # 내부에서 ncu를 조건마다 실행
  python -m bench.framework_gaps hf
  python -m bench.framework_gaps report
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import socket
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "framework_gaps"
V_QWEN = 151936


def out_dir() -> Path:
    d = RES / socket.gethostname().split(".")[0]
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_rows(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}", flush=True)


def logits_inputs(B, K, V, seed=0, dev="cuda"):
    g = torch.Generator(device=dev).manual_seed(seed)
    d = (torch.randn(B, K, V, generator=g, device=dev) * 2).bfloat16()
    t = (torch.randn(B, K + 1, V, generator=g, device=dev) * 2).bfloat16()
    cand = torch.randint(0, V, (B, K), generator=g, device=dev)
    return cand, d, t


# ----------------------------------------------------------------------------- X3 메모리
MEM_STRATEGIES = [("dense", "softmax+flashinfer"), ("dense", "softmax+vllm"), ("dense", "s4"),
                  ("onehot", "softmax+flashinfer"), ("onehot", "s4_onehot")]


@torch.inference_mode()
def mem(Bs=(1, 4, 16, 64, 128, 256), Ks=(4, 8)):
    from bench.graphable import FIXED, FIXED_ONEHOT
    rows = []
    for K in Ks:
        for B in Bs:
            for kind, s in MEM_STRATEGIES:
                torch.cuda.empty_cache()
                try:
                    cand, d, t = logits_inputs(B, K, V_QWEN)
                    call = FIXED["B"][s](cand, d, t) if kind == "dense" else FIXED_ONEHOT["B"][s](cand, t)
                    call()  # JIT·workspace 할당을 측정에서 뺀다
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                    base = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    out = call()
                    torch.cuda.synchronize()
                    extra = torch.cuda.max_memory_allocated() - base
                    del out
                    oom = False
                except torch.OutOfMemoryError:
                    extra, oom = float("nan"), True
                # FP32 q [B,K,V](dense softmax 또는 one-hot q) + p [B,K+1,V]. S4 계열은 확률 텐서를 만들지 않는다
                theory = 0 if s.startswith("s4") else 4 * B * (2 * K + 1) * V_QWEN
                r = {"kind": kind, "strategy": s, "B": B, "K": K, "V": V_QWEN, "extra_peak_mib": extra / 2**20,
                     "fp32_prob_tensors_mib_theory": theory / 2**20,
                     "input_logits_mib": (B * (2 * K + 1) * V_QWEN * 2) / 2**20, "oom": oom}
                rows.append(r)
                print(f"mem {kind:6s} {s:20s} B={B:<4d} K={K} extra={r['extra_peak_mib']:9.1f} MiB "
                      f"(이론 FP32 확률 {r['fp32_prob_tensors_mib_theory']:8.1f} MiB) oom={oom}", flush=True)
                del cand, d, t
    write_rows(out_dir() / "x3_verify_memory.csv", rows)


# ----------------------------------------------------------------------------- X2 ncu
NCU_METRICS = ["gpu__time_duration.sum", "launch__grid_size", "launch__block_size",
               "sm__cycles_active.avg.pct_of_peak_sustained_elapsed",
               "sm__throughput.avg.pct_of_peak_sustained_elapsed",
               "dram__throughput.avg.pct_of_peak_sustained_elapsed",
               "dram__bytes_read.sum", "dram__bytes_write.sum"]
NCU_CASES = [("A", "flashinfer"), ("A", "vllm"), ("A", "s2"), ("A", "s3"), ("B", "softmax+flashinfer"), ("B", "s4")]


@torch.inference_mode()
def ncu_driver(unit, strategy, B, K):
    """ncu가 감싸서 실행하는 쪽: warmup 3회 후 cudaProfilerStart~Stop 사이에서 한 번 호출."""
    from bench.graphable import FIXED
    from specsamp.inputs import make_spec_inputs
    if unit == "A":
        x = make_spec_inputs(B, K, V_QWEN, 0.5, seed=0)
        call = FIXED["A"][strategy](x.cand_ids, x.q, x.p)
    else:
        cand, d, t = logits_inputs(B, K, V_QWEN)
        call = FIXED["B"][strategy](cand, d, t)
    for _ in range(3):
        call()
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    call()
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()


def ncu(Bs=(1, 4, 64), K=8):
    ncu_bin = os.environ.get("NCU", "ncu")
    rows = []
    for (unit, s), B in [(c, b) for c in NCU_CASES for b in Bs]:
        log = out_dir() / f"x2_ncu_{s.replace('+', '_')}_B{B}.csv"
        cmd = [ncu_bin, "--profile-from-start", "off", "--csv", "--log-file", str(log), "--metrics", ",".join(NCU_METRICS),
               sys.executable, "-m", "bench.framework_gaps", "ncu-driver", "--unit", unit, "--strategy", s,
               "--B", str(B), "--K", str(K)]
        t0 = time.time()
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        if p.returncode != 0 or not log.exists():
            print(f"ncu 실패 {s} B={B}: {p.stderr[-500:]}", flush=True)
            continue
        txt = log.read_text()
        lines = txt[txt.find('"ID"'):]  # 앞쪽 ==PROF== 줄 제거
        per = {}
        for r in csv.DictReader(io.StringIO(lines)):
            kid = r["ID"]
            per.setdefault(kid, {"kernel": r["Kernel Name"][:80]})[r["Metric Name"]] = r["Metric Value"].replace(",", "")
        def num(v):
            try:
                return float(v)
            except (TypeError, ValueError):
                return float("nan")
        ks = list(per.values())
        dur = sum(num(k.get("gpu__time_duration.sum")) for k in ks)
        # 커널이 여러 개면 시간 가중 평균(비율 지표), 합(바이트·시간)
        wavg = lambda m: (sum(num(k.get(m)) * num(k.get("gpu__time_duration.sum")) for k in ks) / dur) if dur else float("nan")  # noqa: E731
        main = max(ks, key=lambda k: num(k.get("gpu__time_duration.sum")))
        rows.append({"unit": unit, "strategy": s, "B": B, "K": K, "V": V_QWEN, "kernels": len(ks),
                     "time_us": dur / 1e3, "main_kernel": main["kernel"], "main_grid": main.get("launch__grid_size"),
                     "main_block": main.get("launch__block_size"),
                     "sm_active_pct": wavg("sm__cycles_active.avg.pct_of_peak_sustained_elapsed"),
                     "sm_throughput_pct": wavg("sm__throughput.avg.pct_of_peak_sustained_elapsed"),
                     "dram_throughput_pct": wavg("dram__throughput.avg.pct_of_peak_sustained_elapsed"),
                     "dram_read_mib": sum(num(k.get("dram__bytes_read.sum")) for k in ks) / 2**20,
                     "dram_write_mib": sum(num(k.get("dram__bytes_write.sum")) for k in ks) / 2**20})
        r = rows[-1]
        print(f"ncu {s:20s} B={B:<3d} kernels={r['kernels']:2d} time={r['time_us']:8.1f} us grid={r['main_grid']} "
              f"SM active={r['sm_active_pct']:5.1f}% SM tput={r['sm_throughput_pct']:5.1f}% "
              f"DRAM tput={r['dram_throughput_pct']:5.1f}% read={r['dram_read_mib']:8.1f} MiB ({time.time() - t0:.0f}s)",
              flush=True)
    if rows:
        write_rows(out_dir() / "x2_ncu_summary.csv", rows)


# ----------------------------------------------------------------------------- X1 HF assisted generation
def _count_sync(prof) -> dict:
    c = Counter()
    for e in prof.events():
        n = e.name
        if n in ("aten::_local_scalar_dense", "cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaEventSynchronize",
                 "cudaLaunchKernel", "cudaGraphLaunch", "cudaMemcpyAsync"):
            c[n] += 1
    return dict(c)


@torch.inference_mode()
def hf(K=8, new_tokens=128, sessions=5, pair="0.5b-1.5b"):
    from torch.profiler import ProfilerActivity, profile
    from transformers import AutoTokenizer
    from bench import decode_e2e as E
    from bench import decode_graph as G
    dname, tname = E.PAIRS[pair]
    tok = AutoTokenizer.from_pretrained(tname)
    draft, target = E.load_model(dname), E.load_model(tname)
    V = min(draft.config.vocab_size, target.config.vocab_size)
    prompts = E.load_prompts(tok, sessions + 2).cuda()
    gen_kw = dict(assistant_model=draft, do_sample=True, temperature=1.0, top_k=0, top_p=1.0,
                  max_new_tokens=new_tokens, min_new_tokens=new_tokens, num_assistant_tokens=K,
                  num_assistant_tokens_schedule="constant", assistant_confidence_threshold=0.0,
                  pad_token_id=tok.eos_token_id)
    rows = []

    def hf_run(ids):
        return target.generate(ids, attention_mask=torch.ones_like(ids), **gen_kw)

    # B=2: 공식 구현이 batch를 거부하는지
    try:
        hf_run(prompts[:2])
        b2 = "실행됨"
    except Exception as e:  # noqa: BLE001
        b2 = f"{type(e).__name__}: {e}"
    print(f"HF assisted generate B=2 → {b2}", flush=True)

    hf_run(prompts[-1:])  # warmup
    torch.cuda.synchronize()
    for sess in range(sessions):
        ids = prompts[sess:sess + 1]
        torch.manual_seed(sess)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = hf_run(ids)
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        ntok = out.shape[1] - ids.shape[1]
        rows.append({"impl": "hf_assisted_generate", "B": 1, "K": K, "session": sess, "tokens": ntok, "wall_s": wall,
                     "tokens_per_s": ntok / wall})
        print(f"hf  s{sess} tokens={ntok} wall={wall:.2f}s tok/s={ntok / wall:.1f}", flush=True)

    # 같은 조건의 우리 loop: dynamic(decode_e2e 구조, 같은 Gumbel 샘플러·FlashInfer 검증), graph(+S4)
    steps = 32
    vfi = G.Verify("softmax+flashinfer", 1, K)
    vs4 = G.Verify("s4", 1, K)
    gdec = G.StaticDecoder(draft, target, V, K, 1, G.max_len_for(K, steps), vs4, "sdpa")
    gdec.capture(prompts[:1], seed=0)
    for sess in range(sessions):
        ids = prompts[sess:sess + 1]
        wall, _, ntok, acc = G.run_dynamic(draft, target, V, K, ids, vfi, steps, sess)
        rows.append({"impl": "ours_dynamic_fi", "B": 1, "K": K, "session": sess, "tokens": ntok, "wall_s": wall,
                     "tokens_per_s": ntok / wall})
        wall, _, ntok, acc = G.run_static(gdec, ids, steps, sess, use_graph=True)
        rows.append({"impl": "ours_graph_s4", "B": 1, "K": K, "session": sess, "tokens": ntok, "wall_s": wall,
                     "tokens_per_s": ntok / wall})
        print(f"ours s{sess} dynamic {rows[-2]['tokens_per_s']:.1f} tok/s, graph {rows[-1]['tokens_per_s']:.1f} tok/s",
              flush=True)

    # 동기화·launch 수 (생성 토큰당): profiler로 한 번씩
    sync_rows = []
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        out = hf_run(prompts[:1])
        torch.cuda.synchronize()
    ntok = out.shape[1] - prompts.shape[1]
    sync_rows.append({"impl": "hf_assisted_generate", "tokens": ntok, **_count_sync(prof)})
    dec = E.Decoder(draft, target, V, K)
    dec.sampler = G.gumbel_sample
    dec.prefill(prompts[:1])
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        ns = [dec.step(lambda c, d, t, g: vfi(c, d, t), None, None, ev) for _ in range(steps)]
        torch.cuda.synchronize()
    sync_rows.append({"impl": "ours_dynamic_fi", "tokens": int(sum(int(n.sum()) + 1 for n in ns)), **_count_sync(prof)})
    gdec.prefill(prompts[:1], 0)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(steps):
            gdec.run(True)
        torch.cuda.synchronize()
    sync_rows.append({"impl": "ours_graph_s4", "tokens": int(gdec.tok_sum), **_count_sync(prof)})
    keys = sorted({k for r in sync_rows for k in r} - {"impl", "tokens"})
    for r in sync_rows:
        for k in keys:
            r.setdefault(k, 0)
            r[f"{k}_per_token"] = r[k] / max(r["tokens"], 1)
        print("sync", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    d = out_dir()
    write_rows(d / "x1_hf_throughput.csv", rows)
    write_rows(d / "x1_hf_sync.csv", sync_rows)
    (d / "x1_hf_meta.json").write_text(json.dumps({"pair": pair, "K": K, "new_tokens": new_tokens, "sessions": sessions,
                                                   "our_steps": steps, "b2_result": b2,
                                                   "transformers": __import__("transformers").__version__,
                                                   "gen_kwargs": {k: v for k, v in gen_kw.items() if k != "assistant_model"}},
                                                  indent=2, ensure_ascii=False) + "\n")


# ----------------------------------------------------------------------------- X5 전체 decoding 시간
@torch.inference_mode()
def e2e(N=128, sessions=5, pair="0.5b-1.5b", Bs=(1, 64), k_tag="graph_k_v1_", ngk_tag="graph_ng_v1_",
        ablation=False, out_name="x5_e2e", dataset="sharegpt", cfgset=None, only=None):
    """요청마다 prompt 처리부터 새 토큰 N개를 모두 만들 때까지의 wall 시간(전체 decoding 시간).

    - HF 공식 assisted generation(B=1만 가능, K=8 고정)과 우리 loop(dynamic / graph, 검증 FlashInfer·S4, 최적 K, n-gram).
    - 우리 loop는 batch 안 모든 요청이 N개를 넘을 때까지 step을 반복한다(step마다 한 번 CPU가 GPU 값을 읽음 — 측정에 포함).
      마지막 step에서 N을 넘긴 토큰은 버리지만 그 시간은 포함한다. 처리량 = B·N / wall.
    - CUDA Graph capture는 측정 밖(서버 시작 시 한 번 하는 준비). prompt 처리(prefill)는 측정 안이며 따로도 기록.
    - StaticCache 크기는 예상 step 수(J1·J2의 수락 길이 기준)의 여유분으로 잡는다. 모자라면 incomplete로 표시.
    """
    from transformers import AutoTokenizer
    from bench import decode_e2e as E
    from bench import decode_graph as G
    dname, tname = E.PAIRS[pair]
    tok = AutoTokenizer.from_pretrained(tname)
    draft, target = E.load_model(dname), E.load_model(tname)
    V = min(draft.config.vocab_size, target.config.vocab_size)
    prompts_all = G.load_prompts(tok, max(Bs) * sessions + 1, dataset).cuda()
    L = prompts_all.shape[1]
    acc_est = {2: 1.3, 3: 1.7, 4: 2.0, 6: 2.5, 8: 2.8}  # J1 평균 수락 길이(model draft)
    rows = []
    rng = __import__("random").Random(0)

    def cap_steps(dk, K):
        tps = (acc_est.get(K, 1.0) + 1) if dk == "model" else 1.05  # n-gram: ShareGPT 수락 약 0.05–0.15
        return int(np.ceil(N / (tps * (0.45 if dk == "model" else 0.6)))) + 4  # B=64는 가장 느린 요청 기준

    def gen_hf(ids):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = target.generate(ids, attention_mask=torch.ones_like(ids), assistant_model=draft, do_sample=True,
                              temperature=1.0, top_k=0, top_p=1.0, max_new_tokens=N, min_new_tokens=N,
                              num_assistant_tokens=8, num_assistant_tokens_schedule="constant",
                              assistant_confidence_threshold=0.0, pad_token_id=tok.eos_token_id)
        torch.cuda.synchronize()
        assert out.shape[1] - ids.shape[1] == N
        return time.perf_counter() - t0, float("nan"), 0, True

    def gen_dynamic(prompt, K, verify, seed):
        dec = E.Decoder(draft, target, V, K)
        dec.sampler = G.gumbel_sample
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        dec.prefill(prompt)
        torch.cuda.manual_seed(seed)
        verify.reset(seed)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
        steps = 0
        while True:
            dec.step(lambda c, d, t, g: verify(c, d, t), None, None, ev)
            steps += 1
            if int((dec.P - (L - 1)).min()) >= N:
                break
        torch.cuda.synchronize()
        return time.perf_counter() - t0, t1 - t0, steps, True

    def gen_graph(dec, key, prompt, seed):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        dec.prefill(prompt, seed)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        steps, done = 0, False
        while True:
            dec.run(True, key)
            steps += 1
            new_min, slot = torch.stack([(dec.P - (L - 1)).min(), dec.slot]).tolist()
            if new_min >= N:
                done = True
                break
            if slot + dec.K + 1 > dec.M:
                break
        torch.cuda.synchronize()
        return time.perf_counter() - t0, t1 - t0, steps, done

    def gen_ar_hf(ids):  # SD 없음: HF 공식 generate, target만
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = target.generate(ids, attention_mask=torch.ones_like(ids), do_sample=True, temperature=1.0, top_k=0,
                              top_p=1.0, max_new_tokens=N, min_new_tokens=N, pad_token_id=tok.eos_token_id)
        torch.cuda.synchronize()
        assert out.shape[1] - ids.shape[1] == N
        return time.perf_counter() - t0, float("nan"), N, True

    def gen_ar_graph(dec, prompt, seed):  # SD 없음: 우리 StaticCache + CUDA Graph, 토큰 수가 정해져 있어 중간 동기화 없음
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        dec.prefill(prompt, seed)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        for _ in range(N):
            dec.run(True)
        torch.cuda.synchronize()
        return time.perf_counter() - t0, t1 - t0, N, True

    def swap_fn(kind):  # HF assisted generation의 검증 함수만 교체 (Wagner 논문의 통합 방식과 같음)
        if kind == "wagner":
            if not hasattr(G.Verify, "_wagner"):
                from bench.wagner_compare import build_wagner
                G.Verify._wagner = build_wagner()
            W = G.Verify._wagner

            def fn(cand_ids, cand_logits, k, new_logits, assistant_ensemble_weight=None):
                return W.sampling_cuda(cand_ids, cand_logits.float().contiguous(), k, new_logits.float().contiguous(), False, k)
            return fn
        from specsamp import kernels

        def fn(cand_ids, cand_logits, k, new_logits, assistant_ensemble_weight=None):  # S4: HF가 주는 fp32 logits 그대로
            c = cand_ids[:, -k:].contiguous()
            out = kernels.s4_logits(c, cand_logits.float().contiguous(), new_logits.float().contiguous(),
                                    torch.rand(1, k, device=c.device), torch.rand(1, device=c.device))[0]
            n = int((out >= 0).sum()) - 1
            return out[:, :n + 1], n
        return fn

    def gen_hf_swap(ids, kind):
        import transformers.generation.utils as U
        orig = U._speculative_sampling
        U._speculative_sampling = swap_fn(kind)
        try:
            return gen_hf(ids)
        finally:
            U._speculative_sampling = orig

    cfgset = cfgset or ("ablation" if ablation else "best")
    for B in Bs:
        head = ([("HF", "hf", "model", 8, None)] if B == 1 else []) + [("dyn-K8-FI", "dynamic", "model", 8, "softmax+flashinfer")]
        if cfgset == "kselect":  # 데이터셋마다 K 다시 고르기: graph + S4, K별 전체 시간
            cfgs = head + [(f"graph-K{K}-S4", "graph", "model", K, "s4") for K in (2, 3, 4, 6, 8)]
        elif cfgset == "ngram":  # n-gram(prompt lookup) draft, graph + S4/FI
            cfgs = head + [(f"ngram-K{K}-{t}", "graph", "ngram", K, ("onehot+s4" if t == "S4" else "onehot+flashinfer"))
                           for K in (2, 4) for t in ("FI", "S4")]
        elif cfgset == "pair7b":  # 7B target에서 draft 크기 비교(0.5B·1.5B): SD 없는 기준 + K별 graph+S4, K=4 FlashInfer
            if B == 1:
                cfgs = [("AR-HF", "ar-hf", None, 0, None), ("AR-graph", "ar-graph", None, 0, None)] + [
                    (f"graph-K{K}-S4", "graph", "model", K, "s4") for K in (2, 3, 4, 6)] + [
                    ("graph-K4-FI", "graph", "model", 4, "softmax+flashinfer")]
            else:
                cfgs = [("AR-HF", "ar-hf", None, 0, None), ("AR-graph", "ar-graph", None, 0, None),
                        ("graph-K2-S4", "graph", "model", 2, "s4"), ("graph-K2-FI", "graph", "model", 2, "softmax+flashinfer")]
        elif cfgset == "baselines" and pair != "0.5b-1.5b":  # 큰 target(7B): 메모리 때문에 B=64는 K=2 graph 하나만
            Ks = (2, 4) if B == 1 else (2,)
            cfgs = [("AR-HF", "ar-hf", None, 0, None), ("AR-graph", "ar-graph", None, 0, None)] + [  # HF 공식 SD는 7B·0.5B vocab 크기가 달라 거부함
                (f"graph-K{K}-{t}", "graph", "model", K, s) for K in Ks for t, s in (("S4", "s4"), ("FI", "softmax+flashinfer"))]
        elif cfgset == "baselines":  # SD 없는 기준(AR) + dynamic loop에 외부 검증 구현(Wagner·HF, B=1 전용) 끼우기
            cfgs = head + [("AR-HF", "ar-hf", None, 0, None), ("AR-graph", "ar-graph", None, 0, None),
                           ("graph-K2-S4", "graph", "model", 2, "s4")]
            if B == 1:
                cfgs += [(f"dyn-K{K}-{t}", "dynamic", "model", K, s) for K in (8, 2)
                         for t, s in (("FI", "softmax+flashinfer"), ("S4", "s4"), ("Wagner", "wagner"), ("HFspec", "hf-spec"))
                         if (K, t) != (8, "FI")]
        elif cfgset == "hfswap":  # 전체 시간에서 Wagner와 비교: HF generate에 검증만 교체 + 우리 loop (envs/sonic의 x9_sonic과 짝)
            cfgs = ([("HF", "hf", "model", 8, None), ("HF+Wagner", "hf-wagner", "model", 8, None),
                     ("HF+S4", "hf-s4", "model", 8, None)] if B == 1 else [("dyn-K8-FI", "dynamic", "model", 8, "softmax+flashinfer")]) + [
                ("graph-K2-FI", "graph", "model", 2, "softmax+flashinfer"), ("graph-K2-S4", "graph", "model", 2, "s4")]
        elif cfgset == "vllmmain":  # hfswap의 graph 행(K=2 FI·S4)과 같은 조건에 vLLM main 검증 추가. K=8도(검증 비중이 큼)
            cfgs = [(f"graph-K{K}-{t}", "graph", "model", K, s) for K in (2, 8)
                    for t, s in (("FI", "softmax+flashinfer"), ("S4", "s4"), ("vLLM", "vllm-main"))]
        elif cfgset == "sonic":  # envs/sonic에서 실행(FlashInfer 없음): Sonic vs S4를 같은 graph loop에, AR-graph 기준
            cfgs = ([("HF", "hf", "model", 8, None)] if B == 1 else []) + [("AR-graph", "ar-graph", None, 0, None)] + [
                (f"graph-K{K}-{t}", "graph", "model", K, s) for K in (2, 8) for t, s in (("S4", "s4"), ("Sonic", "sonic"))]
        if cfgset in ("kselect", "ngram", "baselines", "sonic", "hfswap", "pair7b", "vllmmain"):
            pass
        elif ablation:  # 2(loop) × 2(검증) × 2(K) 전체 조합 + HF 공식(B=1)
            cfgs = ([("HF", "hf", "model", 8, None)] if B == 1 else []) + [
                (f"{'dyn' if m == 'dynamic' else 'graph'}-K{K}-{'FI' if s == 'softmax+flashinfer' else 'S4'}", m, "model", K, s)
                for m in ("dynamic", "graph") for K in (8, 2) for s in ("softmax+flashinfer", "s4")]
        else:
            kb = G.best_k(k_tag, "s4", B, pair)
            kn = G.best_k(ngk_tag, "onehot+s4", B, pair)
            cfgs = ([("HF", "hf", "model", 8, None)] if B == 1 else []) + [
            ("dyn-K8-FI", "dynamic", "model", 8, "softmax+flashinfer"),
            ("graph-K8-S4", "graph", "model", 8, "s4"),
            (f"graph-K{kb}-FI", "graph", "model", kb, "softmax+flashinfer"),
            (f"graph-K{kb}-S4", "graph", "model", kb, "s4"),
            (f"ngram-K{kn}-FI", "graph", "ngram", kn, "onehot+flashinfer"),
            (f"ngram-K{kn}-S4", "graph", "ngram", kn, "onehot+s4")]
        if only == "ar":  # 메모리: SD decoder와 AR decoder를 한 프로세스에 같이 못 올릴 때(7B B=64) 나눠 실행
            cfgs = [c for c in cfgs if c[1].startswith("ar-")]
        elif only == "sd":
            cfgs = [c for c in cfgs if not c[1].startswith("ar-")]
        verifies = {(s, K): G.Verify(s, B, K) for _, m, _, K, s in cfgs if s}
        decs, pool = {}, None
        for _, m, dk, K, s in cfgs:
            if m != "graph":
                continue
            if (dk, K) not in decs:
                decs[(dk, K)] = G.make_decoder(dk, draft, target, V, K, B, cap_steps(dk, K), verifies[(s, K)], "sdpa", 3)
            d = decs[(dk, K)]
            if s not in d.graphs:
                d.verify = verifies[(s, K)]
                g = d.capture(prompts_all[:B], seed=0, key=s, pool=pool)
                pool = pool if pool is not None else g.pool()
        ar_dec = None
        if any(c[1] == "ar-graph" for c in cfgs):
            ar_dec = G.ARDecoder(target, V, B, (L + N + 64 + 63) // 64 * 64)
            ar_dec.capture(prompts_all[:B], seed=0, pool=pool)
        print(f"B={B}: graph 준비 끝, M = " + ", ".join(f"{k}:{d.M}" for k, d in decs.items()), flush=True)

        def run(label, m, dk, K, s, prompt, seed):
            if m == "hf":
                return gen_hf(prompt)
            if m in ("hf-wagner", "hf-s4"):
                return gen_hf_swap(prompt, m[3:])
            if m == "ar-hf":
                return gen_ar_hf(prompt)
            if m == "ar-graph":
                return gen_ar_graph(ar_dec, prompt, seed)
            if m == "dynamic":
                return gen_dynamic(prompt, K, verifies[(s, K)], seed)
            d = decs[(dk, K)]
            d.verify = verifies[(s, K)]
            return gen_graph(d, s, prompt, seed)

        for c in cfgs:  # warmup(기록 안 함)
            run(*c, prompts_all[-B:], 0)
        for sess in range(sessions):
            prompt = prompts_all[sess * B:(sess + 1) * B]
            order = cfgs[:]
            rng.shuffle(order)
            for c in order:
                label, m, dk, K, s = c
                wall, pre, steps, done = run(*c, prompt, 1000 * sess + B)
                rows.append({"B": B, "label": label, "mode": m, "draft": dk, "K": K, "strategy": s or "hf",
                             "session": sess, "new_tokens": N, "wall_s": wall, "prefill_s": pre, "steps": steps,
                             "complete": done, "tokens_per_s": B * N / wall})
                print(f"e2e B={B:<3d} s{sess} {label:16s} wall={wall:7.3f}s prefill={pre * 1e3:7.1f}ms steps={steps:4d} "
                      f"tok/s={B * N / wall:9.1f} {'' if done else 'INCOMPLETE'}", flush=True)
        for d in decs.values():
            d.graph, d.graphs = None, {}
        decs.clear()
        if ar_dec is not None:
            ar_dec.graph = None
        ar_dec = None
        pool = None
        torch.cuda.empty_cache()
    write_rows(out_dir() / f"{out_name}.csv", rows)
    # 요약: 같은 세션의 기준(B=1: HF, B=64: dyn-K8-FI) 대비 배율 median
    summ = []
    for B in Bs:
        base_label = "HF" if B == 1 else "dyn-K8-FI"
        labels = list(dict.fromkeys(r["label"] for r in rows if r["B"] == B))
        for lab in labels:
            if cfgset == "vllmmain":  # 같은 K의 FlashInfer 대비 (같은 세션 짝)
                base_label = lab.rsplit("-", 1)[0] + "-FI"
            rs = [r for r in rows if r["B"] == B and r["label"] == lab]
            xs = [b["wall_s"] / r["wall_s"] for r in rs for b in rows
                  if b["B"] == B and b["label"] == base_label and b["session"] == r["session"]]
            ws = np.array([r["wall_s"] for r in rs])
            ts = np.array([r["tokens_per_s"] for r in rs])
            sd = lambda a: float(np.std(a, ddof=1)) if len(a) > 1 else float("nan")  # noqa: E731
            summ.append({"B": B, "label": lab, "sessions": len(rs), "wall_s": float(np.median(ws)),
                         "wall_mean_s": float(ws.mean()), "wall_std_s": sd(ws), "wall_cv": sd(ws) / float(ws.mean()),
                         "tps_mean": float(ts.mean()), "tps_std": sd(ts),
                         "x_mean": float(np.mean(xs)) if xs else float("nan"), "x_std": sd(xs) if xs else float("nan"),
                         "x_min": float(np.min(xs)) if xs else float("nan"), "x_max": float(np.max(xs)) if xs else float("nan"),
                         "prefill_ms": float(np.median([r["prefill_s"] for r in rs])) * 1e3,
                         "steps": float(np.median([r["steps"] for r in rs])),
                         "tokens_per_s": float(np.median([r["tokens_per_s"] for r in rs])),
                         f"x_vs_base": float(np.median(xs)) if xs else float("nan"), "base": base_label,
                         "all_complete": all(r["complete"] for r in rs)})
            ar = [b["wall_s"] / r["wall_s"] for r in rs for b in rows
                  if b["B"] == B and b["label"] == "AR-graph" and b["session"] == r["session"]]
            if ar:
                summ[-1].update({"x_vs_ar_mean": float(np.mean(ar)), "x_vs_ar_std": sd(ar)})
            r = summ[-1]
            print(f"SUMMARY B={B:<3d} {lab:16s} n={len(rs)} wall={r['wall_mean_s']:7.3f}±{r['wall_std_s']:.3f}s "
                  f"(CV {100 * r['wall_cv']:4.1f}%) tok/s={r['tps_mean']:8.1f}±{r['tps_std']:6.1f} "
                  f"x{r['x_mean']:5.2f}±{r['x_std']:.2f} [{r['x_min']:.2f}, {r['x_max']:.2f}] vs {base_label} "
                  f"complete={r['all_complete']}", flush=True)
    write_rows(out_dir() / f"{out_name}_summary.csv", summ)


# ----------------------------------------------------------------------------- X6 ablation: 파트별 GPU 시간
def _attribute(prof, steps):
    """GPU annotation 구간(phase:*)에 kernel 시작 시각이 들어가면 그 단계로 귀속. 단계별 ms/step과 총합."""
    import bisect
    evs = prof.events()
    spans = sorted((e.time_range.start, e.time_range.end, e.name[6:]) for e in evs
                   if e.device_type == torch.autograd.DeviceType.CUDA and e.name.startswith("phase:"))
    starts = [a for a, _, _ in spans]
    out, total = {k: 0.0 for k in ("draft", "target", "verify", "update")}, 0.0
    for e in evs:
        if e.device_type != torch.autograd.DeviceType.CUDA or e.name.startswith("phase:"):
            continue
        d = (e.time_range.end - e.time_range.start) / 1e3
        total += d
        i = bisect.bisect_right(starts, e.time_range.start) - 1
        if i >= 0 and e.time_range.start < spans[i][1]:
            out[spans[i][2]] = out.get(spans[i][2], 0.0) + d
    return {k: v / steps for k, v in out.items()}, total / steps


def _stat(walls):
    w = np.asarray(walls, dtype=float)
    return {"wall_mean_ms": float(w.mean()), "wall_std_ms": float(w.std(ddof=1)) if len(w) > 1 else float("nan"),
            "repeats": len(w)}


@torch.inference_mode()
def parts(pair="0.5b-1.5b", Bs=(1, 64), Ks=(8, 2), steps=16, prof_steps=4, repeats=3,
          out_name="x6_ablation_parts"):
    """조합(loop × 검증 × K)마다 step당 wall 시간과 파트별 GPU kernel 시간(draft / target / verify / update).

    graph 조합은 같은 decoder를 graph 없이 profile해서 kernel 분해를 얻고(같은 kernel), wall은 graph replay로 잰다.
    idle = wall − kernel 합 (CPU launch 대기 등 GPU가 놀았던 시간).
    """
    from torch.profiler import ProfilerActivity, profile
    from transformers import AutoTokenizer
    from bench import decode_e2e as E
    from bench import decode_graph as G
    dname, tname = E.PAIRS[pair]
    tok = AutoTokenizer.from_pretrained(tname)
    draft, target = E.load_model(dname), E.load_model(tname)
    V = min(draft.config.vocab_size, target.config.vocab_size)
    prompts = G.load_prompts(tok, max(Bs)).cuda()
    rows = []
    for B in Bs:
        prompt = prompts[:B]
        for K in Ks:
            for s in ("softmax+flashinfer", "s4"):
                v = G.Verify(s, B, K)
                vfn = lambda c, d, t, g, v=v: v(c, d, t)  # noqa: E731
                # ---- dynamic
                dec = E.Decoder(draft, target, V, K)
                dec.sampler = G.gumbel_sample
                dec.prefill(prompt)
                ev = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
                for _ in range(2):
                    dec.step(vfn, None, None, ev)
                torch.cuda.synchronize()
                walls, ns = [], []
                for _ in range(repeats):  # dynamic loop는 CPU에 묶여 wall이 흔들림 → 반복의 median
                    dec.prefill(prompt)
                    for _ in range(2):
                        dec.step(vfn, None, None, ev)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    ns += [dec.step(vfn, None, None, ev) for _ in range(steps)]
                    torch.cuda.synchronize()
                    walls.append((time.perf_counter() - t0) / steps * 1e3)
                wall, wstat = float(np.median(walls)), _stat(walls)
                acc = float(torch.stack(ns).float().mean())
                dec.prof = True  # profile은 짧게(HF loop는 step당 kernel 약 11,000개 → 이벤트 정리가 느림)
                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                    for _ in range(prof_steps):
                        dec.step(vfn, None, None, ev)
                    torch.cuda.synchronize()
                dec.prof = False
                ph, tot = _attribute(prof, prof_steps)
                rows.append({"B": B, "loop": "dynamic", "K": K, "strategy": s, "wall_step_ms": wall, **wstat,
                             "mean_accept": acc,
                             **{f"{k}_ms": ph.get(k, 0.0) for k in ("draft", "target", "verify", "update")},
                             "kernel_total_ms": tot, "idle_ms": wall - tot})
                del dec
                # ---- graph (wall: replay, 분해: 같은 decoder를 graph 없이 profile)
                sd = G.StaticDecoder(draft, target, V, K, B, G.max_len_for(K, 32), v, "sdpa")  # J3과 같은 cache 길이
                sd.capture(prompt, seed=0)
                walls, accs = [], []
                for rep_i in range(repeats):
                    sd.prefill(prompt, rep_i)
                    for _ in range(2):
                        sd.run(True)
                    torch.cuda.synchronize()
                    sd.acc_sum.zero_()
                    t0 = time.perf_counter()
                    for _ in range(steps):
                        sd.run(True)
                    torch.cuda.synchronize()
                    walls.append((time.perf_counter() - t0) / steps * 1e3)
                    accs.append(float(sd.acc_sum) / (steps * B))
                wall, acc, wstat = float(np.median(walls)), float(np.mean(accs)), _stat(walls)
                sd.prefill(prompt, 0)  # profile용 상태 초기화(cache 길이 안에서)
                sd.prof = True
                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                    for _ in range(prof_steps):
                        sd.run(False)
                    torch.cuda.synchronize()
                sd.prof = False
                ph, tot = _attribute(prof, prof_steps)
                rows.append({"B": B, "loop": "graph", "K": K, "strategy": s, "wall_step_ms": wall, **wstat,
                             "mean_accept": acc,
                             **{f"{k}_ms": ph.get(k, 0.0) for k in ("draft", "target", "verify", "update")},
                             "kernel_total_ms": tot, "idle_ms": wall - tot})
                sd.graph = None
                del sd
                torch.cuda.empty_cache()
                for r in rows[-2:]:
                    print(f"parts B={B:<3d} {r['loop']:7s} K={K} {s:20s} wall={r['wall_step_ms']:7.2f} ms "
                          f"(mean {r['wall_mean_ms']:7.2f}±{r['wall_std_ms']:5.2f}, n={r['repeats']}) "
                          f"draft={r['draft_ms']:6.2f} target={r['target_ms']:6.2f} verify={r['verify_ms']:6.3f} "
                          f"update={r['update_ms']:5.2f} kernel={r['kernel_total_ms']:7.2f} idle={r['idle_ms']:7.2f} "
                          f"acc={r['mean_accept']:.2f}", flush=True)
    write_rows(out_dir() / f"{out_name}.csv", rows)


def report():
    for f in sorted(RES.glob("*/x1_hf_throughput.csv")):
        rows = list(csv.DictReader(f.open()))
        by = {}
        for r in rows:
            by.setdefault(r["impl"], []).append(float(r["tokens_per_s"]))
        print(f"== X1 {f.parent.name}: tokens/s median (B=1, K=8)")
        base = np.median(by.get("hf_assisted_generate", [np.nan]))
        for k, v in by.items():
            print(f"  {k:22s} {np.median(v):8.1f}  x{np.median(v) / base:5.2f} vs HF")
    for name in ("x1_hf_sync.csv", "x2_ncu_summary.csv", "x3_verify_memory.csv"):
        for f in sorted(RES.glob(f"*/{name}")):
            print(f"== {f}")
            print(f.read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["mem", "ncu", "ncu-driver", "hf", "e2e", "ablation", "parts", "report"])
    ap.add_argument("--unit", default="A")
    ap.add_argument("--strategy", default="flashinfer")
    ap.add_argument("--B", type=int, default=1)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--n", type=int, default=0, help="e2e/ablation 세션 수, parts 반복 수 (0 = 기본값)")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--pair", default="0.5b-1.5b", choices=["0.5b-1.5b", "0.5b-7b", "1.5b-7b"])
    ap.add_argument("--Bs", type=int, nargs="+", default=[1, 64])
    ap.add_argument("--only", default=None, choices=["ar", "sd"])
    ap.add_argument("--dataset", default="sharegpt", choices=["sharegpt", "humaneval", "gsm8k"])
    ap.add_argument("--cfgset", default=None, choices=["ablation", "kselect", "ngram", "baselines", "sonic", "hfswap", "pair7b", "vllmmain"])
    a = ap.parse_args()
    if a.mode == "mem":
        mem()
    elif a.mode == "ncu":
        ncu()
    elif a.mode == "ncu-driver":
        ncu_driver(a.unit, a.strategy, a.B, a.K)
    elif a.mode == "hf":
        hf()
    elif a.mode == "e2e":
        e2e(sessions=a.n or 5, out_name="x5_e2e" + a.suffix)
    elif a.mode == "ablation" and a.cfgset in ("baselines", "sonic", "hfswap", "pair7b", "vllmmain"):  # SD 없는 기준 + 외부 검증 구현을 loop에
        tag = "" if a.pair == "0.5b-1.5b" else f"_{a.pair}"
        e2e(sessions=a.n or 5, ablation=True, cfgset=a.cfgset, dataset=a.dataset, pair=a.pair, Bs=tuple(a.Bs), only=a.only,
            out_name=("" if a.dataset == "sharegpt" else f"data_{a.dataset}/") + f"x9_{a.cfgset}{tag}" + a.suffix)
    elif a.mode == "ablation" and a.dataset != "sharegpt":  # 다른 데이터셋: 결과는 하위 폴더 data_<dataset>/
        cs = a.cfgset or "ablation"
        e2e(sessions=a.n or 5, ablation=True, cfgset=cs, dataset=a.dataset,
            out_name=f"data_{a.dataset}/x8_{cs}" + a.suffix)
    elif a.mode == "ablation":
        e2e(sessions=a.n or 5, ablation=True, out_name="x6_ablation_e2e" + a.suffix)
    elif a.mode == "parts":
        parts(repeats=a.n or 3, out_name="x6_ablation_parts" + a.suffix)
    else:
        report()


if __name__ == "__main__":
    main()
