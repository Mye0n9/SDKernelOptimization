"""실제 Qwen2.5 logits로 S1–S4와 기존 구현을 비교한다 (proposal_final §2 "Inputs: synthetic and real Qwen2.5 logits").

1) dump (GPU 1개, 한 번만): ShareGPT 첫 사용자 발화 N_REQ개를 프롬프트로 쓴다.
   - target이 T=1로 PREFIX 토큰을 이어 생성해 "생성 도중" 상태를 만든다.
   - draft가 그 뒤로 KMAX개 후보를 q에서 sampling한다(draft logits [KMAX,V] 기록).
   - target이 후보 KMAX개를 한 번에 검증하는 forward의 logits [KMAX+1,V]를 기록한다.
   - 저장: data/qwen_logits/<pair>.pt (cand int64, d/t bf16). K<KMAX는 앞쪽 K개 위치를 잘라 쓴다
     (target 위치 i의 logits는 후보 0..i-1에만 의존하므로 자른 묶음도 정확한 K-후보 입력이다).
   두 GPU가 같은 파일을 읽으므로 GPU 간 입력이 완전히 같다.
2) measure (GPU 종류마다): bench.percall과 같은 방법(CUDA Graph replay, cold/warm L2, 세션 5회, paired 배율).
   - 차이: graph 8개가 seed뿐 아니라 요청 묶음도 다르게 쓴다(행 (k·B + i) mod N_REQ).
     B=1이면 요청 8개를 순환하므로 특정 요청 하나의 수락 길이에 결과가 좌우되지 않는다.
   - warm은 같은 graph를 한 번 먼저 실행해 그 묶음을 L2에 올린 뒤 잰다.
   - 정확성: 모든 요청에 대해 고정 uniform으로 S1–S4와 FP64 reference의 token 일치를 확인한다.
   - 입력 특성: 수락 길이, 거부 위치, 보정 token id 위치(lazy 커널의 inverse-CDF 조기 종료와 관련),
     p의 entropy, TV(p,q). 같은 통계를 합성 입력(λ=0.5)에도 계산해 나란히 기록한다.
3) report: GPU별 실제 logits 배율과 합성 입력(percall v2 compare) 배율을 나란히 출력한다.

Usage:
  python -m bench.qwen_logits dump
  python -m bench.qwen_logits measure --tag qwen_v1_
  python -m bench.qwen_logits report A6000=a6000_v2_ PRO6000=pro6000_v2_ --tag qwen_v1_
"""
from __future__ import annotations

import argparse
import os
import csv
import itertools
import json
import math
import random
import socket
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "qwen_logits"
RES = ROOT / "results" / "qwen_logits"
PAIRS = {"0.5b-1.5b": ("Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B"),
         "0.5b-7b": ("Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-7B")}
N_REQ, KMAX, PREFIX, MAX_PROMPT = 64, 8, 32, 384
BS, KS = [1, 4, 16, 64], [4, 8]


# ----------------------------------------------------------------------------- dump
def prompts(n: int, seed: int = 0) -> list[str]:
    """ShareGPT 첫 사용자 발화 n개 (bench.spec_workloads.prompts와 같은 순서). HF 캐시에 없으면 내려받는다."""
    from bench.spec_workloads import prompts as sw_prompts
    return sw_prompts("sharegpt", n, seed)


@torch.inference_mode()
def dump(pair: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dname, tname = PAIRS[pair]
    tok = AutoTokenizer.from_pretrained(tname)
    load = lambda n: AutoModelForCausalLM.from_pretrained(  # noqa: E731
        n, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    draft, target = load(dname), load(tname)
    # Qwen2.5-7B의 LM head는 152064행, 0.5B/1.5B는 151936행이다(tokenizer는 151665개, 나머지는 padding).
    # 공통 앞부분 V행만 쓰고, target에서 잘린 padding 행의 확률 질량을 기록한다.
    V = min(target.config.vocab_size, draft.config.vocab_size)
    assert tok.vocab_size <= V and len(tok) <= V, (len(tok), V)
    dropped = []

    cand = torch.empty(N_REQ, KMAX, dtype=torch.long)
    d_all = torch.empty(N_REQ, KMAX, V, dtype=torch.bfloat16)
    t_all = torch.empty(N_REQ, KMAX + 1, V, dtype=torch.bfloat16)
    ctx_len = []
    t0 = time.time()
    for i, text in enumerate(prompts(N_REQ)):
        ids = tok(text, return_tensors="pt").input_ids[:, -MAX_PROMPT:].cuda()
        torch.manual_seed(i)
        # 생성 도중 상태: target이 T=1로 PREFIX 토큰을 이어 쓴다(EOS 없이 길이 고정).
        seq = target.generate(ids, attention_mask=torch.ones_like(ids), do_sample=True, temperature=1.0,
                              top_k=0, top_p=1.0, max_new_tokens=PREFIX, min_new_tokens=PREFIX,
                              pad_token_id=tok.eos_token_id)
        L = seq.shape[1]
        g = torch.Generator(device="cuda").manual_seed(10_000 + i)
        for k in range(KMAX):  # draft: KV cache 없이 매번 전체 forward(짧고 한 번뿐이라 단순하게)
            logit = draft(seq).logits[0, -1]
            logit = logit[:V]
            d_all[i, k] = logit.bfloat16().cpu()
            nxt = torch.multinomial(torch.softmax(logit.float(), -1), 1, generator=g)
            cand[i, k] = nxt.item()
            seq = torch.cat([seq, nxt[None]], dim=1)
        # target 검증 forward 1회: 위치 L-1..L+KMAX-1의 logits = p_0..p_KMAX
        tl = target(seq).logits[0, L - 1:L + KMAX].float()
        dropped.append(1.0 - torch.softmax(tl, -1)[:, :V].sum(-1).min().item())
        t_all[i] = tl[:, :V].bfloat16().cpu()
        ctx_len.append(L)
        if i % 16 == 0:
            print(f"{pair} req {i}/{N_REQ} ctx={L} {time.time() - t0:.0f}s", flush=True)
    DATA.mkdir(parents=True, exist_ok=True)
    torch.save({"cand": cand, "d": d_all, "t": t_all}, DATA / f"{pair}.pt")
    meta = {"pair": pair, "draft": dname, "target": tname, "V": V, "n_req": N_REQ, "kmax": KMAX, "prefix": PREFIX,
            "max_prompt": MAX_PROMPT, "ctx_len": ctx_len, "lm_head_rows": {"draft": draft.config.vocab_size, "target": target.config.vocab_size},
            "target_mass_dropped_max": max(dropped), "source": "ShareGPT_V4.3 first human turn",
            "format": "User: ...\\n\\nAssistant:", "temperature": 1.0, "logits_dtype": "bfloat16",
            "host": socket.gethostname(), "gpu": torch.cuda.get_device_name(0)}
    RES.mkdir(parents=True, exist_ok=True)
    (RES / f"dump_{pair}.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {DATA / f'{pair}.pt'} ({time.time() - t0:.0f}s)")
    del draft, target
    torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- measure
def load_pair(pair: str, K: int):
    z = torch.load(DATA / f"{pair}.pt")
    cand = z["cand"][:, :K].contiguous().cuda()
    d = z["d"][:, :K].contiguous().cuda()
    t = z["t"][:, :K + 1].contiguous().cuda()
    return cand, d, t


def subsets(n_total: int, B: int, n: int) -> list[torch.Tensor]:
    """graph k가 쓸 요청 행: (k·B + i) mod n_total."""
    return [(torch.arange(B) + k * B) % n_total for k in range(n)]


def input_stats(cand, q, p, n_seeds: int = 64) -> dict:
    """수락 길이 분포, 보정/bonus token id 위치, entropy, TV(p_i, q_i). FP64 reference 기준."""
    from specsamp.inputs import make_uniforms
    from specsamp.reference import reference_chain_sampling
    B, K, V = q.shape
    acc, pos = [], []
    for s in range(n_seeds):
        ua, us = make_uniforms(B, K, seed=s)
        r = reference_chain_sampling(cand, q, p, ua.float().double(), us.float().double())
        acc.append(r.accepted_len.cpu())
        last = r.out_tokens.gather(1, r.accepted_len[:, None]).squeeze(1)
        pos.append((last.double() / V).cpu())
    acc, pos = torch.cat(acc).double(), torch.cat(pos)
    pd, qd = p[:, :K].double(), q.double()
    ent = -(p.double() * torch.log(p.double().clamp_min(1e-300))).sum(-1)
    tv = 0.5 * (pd - qd).abs().sum(-1)
    return {"mean_accept": acc.mean().item(), "all_accept": (acc == K).double().mean().item(),
            "reject_at0": (acc == 0).double().mean().item(),
            "sampled_id_frac_median": pos.median().item(), "sampled_id_frac_mean": pos.mean().item(),
            "p_entropy_nats": ent.mean().item(), "p_top1": p.double().amax(-1).mean().item(),
            "tv_pq": tv.mean().item()}


def correctness(cand, d, t) -> dict:
    """모든 요청에 대해 고정 uniform 16개로 S1–S4 출력과 FP64 reference의 token 불일치 수."""
    from specsamp import kernels
    from specsamp.inputs import make_uniforms
    from specsamp.reference import reference_chain_sampling
    B, K, V = d.shape
    qf, pf = torch.softmax(d.float(), -1), torch.softmax(t.float(), -1)
    qd, pdd = torch.softmax(d.double(), -1), torch.softmax(t.double(), -1)
    bad = defaultdict(int)
    for s in range(16):
        ua, us = make_uniforms(B, K, seed=100 + s)
        ua, us = ua.float(), us.float()
        ref_p = reference_chain_sampling(cand, qf, pf, ua.double(), us.double())
        ref_l = reference_chain_sampling(cand, qd, pdd, ua.double(), us.double())
        for name, fn in (("s1", kernels.s1_eager), ("s2", kernels.s2_lazy), ("s3", kernels.s3_multiblock)):
            out, n = fn(cand, qf, pf, ua, us)
            bad[name] += ((out != ref_p.out_tokens).any(-1) | (n.long() != ref_p.accepted_len)).sum().item()
        out, n = kernels.s4_logits(cand, d, t, ua, us)
        bad["s4"] += ((out != ref_l.out_tokens).any(-1) | (n.long() != ref_l.accepted_len)).sum().item()
    return {f"mismatch_{k}": v for k, v in bad.items()} | {"checked_requests": 16 * B}


class WarmTimer:
    """bench.percall.Timer와 같되 graph마다 입력 묶음이 다르므로 warm은 같은 graph를 한 번 먼저 실행한 뒤 잰다."""

    def __init__(self):
        from bench.percall import N_CALLS, flush_bytes
        self.flush_bytes = flush_bytes()
        self.flush = torch.empty(self.flush_bytes // 4, dtype=torch.float32, device="cuda")
        self.ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                   for _ in range(N_CALLS)]

    def __call__(self, replays, cold: bool) -> float:
        for i in range(3):
            replays[i % len(replays)]()
        for i, (s, e) in enumerate(self.ev):
            r = replays[i % len(replays)]
            if cold:
                self.flush.zero_()
            else:
                r()
            s.record()
            r()
            e.record()
        torch.cuda.synchronize()
        return float(np.median([s.elapsed_time(e) for s, e in self.ev]))


def subset_args(args, B: int) -> list[tuple]:
    """N_SEEDS개 입력 묶음(요청 B개씩). 전략들이 같은 묶음을 공유한다(호출은 입력을 읽기만 한다).
    전략마다 따로 복사하면 B=64, V=151936에서 묶음 하나가 약 0.7 GB라 24 GB GPU(RTX 3090/4090)를 넘는다."""
    from bench.percall import N_SEEDS
    out = []
    for idx in subsets(args[0].shape[0], B, N_SEEDS):
        idx = idx.to(args[0].device)
        out.append(tuple(a.index_select(0, idx).contiguous() for a in args))
    return out


def graphs_over_subsets(prep, subs: list[tuple]):
    """subs: subset_args()의 결과. 묶음 k는 seed 1000+k (공유 전과 같다)."""
    from bench.graphable import capture
    calls = [prep(*a, seed=1000 + k) for k, a in enumerate(subs)]
    replays, err = capture(calls)
    if replays is None:
        raise RuntimeError(err)
    return replays


def subset_accept(unit: str, args, B: int):
    from bench.percall import N_SEEDS
    from specsamp import kernels
    fn = kernels.s2_lazy if unit == "A" else kernels.s4_logits
    n = []
    for k, idx in enumerate(subsets(args[0].shape[0], B, N_SEEDS)):
        idx = idx.to(args[0].device)
        n.append(fn(*(a.index_select(0, idx) for a in args), seed=1000 + k)[1].float())
    n = torch.cat(n)
    K = args[0].shape[1]
    return n.mean().item(), (n == K).float().mean().item()


def measure_all(tag: str, pairs: list[str]):
    import bench.stages as st
    from bench.graphable import FIXED
    from bench.percall import measure
    from specsamp import kernels
    from specsamp.inputs import make_spec_inputs

    kernels.ext()
    host = socket.gethostname().split(".")[0]
    out_dir = RES / host
    out_dir.mkdir(parents=True, exist_ok=True)
    timer = WarmTimer()
    lines, stats = [], []
    for pair in pairs:
        for K in KS:
            cand, d, t = load_pair(pair, K)
            V = d.shape[-1]
            q, p = torch.softmax(d.float(), -1), torch.softmax(t.float(), -1)
            stats.append({"host": host, "input": pair, "K": K, **input_stats(cand, q, p), **correctness(cand, d, t)})
            print(json.dumps(stats[-1]), flush=True)
            for B in BS:
                cond = {"input": pair, "B": B, "K": K, "V": V}
                args = (cand, q, p)
                subs = subset_args(args, B)
                strat = {n: graphs_over_subsets(FIXED["A"][n], subs) for n in FIXED["A"]}
                lines += measure(timer, cond, strat, "flashinfer", out_dir, tag + "compare", "A",
                                 subset_accept("A", args, B))
                del strat, subs
                torch.cuda.empty_cache()
                args = (cand, d, t)
                subs = subset_args(args, B)
                strat = {n: graphs_over_subsets(FIXED["B"][n], subs) for n in FIXED["B"]}
                lines += measure(timer, cond, strat, "softmax+flashinfer", out_dir, tag + "compare", "B",
                                 subset_accept("B", args, B))
                del strat, subs
                torch.cuda.empty_cache()
            del cand, d, t, q, p
            torch.cuda.empty_cache()
    # 합성 입력의 같은 통계(λ=0.5, percall compare와 같은 생성기)
    for K in KS:
        x = make_spec_inputs(N_REQ, K, st.QWEN_V, lam=0.5, seed=0)
        stats.append({"host": host, "input": "synthetic(lam=0.5)", "K": K, **input_stats(x.cand_ids, x.q, x.p)})
        print(json.dumps(stats[-1]), flush=True)
    st.write_csv(out_dir / f"{tag}compare_summary.csv", lines)
    st.write_csv(out_dir / f"{tag}input_stats.csv", stats)
    print(f"wrote {out_dir}")


# ----------------------------------------------------------------------------- report
RATIOS = [("A", "s2", "flashinfer"), ("A", "s3", "flashinfer"), ("A", "s3", "s2"), ("A", "s1", "s2"),
          ("B", "s4", "softmax+flashinfer")]


def _rows(path: Path):
    return list(csv.DictReader(path.open())) if path.exists() else []


def report(gpus: dict[str, str], tag: str):
    """gpus: {GPU 이름: 합성 percall tag}. 실제 logits 결과는 results/qwen_logits/<host>/<tag>compare_summary.csv."""
    real = defaultdict(dict)  # gpu -> key -> us
    host_gpu = {}
    for path in sorted(RES.glob(f"*/{tag}compare_summary.csv")):
        meta = path.with_name(f"{tag}compare.jsonl")
        gpu = json.loads(meta.open().readline())["gpu"] if meta.exists() else path.parent.name
        name = next((g for g in gpus if g.replace(" ", "").lower() in gpu.replace(" ", "").lower()), gpu)
        host_gpu[path.parent.name] = name
        for r in _rows(path):
            real[name][(r["input"], r["unit"], int(r["B"]), int(r["K"]), r["l2"], r["strategy"])] = \
                float(r["median_ms"]) * 1e3
    synth = defaultdict(dict)
    for g, stag in gpus.items():
        for r in _rows(ROOT / "results" / "percall" / f"{stag}compare_summary.csv"):
            if int(r["V"]) != 151936:
                continue
            synth[g].setdefault(("synthetic", r["unit"], int(r["B"]), int(r["K"]), r["l2"], r["strategy"]),
                                float(r["median_ms"]) * 1e3)
    out = []
    inputs = ["synthetic"] + list(PAIRS)
    print("== 배율 (기준/대상, 1보다 크면 대상이 빠름). V=151936 ==")
    print(f"{'gpu':8s} {'l2':4s} {'K':>2s} {'B':>3s} {'input':10s}" + "".join(f"{f'{d}/{n}':>24s}" for _, n, d in RATIOS))
    for g in gpus:
        data = {**synth[g], **real[g]}
        for l2, K, B in itertools.product(("cold", "warm"), KS, BS):
            for inp in inputs:
                row = {"gpu": g, "l2": l2, "K": K, "B": B, "input": inp}
                for u, n, d in RATIOS:
                    a, b = data.get((inp, u, B, K, l2, n)), data.get((inp, u, B, K, l2, d))
                    row[f"{d}/{n}"] = b / a if a and b else float("nan")
                for u, n in (("A", "flashinfer"), ("A", "s2"), ("A", "s3"), ("B", "softmax+flashinfer"), ("B", "s4")):
                    row[f"{n}_us"] = data.get((inp, u, B, K, l2, n), float("nan"))
                out.append(row)
                print(f"{g:8s} {l2:4s} {K:2d} {B:3d} {inp:10s}" +
                      "".join(f"{row[f'{d}/{n}']:24.2f}" for _, n, d in RATIOS))
    RES.mkdir(parents=True, exist_ok=True)
    with (RES / f"{tag}real_vs_synthetic.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"hosts: {host_gpu}\nwrote {RES / f'{tag}real_vs_synthetic.csv'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["dump", "measure", "report"])
    ap.add_argument("gpus", nargs="*", help="report: GPU=<synthetic percall tag>")
    ap.add_argument("--pairs", default=",".join(PAIRS))
    ap.add_argument("--tag", default="qwen_v1_")
    a = ap.parse_args()
    pairs = a.pairs.split(",")
    if a.mode == "dump":
        for pr in pairs:
            if (DATA / f"{pr}.pt").exists() and not os.environ.get("FORCE_DUMP"):
                print(f"skip {pr} (이미 있음, 다시 만들려면 FORCE_DUMP=1)")
                continue
            dump(pr)
    elif a.mode == "measure":
        measure_all(a.tag, pairs)
    else:
        report(dict(x.split("=", 1) for x in a.gpus), a.tag)


if __name__ == "__main__":
    main()
