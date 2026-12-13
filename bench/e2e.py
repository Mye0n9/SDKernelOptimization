"""전체 decoding 시간: 같은 step 전체 CUDA Graph loop에 검증기만 바꿔 끼운다 (Softmax + FlashInfer / vLLM main / logit-fused verification).

  python -m bench.e2e                          # B ∈ {1, 64}, K ∈ {2, 8}, 세션 10회 → results/e2e/<host>/e2e.csv, e2e_summary.csv
  python -m bench.e2e --Bs 1 --Ks 2 --sessions 1 --suffix _smoke
  python -m bench.e2e --pair 0.5b-7b --Bs 1 32 --Ks 2 4   # target 7B → e2e_0.5b-7b.csv

- 요청마다 prompt 처리(prefill)부터 새 토큰 N=128개를 모두 만들 때까지의 wall 시간. batch 안 모든 요청이 N개를
  넘을 때까지 step을 반복한다(step마다 한 번 CPU가 진행 상황을 읽음 — 측정에 포함). 넘친 토큰의 시간도 포함.
- 모델: Qwen2.5-0.5B(draft) → Qwen2.5-1.5B 또는 7B(target), bf16, SDPA. 샘플링 T=1. prompt: ShareGPT 마지막 256토큰.
- 세션 s는 서로 다른 prompt(B개)를 쓰고, 세션 안에서 구성 순서를 무작위로 섞는다. 모든 구성이 같은 prompt를 본다.
- CUDA Graph capture는 측정 밖(서버 시작 시 한 번 하는 준비).
- 요약: 같은 세션의 같은 K, Softmax + FlashInfer 대비 시간 비(x = FI 시간 / 이 구성 시간)의 평균 ± 표준편차, 95% CI.
"""
from __future__ import annotations

import argparse
import random
import time

import numpy as np
import torch

from bench.common import PAIRS, RES, Verifier, host, write
from bench.decoder import StaticDecoder, load_model, load_prompts, max_len_for

LABEL = {"softmax+flashinfer": "FI", "vllm-main": "vLLM", "logit-fused": "logit-fused"}
ACC_EST = {2: 1.3, 3: 1.7, 4: 2.0, 6: 2.5, 8: 2.8}  # 평균 수락 길이 대략값(StaticCache 크기 산정용)


@torch.inference_mode()
def run(Bs=(1, 64), Ks=(2, 8), sessions=10, N=128, suffix="", pair="0.5b-1.5b"):
    from transformers import AutoTokenizer
    dname, tname = PAIRS[pair]
    tok = AutoTokenizer.from_pretrained(tname)
    draft, target = load_model(dname), load_model(tname)
    V = min(draft.config.vocab_size, target.config.vocab_size)
    prompts_all = load_prompts(tok, max(Bs) * sessions + max(Bs)).cuda()
    L = prompts_all.shape[1]
    rng = random.Random(0)
    rows = []

    def cap_steps(K):  # batch 안 가장 느린 요청 기준 여유
        return int(np.ceil(N / ((ACC_EST.get(K, 1.0) + 1) * 0.45))) + 4

    def generate(dec, key, prompt, seed):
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
            if slot + dec.K + 1 > dec.M:  # StaticCache가 모자람 → incomplete로 표시
                break
        torch.cuda.synchronize()
        return time.perf_counter() - t0, t1 - t0, steps, done

    for B in Bs:
        cfgs = [(f"graph-K{K}-{LABEL[v]}", K, v) for K in Ks for v in LABEL]
        verifiers = {(v, K): Verifier(v, B, K) for _, K, v in cfgs}
        decs, pool = {}, None
        for _, K, v in cfgs:  # K마다 decoder(=cache) 하나, 검증기마다 graph 하나. 같은 메모리 pool을 쓴다
            if K not in decs:
                decs[K] = StaticDecoder(draft, target, V, K, B, max_len_for(K, cap_steps(K)), verifiers[(v, K)])
            d = decs[K]
            d.verify = verifiers[(v, K)]
            g = d.capture(prompts_all[:B], seed=0, key=v, pool=pool)
            pool = pool if pool is not None else g.pool()
        print(f"B={B}: graph 준비 끝, StaticCache M = " + ", ".join(f"K{k}:{d.M}" for k, d in decs.items()), flush=True)

        def one(label, K, v, prompt, seed):
            d = decs[K]
            d.verify = verifiers[(v, K)]
            return generate(d, v, prompt, seed)

        for c in cfgs:  # warmup (기록 안 함)
            one(*c, prompts_all[-B:], 0)
        for sess in range(sessions):
            prompt = prompts_all[sess * B:(sess + 1) * B]
            order = cfgs[:]
            rng.shuffle(order)
            for label, K, v in order:
                wall, pre, steps, done = one(label, K, v, prompt, 1000 * sess + B)
                rows.append({"pair": pair, "B": B, "label": label, "K": K, "verifier": v, "session": sess, "new_tokens": N,
                             "wall_s": wall, "prefill_s": pre, "steps": steps, "complete": done,
                             "tokens_per_s": B * N / wall, "host": host(), "gpu": torch.cuda.get_device_name(0)})
                print(f"B={B:<3d} s{sess} {label:14s} wall={wall:7.3f}s prefill={pre * 1e3:7.1f}ms steps={steps:4d} "
                      f"tok/s={B * N / wall:9.1f} {'' if done else 'INCOMPLETE'}", flush=True)
        for d in decs.values():
            d.graphs = {}
        decs.clear()
        pool = None
        torch.cuda.empty_cache()
    out = RES / "e2e" / host()
    name = "e2e" + ("" if pair == "0.5b-1.5b" else f"_{pair}") + suffix
    write(out / f"{name}.csv", rows)
    write(out / f"{name}_summary.csv", summarize(rows))


def summarize(rows):
    """같은 세션·같은 K의 FI 대비 배율 x = FI 시간 / 이 구성 시간. t 분포 95% CI."""
    from scipy import stats
    summ = []
    for B in sorted({r["B"] for r in rows}):
        for lab in dict.fromkeys(r["label"] for r in rows if r["B"] == B):
            rs = [r for r in rows if r["B"] == B and r["label"] == lab]
            base = lab.rsplit("-", 1)[0] + "-FI"
            fi = {r["session"]: r["wall_s"] for r in rows if r["B"] == B and r["label"] == base}
            xs = np.array([fi[r["session"]] / r["wall_s"] for r in rs if r["session"] in fi])
            ws = np.array([r["wall_s"] for r in rs])
            n = len(xs)
            sd = float(np.std(xs, ddof=1)) if n > 1 else float("nan")
            half = float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)) if n > 1 else float("nan")
            summ.append({"B": B, "label": lab, "sessions": len(rs), "wall_mean_s": float(ws.mean()),
                         "wall_std_s": float(np.std(ws, ddof=1)) if len(ws) > 1 else float("nan"),
                         "x_vs_fi_mean": float(xs.mean()), "x_vs_fi_std": sd,
                         "x_vs_fi_ci95_lo": float(xs.mean()) - half, "x_vs_fi_ci95_hi": float(xs.mean()) + half,
                         "faster_than_fi": int((xs > 1).sum()), "steps_median": float(np.median([r["steps"] for r in rs])),
                         "all_complete": all(r["complete"] for r in rs)})
            r = summ[-1]
            print(f"SUMMARY B={B:<3d} {lab:14s} n={r['sessions']} wall={r['wall_mean_s']:.3f}±{r['wall_std_s']:.3f}s "
                  f"x{r['x_vs_fi_mean']:.3f} vs FI [95% CI {r['x_vs_fi_ci95_lo']:.3f}, {r['x_vs_fi_ci95_hi']:.3f}] "
                  f"faster in {r['faster_than_fi']}/{n}", flush=True)
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Bs", type=int, nargs="+", default=[1, 64])
    ap.add_argument("--Ks", type=int, nargs="+", default=[2, 8])
    ap.add_argument("--sessions", type=int, default=10)
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--suffix", default="")
    ap.add_argument("--pair", default="0.5b-1.5b", choices=list(PAIRS))
    a = ap.parse_args()
    run(tuple(a.Bs), tuple(a.Ks), a.sessions, a.tokens, a.suffix, a.pair)


if __name__ == "__main__":
    main()
