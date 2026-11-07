"""Sampler-share map: decoding step 한 번에서 검증 sampler가 차지하는 비율 (proposal 11/12 작업).

step 시간 = K·T_draft(1 token) + T_target(K+1 tokens) + T_softmax + T_sampler 로 합성한다.
- T_target, T_draft: Qwen2.5 HF 모델(bf16, sdpa), 길이 CTX의 KV cache 위에서 forward 1회.
  매 반복 전에 cache를 CTX로 잘라 같은 상태에서 잰다(측정 구간 밖).
- T_softmax: target [B,K+1,V], draft [B,K,V] logits → FP32 확률.
- T_sampler: Qwen 실제 V에서 합성 입력(λ=0.5)으로 FlashInfer / vLLM 이식본 측정.
모든 시간은 profiler 없이 CUDA events로 잰다. HF forward에는 Python 오버헤드가 있어
최적화된 엔진보다 느리므로, 여기서의 sampler 비율은 실제 serving보다 작게 나올 수 있다.

Usage: python -m bench.share_map [--out results/share_map]
"""
from __future__ import annotations

import argparse
import csv
import json
import socket
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, DynamicCache

from bench.harness import run_meta, run_paired, summarize
from specsamp.baselines import SAMPLERS
from specsamp.inputs import make_spec_inputs

ROOT = Path(__file__).resolve().parents[1]
TARGET, DRAFT = "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-0.5B"
BS, KS = [1, 4, 16, 64], [2, 4, 8]
CTX = 512
SESSIONS, ITERS = 5, 10


def load(name):
    m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, attn_implementation="sdpa")
    return m.cuda().eval()


@torch.inference_mode()
def forward_ms(model, B: int, n_new: int, seed: int = 0) -> list[float]:
    """길이 CTX cache 위에서 n_new 토큰 forward의 세션별 median ms."""
    vocab = model.config.vocab_size
    g = torch.Generator(device="cuda").manual_seed(seed)
    prompt = torch.randint(0, vocab, (B, CTX), device="cuda", generator=g)
    cache = DynamicCache()
    model(prompt, past_key_values=cache, use_cache=True)
    new = torch.randint(0, vocab, (B, n_new), device="cuda", generator=g)
    pos = torch.arange(CTX, CTX + n_new, device="cuda").expand(B, -1)

    def reset():
        # transformers 5.x: crop(-n)은 끝에서 n개 토큰을 제거한다.
        extra = cache.get_seq_length() - CTX
        if extra > 0:
            cache.crop(-extra)

    def step():
        reset()
        return model(new, past_key_values=cache, position_ids=pos, use_cache=True).logits

    for _ in range(3):
        step()
    out = []
    for _ in range(SESSIONS):
        times = []
        for _ in range(ITERS):
            reset()
            torch.cuda.synchronize()
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            model(new, past_key_values=cache, position_ids=pos, use_cache=True)
            e.record()
            e.synchronize()
            times.append(s.elapsed_time(e))
        out.append(float(np.median(times)))
    del cache
    torch.cuda.empty_cache()
    return out


def sampler_ms(B: int, K: int, V: int) -> dict[str, float]:
    x = make_spec_inputs(B, K, V, lam=0.5, seed=0)
    g = torch.Generator(device="cuda").manual_seed(0)
    runs = {name: SAMPLERS[name](x.cand_ids, x.q, x.p) for name in ["flashinfer", "vllm"]}
    tgt_logits = torch.randn(B, K + 1, V, device="cuda", dtype=torch.bfloat16)
    drf_logits = torch.randn(B, K, V, device="cuda", dtype=torch.bfloat16)
    strategies = {name: (lambda i, r=r: r(g)) for name, r in runs.items()}
    # vLLM처럼 dtype 인자로 FP32 softmax를 한 번에 계산한다 (별도 cast 없음).
    strategies["softmax"] = lambda i: (tgt_logits.softmax(-1, dtype=torch.float32),
                                       drf_logits.softmax(-1, dtype=torch.float32))
    rows = run_paired(strategies, iters=20, sessions=SESSIONS, warmup=10)
    s = summarize(rows)
    del x, runs, tgt_logits, drf_logits
    torch.cuda.empty_cache()
    return {k: v["median_ms"] for k, v in s.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "share_map")
    args = ap.parse_args()
    out_dir = args.out / socket.gethostname()
    out_dir.mkdir(parents=True, exist_ok=True)

    target, draft = load(TARGET), load(DRAFT)
    V = target.config.vocab_size
    assert V == draft.config.vocab_size, (V, draft.config.vocab_size)

    rows = []
    for B in BS:
        t_draft = float(np.median(forward_ms(draft, B, 1)))
        for K in KS:
            t_target = float(np.median(forward_ms(target, B, K + 1)))
            sm = sampler_ms(B, K, V)
            for sampler in ["flashinfer", "vllm"]:
                step = K * t_draft + t_target + sm["softmax"] + sm[sampler]
                rows.append({"B": B, "K": K, "V": V, "sampler": sampler, "ctx": CTX,
                             "draft_1tok_ms": t_draft, "target_ms": t_target,
                             "softmax_ms": sm["softmax"], "sampler_ms": sm[sampler],
                             "step_ms": step, "sampler_share": sm[sampler] / step,
                             "softmax_plus_sampler_share": (sm["softmax"] + sm[sampler]) / step})
                r = rows[-1]
                print(f"B={B:<3d} K={K} {sampler:10s} draft1={t_draft:6.2f} target={t_target:7.2f} "
                      f"softmax={r['softmax_ms']:6.3f} sampler={r['sampler_ms']:6.3f} ms "
                      f"step={step:7.2f} share={100 * r['sampler_share']:5.2f}% "
                      f"(+softmax {100 * r['softmax_plus_sampler_share']:5.2f}%)", flush=True)

    with (out_dir / "share_map.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out_dir / "meta.json").write_text(json.dumps(
        {**run_meta(), "target": TARGET, "draft": DRAFT, "ctx": CTX, "sessions": SESSIONS,
         "dtype": "bfloat16", "attn": "sdpa"}, indent=2) + "\n")
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
