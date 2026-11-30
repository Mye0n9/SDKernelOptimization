"""speculative decoding step 전체를 CUDA Graph 하나로 실행한다 (forward 최적화 ③).

bench.decode_e2e의 loop(HF transformers, DynamicCache, eager 실행)는 step 하나에 kernel 약 11,000개를 CPU가
하나씩 launch해 GPU가 대부분 쉰다(B=1에서 wall 약 235 ms 중 GPU 45 ms, bench/forward_profile.py).
여기서는 step(draft K회 → target 1회 → 검증 → 갱신)의 구조가 K로 고정된다는 점을 이용해 step 전체를 graph로 잡는다.

graph가 되려면
- 모양 고정: HF StaticCache(최대 길이 미리 할당, 쓰기 위치는 GPU 텐서 cumulative_length). step마다 두 cache 모두
  K+1칸씩 늘어난다(draft [pend, cur, d1..d_{K-1}], target [cur, d1..dK]) → 쓰기 위치가 모든 요청에 같다.
  거부된 칸은 지우지 않고 유효 mask [B, M]에서 0으로 둔다(decode_e2e와 같은 방식).
- mask: 4D mask [B,1,q,M]를 우리가 만들어 {"full_attention": mask}로 넘긴다 → HF mask 생성 코드(CPU 분기)를 건너뜀.
- CPU 동기화 없음: 수락 길이·다음 입력·mask·위치 갱신을 모두 GPU 텐서 in-place 연산으로.
- 난수: 기본 CUDA generator(graph replay마다 Philox offset이 자동 전진).
  draft 샘플링 = Gumbel-max(argmax(logit − log E), E~Exp(1)) — 분포는 multinomial과 같다.
  우리 커널은 외부 uniform(u_accept, u_sample)을 graph 안에서 torch.rand로 만든다.
  FlashInfer는 seed/offset을 GPU 텐서로 받고 offset을 step마다 B·(K+1)씩 늘린다(generator 경로와 같은 증가량).

방식(mode) 세 가지를 같은 job에서 잰다:
  dynamic: decode_e2e.Decoder(기존, DynamicCache) + 같은 Gumbel 샘플러·같은 검증 함수
  static : 이 파일의 StaticDecoder를 graph 없이 실행(StaticCache 효과만)
  graph  : StaticDecoder.step을 CUDA Graph로 capture해 replay
한계: StaticCache는 attention이 항상 최대 길이 M칸을 읽는다(유효하지 않은 칸은 mask로 가림).

Usage:
  python -m bench.decode_graph check [--fp32] [--attn sdpa]        # static·graph loop 정확성
  python -m bench.decode_graph measure --tag graph_v1_ [--pair 0.5b-1.5b] [--B 1 4 16 64] [--K 4 8]
  python -m bench.decode_graph report --tag graph_v1_
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import random
import socket
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from bench import decode_e2e as E

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "decode_graph"
MODES = ["dynamic", "static", "graph"]
STRATEGIES = ["softmax+flashinfer", "softmax+s3", "s4"]
BASE_STRATEGY, BASE_MODE = "softmax+flashinfer", "dynamic"
SESSIONS = 5
WARMUP_STEPS = 4
CAPTURE_WARMUP = 3


# ----------------------------------------------------------------------------- 샘플링·검증 (graph-safe)
def gumbel_sample(lg: torch.Tensor) -> torch.Tensor:
    """lg [B,V] → 토큰 [B]. argmax(l − log E), E~Exp(1) ⇔ softmax(l)에서 sampling."""
    e = torch.empty(lg.shape, dtype=torch.float32, device=lg.device).exponential_()
    return (lg.float() - e.clamp_min_(1e-30).log()).argmax(-1)


class Verify:
    """(cand [B,K], d_logits [B,K,V], t_logits [B,K+1,V]) → out [B,K+1] (-1 = 미사용). 난수는 graph-safe."""

    def __init__(self, name: str, B: int, K: int, seed: int = 0):
        self.name, self.B, self.K = name, B, K
        self.fi_seed = torch.tensor([seed], dtype=torch.int64, device="cuda")
        self.fi_off = torch.zeros(1, dtype=torch.int64, device="cuda")

    def reset(self, seed: int):
        self.fi_seed.fill_(seed)
        self.fi_off.zero_()

    def __call__(self, cand, d, t):
        from specsamp import kernels
        B, K = cand.shape
        n = self.name
        if n == "softmax+flashinfer":
            import flashinfer
            out = flashinfer.sampling.chain_speculative_sampling(
                torch.softmax(d.float(), -1), cand.int(), torch.softmax(t.float(), -1),
                seed=self.fi_seed, offset=self.fi_off)[0]
            self.fi_off.add_(B * (K + 1))
            return out
        ua = torch.rand(B, K, device=cand.device)
        us = torch.rand(B, device=cand.device)
        if n == "s4":
            return kernels.s4_logits(cand, d, t, ua, us)[0]
        if n.startswith("softmax+s"):
            fn = {"s1": kernels.s1_eager, "s2": kernels.s2_lazy, "s3": kernels.s3_multiblock}[n.split("+")[1]]
            return fn(cand, torch.softmax(d.float(), -1), torch.softmax(t.float(), -1), ua, us)[0]
        raise ValueError(n)


# ----------------------------------------------------------------------------- static decoder
class StaticDecoder:
    """모든 상태를 고정 주소 텐서에 두고 in-place로만 갱신한다 → step()을 그대로 graph로 capture할 수 있다."""

    def __init__(self, draft, target, V: int, K: int, B: int, max_len: int, verify: Verify, attn: str,
                 record: bool = False):
        from transformers import StaticCache
        self.draft, self.target, self.V, self.K, self.B, self.M = draft, target, V, K, B, max_len
        self.verify, self.attn = verify, attn
        dev = "cuda"
        self.dc = StaticCache(config=draft.config, max_cache_len=max_len)
        self.tc = StaticCache(config=target.config, max_cache_len=max_len)
        L = torch.long
        self.cur = torch.zeros(B, dtype=L, device=dev)
        self.P = torch.zeros(B, dtype=L, device=dev)          # cur의 RoPE 위치
        self.pend = torch.zeros(B, dtype=L, device=dev)       # 전부 수락 시 draft cache에 없는 d_K
        self.pend_ok = torch.zeros(B, dtype=torch.bool, device=dev)
        self.slot = torch.zeros((), dtype=L, device=dev)      # 두 cache의 다음 쓰기 칸 (모든 요청 공통)
        self.vd = torch.zeros(B, max_len, dtype=torch.bool, device=dev)   # draft cache 칸 유효 여부
        self.vt = torch.zeros(B, max_len, dtype=torch.bool, device=dev)   # target cache 칸 유효 여부
        self.d_logits = torch.empty(B, K, V, dtype=draft.dtype, device=dev)
        self.cand = torch.zeros(B, K, dtype=L, device=dev)
        self.n = torch.zeros(B, dtype=L, device=dev)
        self.tok_sum = torch.zeros((), dtype=L, device=dev)  # 확정 토큰 수 누적(측정용)
        self.acc_sum = torch.zeros((), dtype=L, device=dev)
        self.jj = torch.arange(max_len, device=dev)
        self.ar = torch.arange(K + 1, device=dev)
        self.mask_dtype = draft.dtype
        self.record = record
        if record:  # check: 마지막 step의 target 입력, 수락 길이, 첫 위치 logits
            self.r_tinp = torch.zeros(B, K + 1, dtype=L, device=dev)
            self.r_tl0 = torch.zeros(B, V, dtype=torch.float32, device=dev)
            self.r_dl0 = torch.zeros(B, V, dtype=torch.float32, device=dev)
        self.graph = None

    # -- mask: 칸 j가 유효하고 j ≤ 질의 칸이면 볼 수 있다
    def _mask(self, valid, q0, q: int):
        qpos = q0 + self.ar[:q] if q <= self.K + 1 else q0 + torch.arange(q, device=valid.device)
        m = valid[:, None, None, :] & (self.jj[None, :] <= qpos[:, None])[None, None]
        if self.attn == "sdpa":
            return {"full_attention": m}
        z = torch.zeros((), dtype=self.mask_dtype, device=m.device)
        return {"full_attention": torch.where(m, z, torch.finfo(self.mask_dtype).min)}  # eager: 더하는 mask

    def _set(self, valid, q0, vals):
        q = vals.shape[1]
        valid.scatter_(1, (q0 + self.ar[:q])[None].expand(self.B, q), vals)

    @torch.inference_mode()
    def prefill(self, prompt: torch.Tensor, seed: int):
        B, L = prompt.shape
        for c in (self.dc, self.tc):
            for layer in c.layers:
                if getattr(layer, "is_initialized", False):
                    layer.cumulative_length.zero_()
        self.vd.zero_()
        self.vt.zero_()
        self.vd[:, :L - 1] = True
        self.vt[:, :L - 1] = True
        ctx = prompt[:, :-1]
        pos = torch.arange(L - 1, device=prompt.device)[None].expand(B, -1)
        zero = torch.zeros((), dtype=torch.long, device=prompt.device)
        for model, cache, valid in ((self.draft, self.dc, self.vd), (self.target, self.tc, self.vt)):
            model(ctx, attention_mask=self._mask(valid, zero, L - 1), position_ids=pos, past_key_values=cache,
                  use_cache=True, logits_to_keep=1)
        self.cur.copy_(prompt[:, -1])
        self.P.fill_(L - 1)
        self.pend.zero_()
        self.pend_ok.zero_()
        self.slot.fill_(L - 1)
        self.tok_sum.zero_()
        self.acc_sum.zero_()
        torch.cuda.manual_seed(seed)
        self.verify.reset(seed)

    @torch.inference_mode()
    def step(self):
        B, K, V = self.B, self.K, self.V
        s0 = self.slot.clone()
        # ---- draft: 첫 forward [pend, cur] 2토큰, 이후 1토큰씩 K−1회
        self._set(self.vd, s0, torch.stack([self.pend_ok, torch.ones_like(self.pend_ok)], 1))
        inp = torch.stack([self.pend, self.cur], 1)
        pos = torch.stack([(self.P - 1).clamp_min(0), self.P], 1)
        q0, q = s0, 2
        for k in range(K):
            lg = self.draft(inp, attention_mask=self._mask(self.vd, q0, q), position_ids=pos,
                            past_key_values=self.dc, use_cache=True, logits_to_keep=1).logits[:, -1, :V]
            self.d_logits[:, k].copy_(lg)
            tok = gumbel_sample(lg)
            self.cand[:, k].copy_(tok)
            if k < K - 1:
                q0, q = s0 + 2 + k, 1
                self.vd.scatter_(1, q0.expand(B)[:, None], True)
                inp, pos = tok[:, None], (self.P + k + 1)[:, None]
        # ---- target: [cur, d1..dK]
        self._set(self.vt, s0, torch.ones(B, K + 1, dtype=torch.bool, device=self.vt.device))
        t_inp = torch.cat([self.cur[:, None], self.cand], 1)
        t_logits = self.target(t_inp, attention_mask=self._mask(self.vt, s0, K + 1), position_ids=self.P[:, None] + self.ar[None],
                               past_key_values=self.tc, use_cache=True).logits
        if t_logits.shape[-1] != V:
            t_logits = t_logits[..., :V].contiguous()
        # ---- verify
        out = self.verify(self.cand, self.d_logits, t_logits)
        # ---- update (모두 in-place)
        n = (out >= 0).sum(-1) - 1
        y = out.gather(1, n[:, None])[:, 0].long()
        keep = self.ar[None] <= n[:, None]
        self._set(self.vt, s0, keep)
        self._set(self.vd, s0, torch.cat([self.pend_ok[:, None], keep[:, :K]], 1))  # [pend, cur, d1..d_{K-1}]
        full = n == K
        self.pend.copy_(torch.where(full, self.cand[:, -1], torch.zeros_like(self.pend)))
        self.pend_ok.copy_(full)
        if self.record:
            self.r_tinp.copy_(t_inp)
            self.r_tl0.copy_(t_logits[:, 0].float())
            self.r_dl0.copy_(self.d_logits[:, 0].float())
        self.n.copy_(n)
        self.tok_sum.add_((n + 1).sum())
        self.acc_sum.add_(n.sum())
        self.P.add_(n + 1)
        self.cur.copy_(y)
        self.slot.add_(K + 1)

    def capture(self, prompt, seed):
        """warmup(별도 stream) 후 step 하나를 graph로 잡는다. 이후 prefill로 상태만 다시 채우면 같은 graph를 재사용."""
        self.prefill(prompt, seed)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(CAPTURE_WARMUP):
                self.step()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self.step()
        torch.cuda.synchronize()
        self.graph = g

    def run(self, use_graph: bool = True):
        if use_graph and self.graph is not None:
            self.graph.replay()
        else:
            self.step()


def max_len_for(K: int, steps: int) -> int:
    """StaticCache 최대 길이. attention mask 마지막 차원이 정렬돼 있어야 memory-efficient SDPA가 padding 복사를 안 하므로 64의 배수."""
    n = E.PROMPT_LEN + (max(WARMUP_STEPS, CAPTURE_WARMUP) + steps + 2) * (K + 1)
    return (n + 63) // 64 * 64


# ----------------------------------------------------------------------------- 실행 한 번
def timed(run, steps):
    for _ in range(WARMUP_STEPS):
        run()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t0 = time.perf_counter()
    e0.record()
    for _ in range(steps):
        run()
    e1.record()
    torch.cuda.synchronize()
    return time.perf_counter() - t0, e0.elapsed_time(e1)


def run_dynamic(draft, target, V, K, prompt, verify: Verify, steps, seed):
    dec = E.Decoder(draft, target, V, K)
    dec.sampler = gumbel_sample
    dec.prefill(prompt)
    torch.cuda.manual_seed(seed)
    verify.reset(seed)
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
    ns = []
    fn = lambda: ns.append(dec.step(lambda c, d, t, g: verify(c, d, t), None, None, ev))  # noqa: E731
    wall, gpu = timed(fn, steps)
    n = torch.stack(ns[WARMUP_STEPS:]).float()
    return wall, gpu, int((n + 1).sum()), float(n.mean())


def run_static(dec: StaticDecoder, prompt, steps, seed, use_graph: bool):
    """static(graph 없이 step 직접 실행)과 graph(replay)는 같은 decoder·같은 cache를 쓴다."""
    dec.prefill(prompt, seed)
    for _ in range(WARMUP_STEPS):
        dec.run(use_graph)
    torch.cuda.synchronize()
    dec.tok_sum.zero_()
    dec.acc_sum.zero_()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t0 = time.perf_counter()
    e0.record()
    for _ in range(steps):
        dec.run(use_graph)
    e1.record()
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    return wall, e0.elapsed_time(e1), int(dec.tok_sum), float(dec.acc_sum) / (steps * dec.B)


# ----------------------------------------------------------------------------- check
@torch.inference_mode()
def check(pair: str, B: int, K: int, steps: int, fp32: bool, attn: str):
    """static·graph loop의 logits = cache 없이 확정 sequence 전체를 forward한 logits (decode_e2e.check와 같은 기준)."""
    from transformers import AutoTokenizer
    dname, tname = E.PAIRS[pair]
    tok = AutoTokenizer.from_pretrained(tname)
    dt = torch.float32 if fp32 else torch.bfloat16
    draft, target = E.load_model(dname, dt, attn), E.load_model(tname, dt, attn)
    V = min(draft.config.vocab_size, target.config.vocab_size)
    prompt = E.load_prompts(tok, B).cuda()
    worst = 0.0
    for mode in ("static", "graph"):
        dec = StaticDecoder(draft, target, V, K, B, max_len_for(K, steps), Verify("softmax+flashinfer", B, K), attn,
                            record=True)
        if mode == "graph":
            dec.capture(prompt, seed=0)
        dec.prefill(prompt, seed=0)
        use_graph = mode == "graph"
        seqs = [prompt[b, :-1].tolist() for b in range(B)]
        full_acc = 0
        for i in range(steps):
            dec.run(use_graph)
            torch.cuda.synchronize()
            tinp, n = dec.r_tinp.cpu(), dec.n.cpu()
            full_acc += int((n == K).sum())
            if i == steps - 1:
                tl0, dl0 = dec.r_tl0.cpu(), dec.r_dl0.cpu()
                for b in range(B):
                    full = torch.tensor([seqs[b] + [int(tinp[b, 0])]], device="cuda")
                    for name, model, got in (("target", target, tl0[b]), ("draft", draft, dl0[b])):
                        ref = model(full).logits[0, -1, :V].float().cpu()
                        pr, pg = torch.log_softmax(ref, -1), torch.log_softmax(got, -1)
                        kl = float((pr.exp() * (pr - pg)).sum())
                        worst = max(worst, kl)
                        print(f"{mode:6s} row {b} {name:6s} len={full.shape[1]} KL={kl:.2e} "
                              f"max|dlogit|={float((ref - got).abs().max()):.3f} argmax_same={int(ref.argmax()) == int(got.argmax())}")
            for b in range(B):
                seqs[b] += tinp[b, :int(n[b]) + 1].tolist()
        print(f"{mode}: steps={steps} full-accept={full_acc} mean_accept={float(dec.acc_sum) / (steps * B):.2f}")
        del dec
        torch.cuda.empty_cache()
    print(f"attn={attn} dtype={dt} worst KL={worst:.2e} (fp32 기준 1e-6 미만이면 정상)")


# ----------------------------------------------------------------------------- measure
def measure(tag, pairs, Bs, Ks, steps, strategies, modes, attn):
    from bench.harness import run_meta
    from transformers import AutoTokenizer
    host = socket.gethostname().split(".")[0]
    out_dir = RES / host
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{tag}runs.jsonl"
    (out_dir / f"{tag}meta.json").write_text(json.dumps({
        **run_meta(), "prompt_len": E.PROMPT_LEN, "sessions": SESSIONS, "steps": steps, "warmup_steps": WARMUP_STEPS,
        "strategies": strategies, "modes": modes, "attn": attn, "draft_sampler": "gumbel-max"}, indent=2) + "\n")
    rng = random.Random(0)
    gpu_name = torch.cuda.get_device_name(0)
    with path.open("a") as f:
        for pair in pairs:
            dname, tname = E.PAIRS[pair]
            tok = AutoTokenizer.from_pretrained(tname)
            draft, target = E.load_model(dname, attn=attn), E.load_model(tname, attn=attn)
            V = min(draft.config.vocab_size, target.config.vocab_size)
            prompts_all = E.load_prompts(tok, max(Bs) * SESSIONS).cuda()
            for K, B in itertools.product(Ks, Bs):
                for s in strategies:
                    dec = None
                    try:
                        verify = Verify(s, B, K)
                        # static과 graph는 decoder 하나(StaticCache 한 벌)를 같이 쓴다: 7B·B=64에서 cache 두 벌이면 OOM(11/27)
                        if "static" in modes or "graph" in modes:
                            dec = StaticDecoder(draft, target, V, K, B, max_len_for(K, steps), verify, attn)
                            if "graph" in modes:
                                dec.capture(prompts_all[:B], seed=0)
                        for sess in range(SESSIONS):
                            prompt = prompts_all[sess * B:(sess + 1) * B]
                            order = modes[:]
                            rng.shuffle(order)
                            for m in order:
                                seed = 1000 * sess + B
                                if m == "dynamic":
                                    wall, gpu, ntok, acc = run_dynamic(draft, target, V, K, prompt, verify, steps, seed)
                                else:
                                    wall, gpu, ntok, acc = run_static(dec, prompt, steps, seed, use_graph=(m == "graph"))
                                row = {"host": host, "gpu": gpu_name, "pair": pair, "attn": attn, "B": B, "K": K,
                                       "strategy": s, "mode": m, "session": sess, "steps": steps, "wall_s": wall,
                                       "gpu_ms": gpu, "tokens": ntok, "mean_accept": acc}
                                f.write(json.dumps(row) + "\n")
                                f.flush()
                                print(f"{pair} K={K} B={B:<3d} {s:20s} {m:7s} s{sess} step={wall / steps * 1e3:8.2f} ms "
                                      f"gpu={gpu / steps:7.2f} ms tok/s={ntok / wall:9.1f} acc={acc:.2f}", flush=True)
                    except torch.OutOfMemoryError as e:
                        print(f"OOM {pair} K={K} B={B} {s}: {str(e)[:120]}", flush=True)
                        f.write(json.dumps({"host": host, "gpu": gpu_name, "pair": pair, "attn": attn, "B": B, "K": K,
                                            "strategy": s, "oom": True}) + "\n")
                    finally:
                        if dec is not None:
                            dec.graph = None
                        dec = None
                        torch.cuda.empty_cache()
            del draft, target
            torch.cuda.empty_cache()
    print(f"wrote {path}")


# ----------------------------------------------------------------------------- report
def report(tag):
    """step 시간(wall), 수락 길이를 같이 쓴 tokens/s(tps_eq), dynamic 대비 배율, 같은 mode 안 S4 배율.

    event_ms는 CUDA event 구간(첫 step 시작 ~ 마지막 step 끝)이라 GPU가 쉬는 시간도 포함한다(≈ wall). GPU kernel 시간은
    bench/forward_profile.py로 따로 본다.
    """
    rows = []
    for p in sorted(RES.glob(f"*/{tag}runs.jsonl")):
        rows += [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    oom = [r for r in rows if r.get("oom")]
    rows = [r for r in rows if not r.get("oom")]
    if not rows:
        raise SystemExit(f"결과 없음: results/decode_graph/*/{tag}runs.jsonl")
    g = defaultdict(list)
    pooled = defaultdict(list)
    for r in rows:
        k = (r["gpu"], r["pair"], r["attn"], r["K"], r["B"])
        g[k + (r["strategy"], r["mode"])].append(r)
        pooled[k].append(r["mean_accept"])
    step = {k: float(np.median([r["wall_s"] / r["steps"] * 1e3 for r in rs])) for k, rs in g.items()}
    gpu = {k: float(np.median([r["gpu_ms"] / r["steps"] for r in rs])) for k, rs in g.items()}
    out = []
    for k, rs in sorted(g.items()):
        base5 = k[:5]
        acc = float(np.mean(pooled[base5]))
        B = k[4]
        dyn = step.get(base5 + (k[5], "dynamic"), float("nan"))
        same_mode_base = step.get(base5 + (BASE_STRATEGY, k[6]), float("nan"))
        out.append({"gpu": k[0], "pair": k[1], "attn": k[2], "K": k[3], "B": B, "strategy": k[5], "mode": k[6],
                    "sessions": len(rs), "step_ms": step[k], "event_ms": gpu[k],
                    "mean_accept_pooled": acc, "tps_eq": B * (acc + 1) / step[k] * 1e3,
                    "x_vs_dynamic": dyn / step[k], "x_vs_softmax_fi_same_mode": same_mode_base / step[k],
                    "x_vs_dynamic_softmax_fi": step.get(base5 + (BASE_STRATEGY, BASE_MODE), float("nan")) / step[k]})
    dst = RES / f"{tag}summary.csv"
    with dst.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(f"{r['pair']:9s} K={r['K']} B={r['B']:<3d} {r['strategy']:20s} {r['mode']:7s} step={r['step_ms']:8.2f} ms "
              f"tok/s={r['tps_eq']:8.1f} "
              f"x_dyn={r['x_vs_dynamic']:5.2f} S4/FI(same mode)={r['x_vs_softmax_fi_same_mode']:5.3f}")
    for r in oom:
        print(f"OOM: {r['pair']} K={r['K']} B={r['B']} {r['strategy']}")
    print(f"wrote {dst}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["measure", "report", "check"])
    ap.add_argument("--tag", default="graph_v1_")
    ap.add_argument("--pair", nargs="+", default=["0.5b-1.5b"], choices=list(E.PAIRS))
    ap.add_argument("--B", nargs="+", type=int, default=[1, 4, 16, 64])
    ap.add_argument("--K", nargs="+", type=int, default=[4, 8])
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--strategies", nargs="+", default=STRATEGIES)
    ap.add_argument("--modes", nargs="+", default=MODES, choices=MODES)
    ap.add_argument("--attn", default="sdpa", choices=["sdpa", "eager"])
    ap.add_argument("--fp32", action="store_true")
    a = ap.parse_args()
    if a.mode == "measure":
        measure(a.tag, a.pair, a.B, a.K, a.steps, a.strategies, a.modes, a.attn)
    elif a.mode == "check":
        check(a.pair[0], a.B[0], a.K[0], a.steps, a.fp32, a.attn)
    else:
        report(a.tag)


if __name__ == "__main__":
    main()
