"""실제 speculative decoding loop에서 검증 단계만 바꿔 step 시간·tokens/s를 잰다 (PROGRESS §6 "Qwen decoding loop step 시간").

bench.share_map은 forward와 sampler를 따로 재서 더한 추정이다. 여기서는 실제로 생성한다.
step 하나 = draft K회 forward(+T=1 sampling) → target forward 1회(K+1 토큰) → 검증 → KV cache·mask 갱신.
검증 단계(logits → tokens)만 전략마다 다르고 나머지 코드는 같다.

- 모델: HF transformers, bf16, sdpa, DynamicCache, eager 실행(CUDA Graph 없음). 엔진(vLLM 등)보다 forward가 느려
  검증 비중은 실제 serving보다 작게 나온다(상한이 아니라 하한 쪽).
- 배치: 요청마다 수락 길이가 달라도 정확하게 처리한다. cache는 slot을 K+1개씩 늘리고, 거부된 slot은 2D attention mask로 가린다.
  RoPE 위치는 요청별 position_ids. 전부 수락하면 draft cache에 d_K가 없으므로 다음 step 첫 draft forward에 [d_K, cur] 2토큰을 넣는다
  (수락이 덜 되면 첫 칸은 mask로 가린 빈 칸).
- 프롬프트: ShareGPT 첫 발화 중 토큰 PROMPT_LEN개 이상인 것의 마지막 PROMPT_LEN 토큰(padding 없이 같은 길이). EOS에서 멈추지 않는다.
- 시간: step마다 단계별 CUDA event(draft / target / verify / update)와 전체 wall time(시작·끝 synchronize).
  prefill은 측정 밖. 세션 SESSIONS회, 세션 안 전략 순서 무작위, 같은 세션의 전략들은 같은 프롬프트·같은 draft seed.
- 검증 전략(같은 logits에서 시작):
    softmax+flashinfer, softmax+vllm : FP32 softmax 후 기존 구현 (bench.overhead의 단위 B와 같음)
    softmax+s3                       : FP32 softmax 후 Split-Lazy
    s4                               : Logits-Fused (softmax 없음)
  검증 구간에는 prepare(입력 변환)까지 포함한다. 실제 loop에서는 매 step 필요하다.

Usage:
  python -m bench.decode_e2e measure --tag e2e_v1_ [--pair 0.5b-1.5b] [--B 1 4 16 64] [--K 4 8] [--steps 32]
                                    [--attn eager sdpa flash_attention_2]   (HF attention 구현 비교)
  python -m bench.decode_e2e report --tag e2e_v1_
  python -m bench.decode_e2e check --B 4 --K 4 --steps 12   (loop 정확성: cache 없는 전체 forward와 logits 비교)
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

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "decode_e2e"
PAIRS = {"0.5b-1.5b": ("Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B"),
         "0.5b-7b": ("Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-7B"),
         "1.5b-7b": ("Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-7B")}
STRATEGIES = ["softmax+flashinfer", "softmax+vllm", "softmax+s3", "s4"]
BASE = "softmax+flashinfer"
PROMPT_LEN = 256
SESSIONS = 5
WARMUP_STEPS = 4
PROFILE_STEPS = 4
PHASES = ("draft", "target", "verify", "update")


# ----------------------------------------------------------------------------- 검증 전략
def make_verify(name: str):
    """(cand [B,K] int64, d_logits [B,K,V] bf16, t_logits [B,K+1,V] bf16, generator) -> out [B,K+1] (-1 = 미사용)."""
    from specsamp.baselines import LOGIT_SAMPLERS, SAMPLERS
    if name in LOGIT_SAMPLERS:
        prep = LOGIT_SAMPLERS[name]
        return lambda cand, d, t, g: prep(cand, d, t)(g)
    if name.startswith("softmax+"):
        prep = SAMPLERS[name.split("+", 1)[1]]

        def run(cand, d, t, g):
            q, p = torch.softmax(d.float(), -1), torch.softmax(t.float(), -1)
            return prep(cand, q, p)(g)
        return run
    raise ValueError(name)


# ----------------------------------------------------------------------------- 입력
def load_prompts(tok, n: int) -> torch.Tensor:
    from bench.spec_workloads import prompts
    out = []
    for text in prompts("sharegpt", 20000):
        ids = tok(text).input_ids
        if len(ids) >= PROMPT_LEN:
            out.append(ids[-PROMPT_LEN:])
        if len(out) == n:
            return torch.tensor(out, dtype=torch.long)
    raise RuntimeError(f"ShareGPT에서 {PROMPT_LEN} 토큰 이상 프롬프트가 {n}개보다 적음 ({len(out)})")


# ----------------------------------------------------------------------------- decoding loop
class Decoder:
    def __init__(self, draft, target, V: int, K: int):
        self.draft, self.target, self.V, self.K = draft, target, V, K
        self.record = None
        self.sampler = None  # None: torch.multinomial. 함수(lg [B,V]) -> tok [B]로 바꿀 수 있음
        self.prof = False   # True면 단계마다 record_function 범위를 연다(GPU kernel 시간 귀속용)
        self._rf = None

    def _mark(self, ev, j):
        ev[j].record()
        if not self.prof:
            return
        if self._rf is not None:
            self._rf.__exit__(None, None, None)
            self._rf = None
        if j < len(PHASES):
            self._rf = torch.profiler.record_function(f"phase:{PHASES[j]}")
            self._rf.__enter__()

    @torch.inference_mode()
    def prefill(self, prompt: torch.Tensor):
        from transformers import DynamicCache
        B, L = prompt.shape
        dev = prompt.device
        self.B = B
        self.dc, self.tc = DynamicCache(), DynamicCache()
        ctx = prompt[:, :-1]
        ones = torch.ones_like(ctx)
        self.draft(ctx, attention_mask=ones, past_key_values=self.dc, use_cache=True, logits_to_keep=1)
        self.target(ctx, attention_mask=ones, past_key_values=self.tc, use_cache=True, logits_to_keep=1)
        self.d_mask, self.t_mask = ones.clone(), ones.clone()
        self.cur = prompt[:, -1].clone()                      # 마지막 확정 토큰 (아직 cache에 없음)
        self.P = torch.full((B,), L - 1, dtype=torch.long, device=dev)  # cur의 위치
        self.pend = torch.zeros(B, dtype=torch.long, device=dev)       # 전부 수락 시 draft cache에 없는 d_K
        self.pend_ok = torch.zeros(B, dtype=torch.long, device=dev)
        self.d_logits = torch.empty(B, self.K, self.V, dtype=self.draft.dtype, device=dev)
        self.ar = torch.arange(self.K + 1, device=dev)

    @torch.inference_mode()
    def step(self, verify, gen_draft, gen_verify, ev):
        B, K, dev = self.B, self.K, self.cur.device
        ones1 = torch.ones(B, 1, dtype=torch.long, device=dev)
        # ---- draft: K회 forward, q에서 T=1 sampling
        self._mark(ev, 0)
        cand = torch.empty(B, K, dtype=torch.long, device=dev)
        inp = torch.stack([self.pend, self.cur], 1)
        pos = torch.stack([(self.P - 1).clamp_min(0), self.P], 1)
        new_mask = torch.stack([self.pend_ok, torch.ones_like(self.pend_ok)], 1)
        mask = torch.cat([self.d_mask, new_mask], 1)
        for k in range(K):
            lg = self.draft(inp, attention_mask=mask, position_ids=pos, past_key_values=self.dc,
                            use_cache=True, logits_to_keep=1).logits[:, -1, :self.V]
            self.d_logits[:, k] = lg
            if self.sampler is None:
                tok = torch.multinomial(torch.softmax(lg.float(), -1), 1, generator=gen_draft)  # [B,1]
            else:  # bench.decode_graph: graph와 같은 draft 샘플러(Gumbel-max)로 맞출 때
                tok = self.sampler(lg)[:, None]
            cand[:, k] = tok[:, 0]
            if k < K - 1:
                inp, pos = tok, (self.P + k + 1)[:, None]
                mask = torch.cat([mask, ones1], 1)
        # ---- target: K+1 토큰 forward → p_1..p_{K+1}
        self._mark(ev, 1)
        t_inp = torch.cat([self.cur[:, None], cand], 1)
        t_pos = self.P[:, None] + self.ar[None]
        t_mask = torch.cat([self.t_mask, torch.ones(B, K + 1, dtype=torch.long, device=dev)], 1)
        t_logits = self.target(t_inp, attention_mask=t_mask, position_ids=t_pos, past_key_values=self.tc,
                               use_cache=True).logits
        if t_logits.shape[-1] != self.V:  # 7B: LM head 152064행 → 공통 V (qwen_logits와 같음)
            t_logits = t_logits[..., :self.V].contiguous()
        # ---- verify (전략마다 다른 부분)
        self._mark(ev, 2)
        out = verify(cand, self.d_logits, t_logits, gen_verify)
        # ---- update: 수락 길이 n, 다음 cur, mask·위치·pend
        self._mark(ev, 3)
        n = (out >= 0).sum(-1) - 1
        y = out.gather(1, n[:, None])[:, 0].long()
        keep = (self.ar[None] <= n[:, None]).long()                       # target 새 slot [cur, d1..dK]
        self.t_mask = torch.cat([self.t_mask, keep], 1)
        self.d_mask = torch.cat([self.d_mask, self.pend_ok[:, None], keep[:, :K]], 1)  # [pend, cur, d1..d_{K-1}]
        full = (n == K)
        self.pend = torch.where(full, cand[:, -1], torch.zeros_like(self.pend))
        self.pend_ok = full.long()
        if self.record is not None:  # check 모드: 확정 토큰과 이번 step의 첫 위치 logits
            self.record.append((t_inp.cpu(), n.cpu(), t_logits[:, 0].float().cpu(), self.d_logits[:, 0].float().cpu()))
        self.P = self.P + n + 1
        self.cur = y
        self._mark(ev, 4)
        return n


ATTNS = ["eager", "sdpa", "flash_attention_2"]


def attn_available(attn: str) -> bool:
    if attn != "flash_attention_2":
        return True
    try:
        import flash_attn  # noqa: F401
        return True
    except ImportError:
        return False


def load_model(name, dtype=torch.bfloat16, attn="sdpa"):
    """attn: HF attention 구현. eager(행렬곱+softmax), sdpa(torch SDPA), flash_attention_2(flash-attn 패키지, fp16/bf16만).
    flash_attention_2는 2D mask의 구멍을 unpad(varlen)로 처리한다."""
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(name, dtype=dtype, attn_implementation=attn).cuda().eval()


def run_one(dec, prompt, strategy, verify, steps, seed):
    """prefill 후 warmup step, 그 다음 steps개 측정. 반환: 단계별 step 시간 목록, wall, 확정 토큰 수, 수락 길이."""
    dec.prefill(prompt)
    gd = torch.Generator(device="cuda").manual_seed(seed)
    gv = torch.Generator(device="cuda").manual_seed(seed + 1)
    evs = [[torch.cuda.Event(enable_timing=True) for _ in range(5)] for _ in range(steps + WARMUP_STEPS)]
    for i in range(WARMUP_STEPS):
        dec.step(verify, gd, gv, evs[i])
    torch.cuda.synchronize()
    ns = []
    t0 = time.perf_counter()
    for i in range(WARMUP_STEPS, WARMUP_STEPS + steps):
        ns.append(dec.step(verify, gd, gv, evs[i]))
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    ph = {p: [evs[i][j].elapsed_time(evs[i][j + 1]) for i in range(WARMUP_STEPS, WARMUP_STEPS + steps)]
          for j, p in enumerate(PHASES)}
    n = torch.stack(ns).float()  # [steps, B]
    return ph, wall, int((n + 1).sum().item()), float(n.mean().item())


def gpu_kernel_ms(dec, prompt, verify, steps, seed):
    """profiler(CUPTI)로 단계별 GPU kernel 시간 합/step (ms). launch·Python 공백이 빠진 값 = CUDA Graph 엔진에 가까운 하한."""
    from torch.profiler import ProfilerActivity, profile
    dec.prefill(prompt)
    gd = torch.Generator(device="cuda").manual_seed(seed)
    gv = torch.Generator(device="cuda").manual_seed(seed + 1)
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
    for _ in range(2):
        dec.step(verify, gd, gv, ev)
    torch.cuda.synchronize()
    dec.prof = True
    try:
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(steps):
                dec.step(verify, gd, gv, ev)
            torch.cuda.synchronize()
    finally:
        dec.prof = False
    # GPU 쪽 annotation 구간(phase:*)에 kernel 시작 시각이 들어가면 그 단계로 귀속
    evs = prof.events()
    spans = sorted((e.time_range.start, e.time_range.end, e.name[6:]) for e in evs
                   if e.device_type == torch.autograd.DeviceType.CUDA and e.name.startswith("phase:"))
    out = {p: 0.0 for p in PHASES}
    total = 0.0
    starts = [a for a, _, _ in spans]
    import bisect
    for e in evs:
        if e.device_type != torch.autograd.DeviceType.CUDA or e.name.startswith("phase:"):
            continue
        d = (e.time_range.end - e.time_range.start) / 1e3
        total += d
        i = bisect.bisect_right(starts, e.time_range.start) - 1
        if i >= 0 and e.time_range.start < spans[i][1]:
            out[spans[i][2]] += d
    out = {p: v / steps for p, v in out.items()}
    return out, total / steps


def measure(tag: str, pairs: list[str], Bs: list[int], Ks: list[int], steps: int, strategies: list[str],
            attns: list[str] = ("sdpa",)):
    from bench.harness import run_meta
    from transformers import AutoTokenizer
    host = socket.gethostname().split(".")[0]
    out_dir = RES / host
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{tag}steps.jsonl"
    meta = {**run_meta(), "prompt_len": PROMPT_LEN, "sessions": SESSIONS, "steps": steps, "warmup_steps": WARMUP_STEPS,
            "strategies": strategies, "dtype": "bfloat16", "attns": list(attns), "temperature": 1.0}
    (out_dir / f"{tag}meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    verifies = {s: make_verify(s) for s in strategies}
    rng = random.Random(0)
    with path.open("a") as f:
        for attn, pair in itertools.product(attns, pairs):
            if not attn_available(attn):
                print(f"건너뜀: attn={attn} (flash_attn 패키지 없음)", flush=True)
                continue
            dname, tname = PAIRS[pair]
            tok = AutoTokenizer.from_pretrained(tname)
            draft, target = load_model(dname, attn=attn), load_model(tname, attn=attn)
            V = min(draft.config.vocab_size, target.config.vocab_size)
            prompts_all = load_prompts(tok, max(Bs) * SESSIONS).cuda()
            for K in Ks:
                dec = Decoder(draft, target, V, K)
                for B in Bs:
                    for sess in range(SESSIONS):
                        prompt = prompts_all[sess * B:(sess + 1) * B]  # 세션마다 다른 요청 묶음, 전략끼리는 같음
                        order = strategies[:]
                        rng.shuffle(order)
                        for s in order:
                            ph, wall, ntok, acc = run_one(dec, prompt, s, verifies[s], steps, seed=1000 * sess + B)
                            row = {"host": host, "gpu": torch.cuda.get_device_name(0), "pair": pair, "attn": attn, "B": B, "K": K,
                                   "session": sess, "strategy": s, "steps": steps, "wall_s": wall, "tokens": ntok,
                                   "mean_accept": acc, **{f"{p}_ms": ph[p] for p in PHASES}}
                            f.write(json.dumps(row) + "\n")
                            f.flush()
                            med = {p: float(np.median(ph[p])) for p in PHASES}
                            print(f"{attn} {pair} K={K} B={B:<3d} s{sess} {s:20s} step={wall / steps * 1e3:8.2f} ms "
                                  f"tok/s={ntok / wall:9.1f} acc={acc:.2f} | " +
                                  " ".join(f"{p}={med[p]:.3f}" for p in PHASES), flush=True)
                    # 단계별 GPU kernel 시간(전략마다 1회, 세션 0 묶음)
                    for s in strategies:
                        try:
                            kp, ktot = gpu_kernel_ms(dec, prompts_all[:B], verifies[s], PROFILE_STEPS, seed=B)
                        except Exception as e:  # CUPTI 기록이 안 되는 노드(n03 사례)
                            print(f"profile 실패 {s}: {e}", flush=True)
                            continue
                        row = {"host": host, "gpu": torch.cuda.get_device_name(0), "pair": pair, "attn": attn, "B": B, "K": K,
                               "strategy": s, "kind": "gpu_kernel", "steps": PROFILE_STEPS, "kernel_total_ms": ktot,
                               **{f"{p}_kernel_ms": kp[p] for p in PHASES}}
                        f.write(json.dumps(row) + "\n")
                        f.flush()
                        print(f"{attn} {pair} K={K} B={B:<3d} kernel {s:20s} total={ktot:8.3f} ms | " +
                              " ".join(f"{p}={kp[p]:.3f}" for p in PHASES), flush=True)
                    torch.cuda.empty_cache()
            del draft, target
            torch.cuda.empty_cache()
    print(f"wrote {path}")


@torch.inference_mode()
def check(pair: str, B: int, K: int, steps: int, fp32: bool = False, attn: str = "sdpa"):
    """cache·mask loop의 logits가 cache 없이 확정 sequence 전체를 forward한 logits와 같은지 확인.

    step i의 target logits[:,0]과 draft logits[:,0]은 (prompt + 그 전 step까지 확정 토큰)의 마지막 위치 분포다.
    요청마다 수락 길이가 달라 slot 구멍·pend 처리가 모두 섞인 뒤의 마지막 step을 비교한다.
    """
    from transformers import AutoTokenizer
    dname, tname = PAIRS[pair]
    tok = AutoTokenizer.from_pretrained(tname)
    dt = torch.float32 if fp32 else torch.bfloat16
    draft, target = load_model(dname, dt, attn), load_model(tname, dt, attn)
    V = min(draft.config.vocab_size, target.config.vocab_size)
    prompt = load_prompts(tok, B).cuda()
    dec = Decoder(draft, target, V, K)
    dec.prefill(prompt)
    dec.record = []
    gd = torch.Generator(device="cuda").manual_seed(0)
    gv = torch.Generator(device="cuda").manual_seed(1)
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
    verify = make_verify("softmax+flashinfer" if fp32 else "s4")
    for _ in range(steps):
        dec.step(verify, gd, gv, ev)
    rec = dec.record
    worst = {"target": 0.0, "draft": 0.0}
    n_full = sum(int((r[1] == K).sum()) for r in rec)
    for b in range(B):
        seq = prompt[b, :-1].tolist()
        for i, (t_inp, n, tl0, dl0) in enumerate(rec):
            if i == len(rec) - 1:  # 마지막 step: seq + cur가 그 step 입력의 첫 위치
                full = torch.tensor([seq + [int(t_inp[b, 0])]], device="cuda")
                for name, model, got in (("target", target, tl0[b]), ("draft", draft, dl0[b])):
                    ref = model(full).logits[0, -1, :V].float().cpu()
                    pr, pg = torch.log_softmax(ref, -1), torch.log_softmax(got, -1)
                    kl = float((pr.exp() * (pr - pg)).sum())
                    same = int(ref.argmax()) == int(got.argmax())
                    worst[name] = max(worst[name], kl)
                    print(f"row {b} {name:6s} len={full.shape[1]} KL(ref||loop)={kl:.2e} "
                          f"max|dlogit|={float((ref - got).abs().max()):.3f} argmax_same={same}")
            seq += t_inp[b, :int(n[b]) + 1].tolist()
    acc = torch.stack([r[1] for r in rec]).float()
    print(f"steps={steps} mean_accept={acc.mean():.2f} accept per row={acc.mean(0).tolist()} "
          f"full-accept steps={n_full} worst KL target={worst['target']:.2e} draft={worst['draft']:.2e}")
    print(f"attn={attn} dtype={dt}. bf16은 cache 유무만으로도 KL 1e-4–1e-3이 난다. --fp32에서 KL이 1e-6 미만이면 cache/mask 처리 정상.")


# ----------------------------------------------------------------------------- report
def report(tag: str):
    """GPU·쌍·K·B·전략별 요약.

    - step_ms: wall 시간/step (HF eager, CPU launch 포함). 단계별은 CUDA event 구간의 median.
    - tps_eq: 같은 조건의 모든 전략 평균 수락 길이를 공통으로 쓴 tokens/s = B·(acc+1)/step.
      검증 단계의 난수가 달라 전략마다 수락 길이가 조금씩 달라지는 잡음을 뺀 값(분포는 모두 같으므로 기대 수락 길이는 같다).
    - step_vs_base: 같은 세션 기준선(softmax+flashinfer) 대비 step 시간 배율의 median (>1이면 빠름).
    - kernel_*: profiler로 잰 GPU kernel 시간 합/step. launch 공백이 없는 엔진(CUDA Graph)에 가까운 하한.
    """
    rows = []
    for p in sorted(RES.glob(f"*/{tag}steps.jsonl")):
        rows += [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    if not rows:
        raise SystemExit(f"결과 없음: results/decode_e2e/*/{tag}steps.jsonl")
    for r in rows:
        r["pair"] = f'{r["pair"]}|{r.get("attn", "sdpa")}'
    kern = {(r["gpu"], r["pair"], r["K"], r["B"], r["strategy"]): r for r in rows if r.get("kind") == "gpu_kernel"}
    rows = [r for r in rows if r.get("kind") != "gpu_kernel"]
    groups, pooled = defaultdict(list), defaultdict(list)
    for r in rows:
        groups[(r["gpu"], r["pair"], r["K"], r["B"], r["strategy"])].append(r)
        pooled[(r["gpu"], r["pair"], r["K"], r["B"])].append(r["mean_accept"])
    base_step = {(r["gpu"], r["pair"], r["K"], r["B"], r["session"]): r["wall_s"] / r["steps"]
                 for r in rows if r["strategy"] == BASE}
    out = []
    for key, rs in sorted(groups.items()):
        gpu, pair, K, B, s = key
        acc = float(np.mean(pooled[key[:4]]))
        ph = {p: float(np.median(np.concatenate([r[f"{p}_ms"] for r in rs]))) for p in PHASES}
        step = float(np.median([r["wall_s"] / r["steps"] * 1e3 for r in rs]))
        ratios = [base_step[key[:4] + (r["session"],)] / (r["wall_s"] / r["steps"])
                  for r in rs if key[:4] + (r["session"],) in base_step]
        k = kern.get(key, {})
        ktot = k.get("kernel_total_ms", float("nan"))
        kb = kern.get(key[:4] + (BASE,), {}).get("kernel_total_ms", float("nan"))
        out.append({"gpu": gpu, "pair": pair.split("|")[0], "attn": pair.split("|")[1], "K": K, "B": B, "strategy": s, "sessions": len(rs),
                    "step_ms": step, **{f"{p}_ms": ph[p] for p in PHASES},
                    "verify_share": ph["verify"] / sum(ph.values()),
                    "mean_accept_strategy": float(np.mean([r["mean_accept"] for r in rs])), "mean_accept_pooled": acc,
                    "tokens_per_s_measured": float(np.median([r["tokens"] / r["wall_s"] for r in rs])),
                    "tps_eq": B * (acc + 1) / step * 1e3,
                    "step_vs_base": float(np.median(ratios)) if ratios else float("nan"),
                    "step_vs_base_min": float(min(ratios)) if ratios else float("nan"),
                    "step_vs_base_max": float(max(ratios)) if ratios else float("nan"),
                    "kernel_step_ms": ktot, **{f"kernel_{p}_ms": k.get(f"{p}_kernel_ms", float("nan")) for p in PHASES},
                    "kernel_verify_share": k.get("verify_kernel_ms", float("nan")) / ktot if k else float("nan"),
                    "kernel_tps_eq": B * (acc + 1) / ktot * 1e3 if k else float("nan"),
                    "kernel_step_vs_base": kb / ktot if k else float("nan")})
    dst = RES / f"{tag}summary.csv"
    with dst.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(f"{r['gpu'][-8:]:8s} {r['pair']:9s} {r['attn']:17s} K={r['K']} B={r['B']:<3d} {r['strategy']:20s} "
              f"step={r['step_ms']:7.1f} ms (draft {r['draft_ms']:6.1f} target {r['target_ms']:6.1f} "
              f"verify {r['verify_ms']:6.3f}) verify={r['verify_share'] * 100:5.2f}% "
              f"x{r['step_vs_base']:.3f} [{r['step_vs_base_min']:.3f},{r['step_vs_base_max']:.3f}] "
              f"tok/s_eq={r['tps_eq']:7.1f} | kernel step={r['kernel_step_ms']:6.1f} verify={r['kernel_verify_share'] * 100:5.2f}% "
              f"x{r['kernel_step_vs_base']:.3f}")
    print(f"wrote {dst}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["measure", "report", "check"])
    ap.add_argument("--tag", default="e2e_v1_")
    ap.add_argument("--pair", nargs="+", default=["0.5b-1.5b"], choices=list(PAIRS))
    ap.add_argument("--B", nargs="+", type=int, default=[1, 4, 16, 64])
    ap.add_argument("--K", nargs="+", type=int, default=[4, 8])
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--strategies", nargs="+", default=STRATEGIES)
    ap.add_argument("--attn", nargs="+", default=["sdpa"], choices=ATTNS)
    ap.add_argument("--fp32", action="store_true", help="check: 모델을 fp32로 (bf16 반올림 차이 제거)")
    a = ap.parse_args()
    if a.mode == "measure":
        measure(a.tag, a.pair, a.B, a.K, a.steps, a.strategies, a.attn)
    elif a.mode == "check":
        check(a.pair[0], a.B[0], a.K[0], a.steps, a.fp32, a.attn[0])
    else:
        report(a.tag)


if __name__ == "__main__":
    main()
