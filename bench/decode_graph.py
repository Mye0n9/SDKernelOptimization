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
  python -m bench.decode_graph measure --draft ngram --tag graph_ng_v1_ --strategies onehot+flashinfer onehot+s3 onehot+s4 --modes graph
  python -m bench.decode_graph ladder --tag ladder_v1_ --k-from graph_k_v1_ --ngk-from graph_ng_v1_ --B 1 64 --sessions 10
  python -m bench.decode_graph ladder-report --tag ladder_v1_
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
        if name == "vllm-main":  # vLLM main rejection_sample의 고정 입력 (bench/vllm_main_compare.VllmMain과 같은 배치)
            R, dev = K + 1, "cuda"
            self.vm_ds = torch.zeros(B, R, dtype=torch.int64, device=dev)  # draft 토큰 i는 [b, i+1] (vLLM 규칙)
            self.vm_cu = torch.arange(0, B * R + 1, R, dtype=torch.int32, device=dev)
            self.vm_pos = torch.arange(B * R, dtype=torch.int64, device=dev)
            self.vm_idx = torch.arange(B, dtype=torch.int32, device=dev)
            self.vm_eidx = self.vm_idx.repeat_interleave(R)
            self.vm_elpos = torch.arange(R, dtype=torch.int32, device=dev).repeat(B)
            self.vm_temp = torch.ones(B, dtype=torch.float32, device=dev)
            self.vm_seed = torch.zeros(B, dtype=torch.int64, device=dev)
            self.vm_ar = torch.arange(R, device=dev)
            self.reset(seed)

    def reset(self, seed: int):
        self.fi_seed.fill_(seed)
        self.fi_off.zero_()
        if self.name == "vllm-main":  # 요청마다 다른 seed. step마다 B씩 늘려(graph 안 in-place) 같은 (seed, pos)를 다시 쓰지 않는다
            self.vm_seed.copy_(torch.arange(self.B, device="cuda") + seed * (1 << 24))

    def __call__(self, cand, d, t):
        from specsamp import kernels
        B, K = cand.shape
        n = self.name
        if n in ("softmax+flashinfer", "onehot+flashinfer"):
            import flashinfer
            V = t.shape[-1]
            if n == "softmax+flashinfer":
                q = torch.softmax(d.float(), -1)
            else:  # FlashInfer는 draft 확률 텐서가 필요 → one-hot q를 매 step 만든다(엔진이 실제로 치르는 비용)
                q = torch.zeros(B, K, V, dtype=torch.float32, device=cand.device).scatter_(-1, cand[..., None], 1.0)
            out = flashinfer.sampling.chain_speculative_sampling(
                q, cand.int(), torch.softmax(t.float(), -1), seed=self.fi_seed, offset=self.fi_off)[0]
            self.fi_off.add_(B * (K + 1))
            return out
        if n == "vllm-main":  # vLLM main(b338d20) logits 기반 검증. CPU 동기화 없음 → graph 가능. logits를 그대로(bf16) 넘긴다
            from specsamp.vllm_main.draft_logits import DraftLogitsCache
            from specsamp.vllm_main.rejection_sampler_utils import rejection_sample
            V = t.shape[-1]
            self.vm_ds[:, 1:].copy_(cand)
            self.vm_seed.add_(B)
            sampled, num = rejection_sample(t.reshape(B * (K + 1), V), DraftLogitsCache(d), self.vm_ds.view(-1),
                                            self.vm_cu, self.vm_pos, self.vm_idx, self.vm_eidx, self.vm_elpos,
                                            self.vm_temp, self.vm_seed, K)
            return torch.where(self.vm_ar[None] < num[:, None].long(), sampled, -1)  # num = 수락 + 1
        ua = torch.rand(B, K, device=cand.device)
        us = torch.rand(B, device=cand.device)
        if n == "s4":
            return kernels.s4_logits(cand, d, t, ua, us)[0]
        if n.startswith("softmax+s"):
            fn = {"s1": kernels.s1_eager, "s2": kernels.s2_lazy, "s3": kernels.s3_multiblock}[n.split("+")[1]]
            return fn(cand, torch.softmax(d.float(), -1), torch.softmax(t.float(), -1), ua, us)[0]
        if n == "sonic":  # SonicSampler(별도 환경 envs/sonic). graph 가능. draft 확률 bf16 + step마다 노이즈 재생성 포함
            st = getattr(self, "_sonic", None)
            V = t.shape[-1]
            if st is None:
                from sonic_sampler.core import SamplingBuffers
                from sonic_sampler.interface import UnshardedFusedMultistep
                with torch.device("cuda"):
                    buf = SamplingBuffers.default(size=B, timesteps=K + 1, vocab_size=V, device=torch.device("cuda"))
                    ver = UnshardedFusedMultistep.initialize(vocab_size=V, lookahead=K, batch_size=B, pdl=False,
                                                             arch=90, max_top_logprobs=0)
                st = self._sonic = (ver, buf, torch.zeros(B, K + 1, dtype=torch.int32, device="cuda"),
                                    torch.arange(K + 1, device="cuda"))
            ver, buf, toks, ar = st
            toks[:, :K].copy_(cand)
            buf.weights.gumbel.target.exponential_(1.0).log_()
            buf.weights.uniform.uniform_(torch.finfo(torch.bfloat16).tiny, 1.0)
            res = ver(t.to(torch.bfloat16).contiguous(), toks, buf,
                      probabilities=torch.softmax(d.float(), -1).to(torch.bfloat16))
            n_acc = res.offsets[:, :1].long()
            return torch.where(ar[None] <= n_acc, res.tokens.long(), torch.full_like(res.tokens, -1, dtype=torch.long))
        if n in ("wagner", "hf-spec"):  # B=1 전용 외부 구현(내부 .item() 동기화 → graph 불가, dynamic loop에서만)
            assert B == 1, n
            if n == "wagner":
                if not hasattr(Verify, "_wagner"):
                    from bench.wagner_compare import build_wagner
                    Verify._wagner = build_wagner()
                toks, m = Verify._wagner.sampling_cuda(cand, d.float(), K, t.float(), False, K)  # fp32 logits 필요
            else:
                from transformers.generation.utils import _speculative_sampling
                toks, m = _speculative_sampling(cand, d.float(), K, t.float())  # 5번째 인자는 ensemble weight(v5): 넘기지 않음
            out = torch.full((1, K + 1), -1, dtype=torch.long, device=cand.device)
            out[:, :int(m) + 1] = toks
            return out
        # one-hot draft(n-gram): draft logits 없음. q = e_cand
        if n == "onehot+s4":
            return kernels.s4_logits_onehot(cand, t, ua, us)[0]
        if n == "onehot+s3":
            return kernels.s3_multiblock_onehot(cand, torch.softmax(t.float(), -1), ua, us)[0]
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
        self.dc = StaticCache(config=draft.config, max_cache_len=max_len) if draft is not None else None
        self.tc = StaticCache(config=target.config, max_cache_len=max_len)
        L = torch.long
        self.cur = torch.zeros(B, dtype=L, device=dev)
        self.P = torch.zeros(B, dtype=L, device=dev)          # cur의 RoPE 위치
        self.pend = torch.zeros(B, dtype=L, device=dev)       # 전부 수락 시 draft cache에 없는 d_K
        self.pend_ok = torch.zeros(B, dtype=torch.bool, device=dev)
        self.slot = torch.zeros((), dtype=L, device=dev)      # 두 cache의 다음 쓰기 칸 (모든 요청 공통)
        self.vd = torch.zeros(B, max_len, dtype=torch.bool, device=dev) if draft is not None else None  # draft cache 칸
        self.vt = torch.zeros(B, max_len, dtype=torch.bool, device=dev)   # target cache 칸 유효 여부
        self.d_logits = torch.empty(B, K, V, dtype=draft.dtype, device=dev) if draft is not None else None
        self.cand = torch.zeros(B, K, dtype=L, device=dev)
        self.n = torch.zeros(B, dtype=L, device=dev)
        self.tok_sum = torch.zeros((), dtype=L, device=dev)  # 확정 토큰 수 누적(측정용)
        self.acc_sum = torch.zeros((), dtype=L, device=dev)
        self.jj = torch.arange(max_len, device=dev)
        self.ar = torch.arange(K + 1, device=dev)
        self.mask_dtype = target.dtype
        self.record = record
        if record:  # check: 마지막 step의 target 입력, 수락 길이, 첫 위치 logits
            self.r_tinp = torch.zeros(B, K + 1, dtype=L, device=dev)
            self.r_tl0 = torch.zeros(B, V, dtype=torch.float32, device=dev)
            self.r_dl0 = torch.zeros(B, V, dtype=torch.float32, device=dev) if draft is not None else None
        self.graph = None   # 기본 graph (capture()가 key 없이 잡은 것)
        self.graphs = {}    # key → graph (같은 decoder·cache로 검증 전략만 다른 graph 여러 개, J3)
        self.prof = False   # True면 단계마다 profiler 구간(phase:*)을 연다. graph 없이 실행할 때만 쓴다(파트별 GPU 시간)
        self._rf = None

    def _ph(self, name):
        """profile 중이면 이전 단계 구간을 닫고 name 구간을 연다(None이면 닫기만)."""
        if not self.prof:
            return
        if self._rf is not None:
            self._rf.__exit__(None, None, None)
            self._rf = None
        if name is not None:
            self._rf = torch.profiler.record_function(f"phase:{name}")
            self._rf.__enter__()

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
            if c is None:
                continue
            for layer in c.layers:
                if getattr(layer, "is_initialized", False):
                    layer.cumulative_length.zero_()
        self.vt.zero_()
        self.vt[:, :L - 1] = True
        if self.vd is not None:
            self.vd.zero_()
            self.vd[:, :L - 1] = True
        ctx = prompt[:, :-1]
        pos = torch.arange(L - 1, device=prompt.device)[None].expand(B, -1)
        zero = torch.zeros((), dtype=torch.long, device=prompt.device)
        for model, cache, valid in ((self.draft, self.dc, self.vd), (self.target, self.tc, self.vt)):
            if model is None:
                continue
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
        self._ph("draft")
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
        self._ph("target")
        self._set(self.vt, s0, torch.ones(B, K + 1, dtype=torch.bool, device=self.vt.device))
        t_inp = torch.cat([self.cur[:, None], self.cand], 1)
        t_logits = self.target(t_inp, attention_mask=self._mask(self.vt, s0, K + 1), position_ids=self.P[:, None] + self.ar[None],
                               past_key_values=self.tc, use_cache=True).logits
        if t_logits.shape[-1] != V:
            t_logits = t_logits[..., :V].contiguous()
        # ---- verify
        self._ph("verify")
        out = self.verify(self.cand, self.d_logits, t_logits)
        # ---- update (모두 in-place)
        self._ph("update")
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
        self._ph(None)

    def capture(self, prompt, seed, key=None, pool=None):
        """warmup(별도 stream) 후 step 하나를 graph로 잡는다. 이후 prefill로 상태만 다시 채우면 같은 graph를 재사용.

        key를 주면 self.graphs[key]에 저장(검증 전략별 graph). pool을 주면 그 메모리 pool을 같이 쓴다(차례로만 replay하므로 안전).
        """
        self.prefill(prompt, seed)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(CAPTURE_WARMUP):
                self.step()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=pool):
            self.step()
        torch.cuda.synchronize()
        if key is None:
            self.graph = g
        else:
            self.graphs[key] = g
        return g

    def run(self, use_graph: bool = True, key=None):
        g = self.graph if key is None else self.graphs.get(key)
        if use_graph and g is not None:
            g.replay()
        else:
            self.step()


class ARDecoder(StaticDecoder):
    """SD 없는 기준: target만으로 step마다 토큰 1개(T=1, Gumbel-max). StaticCache + 같은 mask 방식이라 graph로 잡을 수 있다."""

    def __init__(self, target, V, B, max_len, attn="sdpa"):
        super().__init__(None, target, V, 0, B, max_len, Verify("s4", B, 0), attn)

    @torch.inference_mode()
    def step(self):
        s0 = self.slot.clone()
        self._set(self.vt, s0, torch.ones(self.B, 1, dtype=torch.bool, device=self.vt.device))
        lg = self.target(self.cur[:, None], attention_mask=self._mask(self.vt, s0, 1), position_ids=self.P[:, None],
                         past_key_values=self.tc, use_cache=True, logits_to_keep=1).logits[:, -1, :self.V]
        self.cur.copy_(gumbel_sample(lg))
        self.P.add_(1)
        self.slot.add_(1)


class NgramDecoder(StaticDecoder):
    """draft 모델 없이 prompt lookup n-gram으로 후보 K개를 만든다(J2). 모든 연산이 GPU 텐서라 graph로 잡을 수 있다.

    확정 토큰 기록 hist [B, M+K+2]에서 마지막 n토큰(위치 P−n+1..P)과 같은 n-gram이 앞쪽에 나온 가장 최근 위치를 찾아
    그 뒤 K토큰을 후보로 쓴다(아직 확정되지 않은 위치는 P에서 자름). 일치가 없으면 cur를 K번 반복.
    draft가 결정적이므로 q = one-hot. 검증은 one-hot 전략("onehot+...")을 쓴다.
    """

    def __init__(self, target, V, K, B, max_len, verify, attn, ngram: int = 3, record: bool = False):
        super().__init__(None, target, V, K, B, max_len, verify, attn, record)
        self.ng = ngram
        self.hist = torch.zeros(B, max_len + K + 2, dtype=torch.long, device="cuda")
        self.kar = torch.arange(K, device="cuda")
        self.nar = torch.arange(ngram, device="cuda")
        self.wst = torch.arange(self.hist.shape[1] - ngram + 1, device="cuda")  # n-gram 창 시작 위치

    @torch.inference_mode()
    def prefill(self, prompt, seed):
        super().prefill(prompt, seed)
        self.hist.zero_()
        self.hist[:, :prompt.shape[1]].copy_(prompt)

    def _propose(self):
        n, P = self.ng, self.P
        last = self.hist.gather(1, (P[:, None] - n + 1 + self.nar[None]).clamp_min(0))      # [B,n]
        match = (self.hist.unfold(1, n, 1) == last[:, None, :]).all(-1)                    # [B,W]
        ok = match & ((self.wst[None] + n - 1) < P[:, None])                                # 현재 창보다 앞
        best = torch.where(ok, self.wst[None], torch.full_like(ok, -1, dtype=torch.long)).amax(-1)  # 가장 최근
        cpos = torch.minimum(best[:, None] + n + self.kar[None], P[:, None]).clamp_min(0)
        cand = self.hist.gather(1, cpos)
        return torch.where((best >= 0)[:, None], cand, self.cur[:, None].expand(-1, self.K))

    @torch.inference_mode()
    def step(self):
        B, K, V = self.B, self.K, self.V
        s0 = self.slot.clone()
        self.cand.copy_(self._propose())
        self._set(self.vt, s0, torch.ones(B, K + 1, dtype=torch.bool, device=self.vt.device))
        t_inp = torch.cat([self.cur[:, None], self.cand], 1)
        t_logits = self.target(t_inp, attention_mask=self._mask(self.vt, s0, K + 1),
                               position_ids=self.P[:, None] + self.ar[None], past_key_values=self.tc,
                               use_cache=True).logits
        if t_logits.shape[-1] != V:
            t_logits = t_logits[..., :V].contiguous()
        out = self.verify(self.cand, None, t_logits)
        n = (out >= 0).sum(-1) - 1
        y = out.gather(1, n[:, None])[:, 0].long()
        keep = self.ar[None] <= n[:, None]
        self._set(self.vt, s0, keep)
        # 확정 토큰 기록: 위치 P+1+k (k ≤ n): d_{k+1}(k < n), y(k = n)
        pos = self.P[:, None] + 1 + self.ar[None]
        newv = torch.cat([self.cand, torch.zeros_like(self.cand[:, :1])], 1).scatter(1, n[:, None], y[:, None])
        self.hist.scatter_(1, pos, torch.where(keep, newv, self.hist.gather(1, pos)))
        if self.record:
            self.r_tinp.copy_(t_inp)
            self.r_tl0.copy_(t_logits[:, 0].float())
        self.n.copy_(n)
        self.tok_sum.add_((n + 1).sum())
        self.acc_sum.add_(n.sum())
        self.P.add_(n + 1)
        self.cur.copy_(y)
        self.slot.add_(K + 1)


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


def run_static(dec: StaticDecoder, prompt, steps, seed, use_graph: bool, key=None):
    """static(graph 없이 step 직접 실행)과 graph(replay)는 같은 decoder·같은 cache를 쓴다."""
    dec.prefill(prompt, seed)
    for _ in range(WARMUP_STEPS):
        dec.run(use_graph, key)
    torch.cuda.synchronize()
    dec.tok_sum.zero_()
    dec.acc_sum.zero_()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t0 = time.perf_counter()
    e0.record()
    for _ in range(steps):
        dec.run(use_graph, key)
    e1.record()
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    return wall, e0.elapsed_time(e1), int(dec.tok_sum), float(dec.acc_sum) / (steps * dec.B)


# ----------------------------------------------------------------------------- 입력
def load_prompts(tok, n: int, dataset: str = "sharegpt") -> torch.Tensor:
    """decode_e2e.load_prompts와 같은 프롬프트(ShareGPT, 마지막 PROMPT_LEN 토큰). 조건을 만족하는 프롬프트가 n개보다 적으면
    순환해서 채운다(J3: B=64 × 세션 10 = 640개 필요). 순환 여부는 출력으로 남긴다."""
    from bench.spec_workloads import fewshot_token_prompts, prompts
    if dataset != "sharegpt":  # HumanEval·GSM8K: few-shot으로 길이를 맞춤
        out, distinct = fewshot_token_prompts(dataset, n, tok, E.PROMPT_LEN)
        print(f"프롬프트 {dataset}: {n}개 중 서로 다른 것 {distinct}개", flush=True)
        return torch.tensor(out, dtype=torch.long)
    out = []
    for text in prompts("sharegpt", 20000):
        ids = tok(text).input_ids
        if len(ids) >= E.PROMPT_LEN:
            out.append(ids[-E.PROMPT_LEN:])
        if len(out) == n:
            break
    if len(out) < n:
        print(f"프롬프트 {len(out)}개 → {n}개로 순환", flush=True)
        out = [out[i % len(out)] for i in range(n)]
    return torch.tensor(out, dtype=torch.long)


def load_pair(pair: str, draft_kind: str, attn: str, dtype=torch.bfloat16):
    from transformers import AutoTokenizer
    dname, tname = E.PAIRS[pair]
    tok = AutoTokenizer.from_pretrained(tname)
    target = E.load_model(tname, dtype, attn)
    draft = E.load_model(dname, dtype, attn) if draft_kind == "model" else None
    V = target.config.vocab_size if draft is None else min(draft.config.vocab_size, target.config.vocab_size)
    return tok, draft, target, V


def make_decoder(draft_kind, draft, target, V, K, B, steps, verify, attn, ngram, record=False):
    if draft_kind == "ngram":
        return NgramDecoder(target, V, K, B, max_len_for(K, steps), verify, attn, ngram=ngram, record=record)
    return StaticDecoder(draft, target, V, K, B, max_len_for(K, steps), verify, attn, record=record)


# ----------------------------------------------------------------------------- check
@torch.inference_mode()
def check(pair: str, B: int, K: int, steps: int, fp32: bool, attn: str, draft_kind: str = "model", ngram: int = 3):
    """static·graph loop의 logits = cache 없이 확정 sequence 전체를 forward한 logits (decode_e2e.check와 같은 기준).
    n-gram draft는 draft 모델이 없으므로 target만 비교한다."""
    dt = torch.float32 if fp32 else torch.bfloat16
    tok, draft, target, V = load_pair(pair, draft_kind, attn, dt)
    prompt = E.load_prompts(tok, B).cuda()
    vname = "softmax+flashinfer" if draft_kind == "model" else "onehot+flashinfer"
    worst = 0.0
    toks = {}
    for mode in ("static", "graph"):
        dec = make_decoder(draft_kind, draft, target, V, K, B, steps, Verify(vname, B, K), attn, ngram, record=True)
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
                tl0 = dec.r_tl0.cpu()
                dl0 = dec.r_dl0.cpu() if dec.r_dl0 is not None else None
                for b in range(B):
                    full = torch.tensor([seqs[b] + [int(tinp[b, 0])]], device="cuda")
                    cmp = [("target", target, tl0[b])] + ([("draft", draft, dl0[b])] if dl0 is not None else [])
                    for name, model, got in cmp:
                        ref = model(full).logits[0, -1, :V].float().cpu()
                        pr, pg = torch.log_softmax(ref, -1), torch.log_softmax(got, -1)
                        kl = float((pr.exp() * (pr - pg)).sum())
                        worst = max(worst, kl)
                        print(f"{mode:6s} row {b} {name:6s} len={full.shape[1]} KL={kl:.2e} "
                              f"max|dlogit|={float((ref - got).abs().max()):.3f} argmax_same={int(ref.argmax()) == int(got.argmax())}")
            for b in range(B):
                seqs[b] += tinp[b, :int(n[b]) + 1].tolist()
        toks[mode] = seqs
        print(f"{mode}: steps={steps} full-accept={full_acc} mean_accept={float(dec.acc_sum) / (steps * B):.2f}")
        del dec
        torch.cuda.empty_cache()
    same = toks["static"] == toks["graph"]
    print(f"draft={draft_kind} attn={attn} dtype={dt} worst KL={worst:.2e} (fp32 기준 1e-6 미만이면 정상) "
          f"static==graph 토큰열: {same}")
    if fp32 and (worst > 1e-6 or not same):
        raise SystemExit("check 실패")


# ----------------------------------------------------------------------------- measure
def measure(tag, pairs, Bs, Ks, steps, strategies, modes, attn, draft_kind="model", ngram=3, sessions=SESSIONS):
    from bench.harness import run_meta
    host = socket.gethostname().split(".")[0]
    out_dir = RES / host
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{tag}runs.jsonl"
    if draft_kind == "ngram" and "dynamic" in modes:
        modes = [m for m in modes if m != "dynamic"]  # n-gram은 graph·static loop만 구현
        print("n-gram draft: dynamic 방식은 건너뜀", flush=True)
    (out_dir / f"{tag}meta.json").write_text(json.dumps({
        **run_meta(), "prompt_len": E.PROMPT_LEN, "sessions": sessions, "steps": steps, "warmup_steps": WARMUP_STEPS,
        "strategies": strategies, "modes": modes, "attn": attn, "draft": draft_kind, "ngram": ngram,
        "draft_sampler": "gumbel-max"}, indent=2) + "\n")
    rng = random.Random(0)
    gpu_name = torch.cuda.get_device_name(0)
    with path.open("a") as f:
        for pair in pairs:
            tok, draft, target, V = load_pair(pair, draft_kind, attn)
            prompts_all = load_prompts(tok, max(Bs) * sessions).cuda()
            for K, B in itertools.product(Ks, Bs):
                for s in strategies:
                    dec = None
                    try:
                        verify = Verify(s, B, K)
                        # static과 graph는 decoder 하나(StaticCache 한 벌)를 같이 쓴다: 7B·B=64에서 cache 두 벌이면 OOM(11/27)
                        if "static" in modes or "graph" in modes:
                            dec = make_decoder(draft_kind, draft, target, V, K, B, steps, verify, attn, ngram)
                            if "graph" in modes:
                                dec.capture(prompts_all[:B], seed=0)
                        for sess in range(sessions):
                            prompt = prompts_all[sess * B:(sess + 1) * B]
                            order = modes[:]
                            rng.shuffle(order)
                            for m in order:
                                seed = 1000 * sess + B
                                torch.cuda.reset_peak_memory_stats()
                                if m == "dynamic":
                                    wall, gpu, ntok, acc = run_dynamic(draft, target, V, K, prompt, verify, steps, seed)
                                else:
                                    wall, gpu, ntok, acc = run_static(dec, prompt, steps, seed, use_graph=(m == "graph"))
                                peak = torch.cuda.max_memory_allocated() / 2**30
                                row = {"host": host, "gpu": gpu_name, "pair": pair, "attn": attn, "draft": draft_kind,
                                       "B": B, "K": K, "strategy": s, "mode": m, "session": sess, "steps": steps,
                                       "wall_s": wall, "gpu_ms": gpu, "tokens": ntok, "mean_accept": acc,
                                       "peak_mem_gib": peak}
                                f.write(json.dumps(row) + "\n")
                                f.flush()
                                print(f"{draft_kind} {pair} K={K} B={B:<3d} {s:20s} {m:7s} s{sess} "
                                      f"step={wall / steps * 1e3:8.2f} ms tok/s={ntok / wall:9.1f} acc={acc:.2f} "
                                      f"peak={peak:5.1f}G", flush=True)
                    except torch.OutOfMemoryError as e:
                        print(f"OOM {pair} K={K} B={B} {s}: {str(e)[:120]}", flush=True)
                        f.write(json.dumps({"host": host, "gpu": gpu_name, "pair": pair, "attn": attn,
                                            "draft": draft_kind, "B": B, "K": K, "strategy": s, "oom": True}) + "\n")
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
    """step 시간(wall), 수락 길이를 같이 쓴 tokens/s(tps_eq), dynamic 대비 배율, 같은 mode 안 S4 배율, peak 메모리.

    event_ms는 CUDA event 구간(첫 step 시작 ~ 마지막 step 끝)이라 GPU가 쉬는 시간도 포함한다(≈ wall). GPU kernel 시간은
    bench/forward_profile.py로 따로 본다. 같은 mode 안 비교 기준은 모델 draft면 softmax+flashinfer, n-gram이면 onehot+flashinfer.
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
        k = (r["gpu"], r["pair"], r["attn"], r.get("draft", "model"), r["K"], r["B"])
        g[k + (r["strategy"], r["mode"])].append(r)
        pooled[k].append(r["mean_accept"])
    step = {k: float(np.median([r["wall_s"] / r["steps"] * 1e3 for r in rs])) for k, rs in g.items()}
    gpu = {k: float(np.median([r["gpu_ms"] / r["steps"] for r in rs])) for k, rs in g.items()}
    out = []
    for k, rs in sorted(g.items()):
        base = k[:6]
        acc = float(np.mean(pooled[base]))
        B = k[5]
        fi = "onehot+flashinfer" if k[3] == "ngram" else BASE_STRATEGY
        dyn = step.get(base + (k[6], "dynamic"), float("nan"))
        peaks = [r["peak_mem_gib"] for r in rs if "peak_mem_gib" in r]
        out.append({"gpu": k[0], "pair": k[1], "attn": k[2], "draft": k[3], "K": k[4], "B": B, "strategy": k[6],
                    "mode": k[7], "sessions": len(rs), "step_ms": step[k], "event_ms": gpu[k],
                    "mean_accept_pooled": acc, "tps_eq": B * (acc + 1) / step[k] * 1e3,
                    "x_vs_dynamic": dyn / step[k],
                    "x_vs_softmax_fi_same_mode": step.get(base + (fi, k[7]), float("nan")) / step[k],
                    "x_vs_dynamic_softmax_fi": step.get(base + (BASE_STRATEGY, BASE_MODE), float("nan")) / step[k],
                    "peak_mem_gib": max(peaks) if peaks else float("nan")})
    dst = RES / f"{tag}summary.csv"
    with dst.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(f"{r['draft']:5s} {r['pair']:9s} K={r['K']} B={r['B']:<3d} {r['strategy']:20s} {r['mode']:7s} "
              f"step={r['step_ms']:8.2f} ms tok/s={r['tps_eq']:8.1f} x_dyn={r['x_vs_dynamic']:5.2f} "
              f"vsFI(same mode)={r['x_vs_softmax_fi_same_mode']:5.3f} peak={r['peak_mem_gib']:5.1f}G")
    for r in oom:
        print(f"OOM: {r.get('draft', 'model')} {r['pair']} K={r['K']} B={r['B']} {r['strategy']}")
    print(f"wrote {dst}")


def best_k(tag: str, strategy: str, B: int, pair: str = "0.5b-1.5b", mode: str = "graph", default: int = 4) -> int:
    """J1·J2 summary에서 (pair, mode, strategy, B) 조건의 tokens/s(tps_eq)가 가장 높은 K. 없으면 default."""
    path = RES / f"{tag}summary.csv"
    if not path.exists():
        print(f"{path} 없음 → K={default}", flush=True)
        return default
    best, bk = -1.0, default
    with path.open() as f:
        for r in csv.DictReader(f):
            if (r["pair"] == pair and r["mode"] == mode and r["strategy"] == strategy and int(r["B"]) == B
                    and float(r["tps_eq"]) > best):
                best, bk = float(r["tps_eq"]), int(r["K"])
    print(f"best K ({tag}, {strategy}, B={B}) = {bk} (tps_eq {best:.1f})", flush=True)
    return bk


# ----------------------------------------------------------------------------- ladder (J3)
def ladder(tag, k_tag, ngk_tag, Bs, pair, steps, sessions, attn, ngram):
    """최종 누적 표: 같은 job·같은 세션(같은 요청 묶음) 안에서 단계별 구성을 무작위 순서로 잰다.

    L0  기존 HF loop(dynamic), K=8, Softmax + FlashInfer
    L1  + S4 (dynamic, K=8)
    L2  + step 전체 CUDA Graph (K=8). 같은 단계의 Softmax + FlashInfer(L2-fi)도 잰다(graph loop에서 S4 몫)
    L3  + 최적 K(J1 결과에서 선택). L3-fi도 같이
    N2·N3  n-gram draft, graph, K=8 / 최적 K(J2 결과), one-hot S4 vs one-hot FlashInfer
    """
    from bench.harness import run_meta
    host = socket.gethostname().split(".")[0]
    out_dir = RES / host
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{tag}runs.jsonl"
    tok, draft, target, V = load_pair(pair, "model", attn)
    prompts_all = load_prompts(tok, max(Bs) * sessions).cuda()
    gpu_name = torch.cuda.get_device_name(0)
    rng = random.Random(1)
    meta = {**run_meta(), "pair": pair, "sessions": sessions, "steps": steps, "attn": attn, "ngram": ngram,
            "k_from": k_tag, "ngk_from": ngk_tag, "configs": {}}
    with path.open("a") as f:
        for B in Bs:
            kb = best_k(k_tag, "s4", B, pair)
            kn = best_k(ngk_tag, "onehot+s4", B, pair)
            cfgs = [("L0", "model", "dynamic", 8, "softmax+flashinfer"), ("L1", "model", "dynamic", 8, "s4"),
                    ("L2-fi", "model", "graph", 8, "softmax+flashinfer"), ("L2", "model", "graph", 8, "s4"),
                    ("L3-fi", "model", "graph", kb, "softmax+flashinfer"), ("L3", "model", "graph", kb, "s4"),
                    ("N2-fi", "ngram", "graph", 8, "onehot+flashinfer"), ("N2", "ngram", "graph", 8, "onehot+s4"),
                    ("N3-fi", "ngram", "graph", kn, "onehot+flashinfer"), ("N3", "ngram", "graph", kn, "onehot+s4")]
            meta["configs"][str(B)] = cfgs
            verifies = {(s, K): Verify(s, B, K) for _, _, _, K, s in cfgs}
            decs, pool = {}, None
            try:
                for _, dk, m, K, s in cfgs:
                    if m != "graph":
                        continue
                    if (dk, K) not in decs:
                        decs[(dk, K)] = make_decoder(dk, draft, target, V, K, B, steps, verifies[(s, K)], attn, ngram)
                    dec = decs[(dk, K)]
                    if s not in dec.graphs:
                        dec.verify = verifies[(s, K)]
                        g = dec.capture(prompts_all[:B], seed=0, key=s, pool=pool)
                        pool = pool if pool is not None else g.pool()
                # 기록하지 않는 warmup 한 바퀴: 첫 실행 비용(cuBLAS·FlashInfer 초기화 등)이 측정에 섞이지 않게 (smoke에서 L0 2배)
                for label, dk, m, K, s in cfgs:
                    if m == "dynamic":
                        run_dynamic(draft, target, V, K, prompts_all[:B], verifies[(s, K)], 4, 0)
                    else:
                        decs[(dk, K)].verify = verifies[(s, K)]
                        run_static(decs[(dk, K)], prompts_all[:B], 4, 0, use_graph=True, key=s)
                for sess in range(sessions):
                    prompt = prompts_all[sess * B:(sess + 1) * B]
                    order = cfgs[:]
                    rng.shuffle(order)
                    for label, dk, m, K, s in order:
                        seed = 1000 * sess + B
                        v = verifies[(s, K)]
                        torch.cuda.reset_peak_memory_stats()
                        if m == "dynamic":
                            wall, gpu, ntok, acc = run_dynamic(draft, target, V, K, prompt, v, steps, seed)
                        else:
                            dec = decs[(dk, K)]
                            dec.verify = v
                            wall, gpu, ntok, acc = run_static(dec, prompt, steps, seed, use_graph=True, key=s)
                        peak = torch.cuda.max_memory_allocated() / 2**30
                        row = {"host": host, "gpu": gpu_name, "pair": pair, "B": B, "label": label, "draft": dk,
                               "mode": m, "K": K, "strategy": s, "session": sess, "steps": steps, "wall_s": wall,
                               "tokens": ntok, "mean_accept": acc, "peak_mem_gib": peak}
                        f.write(json.dumps(row) + "\n")
                        f.flush()
                        print(f"B={B:<3d} s{sess} {label:6s} {dk:5s} {m:7s} K={K} {s:20s} step={wall / steps * 1e3:8.2f} ms "
                              f"tok/s={ntok / wall:9.1f} acc={acc:.2f}", flush=True)
            except torch.OutOfMemoryError as e:
                print(f"OOM B={B}: {str(e)[:160]}", flush=True)
                f.write(json.dumps({"host": host, "gpu": gpu_name, "pair": pair, "B": B, "oom": True}) + "\n")
            finally:
                for d in decs.values():
                    d.graph, d.graphs = None, {}
                decs.clear()
                pool = None
                torch.cuda.empty_cache()
    (out_dir / f"{tag}meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {path}")


def _boot_ci(x, n=10000, seed=0):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float("nan"), float("nan")
    r = np.random.default_rng(seed)
    meds = np.median(x[r.integers(0, len(x), (n, len(x)))], axis=1)
    return float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def ladder_report(tag):
    """단계별 step 시간·tokens/s, 같은 세션 L0 대비 배율(median, bootstrap 95% CI), 같은 단계 안 S4/FlashInfer 배율."""
    rows = []
    for p in sorted(RES.glob(f"*/{tag}runs.jsonl")):
        rows += [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    for r in rows:
        if r.get("oom"):
            print(f"OOM: B={r['B']}")
    rows = [r for r in rows if not r.get("oom")]
    by = defaultdict(dict)  # (B, session) → label → row
    for r in rows:
        by[(r["B"], r["session"])][r["label"]] = r
    labels = sorted({r["label"] for r in rows}, key=lambda x: (x[0] != "L", x))
    out = []
    for B in sorted({r["B"] for r in rows}):
        sess = [v for (b, _), v in by.items() if b == B]
        for lab in labels:
            rs = [d[lab] for d in sess if lab in d]
            if not rs:
                continue
            step_ms = [r["wall_s"] / r["steps"] * 1e3 for r in rs]
            tps = [r["tokens"] / r["wall_s"] for r in rs]
            x_step = [d["L0"]["wall_s"] / d[lab]["wall_s"] for d in sess if lab in d and "L0" in d]
            x_tps = [(d[lab]["tokens"] / d[lab]["wall_s"]) / (d["L0"]["tokens"] / d["L0"]["wall_s"])
                     for d in sess if lab in d and "L0" in d]
            fi = lab + "-fi" if not lab.endswith("-fi") and lab not in ("L0", "L1") else None
            s4_gain = [d[fi]["wall_s"] / d[lab]["wall_s"] for d in sess if fi and lab in d and fi in d]
            lo, hi = _boot_ci(x_tps)
            glo, ghi = _boot_ci(s4_gain)
            r0 = rs[0]
            out.append({"B": B, "label": lab, "draft": r0["draft"], "mode": r0["mode"], "K": r0["K"],
                        "strategy": r0["strategy"], "sessions": len(rs), "step_ms": float(np.median(step_ms)),
                        "tokens_per_s": float(np.median(tps)), "mean_accept": float(np.mean([r["mean_accept"] for r in rs])),
                        "x_step_vs_L0": float(np.median(x_step)) if x_step else float("nan"),
                        "x_tps_vs_L0": float(np.median(x_tps)) if x_tps else float("nan"),
                        "x_tps_ci_low": lo, "x_tps_ci_high": hi,
                        "s4_step_gain_same_stage": float(np.median(s4_gain)) if s4_gain else float("nan"),
                        "s4_gain_ci_low": glo, "s4_gain_ci_high": ghi,
                        "peak_mem_gib": float(max(r["peak_mem_gib"] for r in rs))})
    dst = RES / f"{tag}summary.csv"
    with dst.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(f"B={r['B']:<3d} {r['label']:6s} {r['draft']:5s} {r['mode']:7s} K={r['K']} {r['strategy']:20s} "
              f"step={r['step_ms']:8.2f} ms tok/s={r['tokens_per_s']:8.1f} x_tps={r['x_tps_vs_L0']:5.2f} "
              f"[{r['x_tps_ci_low']:.2f},{r['x_tps_ci_high']:.2f}] S4gain={r['s4_step_gain_same_stage']:.3f} "
              f"[{r['s4_gain_ci_low']:.3f},{r['s4_gain_ci_high']:.3f}]")
    print(f"wrote {dst}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["measure", "report", "check", "ladder", "ladder-report"])
    ap.add_argument("--tag", default="graph_v1_")
    ap.add_argument("--pair", nargs="+", default=["0.5b-1.5b"], choices=list(E.PAIRS))
    ap.add_argument("--B", nargs="+", type=int, default=[1, 4, 16, 64])
    ap.add_argument("--K", nargs="+", type=int, default=[4, 8])
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--sessions", type=int, default=SESSIONS)
    ap.add_argument("--strategies", nargs="+", default=STRATEGIES)
    ap.add_argument("--modes", nargs="+", default=MODES, choices=MODES)
    ap.add_argument("--attn", default="sdpa", choices=["sdpa", "eager"])
    ap.add_argument("--draft", default="model", choices=["model", "ngram"])
    ap.add_argument("--ngram", type=int, default=3)
    ap.add_argument("--k-from", default="graph_k_v1_", help="ladder: 최적 K를 고를 J1 tag")
    ap.add_argument("--ngk-from", default="graph_ng_v1_", help="ladder: n-gram 최적 K를 고를 J2 tag")
    ap.add_argument("--fp32", action="store_true")
    a = ap.parse_args()
    if a.mode == "measure":
        measure(a.tag, a.pair, a.B, a.K, a.steps, a.strategies, a.modes, a.attn, a.draft, a.ngram, a.sessions)
    elif a.mode == "check":
        check(a.pair[0], a.B[0], a.K[0], a.steps, a.fp32, a.attn, a.draft, a.ngram)
    elif a.mode == "ladder":
        ladder(a.tag, a.k_from, a.ngk_from, a.B, a.pair[0], a.steps, a.sessions, a.attn, a.ngram)
    elif a.mode == "ladder-report":
        ladder_report(a.tag)
    else:
        report(a.tag)


if __name__ == "__main__":
    main()
