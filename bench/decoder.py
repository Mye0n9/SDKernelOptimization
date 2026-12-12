"""step 전체를 CUDA Graph 하나로 실행하는 speculative decoding loop (HF transformers 모델 + StaticCache).

step = draft K회(Gumbel-max 샘플링) → target 1회(K+1 토큰) → 검증(bench.common.Verifier) → 상태 갱신.
graph가 되려면
- 모양 고정: StaticCache(최대 길이 미리 할당). step마다 두 cache 모두 K+1칸씩 늘어난다
  (draft [pend, cur, d1..d_{K-1}], target [cur, d1..dK]) → 쓰기 위치가 모든 요청에 같다.
  거부된 칸은 지우지 않고 유효 mask [B, M]에서 0으로 둔다.
- mask: 4D mask를 직접 만들어 {"full_attention": mask}로 넘긴다 → HF mask 생성 코드(CPU 분기)를 건너뜀.
- CPU 동기화 없음: 수락 길이·다음 입력·mask·위치 갱신을 모두 GPU 텐서 in-place 연산으로.
- 난수: 기본 CUDA generator(graph replay마다 Philox offset이 자동 전진).
한계: attention이 항상 최대 길이 M칸을 읽는다(유효하지 않은 칸은 mask로 가림).
"""
from __future__ import annotations

import torch

PROMPT_LEN = 256     # 요청마다 ShareGPT prompt의 마지막 256토큰
CAPTURE_WARMUP = 3


def gumbel_sample(lg: torch.Tensor) -> torch.Tensor:
    """lg [B,V] → 토큰 [B]. argmax(l − log E), E~Exp(1) ⇔ softmax(l)에서 sampling."""
    e = torch.empty(lg.shape, dtype=torch.float32, device=lg.device).exponential_()
    return (lg.float() - e.clamp_min_(1e-30).log()).argmax(-1)


def load_model(name: str, dtype=torch.bfloat16, attn: str = "sdpa"):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(name, dtype=dtype, attn_implementation=attn).cuda().eval()


def load_prompts(tok, n: int) -> torch.Tensor:
    """ShareGPT prompt n개, 각각 마지막 PROMPT_LEN 토큰 [n, PROMPT_LEN]. 조건을 만족하는 prompt가 모자라면 순환."""
    from bench.dump import prompts
    out = []
    for text in prompts("sharegpt", 20000):
        ids = tok(text).input_ids
        if len(ids) >= PROMPT_LEN:
            out.append(ids[-PROMPT_LEN:])
        if len(out) == n:
            break
    if len(out) < n:
        print(f"prompt {len(out)}개 → {n}개로 순환", flush=True)
        out = [out[i % len(out)] for i in range(n)]
    return torch.tensor(out, dtype=torch.long)


def max_len_for(K: int, steps: int) -> int:
    """StaticCache 최대 길이. mask 마지막 차원이 64의 배수여야 memory-efficient SDPA가 padding 복사를 안 한다."""
    n = PROMPT_LEN + (CAPTURE_WARMUP + steps + 2) * (K + 1)
    return (n + 63) // 64 * 64


class StaticDecoder:
    """모든 상태를 고정 주소 텐서에 두고 in-place로만 갱신한다 → step()을 그대로 graph로 capture할 수 있다."""

    def __init__(self, draft, target, V: int, K: int, B: int, max_len: int, verify, attn: str = "sdpa"):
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
        self.graph = None   # 기본 graph (capture()가 key 없이 잡은 것)
        self.graphs = {}    # key → graph (같은 decoder·cache로 검증기만 다른 graph 여러 개)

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
        self.n.copy_(n)
        self.tok_sum.add_((n + 1).sum())
        self.acc_sum.add_(n.sum())
        self.P.add_(n + 1)
        self.cur.copy_(y)
        self.slot.add_(K + 1)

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
