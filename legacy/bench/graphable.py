"""CUDA Graph로 capture할 수 있는 호출과 capture 도구.

- 각 prepare(*args, seed) -> 인자 없는 callable. generator 객체 대신 고정 seed를 넘겨
  호출 안에서 CPU가 RNG 상태를 읽고 쓰지 않게 한다(graph capture 조건).
- seed는 입력 묶음마다 다르게 준다. graph 하나는 replay마다 같은 uniform을 쓰므로,
  묶음 수만큼 서로 다른 난수가 생긴다. vLLM 이식본은 기본 CUDA generator를 쓰며
  torch가 replay마다 Philox offset을 전진시킨다.
- 측정 기준(overhead 실험 결론): 구현 간 비교는 graph replay 시간(= CPU launch 비용을 뺀 GPU 시간),
  Python API 그대로의 비용은 eager 시간으로 따로 보고한다.
"""
from __future__ import annotations

import torch

from specsamp import kernels
from specsamp.vllm_port import VllmInputs, vllm_greedy_verify, vllm_rejection_sample


def _fi(cand, q, p, seed=0):
    import flashinfer
    c32 = cand.int()
    return lambda: flashinfer.sampling.chain_speculative_sampling(q, c32, p, seed=seed, offset=0)[0]


def _vllm(cand, q, p, seed=0):
    x = VllmInputs.from_chain(cand, q, p)
    return lambda: vllm_rejection_sample(x, generator=None)


def _fi_logits(cand, d, t, seed=0):
    import flashinfer
    c32 = cand.int()
    return lambda: flashinfer.sampling.chain_speculative_sampling(
        torch.softmax(d.float(), -1), c32, torch.softmax(t.float(), -1), seed=seed, offset=0)[0]


def _vllm_logits(cand, d, t, seed=0):
    B, K, V = d.shape
    ids = cand.reshape(-1).int()
    cu = torch.arange(1, B + 1, device=cand.device, dtype=torch.int32) * K

    def call():
        q, p = torch.softmax(d.float(), -1), torch.softmax(t.float(), -1)
        return vllm_rejection_sample(VllmInputs(ids, cu, q.view(B * K, V), p[:, :K].reshape(B * K, V), p[:, K], K))
    return call


FIXED = {
    "A": {"flashinfer": _fi, "vllm": _vllm,
          "s1": lambda c, q, p, seed=0: lambda: kernels.s1_eager(c, q, p, seed=seed, offset=0)[0],
          "s2": lambda c, q, p, seed=0: lambda: kernels.s2_lazy(c, q, p, seed=seed, offset=0)[0],
          "s3": lambda c, q, p, seed=0: lambda: kernels.s3_multiblock(c, q, p, seed=seed, offset=0)[0]},
    "B": {"softmax+flashinfer": _fi_logits, "softmax+vllm": _vllm_logits,
          "s4": lambda c, d, t, seed=0: lambda: kernels.s4_logits(c, d, t, seed=seed, offset=0)[0]},
}


# ------------------------------------------------------------ one-hot draft (n-gram / prompt lookup)
# 입력: (cand [B,K], p [B,K+1,V]) 또는 (cand, t logits [B,K+1,V]). draft 확률이 없다.
# - FlashInfer는 draft 확률 텐서가 필요하므로 one-hot q를 호출마다 만든다(엔진이 실제로 치르는 비용).
# - vLLM은 원본 NO_DRAFT_PROBS 경로(q 없이 처리).
# - 우리 커널: dense 경로(one-hot q를 만들어 넘김, ablation)와 one-hot 경로(q 없이).

ONEHOT_LOGIT = -1.0e4  # one-hot draft logits: 후보 0, 나머지 -1e4 (exp 하면 0)


def onehot_q(cand, V, dtype=torch.float32):
    return torch.zeros(*cand.shape, V, device=cand.device, dtype=dtype).scatter_(-1, cand[..., None], 1.0)


def onehot_logits(cand, V, dtype=torch.bfloat16):
    return torch.full((*cand.shape, V), ONEHOT_LOGIT, device=cand.device, dtype=dtype).scatter_(
        -1, cand[..., None], 0.0)


def _fi_onehot(cand, p, seed=0):
    import flashinfer
    c32 = cand.int()
    V = p.shape[-1]
    return lambda: flashinfer.sampling.chain_speculative_sampling(onehot_q(cand, V, p.dtype), c32, p,
                                                                  seed=seed, offset=0)[0]


def _vllm_onehot(cand, p, seed=0):
    x = VllmInputs.from_chain_onehot(cand, p)
    return lambda: vllm_rejection_sample(x, generator=None)


def _dense_onehot(fn):
    return lambda cand, p, seed=0: (lambda: fn(cand, onehot_q(cand, p.shape[-1], p.dtype), p, seed=seed, offset=0)[0])


def _fi_onehot_logits(cand, t, seed=0):
    import flashinfer
    c32 = cand.int()
    V = t.shape[-1]
    return lambda: flashinfer.sampling.chain_speculative_sampling(onehot_q(cand, V), c32, torch.softmax(t.float(), -1),
                                                                  seed=seed, offset=0)[0]


def _vllm_onehot_logits(cand, t, seed=0):
    B, K1, V = t.shape
    K = K1 - 1
    ids = cand.reshape(-1).int()
    cu = torch.arange(1, B + 1, device=cand.device, dtype=torch.int32) * K

    def call():
        p = torch.softmax(t.float(), -1)
        return vllm_rejection_sample(VllmInputs(ids, cu, None, p[:, :K].reshape(B * K, V), p[:, K], K))
    return call


FIXED_ONEHOT = {
    "A": {"flashinfer": _fi_onehot, "vllm": _vllm_onehot,
          "s1": _dense_onehot(kernels.s1_eager), "s2": _dense_onehot(kernels.s2_lazy),
          "s3": _dense_onehot(kernels.s3_multiblock),
          "s1_onehot": lambda c, p, seed=0: lambda: kernels.s1_eager_onehot(c, p, seed=seed, offset=0)[0],
          "s2_onehot": lambda c, p, seed=0: lambda: kernels.s2_lazy_onehot(c, p, seed=seed, offset=0)[0],
          "s3_onehot": lambda c, p, seed=0: lambda: kernels.s3_multiblock_onehot(c, p, seed=seed, offset=0)[0]},
    "B": {"softmax+flashinfer": _fi_onehot_logits, "softmax+vllm": _vllm_onehot_logits,
          "s4": lambda c, t, seed=0: lambda: kernels.s4_logits(c, onehot_logits(c, t.shape[-1], t.dtype), t,
                                                               seed=seed, offset=0)[0],
          "s4_onehot": lambda c, t, seed=0: lambda: kernels.s4_logits_onehot(c, t, seed=seed, offset=0)[0]},
}

# ------------------------------------------------------------ greedy 검증 (temperature 0)
# 입력: (cand [B,K], t logits [B,K+1,V]). 결정적이므로 seed는 쓰지 않는다.
FIXED_GREEDY = {
    "B": {"vllm_greedy": lambda c, t, seed=0: lambda: vllm_greedy_verify(c, t),
          "greedy": lambda c, t, seed=0: lambda: kernels.greedy_verify(c, t)[0]},
}


def capture(calls, *, share_pool: bool = True):
    """호출마다 CUDA Graph 하나를 만들어 replay 함수 목록을 돌려준다. 실패하면 (None, 사유).

    share_pool: 같은 전략의 graph들이 메모리 pool을 공유한다. 순차 replay만 하고
    출력을 다음 graph의 입력으로 쓰지 않으므로 안전하며, 큰 B에서 메모리를 아낀다.
    """
    graphs = []
    try:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for c in calls[:3]:
                c()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        pool = torch.cuda.graph_pool_handle() if share_pool else None
        for c in calls:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool):
                c()
            graphs.append(g)
    except Exception as ex:  # noqa: BLE001 — capture 불가 사유를 결과에 남긴다
        torch.cuda.synchronize()
        return None, f"{type(ex).__name__}: {str(ex).splitlines()[0][:120]}"
    torch.cuda.synchronize()
    # replay 함수가 callable(과 그것이 잡고 있는 입력 사본: cand.int(), VllmInputs 등)을 계속 참조해야 한다.
    # 그렇지 않으면 capture 뒤 사본이 해제되고, 그 주소를 다른 할당이 재사용해 replay가 해제된 메모리를 읽는다.
    return [(lambda g=g, c=c: g.replay()) for g, c in zip(graphs, calls)], ""
