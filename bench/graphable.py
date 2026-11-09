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
from specsamp.vllm_port import VllmInputs, vllm_rejection_sample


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
