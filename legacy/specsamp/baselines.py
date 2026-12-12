"""비교 기준 구현을 같은 입출력 형식으로 감싼다.

각 sampler는 prepare(cand_ids [B,K] int64, q [B,K,V], p [B,K+1,V]) -> run(generator)이다.
- prepare: 구현별 입력 layout/dtype 변환. 실제 엔진에서는 sampler 이전에 이미 그 형식으로
  존재하므로 측정 구간 밖에 둔다.
- run: 측정 대상. out_tokens [B,K+1] (확정 토큰, 사용하지 않는 자리는 -1)를 반환한다.
난수는 각 구현이 자체 방식으로 생성하므로 구현 간 비교는 token ID가 아니라 분포로 한다.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Callable

import torch
from torch.utils.cpp_extension import load

from specsamp.reference import reference_chain_sampling
from specsamp.vllm_port import VllmInputs, vllm_rejection_sample

ROOT = Path(__file__).resolve().parents[1]
WAGNER_DIR = ROOT / "third_party" / "optimized-speculative-sampling"

Run = Callable[[torch.Generator | None], torch.Tensor]


def accepted_len(out_tokens: torch.Tensor) -> torch.Tensor:
    return (out_tokens >= 0).sum(-1) - 1


def prepare_reference(cand_ids, q, p) -> Run:
    B, K = cand_ids.shape

    def run(generator=None):
        u_accept = torch.rand((B, K), device=q.device, dtype=torch.float64, generator=generator)
        u_sample = torch.rand((B,), device=q.device, dtype=torch.float64, generator=generator)
        return reference_chain_sampling(cand_ids, q, p, u_accept, u_sample).out_tokens

    return run


def prepare_flashinfer(cand_ids, q, p) -> Run:
    import flashinfer

    cand32 = cand_ids.to(torch.int32)

    def run(generator=None):
        out, _, _ = flashinfer.sampling.chain_speculative_sampling(q, cand32, p, generator=generator)
        return out

    return run


def prepare_vllm(cand_ids, q, p) -> Run:
    x = VllmInputs.from_chain(cand_ids, q, p)
    return lambda generator=None: vllm_rejection_sample(x, generator=generator)


@lru_cache(maxsize=1)
def _wagner_ext():
    return load(name="wagner_speculative_sampling_fp32",
                sources=[str(WAGNER_DIR / "main.cpp"), str(WAGNER_DIR / "speculative_sampling_fp32.cu")],
                extra_cuda_cflags=["-O3", "-lineinfo"], verbose=False)


def prepare_wagner(cand_ids, q, p) -> Run:
    """Wagner et al. exact FP32 커널(speculative_sampling_fp32.cu).

    원본은 logits를 받아 내부에서 softmax를 계산하므로 log 확률을 넘긴다(softmax(log p) = p).
    원본 인덱싱과 `.item()` 기반 n_matches는 batch 1만 올바르게 처리하므로 B=1만 허용한다.
    난수는 torch 전역 RNG를 쓴다(generator 인자 무시).
    """
    B, K, V = q.shape
    if B != 1:
        raise ValueError("Wagner exact kernel supports batch size 1 only")
    ext = _wagner_ext()
    q_logits, p_logits = q.log().contiguous(), p.log().contiguous()

    def run(generator=None):
        valid, n_matches = ext.sampling_cuda(cand_ids, q_logits, K, p_logits, False, K)
        out = torch.full((1, K + 1), -1, dtype=torch.long, device=q.device)
        out[0, : n_matches + 1] = valid.reshape(-1)
        return out

    return run


def _kernels():
    from specsamp import kernels  # CUDA extension JIT 빌드는 처음 쓸 때만
    return kernels


SAMPLERS: dict[str, Callable[..., Run]] = {
    "reference": prepare_reference,
    "flashinfer": prepare_flashinfer,
    "vllm": prepare_vllm,
    "wagner": prepare_wagner,
    "s1": lambda cand_ids, q, p: _kernels().prepare_s1(cand_ids, q, p),
    "s2": lambda cand_ids, q, p: _kernels().prepare_s2(cand_ids, q, p),
    "s3": lambda cand_ids, q, p: _kernels().prepare_s3(cand_ids, q, p),
}


# ------------------------------------------------------------ logits -> tokens (측정 단위 B)
# prepare(cand_ids [B,K], draft_logits [B,K,V], target_logits [B,K+1,V]) -> run(generator).
# 확률 기반 sampler는 측정 구간 안에서 FP32 softmax를 먼저 계산한다(share_map의 T_softmax와 같은 연산).


def _softmax_probs(d_logits, t_logits, dtype=torch.float32):
    return torch.softmax(d_logits.to(dtype), -1), torch.softmax(t_logits.to(dtype), -1)


def prepare_reference_logits(cand_ids, d_logits, t_logits) -> Run:
    q, p = _softmax_probs(d_logits, t_logits, torch.float64)
    return prepare_reference(cand_ids, q, p)


def prepare_flashinfer_logits(cand_ids, d_logits, t_logits) -> Run:
    import flashinfer

    cand32 = cand_ids.to(torch.int32)

    def run(generator=None):
        q, p = _softmax_probs(d_logits, t_logits)
        out, _, _ = flashinfer.sampling.chain_speculative_sampling(q, cand32, p, generator=generator)
        return out

    return run


def prepare_vllm_logits(cand_ids, d_logits, t_logits) -> Run:
    B, K, V = d_logits.shape
    draft_ids = cand_ids.reshape(-1).to(torch.int32)
    cu = torch.arange(1, B + 1, device=cand_ids.device, dtype=torch.int32) * K

    def run(generator=None):
        q, p = _softmax_probs(d_logits, t_logits)
        x = VllmInputs(draft_token_ids=draft_ids, cu_num_draft_tokens=cu, draft_probs=q.view(B * K, V),
                       target_probs=p[:, :K].reshape(B * K, V), bonus_probs=p[:, K], K=K)
        return vllm_rejection_sample(x, generator=generator)

    return run


LOGIT_SAMPLERS: dict[str, Callable[..., Run]] = {
    "reference": prepare_reference_logits,
    "softmax+flashinfer": prepare_flashinfer_logits,
    "softmax+vllm": prepare_vllm_logits,
    "s4": lambda cand_ids, d, t: _kernels().prepare_s4(cand_ids, d, t),
}
