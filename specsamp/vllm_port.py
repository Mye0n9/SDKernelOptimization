"""vLLM v1 rejection sampler의 stochastic 경로를 독립 실행하기 위한 이식본.

출처: vllm-project/vllm @ 5689c2790c911a55c75825aac5166305df0b591d
      vllm/v1/sample/rejection_sampler.py (Apache-2.0)

pre_analysis §3: 전체 엔진을 설치하지 않고 해당 sampler 경로만 독립 실행한다.
아래 Triton 커널은 원본에서 FLy/synthetic 분기와 warmup dispatcher만 제거했고,
나머지 연산은 원본과 같다. NO_DRAFT_PROBS 분기(n-gram 등 draft 확률이 없는 경우, q = one-hot)와
greedy 경로(rejection_greedy_sample_kernel)는 one-hot / greedy 측정용으로 원본과 같은 규칙으로 복원했다
(원본은 target 확률의 draft token 자리를 잠시 0으로 덮어쓰고 되돌린다. 여기서는 tl.where로 같은 값을 쓴다).
원본과 다른 점:
- 확률 입력을 받는다(측정 단위 A). 원본은 target logits에 softmax를 적용한다(단위 B).
- bonus 토큰은 원본 Sampler의 random 경로(probs / Exp(1) 의 argmax)를 torch로 재현한다.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

VLLM_COMMIT = "5689c2790c911a55c75825aac5166305df0b591d"
PLACEHOLDER_TOKEN_ID = -1
RECOVERED_BLOCK_SIZE = 8192  # 원본 _sample_recovered_tokens의 BLOCK_SIZE


@triton.jit
def sample_recovered_tokens_kernel(
    output_token_ids_ptr,  # [num_tokens]
    cu_num_draft_tokens_ptr,  # [batch_size]
    draft_token_ids_ptr,  # [num_tokens]
    draft_probs_ptr,  # [num_tokens, vocab_size] (NO_DRAFT_PROBS이면 사용 안 함)
    target_probs_ptr,  # [num_tokens, vocab_size]
    inv_q_ptr,  # [batch_size, vocab_size]
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
    NO_DRAFT_PROBS: tl.constexpr,
):
    req_idx = tl.program_id(0)
    start_idx = 0 if req_idx == 0 else tl.load(cu_num_draft_tokens_ptr + req_idx - 1)
    end_idx = tl.load(cu_num_draft_tokens_ptr + req_idx)
    num_draft_tokens = end_idx - start_idx

    # 원본과 같이 (요청, 위치)마다 program 하나: 모든 후보 위치의 보정 토큰을 미리 뽑는다.
    pos = tl.program_id(1)
    if pos >= num_draft_tokens:
        return
    token_idx = start_idx + pos

    max_val = tl.full((), float("-inf"), tl.float32)
    recovered_id = 0
    draft_token_id = tl.load(draft_token_ids_ptr + token_idx)
    for v in range(0, vocab_size, BLOCK_SIZE):
        vocab_offset = v + tl.arange(0, BLOCK_SIZE)
        vocab_mask = vocab_offset < vocab_size
        target_prob = tl.load(target_probs_ptr + token_idx * vocab_size + vocab_offset,
                              mask=vocab_mask, other=0.0)
        if NO_DRAFT_PROBS:
            # q = one-hot(draft token): residual은 target에서 draft token만 0
            prob = tl.where(vocab_offset == draft_token_id, 0.0, target_prob)
        else:
            draft_prob = tl.load(draft_probs_ptr + token_idx * vocab_size + vocab_offset,
                                 mask=vocab_mask, other=0.0)
            prob = tl.maximum(target_prob - draft_prob, 0.0)
        inv_q = tl.load(inv_q_ptr + req_idx * vocab_size + vocab_offset, mask=vocab_mask, other=0.0)
        score = prob * inv_q
        score = tl.where(vocab_mask, score, float("-inf"))
        local_max, local_id = tl.max(score, axis=0, return_indices=True)
        if local_max > max_val:
            max_val = local_max
            recovered_id = v + local_id
    recovered_id = tl.minimum(recovered_id, vocab_size - 1)
    tl.store(output_token_ids_ptr + token_idx, recovered_id)


@triton.jit
def rejection_random_sample_kernel(
    output_token_ids_ptr,  # [batch_size, max_spec_len + 1]
    cu_num_draft_tokens_ptr,  # [batch_size]
    draft_token_ids_ptr,  # [num_tokens]
    draft_probs_ptr,  # [num_tokens, vocab_size]
    target_probs_ptr,  # [num_tokens, vocab_size]
    bonus_token_ids_ptr,  # [batch_size]
    recovered_token_ids_ptr,  # [num_tokens]
    uniform_probs_ptr,  # [num_tokens]
    max_spec_len,
    vocab_size,
    NO_DRAFT_PROBS: tl.constexpr,
):
    req_idx = tl.program_id(0)
    start_idx = 0 if req_idx == 0 else tl.load(cu_num_draft_tokens_ptr + req_idx - 1)
    end_idx = tl.load(cu_num_draft_tokens_ptr + req_idx)
    num_draft_tokens = end_idx - start_idx

    rejected = False
    for pos in range(num_draft_tokens):
        if not rejected:
            draft_token_id = tl.load(draft_token_ids_ptr + start_idx + pos)
            uniform_prob = tl.load(uniform_probs_ptr + start_idx + pos)
            if NO_DRAFT_PROBS:
                draft_prob = 1
            else:
                draft_prob = tl.load(draft_probs_ptr + (start_idx + pos) * vocab_size + draft_token_id)
            target_prob = tl.load(target_probs_ptr + (start_idx + pos) * vocab_size + draft_token_id)
            accepted = draft_prob > 0 and target_prob / draft_prob >= uniform_prob
            if accepted:
                token_id = draft_token_id
            else:
                rejected = True
                token_id = tl.load(recovered_token_ids_ptr + start_idx + pos)
            tl.store(output_token_ids_ptr + req_idx * (max_spec_len + 1) + pos, token_id)
    if not rejected:
        bonus_token_id = tl.load(bonus_token_ids_ptr + req_idx)
        tl.store(output_token_ids_ptr + req_idx * (max_spec_len + 1) + num_draft_tokens,
                 bonus_token_id)


@triton.jit
def rejection_greedy_sample_kernel(
    output_token_ids_ptr,  # [batch_size, max_spec_len + 1]
    cu_num_draft_tokens_ptr,  # [batch_size]
    draft_token_ids_ptr,  # [num_tokens]
    target_argmax_ptr,  # [num_tokens]
    bonus_token_ids_ptr,  # [batch_size]
    max_spec_len,
):
    req_idx = tl.program_id(0)
    start_idx = 0 if req_idx == 0 else tl.load(cu_num_draft_tokens_ptr + req_idx - 1)
    end_idx = tl.load(cu_num_draft_tokens_ptr + req_idx)
    num_draft_tokens = end_idx - start_idx

    rejected = False
    for pos in range(num_draft_tokens):
        if not rejected:
            draft_token_id = tl.load(draft_token_ids_ptr + start_idx + pos)
            target_argmax_id = tl.load(target_argmax_ptr + start_idx + pos)
            tl.store(output_token_ids_ptr + req_idx * (max_spec_len + 1) + pos, target_argmax_id)
            if draft_token_id != target_argmax_id:
                rejected = True
    if not rejected:
        bonus_token_id = tl.load(bonus_token_ids_ptr + req_idx)
        tl.store(output_token_ids_ptr + req_idx * (max_spec_len + 1) + num_draft_tokens, bonus_token_id)


def vllm_greedy_verify(cand_ids: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """원본 greedy 경로: target logits(또는 확률)의 argmax → rejection_greedy_sample_kernel. 반환 [B,K+1] int32.

    원본에서 bonus 토큰은 Sampler의 greedy 경로(argmax)로 먼저 계산된다.
    """
    B, K = cand_ids.shape
    device = target.device
    target_argmax = target[:, :K].argmax(-1).reshape(-1).to(torch.int32)
    bonus_token_ids = target[:, K].argmax(-1).to(torch.int32)
    output_token_ids = torch.full((B, K + 1), PLACEHOLDER_TOKEN_ID, dtype=torch.int32, device=device)
    cu = torch.arange(1, B + 1, device=device, dtype=torch.int32) * K
    rejection_greedy_sample_kernel[(B,)](output_token_ids, cu, cand_ids.reshape(-1).to(torch.int32), target_argmax,
                                         bonus_token_ids, K)
    return output_token_ids


@dataclass
class VllmInputs:
    """vLLM이 sampler에 넘기는 layout. 원본에서는 엔진의 metadata 준비 단계에서 만들어진다."""
    draft_token_ids: torch.Tensor  # [B*K] int32
    cu_num_draft_tokens: torch.Tensor  # [B] int32
    draft_probs: torch.Tensor | None  # [B*K, V]. None이면 one-hot draft (원본 NO_DRAFT_PROBS)
    target_probs: torch.Tensor  # [B*K, V] (원본: target logits의 softmax 결과)
    bonus_probs: torch.Tensor  # [B, V] (원본: bonus logits의 softmax 결과)
    K: int

    @classmethod
    def from_chain(cls, cand_ids, q, p) -> "VllmInputs":
        B, K, V = q.shape
        return cls(draft_token_ids=cand_ids.reshape(-1).to(torch.int32),
                   cu_num_draft_tokens=torch.arange(1, B + 1, device=q.device, dtype=torch.int32) * K,
                   draft_probs=q.reshape(B * K, V).contiguous(),
                   target_probs=p[:, :K].reshape(B * K, V).contiguous(),
                   bonus_probs=p[:, K].contiguous(), K=K)

    @classmethod
    def from_chain_onehot(cls, cand_ids, p) -> "VllmInputs":
        """draft 확률 없이(n-gram 등) 후보 token만 있는 경우."""
        B, K1, V = p.shape
        K = K1 - 1
        return cls(draft_token_ids=cand_ids.reshape(-1).to(torch.int32),
                   cu_num_draft_tokens=torch.arange(1, B + 1, device=p.device, dtype=torch.int32) * K,
                   draft_probs=None, target_probs=p[:, :K].reshape(B * K, V).contiguous(),
                   bonus_probs=p[:, K].contiguous(), K=K)


def vllm_rejection_sample(x: VllmInputs, generator: torch.Generator | None = None) -> torch.Tensor:
    """원본 rejection_sample()의 all-random 경로와 같은 순서로 실행한다. 반환 [B,K+1] int32."""
    B, V = x.bonus_probs.shape
    K = x.K
    device = x.bonus_probs.device
    draft_token_ids, cu_num_draft_tokens = x.draft_token_ids, x.cu_num_draft_tokens
    draft_probs, target_probs = x.draft_probs, x.target_probs

    # Sampler(bonus): probs / Exp(1) 의 argmax. 원본은 수락 판정 전에 항상 계산한다.
    bonus_noise = torch.empty((B, V), device=device, dtype=torch.float32).exponential_(generator=generator)
    bonus_token_ids = x.bonus_probs.div(bonus_noise).argmax(-1)

    output_token_ids = torch.full((B, K + 1), PLACEHOLDER_TOKEN_ID, dtype=torch.int32, device=device)
    uniform_probs = torch.rand((B * K,), dtype=torch.float64, device=device, generator=generator)

    inv_q = torch.empty((B, V), dtype=torch.float32, device=device).exponential_(generator=generator)
    inv_q = inv_q.reciprocal()
    recovered_token_ids = torch.empty_like(draft_token_ids)
    no_draft = draft_probs is None
    dp = target_probs if no_draft else draft_probs  # NO_DRAFT_PROBS이면 읽지 않는 자리표시
    sample_recovered_tokens_kernel[(B, K)](
        recovered_token_ids, cu_num_draft_tokens, draft_token_ids, dp, target_probs, inv_q, V,
        BLOCK_SIZE=RECOVERED_BLOCK_SIZE, NO_DRAFT_PROBS=no_draft)

    rejection_random_sample_kernel[(B,)](
        output_token_ids, cu_num_draft_tokens, draft_token_ids, dp, target_probs,
        bonus_token_ids, recovered_token_ids, uniform_probs, K, V, NO_DRAFT_PROBS=no_draft)
    return output_token_ids
