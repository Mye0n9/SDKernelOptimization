"""FP64 참조 구현: 표준 token-wise chain speculative sampling (Leviathan et al., 2023).

- 후보 x_i는 i=0..K-1 순서로 u_i < min(1, p_i(x_i)/q_i(x_i)) 이면 수락한다.
- 최초 거부 위치 j에서는 max(p_j - q_j, 0)에 비례하는 분포에서 보정 토큰을 뽑는다.
- 모두 수락하면 p_K에서 bonus 토큰을 뽑는다.
- 보정/bonus 샘플링은 CDF 역변환(u_sample)을 쓴다. 다른 변환(Gumbel 등)을 쓰는 구현과는
  token ID가 아니라 분포로 비교해야 한다(pre_analysis §7).

속도가 아니라 정확성 기준이므로 단순하게 작성한다.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class SamplerOutput:
    accepted_len: torch.Tensor  # [B] 수락된 후보 수 (0..K)
    out_tokens: torch.Tensor  # [B,K+1] 확정 토큰, 사용하지 않는 자리는 -1
    zero_residual: torch.Tensor  # [B] 거부됐는데 residual mass가 0이었던 요청 (수치 경계)


def accept_mask(cand_ids: torch.Tensor, q: torch.Tensor, p: torch.Tensor,
                u_accept: torch.Tensor) -> torch.Tensor:
    """[B,K] bool. 각 후보가 (앞 후보와 무관하게) 수락 조건을 만족하는지."""
    K = cand_ids.shape[1]
    idx = cand_ids[..., None]
    q_x = q.double().gather(-1, idx).squeeze(-1)
    p_x = p[:, :K].double().gather(-1, idx).squeeze(-1)
    return u_accept.double() < torch.clamp(p_x / q_x, max=1.0)


def inverse_cdf_sample(weights: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """weights [B,V] (비정규화 가능)에서 u [B]로 CDF 역변환 샘플링."""
    cdf = weights.cumsum(-1)
    target = (u * cdf[:, -1])[:, None]
    tok = torch.searchsorted(cdf, target, right=True).squeeze(-1)
    return tok.clamp_(max=weights.shape[-1] - 1)


def reference_chain_sampling(cand_ids: torch.Tensor, q: torch.Tensor, p: torch.Tensor,
                             u_accept: torch.Tensor, u_sample: torch.Tensor) -> SamplerOutput:
    B, K = cand_ids.shape
    acc = accept_mask(cand_ids, q, p, u_accept)
    accepted_len = acc.long().cumprod(-1).sum(-1)  # 앞에서부터 연속 수락된 개수

    rows = torch.arange(B, device=cand_ids.device)
    rejected = accepted_len < K
    j = accepted_len.clamp(max=K - 1)
    residual = torch.clamp(p[rows, j].double() - q[rows, j].double(), min=0.0)
    zero_residual = rejected & (residual.sum(-1) <= 0)
    # 이론상 거부가 일어났다면 residual mass > 0 이다. 0이면 p_j == q_j인 수치 경계이므로
    # p_j에서 뽑고 플래그로 따로 보고한다.
    residual = torch.where(zero_residual[:, None], p[rows, j].double(), residual)

    weights = torch.where(rejected[:, None], residual, p[:, K].double())
    new_tok = inverse_cdf_sample(weights, u_sample.double())

    out = torch.full((B, K + 1), -1, dtype=torch.long, device=cand_ids.device)
    pos = torch.arange(K + 1, device=cand_ids.device)[None, :]
    keep = pos < accepted_len[:, None]
    out[:, :K] = torch.where(keep[:, :K], cand_ids, out[:, :K])
    out[rows, accepted_len] = new_tok
    return SamplerOutput(accepted_len=accepted_len, out_tokens=out, zero_residual=zero_residual)
