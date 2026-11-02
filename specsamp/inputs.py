"""Chain speculative sampling용 합성 입력 생성기.

target 분포 p [B,K+1,V]와 draft 분포 q [B,K,V]를 만들고, 후보 토큰은 반드시
q에서 실제로 샘플링한다(pre_analysis §2, §6). 수락률은 직접 지정하지 않고
q = (1-lam)*p + lam*r 의 lam으로 p/q 유사도만 조절한다. lam은 수락률이 아니므로
실제 수락 길이는 sampler 실행 결과로 기록한다.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class SpecInputs:
    cand_ids: torch.Tensor  # [B,K] int64, q에서 샘플링한 후보
    q: torch.Tensor  # [B,K,V] draft 분포
    p: torch.Tensor  # [B,K+1,V] target 분포 (마지막 행은 bonus용)
    lam: torch.Tensor  # [B,K] 위치별 혼합 계수
    seed: int

    @property
    def shape(self) -> tuple[int, int, int]:
        B, K, V = self.q.shape
        return B, K, V


def random_distribution(shape, *, scale: float, generator: torch.Generator,
                        device, dtype) -> torch.Tensor:
    """logits ~ N(0, scale^2) 의 softmax. scale이 클수록 분포가 뾰족해진다."""
    logits = torch.randn(shape, generator=generator, device=device, dtype=torch.float32) * scale
    return torch.softmax(logits, dim=-1).to(dtype)


def make_spec_inputs(B: int, K: int, V: int, lam: float | torch.Tensor = 0.5, *,
                     seed: int = 0, scale: float = 2.0, device="cuda",
                     dtype=torch.float32) -> SpecInputs:
    """합성 입력 한 묶음을 만든다.

    lam은 scalar 또는 [B,K]/[K] 텐서. 위치마다 lam을 다르게 주면 평균 수락률이
    같아도 거부 위치 패턴이 다른 입력을 만들 수 있다.
    """
    g = torch.Generator(device=device).manual_seed(seed)
    p = random_distribution((B, K + 1, V), scale=scale, generator=g, device=device, dtype=dtype)
    r = random_distribution((B, K, V), scale=scale, generator=g, device=device, dtype=dtype)

    lam_t = torch.as_tensor(lam, device=device, dtype=dtype).expand(B, K).contiguous()
    if (lam_t < 0).any() or (lam_t > 1).any():
        raise ValueError("lam must be in [0, 1]")
    q = (1 - lam_t[..., None]) * p[:, :K] + lam_t[..., None] * r
    q = q / q.sum(-1, keepdim=True)

    cand_ids = torch.multinomial(q.reshape(B * K, V).float(), 1, generator=g).reshape(B, K)
    return SpecInputs(cand_ids=cand_ids, q=q, p=p, lam=lam_t, seed=seed)


def make_uniforms(B: int, K: int, *, seed: int, device="cuda",
                  dtype=torch.float64) -> tuple[torch.Tensor, torch.Tensor]:
    """수락 판정용 u_accept [B,K]와 보정/bonus 샘플링용 u_sample [B].

    두 난수 스트림을 분리해 같은 수락 난수로 구현끼리 수락 길이를 대조할 수 있게 한다.
    """
    g = torch.Generator(device=device).manual_seed(seed)
    u_accept = torch.rand((B, K), generator=g, device=device, dtype=dtype)
    u_sample = torch.rand((B,), generator=g, device=device, dtype=dtype)
    return u_accept, u_sample
