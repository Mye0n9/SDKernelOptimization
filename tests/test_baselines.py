"""baseline 래퍼가 표준 chain speculative sampling 분포를 내는지 확인 (GPU 필요).

구현마다 난수 변환이 달라 token ID는 비교하지 않고, 첫 토큰 분포(= p_0)와
수락률(= 1 - TV(p_0, q_0))을 이론값과 비교한다.
"""
import pytest
import torch

from specsamp.baselines import SAMPLERS, accepted_len

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def tv(a, b):
    return 0.5 * (a - b).abs().sum().item()


def shared_problem(K: int, V: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    p = torch.softmax(torch.randn(K + 1, V, generator=g) * 1.5, -1)
    q = torch.softmax(torch.randn(K, V, generator=g) * 1.5, -1)
    return p.cuda(), q.cuda()


def draw(sampler, p_rows, q_rows, N: int, batch: int, seed: int):
    """N개 요청을 batch 크기로 나눠 실행하고 out_tokens를 모은다. 후보는 매번 q에서 샘플링."""
    K, V = q_rows.shape
    g = torch.Generator(device="cuda").manual_seed(seed)
    outs = []
    for _ in range(N // batch):
        cand = torch.multinomial(q_rows, batch, replacement=True, generator=g).T.contiguous()
        q = q_rows.expand(batch, K, V).contiguous()
        p = p_rows.expand(batch, K + 1, V).contiguous()
        outs.append(sampler(cand, q, p)(g).long())
    return torch.cat(outs)


@pytest.mark.parametrize("name,N,batch,tol", [
    ("reference", 200_000, 200_000, 0.008),
    ("flashinfer", 200_000, 200_000, 0.008),
    ("vllm", 200_000, 200_000, 0.008),
    ("wagner", 4_000, 1, 0.05),
    ("s1", 200_000, 50_000, 0.008),  # batch를 나눠 Philox offset 전진도 확인
    ("s2", 200_000, 50_000, 0.008),
    ("s3", 200_000, 50_000, 0.008),
])
def test_first_token_distribution(name, N, batch, tol):
    K, V = 3, 6
    p_rows, q_rows = shared_problem(K, V, seed=11)
    out = draw(SAMPLERS[name], p_rows, q_rows, N, batch, seed=12)

    assert out.shape == (N, K + 1)
    n = accepted_len(out)
    assert ((n >= 0) & (n <= K)).all()

    emp = torch.bincount(out[:, 0], minlength=V).double().cpu() / N
    assert tv(emp, p_rows[0].double().cpu()) < tol

    rate = (n >= 1).double().mean().item()
    assert abs(rate - (1 - tv(p_rows[0], q_rows[0]))) < tol
