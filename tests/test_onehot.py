"""one-hot draft 경로(*_onehot)와 greedy 검증 커널의 정확성 (GPU 필요).

1) one-hot 경로 = dense 경로에 one-hot q를 넘긴 결과 = FP64 reference (같은 uniform).
2) greedy_verify = torch.argmax 기준 결과 = vLLM greedy 경로(이식본). bf16 동률은 첫 index 규칙.
3) PLD(prompt lookup) 후보 생성기 단위 검사 (CPU).
"""
import pytest
import torch

from bench.spec_workloads import prompt_lookup
from specsamp.inputs import make_spec_inputs, make_uniforms
from specsamp.reference import reference_chain_sampling

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

if torch.cuda.is_available():
    from bench.graphable import onehot_q
    from specsamp import kernels


def uniforms32(B, K, seed):
    ua, us = make_uniforms(B, K, seed=seed)
    return ua.float(), us.float()


def assert_matches(out, n, ref, B):
    tol = 1 + int(0.001 * B)
    assert (n.long() != ref.accepted_len).sum().item() <= tol
    assert (out != ref.out_tokens).any(-1).sum().item() <= tol


ONEHOT_CASES = [(1, 4, 32000), (16, 8, 151936), (64, 2, 1001), (32, 8, 49152)]  # 1001: scalar 경로


@cuda
@pytest.mark.parametrize("stage", ["s1", "s2", "s3"])
@pytest.mark.parametrize("B,K,V", ONEHOT_CASES)
def test_prob_onehot_matches_dense_and_reference(stage, B, K, V):
    x = make_spec_inputs(B, K, V, lam=0.5, seed=B + K)
    p = x.p
    q1 = onehot_q(x.cand_ids, V)
    ua, us = uniforms32(B, K, seed=3)
    ref = reference_chain_sampling(x.cand_ids, q1.double(), p.double(), ua.double(), us.double())
    dense = {"s1": kernels.s1_eager, "s2": kernels.s2_lazy, "s3": kernels.s3_multiblock}[stage]
    onehot = {"s1": kernels.s1_eager_onehot, "s2": kernels.s2_lazy_onehot, "s3": kernels.s3_multiblock_onehot}[stage]
    out_d, n_d = dense(x.cand_ids, q1, p, ua, us)
    out_o, n_o = onehot(x.cand_ids, p, ua, us)
    assert_matches(out_o, n_o, ref, B)
    assert torch.equal(out_d, out_o) and torch.equal(n_d, n_o)


@cuda
@pytest.mark.parametrize("B,K,V", ONEHOT_CASES)
@pytest.mark.parametrize("G", [None, 1, 3])
def test_logits_onehot_matches_reference(B, K, V, G):
    g = torch.Generator(device="cuda").manual_seed(B * K)
    t = (torch.randn(B, K + 1, V, generator=g, device="cuda") * 2).bfloat16()
    cand = torch.multinomial(torch.softmax(t[:, :K].float(), -1).reshape(B * K, V), 1, generator=g).reshape(B, K)
    ua, us = uniforms32(B, K, seed=5)
    p = torch.softmax(t.double(), -1)
    ref = reference_chain_sampling(cand, onehot_q(cand, V, torch.float64), p, ua.double(), us.double())
    out, n, lse = kernels.s4_logits_onehot(cand, t, ua, us, lse_split=G, return_lse=True)
    assert lse.shape == (B, K + 1)
    torch.testing.assert_close(lse.double(), t.double().logsumexp(-1), rtol=1e-5, atol=1e-4)
    assert_matches(out, n, ref, B)


@cuda
def test_onehot_accepts_with_probability_p_of_x():
    """q = one-hot이면 첫 후보 수락률은 p_0(x_0). 커널 내부 Philox로 분포 검사."""
    B, K, V = 200_000, 1, 64
    g = torch.Generator(device="cuda").manual_seed(0)
    p = torch.softmax(torch.randn(1, K + 1, V, generator=g, device="cuda"), -1).expand(B, -1, -1).contiguous()
    cand = torch.full((B, K), 7, dtype=torch.long, device="cuda")
    _, n = kernels.s2_lazy_onehot(cand, p, seed=1)
    rate = n.float().mean().item()
    assert abs(rate - p[0, 0, 7].item()) < 4e-3


def greedy_reference(cand, t):
    B, K = cand.shape
    am = t.argmax(-1)
    acc = (cand == am[:, :K]).long().cumprod(-1).sum(-1)
    ref = torch.full((B, K + 1), -1, dtype=torch.long, device=t.device)
    for b in range(B):
        j = acc[b].item()
        ref[b, :j] = cand[b, :j]
        ref[b, j] = am[b, j]
    return ref, acc


@cuda
@pytest.mark.parametrize("B,K,V", [(1, 4, 32000), (16, 8, 151936), (64, 2, 1001), (8, 8, 49152)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("G", [None, 1, 5])
def test_greedy_matches_argmax_reference(B, K, V, dtype, G):
    g = torch.Generator(device="cuda").manual_seed(B + K)
    t = (torch.randn(B, K + 1, V, generator=g, device="cuda") * 3).to(dtype)
    am = t.argmax(-1)
    cand = am[:, :K].clone()
    flip = torch.rand(B, K, generator=g, device="cuda") < 0.3  # 일부 위치는 일부러 틀리게
    cand[flip] = (cand[flip] + 1) % V
    ref, acc = greedy_reference(cand, t)
    out, n = kernels.greedy_verify(cand, t, row_split=G)
    assert torch.equal(out, ref) and torch.equal(n.long(), acc)


@cuda
def test_greedy_ties_take_first_index():
    B, K, V = 4, 2, 4096
    t = torch.zeros(B, K + 1, V, device="cuda", dtype=torch.bfloat16)
    t[..., 100] = 1.0
    t[..., 3000] = 1.0  # 같은 최댓값: torch.argmax처럼 100을 골라야 한다
    cand = torch.full((B, K), 100, dtype=torch.long, device="cuda")
    out, n = kernels.greedy_verify(cand, t, row_split=4)
    assert (n == K).all() and (out[:, K] == 100).all()


@cuda
def test_greedy_matches_vllm_port():
    from specsamp.vllm_port import vllm_greedy_verify
    B, K, V = 32, 8, 151936
    g = torch.Generator(device="cuda").manual_seed(9)
    t = torch.randn(B, K + 1, V, generator=g, device="cuda").bfloat16()
    cand = t.argmax(-1)[:, :K].clone()
    cand[:, 3] = (cand[:, 3] + 1) % V
    out, _ = kernels.greedy_verify(cand, t)
    assert torch.equal(out, vllm_greedy_verify(cand, t).long())


def test_prompt_lookup():
    toks = [1, 2, 3, 9, 9, 1, 2, 3]  # 마지막 3-gram (1,2,3)이 앞에 있고 그 뒤가 9, 9, 1, ...
    cand, hit = prompt_lookup(toks, 4)
    assert hit and cand == [9, 9, 1, 2]
    cand, hit = prompt_lookup([5, 6, 7], 3)  # 일치 없음 → 마지막 token 반복
    assert not hit and cand == [7, 7, 7]
