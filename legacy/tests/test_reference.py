"""FP64 참조 구현과 입력 생성기의 정확성 검사 (CPU에서 실행)."""
import torch

from specsamp.inputs import make_spec_inputs, make_uniforms
from specsamp.reference import reference_chain_sampling

DEV = "cpu"


def tv(a: torch.Tensor, b: torch.Tensor) -> float:
    return 0.5 * (a - b).abs().sum().item()


def shared_inputs(p_rows: torch.Tensor, q_rows: torch.Tensor, N: int, seed: int):
    """하나의 (p,q)를 N개 요청에 복제하고 후보를 q에서 샘플링한다."""
    K, V = q_rows.shape
    p = p_rows.expand(N, K + 1, V)
    q = q_rows.expand(N, K, V)
    g = torch.Generator().manual_seed(seed)
    cand = torch.multinomial(q_rows, N, replacement=True, generator=g).T.contiguous()
    u_acc, u_s = make_uniforms(N, K, seed=seed + 1, device=DEV)
    return cand, q, p, u_acc, u_s


def test_inputs_shapes_and_support():
    x = make_spec_inputs(4, 3, 50, lam=0.3, seed=1, device=DEV, dtype=torch.float64)
    assert x.q.shape == (4, 3, 50) and x.p.shape == (4, 4, 50) and x.cand_ids.shape == (4, 3)
    torch.testing.assert_close(x.q.sum(-1), torch.ones(4, 3, dtype=torch.float64))
    assert (x.q.gather(-1, x.cand_ids[..., None]) > 0).all()


def test_identical_distributions_accept_all():
    x = make_spec_inputs(64, 4, 100, lam=0.0, seed=2, device=DEV, dtype=torch.float64)
    u_acc, u_s = make_uniforms(64, 4, seed=3, device=DEV)
    out = reference_chain_sampling(x.cand_ids, x.q, x.p, u_acc * 0.999, u_s)
    assert (out.accepted_len == 4).all()
    torch.testing.assert_close(out.out_tokens[:, :4], x.cand_ids)


def test_output_layout():
    x = make_spec_inputs(256, 5, 30, lam=0.8, seed=4, device=DEV, dtype=torch.float64)
    u_acc, u_s = make_uniforms(256, 5, seed=5, device=DEV)
    out = reference_chain_sampling(x.cand_ids, x.q, x.p, u_acc, u_s)
    for b in range(256):
        n = out.accepted_len[b].item()
        assert torch.equal(out.out_tokens[b, :n], x.cand_ids[b, :n])
        assert out.out_tokens[b, n] >= 0
        assert (out.out_tokens[b, n + 1:] == -1).all()
    assert not out.zero_residual.any()


def test_zero_target_prob_candidate_is_rejected_and_corrected():
    # 후보 0은 p에서 확률 0 → 항상 거부, 보정 토큰은 p > q 인 토큰(2)에서만 나와야 한다.
    p = torch.tensor([[0.0, 0.5, 0.5], [0.2, 0.3, 0.5]], dtype=torch.float64)
    q = torch.tensor([[0.5, 0.5, 0.0]], dtype=torch.float64)
    cand = torch.zeros(1000, 1, dtype=torch.long)
    u_acc, u_s = make_uniforms(1000, 1, seed=6, device=DEV)
    out = reference_chain_sampling(cand, q.expand(1000, 1, 3), p.expand(1000, 2, 3), u_acc, u_s)
    assert (out.accepted_len == 0).all()
    assert (out.out_tokens[:, 0] == 2).all()


def test_first_token_marginal_matches_target():
    # 정확성의 핵심: 첫 출력 토큰의 분포는 p_0과 같아야 하고, 수락률은 1 - TV(p_0, q_0)이다.
    N, K, V = 400_000, 2, 6
    g = torch.Generator().manual_seed(7)
    p_rows = torch.softmax(torch.randn(K + 1, V, generator=g, dtype=torch.float64) * 1.5, -1)
    q_rows = torch.softmax(torch.randn(K, V, generator=g, dtype=torch.float64) * 1.5, -1)
    cand, q, p, u_acc, u_s = shared_inputs(p_rows, q_rows, N, seed=8)
    out = reference_chain_sampling(cand, q, p, u_acc, u_s)

    emp = torch.bincount(out.out_tokens[:, 0], minlength=V).double() / N
    assert tv(emp, p_rows[0]) < 0.006, tv(emp, p_rows[0])

    accept_rate = (out.accepted_len >= 1).double().mean().item()
    assert abs(accept_rate - (1 - tv(p_rows[0], q_rows[0]))) < 0.004


def test_second_token_given_first_accepted_matches_target():
    # 첫 후보가 수락된 요청에서 두 번째 출력 토큰 분포는 p_1 이어야 한다.
    N, K, V = 400_000, 2, 5
    g = torch.Generator().manual_seed(9)
    p_rows = torch.softmax(torch.randn(K + 1, V, generator=g, dtype=torch.float64), -1)
    q_rows = torch.softmax(torch.randn(K, V, generator=g, dtype=torch.float64), -1)
    cand, q, p, u_acc, u_s = shared_inputs(p_rows, q_rows, N, seed=10)
    out = reference_chain_sampling(cand, q, p, u_acc, u_s)

    sel = out.accepted_len >= 1
    emp = torch.bincount(out.out_tokens[sel, 1], minlength=V).double() / sel.sum()
    assert tv(emp, p_rows[1]) < 0.008, tv(emp, p_rows[1])
