"""S1/S2/S4 CUDA 커널 정확성 검사 (GPU 필요).

1) 같은 uniform을 넣으면 FP64 reference와 token 단위로 같아야 한다.
   FP32 누적과 FP64 cumsum의 반올림 차이로 CDF 경계에 걸린 요청만 달라질 수 있으므로,
   불일치 요청 수를 1 + 0.1%·B 이하로 허용한다.
2) 커널 내부 Philox를 쓸 때는 출력 분포를 이론값과 비교한다(첫 토큰 = p_0, 수락률 = 1 - TV).
"""
import pytest
import torch

from specsamp.inputs import make_spec_inputs, make_uniforms
from specsamp.reference import reference_chain_sampling

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

if torch.cuda.is_available():
    from specsamp import kernels


PROB_STAGES = ["s1", "s2", "s3"]


def prob_fn(stage):
    return {"s1": kernels.s1_eager, "s2": kernels.s2_lazy, "s3": kernels.s3_multiblock}[stage]


def uniforms32(B, K, seed):
    """fp32로 반올림한 uniform. 커널과 reference가 정확히 같은 값을 본다."""
    ua, us = make_uniforms(B, K, seed=seed)
    return ua.float(), us.float()


def assert_matches(out, acc_len, ref, B):
    tol = 1 + int(0.001 * B)
    bad_len = (acc_len.long() != ref.accepted_len).sum().item()
    bad_tok = (out != ref.out_tokens).any(-1).sum().item()
    assert bad_len <= tol and bad_tok <= tol, (bad_len, bad_tok)


PROB_CASES = [  # B, K, V, lam
    (1, 4, 32000, 0.5),
    (16, 8, 151936, 0.5),
    (64, 2, 1001, 0.8),  # V % 4 != 0 → scalar 경로
    (256, 1, 4096, 0.2),
    (32, 4, 50000, 0.0),  # p_i == q_i → 전부 수락, bonus 경로
    (128, 8, 32768, 1.0),  # 거의 첫 위치에서 거부
]


@pytest.mark.parametrize("stage", PROB_STAGES)
@pytest.mark.parametrize("B,K,V,lam", PROB_CASES)
def test_prob_stage_matches_reference(stage, B, K, V, lam):
    x = make_spec_inputs(B, K, V, lam=lam, seed=B + K + V)
    ua, us = uniforms32(B, K, seed=7)
    ref = reference_chain_sampling(x.cand_ids, x.q, x.p, ua.double(), us.double())
    fn = prob_fn(stage)
    out, acc_len = fn(x.cand_ids, x.q, x.p, ua, us)
    assert out.shape == (B, K + 1) and out.dtype == torch.int64
    assert_matches(out, acc_len, ref, B)
    if lam == 0.0:
        assert (acc_len == K).all()


@pytest.mark.parametrize("stage", PROB_STAGES)
@pytest.mark.parametrize("block", [128, 256, 512, 1024])
@pytest.mark.parametrize("vec", [True, False])
def test_prob_stage_tuning_variants_agree(stage, block, vec):
    B, K, V = 32, 4, 32768
    x = make_spec_inputs(B, K, V, lam=0.6, seed=3)
    ua, us = uniforms32(B, K, seed=4)
    ref = reference_chain_sampling(x.cand_ids, x.q, x.p, ua.double(), us.double())
    fn = prob_fn(stage)
    out, acc_len = fn(x.cand_ids, x.q, x.p, ua, us, block=block, vec=vec)
    assert_matches(out, acc_len, ref, B)


@pytest.mark.parametrize("stage", PROB_STAGES)
def test_prob_stage_bf16_inputs(stage):
    B, K, V = 16, 4, 32000
    x = make_spec_inputs(B, K, V, lam=0.5, seed=5)
    q, p = x.q.bfloat16(), x.p.bfloat16()
    ua, us = uniforms32(B, K, seed=6)
    ref = reference_chain_sampling(x.cand_ids, q.double(), p.double(), ua.double(), us.double())
    fn = prob_fn(stage)
    assert_matches(*fn(x.cand_ids, q, p, ua, us), ref, B)


@pytest.mark.parametrize("stage", PROB_STAGES)
def test_zero_target_prob_candidate_is_rejected_and_corrected(stage):
    N = 1000
    p = torch.tensor([[0.0, 0.5, 0.5], [0.2, 0.3, 0.5]], device="cuda").expand(N, 2, 3).contiguous()
    q = torch.tensor([[0.5, 0.5, 0.0]], device="cuda").expand(N, 1, 3).contiguous()
    cand = torch.zeros(N, 1, dtype=torch.long, device="cuda")
    fn = prob_fn(stage)
    out, acc_len = fn(cand, q, p, seed=1)
    assert (acc_len == 0).all() and (out[:, 0] == 2).all() and (out[:, 1] == -1).all()


@pytest.mark.parametrize("stage", ["s1", "s3"])
def test_last_block_counter_resets_between_calls(stage):
    # last-block 카운터가 매 호출 끝에 0으로 돌아가야 다음 호출이 올바르다.
    B, K, V = 8, 4, 4096
    x = make_spec_inputs(B, K, V, lam=0.5, seed=9)
    ua, us = uniforms32(B, K, seed=10)
    fn = prob_fn(stage)
    first = fn(x.cand_ids, x.q, x.p, ua, us)[0]
    for _ in range(5):
        torch.testing.assert_close(fn(x.cand_ids, x.q, x.p, ua, us)[0], first)


@pytest.mark.parametrize("B,V,vec", [(1, 151936, True), (4, 32000, True), (16, 1001, False), (3, 1001, True)])
@pytest.mark.parametrize("G", [1, 2, 7, 64, 1024])
def test_s3_row_split_variants_agree(B, V, vec, G):
    # G=1은 S2와 같은 단일 block, 큰 G는 구간이 VEC 몇 개뿐인 경우(G는 block·V/VEC로 잘린다)까지 확인한다.
    K = 4
    x = make_spec_inputs(B * 64, K, V, lam=0.7, seed=G + V)
    ua, us = uniforms32(B * 64, K, seed=G)
    ref = reference_chain_sampling(x.cand_ids, x.q, x.p, ua.double(), us.double())
    out, acc_len = kernels.s3_multiblock(x.cand_ids, x.q, x.p, ua, us, block=1024, vec=vec, row_split=G)
    assert_matches(out, acc_len, ref, B * 64)


def test_s3_bonus_path_with_split():
    # 전부 수락(λ=0) → bonus 행 p_K를 G개 구간으로 나눠 샘플링
    B, K, V = 8, 4, 151936
    x = make_spec_inputs(B, K, V, lam=0.0, seed=17)
    ua, us = uniforms32(B, K, seed=18)
    ref = reference_chain_sampling(x.cand_ids, x.q, x.p, ua.double() * 0.999, us.double())
    out, acc_len = kernels.s3_multiblock(x.cand_ids, x.q, x.p, ua * 0.999, us, row_split=37)
    assert (acc_len == K).all()
    assert_matches(out, acc_len, ref, B)


# ------------------------------------------------------------ S4: logits → tokens


def make_logit_inputs(B, K, V, *, noise=1.0, scale=2.0, seed=0, dtype=torch.bfloat16):
    """target logits ~ N(0, scale²), draft logits = target + N(0, noise²). 후보는 softmax(draft)에서 샘플링."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    t = torch.randn(B, K + 1, V, generator=g, device="cuda") * scale
    d = t[:, :K] + torch.randn(B, K, V, generator=g, device="cuda") * noise
    t, d = t.to(dtype), d.to(dtype)
    q = torch.softmax(d.double(), -1)
    cand = torch.multinomial(q.reshape(B * K, V).float(), 1, generator=g).reshape(B, K)
    return cand, d, t


LOGIT_CASES = [  # B, K, V, noise, lse_split
    (1, 8, 151936, 1.0, None),  # 자동 G (작은 B → 큰 G)
    (16, 4, 151936, 1.0, None),
    (64, 8, 32000, 0.5, None),
    (8, 2, 1001, 1.0, None),  # scalar 경로
    (32, 4, 50000, 0.0, None),  # d == t → 전부 수락
    (4, 4, 65536, 3.0, 1),
    (4, 4, 65536, 1.0, 7),
]


@pytest.mark.parametrize("B,K,V,noise,G", LOGIT_CASES)
def test_s4_matches_reference(B, K, V, noise, G):
    cand, d, t = make_logit_inputs(B, K, V, noise=noise, seed=B * K)
    ua, us = uniforms32(B, K, seed=11)
    q, p = torch.softmax(d.double(), -1), torch.softmax(t.double(), -1)
    ref = reference_chain_sampling(cand, q, p, ua.double(), us.double())
    out, acc_len, lse = kernels.s4_logits(cand, d, t, ua, us, lse_split=G, return_lse=True)
    ref_lse = torch.cat([t.double().logsumexp(-1), d.double().logsumexp(-1)], dim=1)
    torch.testing.assert_close(lse.double(), ref_lse, rtol=1e-5, atol=1e-4)
    assert_matches(out, acc_len, ref, B)
    if noise == 0.0:
        assert (acc_len == K).all()


@pytest.mark.parametrize("block", [128, 256, 512, 1024])
@pytest.mark.parametrize("vec", [True, False])
def test_s4_tuning_variants_agree(block, vec):
    B, K, V = 8, 4, 32768
    cand, d, t = make_logit_inputs(B, K, V, seed=12)
    ua, us = uniforms32(B, K, seed=13)
    ref = reference_chain_sampling(cand, torch.softmax(d.double(), -1), torch.softmax(t.double(), -1),
                                   ua.double(), us.double())
    for G in (1, 3, 16):
        assert_matches(*kernels.s4_logits(cand, d, t, ua, us, block=block, vec=vec, lse_split=G), ref, B)


def test_s4_fp32_logits():
    B, K, V = 8, 4, 32000
    cand, d, t = make_logit_inputs(B, K, V, seed=14, dtype=torch.float32)
    ua, us = uniforms32(B, K, seed=15)
    ref = reference_chain_sampling(cand, torch.softmax(d.double(), -1), torch.softmax(t.double(), -1),
                                   ua.double(), us.double())
    assert_matches(*kernels.s4_logits(cand, d, t, ua, us), ref, B)


# ------------------------------------------------------------ Philox 경로: 분포 검사


def tv(a, b):
    return 0.5 * (a - b).abs().sum().item()


def test_s4_philox_first_token_distribution():
    K, V, N, batch = 3, 6, 200_000, 50_000
    g = torch.Generator(device="cuda").manual_seed(21)
    t_rows = (torch.randn(K + 1, V, generator=g, device="cuda") * 1.5).bfloat16()
    d_rows = (torch.randn(K, V, generator=g, device="cuda") * 1.5).bfloat16()
    p0, q0 = torch.softmax(t_rows[0].double(), -1), torch.softmax(d_rows[0].double(), -1)
    q_rows = torch.softmax(d_rows.float(), -1)
    run_ = kernels.prepare_s4
    outs = []
    for _ in range(N // batch):
        cand = torch.multinomial(q_rows, batch, replacement=True, generator=g).T.contiguous()
        d = d_rows.expand(batch, K, V).contiguous()
        t = t_rows.expand(batch, K + 1, V).contiguous()
        outs.append(run_(cand, d, t)(g))
    out = torch.cat(outs)
    emp = torch.bincount(out[:, 0], minlength=V).double() / N
    assert tv(emp, p0) < 0.008
    rate = ((out >= 0).sum(-1) - 1 >= 1).double().mean().item()
    assert abs(rate - (1 - tv(p0, q0))) < 0.008
