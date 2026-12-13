"""Logit-Fused Verification 커널 정확성 검사 (GPU 필요).  python -m pytest tests -q

1) 같은 uniform을 넣으면 FP64 reference(specverify.reference)와 token 단위로 같아야 한다.
   FP32 누적과 FP64 cumsum의 반올림 차이로 CDF 경계에 걸린 요청만 달라질 수 있으므로,
   불일치 요청 수를 1 + 0.1%·B 이하로 허용한다. LSE도 FP64 값과 비교한다.
2) 커널 내부 Philox를 쓸 때는 출력 분포를 이론값과 비교한다(첫 토큰 = p_0, 수락률 = 1 - TV(p_0, q_0)).
"""
import pytest
import torch

from specverify.reference import reference_chain_sampling

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

if torch.cuda.is_available():
    from specverify.logit_fused_verification import OFFSET_STRIDE, logit_fused_verify


def uniforms32(B, K, seed):
    """fp32로 반올림한 uniform. 커널과 reference가 정확히 같은 값을 본다."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    ua = torch.rand((B, K), generator=g, device="cuda", dtype=torch.float64)
    us = torch.rand((B,), generator=g, device="cuda", dtype=torch.float64)
    return ua.float(), us.float()


def assert_matches(out, acc_len, ref, B):
    tol = 1 + int(0.001 * B)
    bad_len = (acc_len.long() != ref.accepted_len).sum().item()
    bad_tok = (out != ref.out_tokens).any(-1).sum().item()
    assert bad_len <= tol and bad_tok <= tol, (bad_len, bad_tok)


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


@pytest.mark.parametrize("RS", [0, 7, 64, None], ids=["rs0", "rs7", "rs64", "rsauto"])
@pytest.mark.parametrize("B,K,V,noise,G", LOGIT_CASES)
def test_logit_fused_matches_reference(B, K, V, noise, G, RS):
    cand, d, t = make_logit_inputs(B, K, V, noise=noise, seed=B * K)
    ua, us = uniforms32(B, K, seed=11)
    q, p = torch.softmax(d.double(), -1), torch.softmax(t.double(), -1)
    ref = reference_chain_sampling(cand, q, p, ua.double(), us.double())
    out, acc_len, lse = logit_fused_verify(cand, d, t, ua, us, lse_split=G, resample_split=RS, return_lse=True)
    ref_lse = torch.cat([t.double().logsumexp(-1), d.double().logsumexp(-1)], dim=1)
    torch.testing.assert_close(lse.double(), ref_lse, rtol=1e-5, atol=1e-4)
    assert_matches(out, acc_len, ref, B)
    if noise == 0.0:
        assert (acc_len == K).all()


@pytest.mark.parametrize("block", [128, 256, 512, 1024])
@pytest.mark.parametrize("vec", [True, False])
def test_logit_fused_tuning_variants_agree(block, vec):
    B, K, V = 8, 4, 32768
    cand, d, t = make_logit_inputs(B, K, V, seed=12)
    ua, us = uniforms32(B, K, seed=13)
    ref = reference_chain_sampling(cand, torch.softmax(d.double(), -1), torch.softmax(t.double(), -1),
                                   ua.double(), us.double())
    for G in (1, 3, 16):
        assert_matches(*logit_fused_verify(cand, d, t, ua, us, block=block, vec=vec, lse_split=G), ref, B)


@pytest.mark.parametrize("rblock", [128, 256, 512, 1024])
def test_logit_fused_resample_block_variants_agree(rblock):
    B, K, V = 8, 4, 151936
    cand, d, t = make_logit_inputs(B, K, V, seed=16)
    ua, us = uniforms32(B, K, seed=17)
    ref = reference_chain_sampling(cand, torch.softmax(d.double(), -1), torch.softmax(t.double(), -1),
                                   ua.double(), us.double())
    for RS in (1, 5, rblock):
        assert_matches(*logit_fused_verify(cand, d, t, ua, us, resample_split=RS, resample_block=rblock), ref, B)


def test_logit_fused_fp32_logits():
    B, K, V = 8, 4, 32000
    cand, d, t = make_logit_inputs(B, K, V, seed=14, dtype=torch.float32)
    ua, us = uniforms32(B, K, seed=15)
    ref = reference_chain_sampling(cand, torch.softmax(d.double(), -1), torch.softmax(t.double(), -1),
                                   ua.double(), us.double())
    assert_matches(*logit_fused_verify(cand, d, t, ua, us), ref, B)


# ------------------------------------------------------------ Philox 경로: 분포 검사


def tv(a, b):
    return 0.5 * (a - b).abs().sum().item()


@pytest.mark.parametrize("RS", [0, 32])
def test_logit_fused_philox_first_token_distribution(RS):
    K, V, N, batch = 3, 6, 200_000, 50_000
    g = torch.Generator(device="cuda").manual_seed(21)
    t_rows = (torch.randn(K + 1, V, generator=g, device="cuda") * 1.5).bfloat16()
    d_rows = (torch.randn(K, V, generator=g, device="cuda") * 1.5).bfloat16()
    p0, q0 = torch.softmax(t_rows[0].double(), -1), torch.softmax(d_rows[0].double(), -1)
    q_rows = torch.softmax(d_rows.float(), -1)
    outs = []
    for i in range(N // batch):
        cand = torch.multinomial(q_rows, batch, replacement=True, generator=g).T.contiguous()
        d = d_rows.expand(batch, K, V).contiguous()
        t = t_rows.expand(batch, K + 1, V).contiguous()
        outs.append(logit_fused_verify(cand, d, t, seed=21, offset=i * OFFSET_STRIDE, resample_split=RS)[0])
    out = torch.cat(outs)
    emp = torch.bincount(out[:, 0], minlength=V).double() / N
    assert tv(emp, p0) < 0.008
    rate = ((out >= 0).sum(-1) - 1 >= 1).double().mean().item()
    assert abs(rate - (1 - tv(p0, q0))) < 0.008
