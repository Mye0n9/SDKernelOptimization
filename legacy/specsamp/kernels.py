"""Fused-Eager(s1) / Lazy(s2) / Split-Lazy(s3, multi-block lazy) / Logits-Fused(s4) CUDA 커널의 Python 인터페이스 (proposal_final §2).

반환값은 (out_tokens [B,K+1] int64, accepted_len [B] int32). out_tokens 형식은 reference와 같다.

난수
- u_accept [B,K], u_sample [B]를 넘기면 그 값을 쓴다(fp32로 변환). reference와 token 단위로 대조할 때 쓴다.
- 넘기지 않으면 커널 내부 Philox(seed, offset)를 쓴다. 측정 시 별도 RNG kernel launch가 없다.
  한 호출은 요청마다 offset 기준 64개 슬롯을 쓰므로, 연속 호출은 offset을 64씩 늘려야 한다.

튜닝 인자(hyperparameter)
- block: thread block 크기 {128, 256, 512, 1024}
- vec: 16-byte vectorized load 사용 여부 (V가 4(fp32)/8(bf16)로 나누어떨어질 때만 적용)
- row_split (S3): 거부 행 하나를 몇 개 block으로 나눌지(G <= block). None이면 SM 수 기반 자동 선택.
- lse_split (S4): 행 하나의 LSE를 몇 개 block으로 나눌지(G). None이면 SM 수 기반 자동 선택.
"""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "csrc" / "specsamp"
OFFSET_STRIDE = 64
DEFAULT_BLOCK = {"s1": 1024, "s2": 1024, "s4": 1024,  # n03 sweep (B∈{1,16,64}, K=8, V=151936)
                 "s3": 256}  # n05 percall sweep (B∈{1,4,16,64}, K=8, V∈{32000,151936}, cold/warm)


@lru_cache(maxsize=1)
def ext():
    return load(name="specsamp_kernels", sources=[str(SRC / "kernels.cu")],
                extra_include_paths=[str(SRC)],
                extra_cuda_cflags=["-O3", "-lineinfo", "--expt-relaxed-constexpr"],
                verbose=False)


_COUNTERS: dict[torch.device, torch.Tensor] = {}


def _counter(device: torch.device, n: int) -> torch.Tensor:
    """last-block 패턴용 요청별 카운터. 0으로 시작하고 커널이 끝에서 0으로 되돌린다.

    같은 장치의 여러 stream에서 동시에 실행하면 공유되므로 안전하지 않다.
    """
    device = torch.device(device)
    c = _COUNTERS.get(device)
    if c is None or c.numel() < n:
        c = torch.zeros(max(n, 1024), dtype=torch.int32, device=device)
        _COUNTERS[device] = c
    return c


def _uniforms(u_accept, u_sample):
    if u_accept is None:
        return None, None
    return u_accept.float().contiguous(), u_sample.float().contiguous()


def s1_eager(cand_ids, q, p, u_accept=None, u_sample=None, *, seed: int = 0, offset: int = 0,
             block: int = DEFAULT_BLOCK["s1"], vec: bool = True):
    ua, us = _uniforms(u_accept, u_sample)
    return tuple(ext().s1_eager(cand_ids, q, p, ua, us, seed, offset,
                                _counter(p.device, cand_ids.shape[0]), block, vec))


def s2_lazy(cand_ids, q, p, u_accept=None, u_sample=None, *, seed: int = 0, offset: int = 0,
            block: int = DEFAULT_BLOCK["s2"], vec: bool = True):
    ua, us = _uniforms(u_accept, u_sample)
    return tuple(ext().s2_lazy(cand_ids, q, p, ua, us, seed, offset, block, vec))


@lru_cache(maxsize=None)
def _num_sms(index: int) -> int:
    return torch.cuda.get_device_properties(index).multi_processor_count


def auto_lse_split(B: int, K: int, V: int, device, *, block: int = DEFAULT_BLOCK["s4"],
                   waves: float = 2.0, min_chunk: int = 16384, rows: int | None = None) -> int:
    """S4의 G 기본값: 전체 block 수가 SM 수의 `waves`배가 되도록 하되 block당 원소가 min_chunk 이상.

    rows: 요청당 행 수 (기본 2K+1, one-hot draft는 K+1).
    """
    sms = _num_sms(torch.device(device).index or 0)
    rows = B * (rows or (2 * K + 1))
    g = math.ceil(waves * sms / rows)
    return max(1, min(g, V // max(min_chunk, block)))


def auto_row_split(B: int, V: int, device, *, block: int = DEFAULT_BLOCK["s3"], waves: float = 4.0,
                   g_min: int = 16, g_max: int = 128, min_chunk: int = 256) -> int:
    """S3의 G 기본값: B·G ≈ SM 수 × waves, G ∈ [g_min, g_max], 구간당 원소 >= min_chunk, G <= block.

    n05 sweep에서 조건별 최적 G는 B=1: 64–256, B=4: 32–128, B=16: 32, B=64: 16–32였다.
    전체 block 수가 SM 수의 여러 배일 때 빨랐다(SM당 여러 block으로 DRAM 지연을 숨긴다).
    """
    sms = _num_sms(torch.device(device).index or 0)
    g = min(max(math.ceil(waves * sms / B), g_min), g_max)
    return max(1, min(g, V // min_chunk, block))


def s3_multiblock(cand_ids, q, p, u_accept=None, u_sample=None, *, seed: int = 0, offset: int = 0,
                  block: int = DEFAULT_BLOCK["s3"], vec: bool = True, row_split: int | None = None):
    B, V = p.shape[0], p.shape[2]
    G = row_split or auto_row_split(B, V, p.device, block=block)
    ua, us = _uniforms(u_accept, u_sample)
    return tuple(ext().s3_multiblock(cand_ids, q, p, ua, us, seed, offset, _counter(p.device, B), block, vec, G))


def s4_logits(cand_ids, draft_logits, target_logits, u_accept=None, u_sample=None, *, seed: int = 0,
              offset: int = 0, block: int = DEFAULT_BLOCK["s4"], vec: bool = True,
              lse_split: int | None = None, return_lse: bool = False):
    B, K = cand_ids.shape
    V = target_logits.shape[2]
    rows = K + 1 if draft_logits is None else 2 * K + 1
    G = lse_split or auto_lse_split(B, K, V, target_logits.device, block=block, rows=rows)
    ua, us = _uniforms(u_accept, u_sample)
    return tuple(ext().s4_logits(cand_ids, draft_logits, target_logits, ua, us, seed, offset,
                                 _counter(target_logits.device, B), block, vec, G, return_lse))


# ------------------------------------------------------------ one-hot draft (n-gram / prompt lookup / greedy draft)
# draft가 결정적이면 q = e_{cand}. q / draft logits 텐서 없이 호출하고, 커널은 draft 행을 읽지 않는다.
# 결과는 one-hot q를 dense로 만들어 넘긴 호출과 같다(tests/test_onehot.py).


def s1_eager_onehot(cand_ids, p, u_accept=None, u_sample=None, **kw):
    return s1_eager(cand_ids, None, p, u_accept, u_sample, **kw)


def s2_lazy_onehot(cand_ids, p, u_accept=None, u_sample=None, **kw):
    return s2_lazy(cand_ids, None, p, u_accept, u_sample, **kw)


def s3_multiblock_onehot(cand_ids, p, u_accept=None, u_sample=None, **kw):
    return s3_multiblock(cand_ids, None, p, u_accept, u_sample, **kw)


def s4_logits_onehot(cand_ids, target_logits, u_accept=None, u_sample=None, **kw):
    return s4_logits(cand_ids, None, target_logits, u_accept, u_sample, **kw)


# ------------------------------------------------------------ greedy 검증 (temperature 0)


def auto_greedy_split(B: int, K: int, V: int, device, *, block: int = 1024, waves: float = 2.0,
                      min_chunk: int = 16384) -> int:
    """greedy 검증의 G 기본값: Logits-Fused와 같은 규칙(행 K+1개)."""
    return auto_lse_split(B, K, V, device, block=block, waves=waves, min_chunk=min_chunk, rows=K + 1)


def greedy_verify(cand_ids, target, *, block: int = 1024, vec: bool = True, row_split: int | None = None):
    """target [B,K+1,V] (logits 또는 확률)의 행별 argmax로 후보를 검증한다. (out [B,K+1], accepted_len [B]).

    수락 = cand_i == argmax_i, 첫 불일치 j에서 argmax_j, 전부 일치하면 argmax_K(bonus). vLLM greedy 경로와 같다.
    """
    B, K = cand_ids.shape
    G = row_split or auto_greedy_split(B, K, target.shape[2], target.device, block=block)
    return tuple(ext().greedy_verify(cand_ids, target, _counter(target.device, B), block, vec, G))


# ------------------------------------------------------------ baselines.SAMPLERS 형식


class _Rng:
    """generator에서 (seed, offset)을 얻는다. CUDA generator는 offset을 직접 전진시켜 GPU 동기화를 피한다."""

    def __init__(self):
        self.calls = 0

    def __call__(self, generator: torch.Generator | None) -> tuple[int, int]:
        if generator is None:
            self.calls += 1
            return 0, (self.calls - 1) * OFFSET_STRIDE
        if generator.device.type == "cuda":
            off = generator.get_offset()
            generator.set_offset(off + OFFSET_STRIDE)
            return generator.initial_seed(), off
        return int(torch.randint(0, 2**62, (1,), generator=generator)), 0


def _prepare(fn, **kw):
    def prepare(cand_ids, q, p):
        rng = _Rng()

        def run(generator=None):
            seed, offset = rng(generator)
            return fn(cand_ids, q, p, seed=seed, offset=offset, **kw)[0]

        return run

    return prepare


prepare_s1 = _prepare(s1_eager)
prepare_s2 = _prepare(s2_lazy)
prepare_s3 = _prepare(s3_multiblock)
prepare_s4 = _prepare(s4_logits)  # (cand_ids, draft_logits, target_logits)

# 키워드 이름(specsamp.names) 별칭. 기존 s1–s4 이름도 그대로 쓸 수 있다.
fused_eager = s1_eager
lazy = s2_lazy
split_lazy = s3_multiblock
logits_fused = s4_logits
fused_eager_onehot = s1_eager_onehot
lazy_onehot = s2_lazy_onehot
split_lazy_onehot = s3_multiblock_onehot
logits_fused_onehot = s4_logits_onehot
