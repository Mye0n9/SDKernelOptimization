"""Logit-Fused Verification CUDA 커널의 Python 인터페이스.

logit_fused_verify(cand, draft_logits, target_logits) -> (out_tokens [B,K+1] int64, accepted_len [B] int32)
  out_tokens: 확정 토큰, 사용하지 않는 자리는 -1 (specverify.reference와 같은 형식)

동작 (kernels/logit_fused_verification/: verify_kernel.cuh, resample_kernel.cuh, 실행 코드는 logit_fused_verification.cu)
  1) 행(target K+1개, draft K개)마다 V를 G개 구간으로 나눠 block마다 online softmax 부분값 (max, sum-exp)을 계산
  2) 요청의 마지막 block이 부분값을 합쳐 LSE를 만들고 log-domain에서 수락 판정: u < exp(log p(x) - log q(x))
  3) 첫 거부 위치에서 max(p - q, 0)을 logits에서 즉석 계산해 inverse CDF로 보정 토큰을 뽑는다(전부 수락이면 p_K에서 bonus)
     - resample_split=0: 요청의 마지막 block 하나가 행 전체를 두 번 훑는다(launch 1회)
     - resample_split=G' > 0: 두 번째 커널이 행을 G'개 구간으로 나눠 block G'개가 구간 합을 구하고,
       마지막 block이 구간을 골라 그 구간만 scan한다(launch 2회). 작은 B에서 보정 단계가 SM 하나에 몰리는 것을 막는다.
  FP32 확률 텐서를 만들지 않는다. CPU 동기화 없음 → CUDA Graph로 잡을 수 있다.

난수
- u_accept [B,K], u_sample [B]를 넘기면 그 값을 쓴다(fp32로 변환). FP64 reference와 token 단위로 대조할 때 쓴다.
- 넘기지 않으면 커널 내부 Philox(seed, offset). 한 호출은 요청마다 OFFSET_STRIDE개 슬롯을 쓰므로
  연속 호출은 offset을 OFFSET_STRIDE씩 늘려야 한다.

튜닝 인자
- block: thread block 크기 {128, 256, 512, 1024}
- vec: 16-byte vectorized load 사용 여부 (V가 4(fp32)/8(bf16)로 나누어떨어질 때만 적용)
- lse_split: 행 하나를 몇 개 block으로 나눌지(G). None이면 SM 수 기반 자동 선택(auto_lse_split).
- resample_split: 보정 샘플링을 몇 개 block으로 나눌지(G'). None(기본) = 자동(auto_resample_split), 0 = 단일 block(첫 버전).
  기본값은 results/sweep/b26/resample.csv 기준: 모든 B에서 단일 block보다 1.01–1.97배 빠르다.
- resample_block: 보정 샘플링 커널의 block 크기 (G' <= resample_block).
"""
from __future__ import annotations

import hashlib
import math
from functools import lru_cache
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "kernels" / "logit_fused_verification"
OFFSET_STRIDE = 64
DEFAULT_BLOCK = 1024  # RTX A6000 sweep (B ∈ {1,16,64}, K=8, V=151936)


@lru_cache(maxsize=1)
def ext():
    """CUDA 확장을 JIT 빌드한다(처음 한 번 수 분, 이후 캐시).

    torch는 sources만 해시하므로 헤더(.cuh) 해시를 빌드 인자에 넣어 헤더만 바뀌어도 다시 빌드되게 한다.
    """
    headers = hashlib.sha1(b"".join(p.read_bytes() for p in sorted(SRC.glob("*.cuh")))).hexdigest()[:12]
    return load(name="logit_fused_verification_ext", sources=[str(SRC / "logit_fused_verification.cu")],
                extra_include_paths=[str(SRC)], verbose=False,
                extra_cuda_cflags=["-O3", "-lineinfo", "--expt-relaxed-constexpr", f"-DLFV_HEADERS_SHA={headers}"])


_COUNTERS: dict[tuple[torch.device, int], torch.Tensor] = {}


def _counter(device: torch.device, n: int, slot: int = 0) -> torch.Tensor:
    """last-block 패턴용 요청별 카운터. 0으로 시작하고 커널이 끝에서 0으로 되돌린다.

    같은 장치의 여러 stream에서 동시에 실행하면 공유되므로 안전하지 않다.
    """
    key = (torch.device(device), slot)  # slot 0: logit_fused_verify_kernel, 1: logit_fused_resample_kernel
    c = _COUNTERS.get(key)
    if c is None or c.numel() < n:
        c = torch.zeros(max(n, 1024), dtype=torch.int32, device=key[0])
        _COUNTERS[key] = c
    return c


@lru_cache(maxsize=None)
def _num_sms(index: int) -> int:
    return torch.cuda.get_device_properties(index).multi_processor_count


def auto_lse_split(B: int, K: int, V: int, device, *, block: int = DEFAULT_BLOCK, waves: float = 2.0,
                   min_chunk: int = 32768, rows: int | None = None) -> int:
    """G 기본값: 전체 block 수(B·행 수·G)가 SM 수의 `waves`배가 되도록 하되 block당 원소가 min_chunk 이상.

    min_chunk=32768은 tile sweep(results/sweep/b26/sweep.csv)에서 정했다: block 1024에서 tile이 이보다 작으면
    thread당 load가 4회 미만이라 tile 수가 늘수록 오히려 느려진다(B=1: G=4 25.6 us, G=9 30.4 us, G=16 36.9 us).
    예) RTX 3090(SM 82), K=8, V=151936: B=1이면 17행 × G=4 = 68 block, B=4면 G=3, B>=5면 G=1.
    rows: 요청당 행 수 (기본 2K+1, one-hot draft는 K+1).
    """
    sms = _num_sms(torch.device(device).index or 0)
    rows = B * (rows or (2 * K + 1))
    g = math.ceil(waves * sms / rows)
    return max(1, min(g, V // max(min_chunk, block)))


def auto_resample_split(B: int, device, *, block: int = 256, waves: float = 4.0, g_min: int = 16, g_max: int = 128,
                        min_chunk: int = 1024, V: int = 151936) -> int:
    """G' 기본값: B·G' ≈ SM 수 × waves, G' ∈ [g_min, g_max], 구간당 원소 >= min_chunk, G' <= block."""
    sms = _num_sms(torch.device(device).index or 0)
    g = min(max(math.ceil(waves * sms / B), g_min), g_max)
    return max(1, min(g, V // min_chunk, block))


def logit_fused_verify(cand_ids, draft_logits, target_logits, u_accept=None, u_sample=None, *, seed: int = 0,
              offset: int = 0, block: int = DEFAULT_BLOCK, vec: bool = True, lse_split: int | None = None,
              resample_split: int | None = None, resample_block: int = 256, return_lse: bool = False):
    """draft_logits=None이면 one-hot draft(q = e_cand, n-gram 등). return_lse=True면 행별 LSE [B,R]도 돌려준다."""
    B, K = cand_ids.shape
    V = target_logits.shape[2]
    rows = K + 1 if draft_logits is None else 2 * K + 1
    G = lse_split or auto_lse_split(B, K, V, target_logits.device, block=block, rows=rows)
    if resample_split is None:
        resample_split = auto_resample_split(B, target_logits.device, block=resample_block, V=V)
    if u_accept is None:
        ua = us = None
    else:
        ua, us = u_accept.float().contiguous(), u_sample.float().contiguous()
    c2 = _counter(target_logits.device, B, slot=1) if resample_split > 0 else None
    return tuple(ext().logit_fused_verify(cand_ids, draft_logits, target_logits, ua, us, seed, offset,
                                 _counter(target_logits.device, B), block, vec, G, return_lse,
                                 resample_split, resample_block, c2))
