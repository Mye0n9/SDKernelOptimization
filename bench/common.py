"""측정 공통: 입력 dump, 타이머, 검증기 3종(Softmax + FlashInfer, vLLM main, logit-fused verification).

검증기 입력은 모두 같다: cand [B,K] int64, d (draft logits) [B,K,V], t (target logits) [B,K+1,V], temperature 1.
  softmax+flashinfer  torch.softmax로 FP32 확률 q, p를 만들고 flashinfer.sampling.chain_speculative_sampling (기준)
  vllm-main           vLLM main(Model Runner V2)의 logits 기반 rejection_sample (specverify/vllm_main, Triton)
  logit-fused         우리 Logit-Fused Verification 커널 (specverify/logit_fused_verification.py)

두 가지 형태로 쓴다.
  kernel_call(name, c, d, t)  인자 없는 callable. 고정 seed (커널 단독 시간, bench/kernel.py · bench/memory.py)
  Verifier(name, B, K)        decoding loop용. step마다 난수가 바뀌고 CPU 동기화가 없어 step 전체를 CUDA Graph로 잡을 수 있다
"""
from __future__ import annotations

import csv
import socket
import statistics
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "spec_workloads"   # bench/dump.py가 만든 logits dump
RES = ROOT / "results"
VERIFIERS = ("softmax+flashinfer", "vllm-main", "logit-fused")
DATASETS = ("sharegpt", "humaneval", "gsm8k")
# draft → target (같은 tokenizer, vocab 151936으로 자름). 0.5B→7B는 크기 차이 14배
PAIRS = {"0.5b-1.5b": ("Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B"), "0.5b-7b": ("Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-7B")}


def workload(dataset: str, pair: str = "0.5b-1.5b") -> str:
    """dump 이름. 예) sharegpt__model-qwen0.5b-1.5b__T1"""
    return f"{dataset}__model-qwen{pair}__T1"


def workloads(pair: str = "0.5b-1.5b") -> list[str]:
    return [workload(ds, pair) for ds in DATASETS]


WORKLOADS = workloads("0.5b-1.5b")


def host() -> str:
    return socket.gethostname().split(".")[0]


def write(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}", flush=True)


def load(name: str, K: int):
    """dump → (cand [N,K], d [N,K,V], t [N,K+1,V]) bf16 logits, GPU."""
    z = torch.load(DATA / f"{name}.pt")
    return (z["cand"][:, :K].contiguous().cuda(), z["d"][:, :K].contiguous().cuda(),
            z["t"][:, :K + 1].contiguous().cuda())


def rows_for(n: int, B: int) -> torch.Tensor:
    """요청 N개 중 B개. B가 N보다 크면 순환."""
    return torch.arange(B, device="cuda") % n


def gtime(fn, iters: int = 20, reps: int = 30) -> float:
    """호출 iters번을 CUDA Graph 하나로 잡아 replay한다(CPU launch 비용 제외, L2 warm). 호출당 ms의 median."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(iters):
            fn()
    g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) / iters)
    del g
    return statistics.median(ts)


# ----------------------------------------------------------------------------- vLLM main 입력 배치
class VllmMain:
    """rejection_sample 호출에 필요한 고정 버퍼. 요청 b의 logits 행 = b*(K+1) .. b*(K+1)+K.

    vLLM 기본 설정: draft logits는 head dtype(bf16) 그대로, T=1이면 target logits FP32 복사 없음,
    FP32 Gumbel(use_fp64=False), block verification·FLy·watermark 끔.
    반환: (sampled [B,K+1], num_sampled [B] = 수락 + 1)
    """

    def __init__(self, B: int, K: int, seed0: int = 0):
        R, dev = K + 1, "cuda"
        self.B, self.K = B, K
        self.ds = torch.zeros(B, R, dtype=torch.int64, device=dev)  # vLLM 규칙: draft 토큰 i는 [b, i+1]
        self.cu = torch.arange(0, B * R + 1, R, dtype=torch.int32, device=dev)
        self.pos = torch.arange(B * R, dtype=torch.int64, device=dev)
        self.idx = torch.arange(B, dtype=torch.int32, device=dev)
        self.eidx = self.idx.repeat_interleave(R)
        self.elpos = torch.arange(R, dtype=torch.int32, device=dev).repeat(B)
        self.temp = torch.ones(B, dtype=torch.float32, device=dev)
        self.seed = torch.arange(seed0, seed0 + B, dtype=torch.int64, device=dev)

    def __call__(self, cand, d, t, copy_cand: bool = True):
        """copy_cand=False: 후보가 이미 self.ds에 들어 있다(커널 단독 측정에서 복사 kernel을 시간에 넣지 않는다)."""
        from specverify.vllm_main.draft_logits import DraftLogitsCache
        from specverify.vllm_main.rejection_sampler_utils import rejection_sample
        V = t.shape[-1]
        if copy_cand:
            self.ds[:, 1:].copy_(cand)
        return rejection_sample(t.reshape(self.B * (self.K + 1), V), DraftLogitsCache(d), self.ds.view(-1), self.cu,
                                self.pos, self.idx, self.eidx, self.elpos, self.temp, self.seed, self.K)


# ----------------------------------------------------------------------------- 커널 단독 (고정 seed)
def kernel_call(name: str, cand, d, t, seed: int = 0):
    """인자 없는 callable. 같은 입력·같은 난수로 반복 호출한다(시간·메모리 측정용)."""
    if name == "softmax+flashinfer":
        import flashinfer
        c32 = cand.int()
        return lambda: flashinfer.sampling.chain_speculative_sampling(
            torch.softmax(d.float(), -1), c32, torch.softmax(t.float(), -1), seed=seed, offset=0)[0]
    if name == "vllm-main":
        vm = VllmMain(*cand.shape, seed0=seed)
        vm.ds[:, 1:].copy_(cand)
        return lambda: vm(cand, d, t, copy_cand=False)[0]
    if name == "logit-fused":
        from specverify.logit_fused_verification import logit_fused_verify
        return lambda: logit_fused_verify(cand, d, t, seed=seed, offset=0)[0]
    raise ValueError(name)


# ----------------------------------------------------------------------------- decoding loop용 (graph-safe)
class Verifier:
    """(cand, d, t) → out [B,K+1] (-1 = 미사용). step마다 다른 난수, CPU 동기화 없음."""

    def __init__(self, name: str, B: int, K: int, seed: int = 0):
        assert name in VERIFIERS, name
        self.name, self.B, self.K = name, B, K
        self.fi_seed = torch.tensor([seed], dtype=torch.int64, device="cuda")
        self.fi_off = torch.zeros(1, dtype=torch.int64, device="cuda")
        self.vm = VllmMain(B, K) if name == "vllm-main" else None
        self.ar = torch.arange(K + 1, device="cuda")
        self.reset(seed)

    def reset(self, seed: int):
        self.fi_seed.fill_(seed)
        self.fi_off.zero_()
        if self.vm is not None:  # 요청마다 다른 seed. step마다 B씩 늘려 같은 (seed, pos)를 다시 쓰지 않는다
            self.vm.seed.copy_(torch.arange(self.B, device="cuda") + seed * (1 << 24))

    def __call__(self, cand, d, t):
        B, K = cand.shape
        if self.name == "softmax+flashinfer":  # FlashInfer는 seed/offset을 GPU 텐서로 받고 offset을 step마다 늘린다
            import flashinfer
            out = flashinfer.sampling.chain_speculative_sampling(
                torch.softmax(d.float(), -1), cand.int(), torch.softmax(t.float(), -1),
                seed=self.fi_seed, offset=self.fi_off)[0]
            self.fi_off.add_(B * (K + 1))
            return out
        if self.name == "vllm-main":
            self.vm.seed.add_(B)
            sampled, num = self.vm(cand, d, t)
            return torch.where(self.ar[None] < num[:, None].long(), sampled, -1)
        from specverify.logit_fused_verification import logit_fused_verify  # uniform을 graph 안에서 torch.rand로 만든다(기본 CUDA generator)
        return logit_fused_verify(cand, d, t, torch.rand(B, K, device=cand.device), torch.rand(B, device=cand.device))[0]
