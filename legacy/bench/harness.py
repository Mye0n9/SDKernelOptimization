"""공통 GPU 측정 도구 (pre_analysis §6 측정 원칙).

- 측정 전 warm-up(JIT·컴파일·할당 제외), CUDA events로 측정한다.
- 한 세션 안에서 전략들을 무작위 순서로 번갈아 실행하고, 세션 단위로 paired 결과를 남긴다.
- 각 전략은 `fn(i)` 형태로 받는다. i는 반복 번호이므로 호출 쪽에서 여러 입력 묶음을
  순환시켜 단일 tensor의 cache 효과만 재지 않게 할 수 있다.
- NVTX 구간을 붙여 nsys timeline에서 전략별 구간을 찾을 수 있게 한다.
"""
from __future__ import annotations

import json
import random
import socket
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]

Strategy = Callable[[int], Any]


def time_cuda(fn: Strategy, iters: int, *, name: str = "") -> float:
    """fn(0..iters-1)을 연속 실행한 평균 ms/iter."""
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.nvtx.range_push(name or "timed")
    start.record()
    for i in range(iters):
        fn(i)
    end.record()
    torch.cuda.nvtx.range_pop()
    end.synchronize()
    return start.elapsed_time(end) / iters


def run_paired(strategies: dict[str, Strategy], *, iters: int, sessions: int = 5,
               warmup: int = 20, seed: int = 0) -> list[dict]:
    """전략별 ms/iter를 세션마다 측정한다. 반환값은 행 단위 원시 기록."""
    if sessions < 5:
        raise ValueError("pre_analysis §6: 독립 측정 세션은 5회 이상")
    for name, fn in strategies.items():
        torch.cuda.nvtx.range_push(f"warmup/{name}")
        for i in range(warmup):
            fn(i)
        torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize()

    rng = random.Random(seed)
    rows = []
    for s in range(sessions):
        order = list(strategies)
        rng.shuffle(order)
        for k, name in enumerate(order):
            ms = time_cuda(strategies[name], iters, name=f"s{s}/{name}")
            rows.append({"session": s, "order": k, "strategy": name, "iters": iters, "ms": ms})
    return rows


def summarize(rows: list[dict]) -> dict[str, dict]:
    """전략별 세션 ms의 median/p95."""
    out = {}
    for name in dict.fromkeys(r["strategy"] for r in rows):
        ms = np.array([r["ms"] for r in rows if r["strategy"] == name])
        out[name] = {"median_ms": float(np.median(ms)), "p95_ms": float(np.percentile(ms, 95)),
                     "sessions": int(ms.size)}
    return out


def paired_speedup(rows: list[dict], base: str, new: str, *, n_boot: int = 10000,
                   ci: float = 0.95, seed: int = 0) -> dict:
    """세션별 base/new 비율의 median과 bootstrap 신뢰구간. >1 이면 new가 빠르다."""
    by = {(r["session"], r["strategy"]): r["ms"] for r in rows}
    sessions = sorted({r["session"] for r in rows})
    ratio = np.array([by[(s, base)] / by[(s, new)] for s in sessions])
    rng = np.random.default_rng(seed)
    boot = np.median(rng.choice(ratio, size=(n_boot, ratio.size), replace=True), axis=1)
    lo, hi = np.percentile(boot, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    return {"base": base, "new": new, "median_speedup": float(np.median(ratio)),
            "ci_low": float(lo), "ci_high": float(hi), "sessions": int(ratio.size)}


def run_meta() -> dict:
    """결과 파일에 붙일 최소 메타데이터. 전체 환경은 env/collect_env.py가 기록한다."""
    try:
        sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"],
                                    capture_output=True, text=True).stdout.strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        sha, dirty = None, None
    return {"host": socket.gethostname(), "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__, "git_sha": sha, "git_dirty": dirty,
            "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}


def write_jsonl(path: str | Path, rows: list[dict], **fields) -> Path:
    """각 행에 메타데이터와 실험 조건(fields)을 붙여 JSONL로 추가 저장한다."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = run_meta()
    with path.open("a") as f:
        for r in rows:
            f.write(json.dumps({**meta, **fields, **r}) + "\n")
    return path
