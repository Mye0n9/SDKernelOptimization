"""측정 도구 동작 검사 (GPU 필요)."""
import pytest
import torch

from bench.harness import paired_speedup, run_paired, summarize, write_jsonl

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_paired_run_and_summary(tmp_path):
    x = torch.randn(1 << 22, device="cuda")
    y = torch.randn(1 << 24, device="cuda")
    rows = run_paired({"small": lambda i: x.sum(), "large": lambda i: y.sum()},
                      iters=50, sessions=5, warmup=5)
    assert len(rows) == 10
    s = summarize(rows)
    assert s["large"]["median_ms"] > s["small"]["median_ms"]
    sp = paired_speedup(rows, base="large", new="small")
    assert sp["ci_low"] <= sp["median_speedup"] <= sp["ci_high"] and sp["median_speedup"] > 1
    out = write_jsonl(tmp_path / "r.jsonl", rows, shape=[1, 2, 3])
    assert len(out.read_text().splitlines()) == 10


def test_rejects_too_few_sessions():
    with pytest.raises(ValueError):
        run_paired({"a": lambda i: None}, iters=1, sessions=2)
