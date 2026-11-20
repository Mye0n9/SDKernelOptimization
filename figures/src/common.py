"""그림 공통: 스타일 helper 경로, 엔티티(구현)별 색/marker, 결과 파일 로더.

모든 그림 스크립트는 `python <render_guard> figures/src/<fig>.py <research-plot skill dir> figures/out`으로 실행한다.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from specsamp.names import label  # noqa: E402


def helper(skill_dir: str):
    sys.path.insert(0, str(Path(skill_dir).resolve() / "scripts"))
    import research_plot  # noqa: PLC0415
    return research_plot


DARK = "#5B6675"
LIGHT_BLUE = "#7FA7D9"
# 결과 strategy id -> (색, marker, linestyle). 같은 구현은 모든 그림에서 같은 모양.
STYLE = {
    "vllm": ("#9AA5B1", "v", "--"),
    "flashinfer": (DARK, "s", "--"),
    "s1": (LIGHT_BLUE, "^", "-"),
    "s2": ("#2563B9", "o", "-"),
    "s3": ("#C97212", "D", "-"),
    "softmax+vllm": ("#9AA5B1", "v", "--"),
    "softmax+flashinfer": (DARK, "s", "--"),
    "s4": ("#7652AF", "P", "-"),
}
PROB = ["vllm", "flashinfer", "s1", "s2", "s3"]
LOGIT = ["softmax+vllm", "softmax+flashinfer", "s4"]
BS = [1, 4, 16, 64]
QWEN_V = 151936
SMS = {"A6000": 84, "PRO6000": 188}
GPU_LABEL = {"A6000": "RTX A6000 (84 SMs)", "PRO6000": "RTX PRO 6000 Blackwell (188 SMs)"}
REAL_HOST = {"A6000": "n02", "PRO6000": "n05"}
SYNTH_TAG = {"A6000": "a6000_v2_", "PRO6000": "pro6000_v2_"}


def rows(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def real(gpu: str, pair: str = "0.5b-1.5b") -> dict:
    """(unit, B, K, l2, strategy) -> row. 실제 Qwen logits (bench.qwen_logits)."""
    out = {}
    for r in rows(ROOT / "results" / "qwen_logits" / REAL_HOST[gpu] / "qwen_v1_compare_summary.csv"):
        if r["input"] == pair:
            out[(r["unit"], int(r["B"]), int(r["K"]), r["l2"], r["strategy"])] = r
    return out


def synthetic(gpu: str) -> dict:
    """합성 입력 (bench.percall compare, V=151936). ANCHOR 중복은 첫 행만."""
    out = {}
    for r in rows(ROOT / "results" / "percall" / f"{SYNTH_TAG[gpu]}compare_summary.csv"):
        if int(r["V"]) == QWEN_V:
            out.setdefault((r["unit"], int(r["B"]), int(r["K"]), r["l2"], r["strategy"]), r)
    return out


__all__ = ["ROOT", "label", "helper", "STYLE", "PROB", "LOGIT", "BS", "QWEN_V", "SMS", "GPU_LABEL",
           "real", "synthetic", "DARK"]
