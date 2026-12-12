"""그림 공통: 스타일 helper 경로, 엔티티(구현)별 색/marker, 결과 파일 로더.

모든 그림 스크립트는 `python <render_guard> figures/src/<fig>.py <research-plot skill dir> figures/out`으로 실행한다.
"""
from __future__ import annotations

import csv
import json
import os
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
SMS = {"A6000": 84, "PRO6000": 188, "RTX3090": 82, "RTX4090": 128}
GPU_LABEL = {"A6000": "RTX A6000 (84 SMs)", "PRO6000": "RTX PRO 6000 Blackwell (188 SMs)",
             "RTX3090": "RTX 3090 (82 SMs)", "RTX4090": "RTX 4090 (128 SMs)"}
# 실제 logits 결과 폴더(host). 이전 클러스터는 고정 host, 현재 클러스터는 jsonl의 gpu 이름으로 찾는다(_real_path).
REAL_HOST = {"A6000": "n02", "PRO6000": "n05"}
REAL_TAG = {"A6000": "qwen_v1_", "PRO6000": "qwen_v1_", "RTX3090": "qwen_v1_rtx_", "RTX4090": "qwen_v1_rtx_"}
SYNTH_TAG = {"A6000": "a6000_v2_", "PRO6000": "pro6000_v2_", "RTX3090": "rtx3090_v2_", "RTX4090": "rtx4090_v2_"}
# 그림에 넣을 GPU (fig3 등). 예) FIG_GPUS=RTX3090,RTX4090 bash figures/make_all.sh
FIG_GPUS = os.environ.get("FIG_GPUS", "A6000,PRO6000").split(",")


def _real_path(gpu: str) -> Path:
    res = ROOT / "results" / "qwen_logits"
    tag = REAL_TAG[gpu]
    if gpu in REAL_HOST:
        return res / REAL_HOST[gpu] / f"{tag}compare_summary.csv"
    key = gpu.lower()
    for path in sorted(res.glob(f"*/{tag}compare_summary.csv")):
        meta = path.with_name(f"{tag}compare.jsonl")
        if meta.exists() and key in json.loads(meta.open().readline())["gpu"].replace(" ", "").lower():
            return path
    raise FileNotFoundError(f"{gpu}: results/qwen_logits/*/{tag}compare_summary.csv 없음")


def rows(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def real(gpu: str, pair: str = "0.5b-1.5b") -> dict:
    """(unit, B, K, l2, strategy) -> row. 실제 Qwen logits (bench.qwen_logits)."""
    out = {}
    for r in rows(_real_path(gpu)):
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


__all__ = ["ROOT", "label", "helper", "STYLE", "PROB", "LOGIT", "BS", "QWEN_V", "SMS", "GPU_LABEL", "FIG_GPUS",
           "real", "synthetic", "DARK"]
