"""P0 산출물: 실험 환경을 results/environment/<host>.json 으로 기록한다.

Usage: python env/collect_env.py [--out PATH]
"""
from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import os
import platform
import shutil
import socket
import subprocess
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ["torch", "numpy", "scipy", "pandas", "transformers", "triton", "flashinfer-python", "vllm"]
NVSMI_FIELDS = ["name", "driver_version", "memory.total", "clocks.sm", "clocks.mem",
                "clocks.max.sm", "clocks.max.mem", "temperature.gpu", "power.limit",
                "utilization.gpu", "memory.used"]


def run(cmd: list[str]) -> str | None:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def git_info() -> dict:
    sha = run(["git", "-C", str(ROOT), "rev-parse", "HEAD"])
    status = run(["git", "-C", str(ROOT), "status", "--porcelain"])
    return {"sha": sha, "dirty": bool(status) if status is not None else None}


def gpu_info() -> list[dict]:
    """CUDA_VISIBLE_DEVICES로 보이는 GPU들의 정적 속성과 현재 clock/온도."""
    smi = run(["nvidia-smi", f"--query-gpu=index,uuid,{','.join(NVSMI_FIELDS)}",
               "--format=csv,noheader,nounits"])
    smi_by_uuid = {}
    for line in (smi or "").splitlines():
        vals = [v.strip() for v in line.split(",")]
        smi_by_uuid[vals[1]] = dict(zip(NVSMI_FIELDS, vals[2:]))

    gpus = []
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        uuid = "GPU-" + str(p.uuid) if hasattr(p, "uuid") else None
        gpus.append({
            "index": i, "name": p.name, "uuid": uuid, "compute_capability": f"{p.major}.{p.minor}",
            "sm_count": p.multi_processor_count, "total_memory_bytes": p.total_memory,
            "l2_cache_bytes": getattr(p, "L2_cache_size", None),
            "nvidia_smi": smi_by_uuid.get(uuid),
        })
    return gpus


def profiling_restricted() -> str | None:
    try:
        for line in Path("/proc/driver/nvidia/params").read_text().splitlines():
            if line.startswith("RmProfilingAdminOnly"):
                return line.split(":")[1].strip()
    except OSError:
        pass
    return None


def collect() -> dict:
    nvcc = run(["nvcc", "--version"])
    return {
        "collected_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "os": platform.platform(),
        "python": platform.python_version(),
        "git": git_info(),
        "torch": {"version": torch.__version__, "cuda_runtime": torch.version.cuda,
                  "cudnn": torch.backends.cudnn.version(), "cuda_available": torch.cuda.is_available()},
        "nvcc": nvcc.splitlines()[-1] if nvcc else None,
        "nvcc_path": shutil.which("nvcc"),
        "cuda_home": os.environ.get("CUDA_HOME"),
        "torch_cuda_arch_list": os.environ.get("TORCH_CUDA_ARCH_LIST"),
        "packages": {name: _version(name) for name in PACKAGES},
        "gpus": gpu_info() if torch.cuda.is_available() else [],
        "profiling": {"RmProfilingAdminOnly": profiling_restricted(),
                      "nsys": shutil.which("nsys"), "ncu": shutil.which("ncu")},
    }


def _version(name: str) -> str | None:
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    env = collect()
    out = args.out or ROOT / "results" / "environment" / f"{env['host']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(env, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
