"""커널 변형별 register / spill / shared memory / 이론 occupancy (ptxas -v).

csrc/specsamp/kernels.cu를 아키텍처마다 컴파일해 ptxas 출력을 표로 만든다.
이론 occupancy는 SM당 register 65536개, thread 1536개(sm_86, sm_89, sm_120 공통)와
아키텍처별 block 상한(sm_86 16, sm_89 24, sm_120 32)으로 계산한다.

Usage: python scripts/ptxas_resources.py [--archs 86 89 120] [--out results/resources]
"""
from __future__ import annotations

import argparse
import csv
import math
import re
import subprocess
import sysconfig
from pathlib import Path

from torch.utils.cpp_extension import include_paths

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "csrc" / "specsamp" / "kernels.cu"
REGS_PER_SM, THREADS_PER_SM = 65536, 1536
BLOCKS_PER_SM = {"86": 16, "89": 24, "120": 32}  # CUDA Programming Guide, compute capability 표


def ptxas_log(arch: str) -> list[str]:
    incs = [f"-I{p}" for p in include_paths() + [sysconfig.get_paths()["include"], str(SRC.parent)]]
    cmd = ["nvcc", "-std=c++17", "-O3", "--expt-relaxed-constexpr", "-gencode", f"arch=compute_{arch},code=sm_{arch}",
           "-Xptxas", "-v", "-c", str(SRC), "-DTORCH_EXTENSION_NAME=x", "-o", "/dev/null", *incs]
    r = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return (r.stdout + r.stderr).splitlines()


def parse(lines: list[str], arch: str) -> list[dict]:
    rows, cur = [], None
    for line in lines:
        if m := re.search(r"Compiling entry function '(\S+)'", line):
            cur = {"mangled": m.group(1)}
            rows.append(cur)
        elif cur is not None and (m := re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, "
                                                  r"(\d+) bytes spill loads", line)):
            cur["stack"], cur["spill_st"], cur["spill_ld"] = map(int, m.groups())
        elif cur is not None and (m := re.search(r"Used (\d+) registers", line)):
            cur["regs"] = int(m.group(1))
            s = re.search(r"(\d+) bytes smem", line)
            cur["smem"] = int(s.group(1)) if s else 0
    names = subprocess.run(["cu++filt"], input="\n".join(r["mangled"] for r in rows), capture_output=True,
                           text=True, check=True).stdout.splitlines()
    out = []
    for r, name in zip(rows, names):
        m = re.search(r"(s\d+_\w+_kernel)<\(int\)(\d+), \(int\)(\d+), ([^>]+)>", name)
        if not m:
            continue
        kernel, block, vec, dtype = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)
        regs_alloc = math.ceil(r["regs"] / 8) * 8
        blocks = min(REGS_PER_SM // (regs_alloc * block), THREADS_PER_SM // block, BLOCKS_PER_SM.get(arch, 32))
        out.append({"arch": f"sm_{arch}", "kernel": kernel, "dtype": "bf16" if "bfloat" in dtype else "fp32",
                    "VEC": vec, "BLOCK": block, "regs": r["regs"], "spill_st": r["spill_st"],
                    "spill_ld": r["spill_ld"], "stack": r["stack"], "smem": r["smem"], "blocks_per_sm": blocks,
                    "occupancy": round(blocks * block / THREADS_PER_SM, 3)})
    return sorted(out, key=lambda o: (o["kernel"], o["dtype"], -o["VEC"], o["BLOCK"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archs", nargs="+", default=["86", "89"])
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "resources")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for arch in a.archs:
        rows = parse(ptxas_log(arch), arch)
        path = a.out / f"ptxas_sm{arch}.csv"
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        spills = [r for r in rows if r["spill_st"] or r["spill_ld"]]
        print(f"sm_{arch}: {len(rows)} variants, {len(spills)} with spills -> {path}")


if __name__ == "__main__":
    main()
