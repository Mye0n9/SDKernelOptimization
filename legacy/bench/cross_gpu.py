"""GPU 종류별 percall 결과를 나란히 비교한다 (같은 측정 방법, 같은 코드).

입력: results/percall/<tag>compare_summary.csv, results/percall/<tag>sweep_summary.csv (merge 결과)
출력: 표준 출력 + results/cross_gpu/<name>.csv

1) compare: 조건(B,K,V,L2)마다 GPU별 주요 배율
   - 확률 입력: S2/FlashInfer, S3/FlashInfer, S3/S2, S1/S2
   - logits 입력: S4/softmax+FlashInfer
2) sweep: GPU별, stage별로 조건마다 가장 빠른 설정과 현재 기본 설정의 손해(기본/최적),
   그리고 모든 조건에서 평균적으로 가장 좋은 고정 설정

Usage: python -m bench.cross_gpu A6000=a6000_v2_ PRO6000=pro6000_v2_
"""
from __future__ import annotations

import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "percall"
OUT = ROOT / "results" / "cross_gpu"


def load(tag: str, kind: str) -> list[dict]:
    path = RES / f"{tag}{kind}_summary.csv"
    if not path.exists():
        return []
    rows = list(csv.DictReader(path.open()))
    # ANCHOR 조건은 shard마다 중복된다: 첫 shard 것만 쓴다.
    first = {}
    out = []
    for r in rows:
        key = (r["unit"], r["B"], r["K"], r["V"], r["l2"], r["strategy"])
        if key in first:
            continue
        first[key] = True
        out.append(r)
    return out


def us(r):
    return float(r["median_ms"]) * 1e3


# 현재 기본 설정의 sweep 전략 이름 (specsamp.kernels.DEFAULT_BLOCK, 자동 G)
DEFAULT_BLOCK = {"s1": 1024, "s2": 1024, "s4": 1024}


def default_name(stage: str, r: dict) -> str:
    if stage in ("s1", "s2"):
        return f"{stage}/b{DEFAULT_BLOCK[stage]}/v1"
    if stage == "s3":
        return f"s3/default/G{r['auto_G']}"
    return f"s4/b{DEFAULT_BLOCK['s4']}/G{r['auto_G']}"


def compare_table(gpus: dict[str, str]):
    data = {g: {(r["unit"], int(r["B"]), int(r["K"]), int(r["V"]), r["l2"], r["strategy"]): r
                for r in load(t, "compare")} for g, t in gpus.items()}
    ratios = [("A", "s2", "flashinfer"), ("A", "s3", "flashinfer"), ("A", "s3", "s2"), ("A", "s1", "s2"),
              ("B", "s4", "softmax+flashinfer")]
    out = []
    keys = sorted({k[:5] for d in data.values() for k in d})
    hdr = f"{'cond':28s}" + "".join(f"{f'{n}/{d}':>26s}" for _, n, d in ratios)
    print("== compare: 배율 (GPU별, 같은 L2 조건) ==")
    print(hdr)
    for unit, B, K, V, l2 in keys:
        if unit != "A":
            continue
        for g in gpus:
            cells, row = [], {"gpu": g, "B": B, "K": K, "V": V, "l2": l2}
            for u, n, dname in ratios:
                a, b = data[g].get((u, B, K, V, l2, n)), data[g].get((u, B, K, V, l2, dname))
                val = us(b) / us(a) if a and b else float("nan")
                row[f"{n}/{dname}"] = val
                cells.append(f"{val:26.2f}")
            out.append(row)
            print(f"{f'B={B} K={K} V={V} {l2} {g}':28s}" + "".join(cells))
    return out


def sweep_table(gpus: dict[str, str]):
    print("\n== sweep: stage별 기본 설정 손해와 GPU별 최적 고정 설정 ==")
    out = []
    for g, tag in gpus.items():
        rows = load(tag, "sweep")
        if not rows:
            print(f"{g}: sweep 결과 없음")
            continue
        by = defaultdict(list)
        for r in rows:
            stage = r["strategy"].split("/")[0]
            by[(stage, int(r["B"]), int(r["V"]), r["l2"])].append(r)
        agg = defaultdict(list)
        for (stage, B, V, l2), rs in sorted(by.items()):
            best = min(rs, key=us)
            d = next((r for r in rs if r["strategy"] == default_name(stage, r)), None)
            loss = us(d) / us(best) if d else float("nan")
            out.append({"gpu": g, "stage": stage, "B": B, "V": V, "l2": l2, "best": best["strategy"],
                        "best_us": us(best), "default": d["strategy"] if d else "", "default_over_best": loss})
            for r in rs:
                if "default" not in r["strategy"]:
                    agg[(stage, r["strategy"].split("/", 1)[1])].append(us(r) / us(best))
        for stage in ("s1", "s2", "s3", "s4"):
            losses = [o["default_over_best"] for o in out if o["gpu"] == g and o["stage"] == stage
                      and not math.isnan(o["default_over_best"])]
            if not losses:
                continue
            cand = [(k[1], v) for k, v in agg.items() if k[0] == stage]
            full = max(len(v) for _, v in cand)
            best_fixed = min(((n, v) for n, v in cand if len(v) == full),
                             key=lambda nv: sum(map(math.log, nv[1])) / len(nv[1]))
            gm = math.exp(sum(map(math.log, best_fixed[1])) / len(best_fixed[1]))
            print(f"{g:8s} {stage}: 기본 설정 손해 geomean x{math.exp(sum(map(math.log, losses)) / len(losses)):.3f} "
                  f"(max x{max(losses):.2f}) | 최적 고정 설정 {best_fixed[0]} geomean x{gm:.3f}")
    return out


def write(name: str, rows: list[dict]):
    if not rows:
        return
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f"{name}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    gpus = dict(a.split("=", 1) for a in sys.argv[1:])
    write("compare_ratios", compare_table(gpus))
    write("sweep_defaults", sweep_table(gpus))


if __name__ == "__main__":
    main()
