"""Fig 5: 기준 알고리즘의 순차 단계가 커널에서 어떤 병렬 연산으로 바뀌는가 (schematic).

그림 문법: 가로 = 시간(순서가 있는 단계), 세로로 쌓인 칸 = 같은 시간에 동시에 일하는 thread/block.
행 (각 행 = 기준 알고리즘의 순차 단계 하나)
  A. 위치 루프: for i < K: if u_i >= p_i(x_i)/q_i(x_i): break
     -> lane i가 동시에 판정, __ballot_sync 비트마스크, __ffs로 첫 거부 j   (kernels.cu s2/s3/s4)
  B. 정규화 합 s = sum_v max(p_j - q_j, 0)
     -> thread별 부분합(V/T개) -> warp shuffle 트리 -> block 트리         (common.cuh block_sum)
  C. 역CDF: c += r_v; if c > u*s: return v
     -> Split-Lazy: G개 구간 합 scan으로 구간 g 선택 -> 그 구간만 block scan (s3 last block, row_sample_range)
  D. softmax: m = max_v l_v (1회 순회), s = sum_v exp(l_v - m) (2회째 순회)
     -> 구간별 (m_g, s_g) 한 번에, ms_combine 병합                              (s4, block_ms / ms_combine)
Usage: python <render_guard.py> figures/src/fig5_seq_to_parallel.py <research-plot skill dir> figures/out
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import helper  # noqa: E402

rp = helper(sys.argv[1])
OUT = Path(sys.argv[2])

INK, MUTED = "#1F2937", "#64748B"
SEQ = "#D5DCE5"      # 순차 단계
PAR = "#BFD3EE"      # 병렬 작업
ACC, REJ, SKIP = "#BFD3EE", "#F2C894", "#F1F4F8"
OUTC = "#C97212"     # 결과

ROW_H = 2.7
X_SEQ, X_PAR, X_USE = 0.0, 8.6, 17.4


def chip(ax, x, y, text, w=0.95, h=0.42, fc=SEQ, ec="#94A3B8", fs=10.5, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=0.9, ls=ls))
    ax.text(x + w / 2, y, text, ha="center", va="center", fontsize=fs, color=INK)
    return x + w


def arrow(ax, x0, y0, x1, y1, color=MUTED, lw=1.1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, color=color, lw=lw,
                                 shrinkA=1, shrinkB=1))


def chain(ax, x, y, labels, fcs=None, gap=0.28, w=0.95):
    """순차 실행: 칸 사이를 화살표로 잇는다."""
    for k, lab in enumerate(labels):
        fc = fcs[k] if fcs else SEQ
        ls = "--" if fc == SKIP else "-"
        x1 = chip(ax, x, y, lab, w=w, fc=fc, ls=ls)
        if k < len(labels) - 1:
            arrow(ax, x1, y, x1 + gap, y, color=MUTED if fc != SKIP else "#CBD5E1")
        x = x1 + gap
    return x - gap


def stack(ax, x, yc, labels, fc=PAR, w=0.95, h=0.34, dy=0.4):
    """동시 실행: 같은 x에 세로로 쌓는다. 각 칸의 중심 y 목록을 돌려준다."""
    n = len(labels)
    ys = [yc + (n - 1) / 2 * dy - k * dy for k in range(n)]
    for lab, y in zip(labels, ys):
        chip(ax, x, y, lab, w=w, h=h, fc=fc, fs=9.5)
    return ys


def tree(ax, x, yc, widths=(8, 4, 2, 1), step=0.85, dy=0.22, fc=PAR, labels=None):
    """reduction 트리: 단계마다 칸 수가 절반."""
    prev = None
    for lv, n in enumerate(widths):
        ys = [yc + (n - 1) / 2 * dy * (8 / n) ** 0 * 1 - k * dy * (widths[0] / n) for k in range(n)]
        ys = [yc + ((n - 1) / 2 - k) * dy * (widths[0] / n) for k in range(n)]
        xx = x + lv * step
        for y in ys:
            ax.add_patch(FancyBboxPatch((xx, y - 0.1), 0.42, 0.2, boxstyle="round,pad=0.01,rounding_size=0.05",
                                        fc=fc if lv < len(widths) - 1 else OUTC, ec="#94A3B8", lw=0.7))
        if prev is not None:
            for k, y in enumerate(ys):
                for py in prev[2 * k:2 * k + 2]:
                    ax.plot([xx - step + 0.42, xx], [py, y], color=MUTED, lw=0.8)
        if labels:
            ax.text(xx + 0.21, yc - 0.95, labels[lv], ha="center", va="top", fontsize=9.5, color=MUTED)
        prev = ys
    return x + (len(widths) - 1) * step + 0.42


def header(ax, y, letter, title):
    ax.text(X_SEQ - 0.2, y + 1.15, f"{letter}  {title}", fontsize=13, fontweight="bold", color=INK, va="center")
    ax.plot([X_SEQ - 0.2, X_USE + 4.4], [y + 1.42, y + 1.42], color="#E3E8EF", lw=1)


def steps(ax, x, y, text):
    ax.text(x, y, text, fontsize=10.5, color=MUTED, va="center", style="italic")


with rp.style_context():
    fig, ax = plt.subplots(figsize=(16, 12), layout="constrained")
    ax.set_xlim(-0.4, X_USE + 4.6)
    ax.set_ylim(-4 * ROW_H + 0.9, 2.6)
    ax.axis("off")

    ax.text(X_SEQ, 2.3, "sequential reference (1 thread)", fontsize=14, fontweight="bold", color=INK)
    ax.text(X_PAR, 2.3, "parallel kernel (threads / blocks)", fontsize=14, fontweight="bold", color=INK)
    ax.text(X_USE, 2.3, "used by", fontsize=14, fontweight="bold", color=INK)
    arrow(ax, X_SEQ, 1.95, X_SEQ + 7.6, 1.95, color=INK, lw=1.4)
    ax.text(X_SEQ + 7.7, 1.95, "time", fontsize=11, va="center", color=INK)
    arrow(ax, X_PAR, 1.95, X_PAR + 7.6, 1.95, color=INK, lw=1.4)
    ax.text(X_PAR + 7.7, 1.95, "time", fontsize=11, va="center", color=INK)
    ax.text(X_PAR - 0.25, 1.62, "↕ same time = concurrent", fontsize=10.5, color=MUTED, va="center")

    # ---- A. 위치 루프
    y = 0.0
    header(ax, y, "A", "acceptance loop over positions i = 0..K−1 (stop at first reject)")
    fcs = [SEQ, SEQ, REJ, SKIP, SKIP, SKIP]
    end = chain(ax, X_SEQ, y, [f"test {i}" for i in range(6)], fcs=fcs, w=0.9)
    steps(ax, X_SEQ, y - 0.62, "j+1 dependent steps (up to K); break at j = 2")
    ys = stack(ax, X_PAR, y, [f"lane {i}" for i in range(6)], fc=PAR, w=0.9, h=0.3, dy=0.34)
    for i, yy in enumerate(ys):
        ax.text(X_PAR + 1.0, yy, "1" if i == 2 or i == 4 else "0", fontsize=9.5, va="center", color=INK)
        arrow(ax, X_PAR + 1.2, yy, X_PAR + 2.0, y, color="#CBD5E1", lw=0.8)
    x = chip(ax, X_PAR + 2.05, y, "__ballot_sync", w=1.55, fc="#E0E7F1")
    arrow(ax, x, y, x + 0.3, y)
    x = chip(ax, x + 0.3, y, "0b010100", w=1.25, fc="#E0E7F1")
    arrow(ax, x, y, x + 0.3, y)
    x = chip(ax, x + 0.3, y, "__ffs", w=0.8, fc="#E0E7F1")
    arrow(ax, x, y, x + 0.3, y)
    chip(ax, x + 0.3, y, "j = 2", w=0.85, fc=OUTC, ec=OUTC)
    steps(ax, X_PAR + 2.05, y - 0.62, "K tests at once + 2 warp instructions")
    ax.text(X_USE, y + 0.15, "Lazy, Split-Lazy,\nLogits-Fused", fontsize=11.5, va="center", color=INK)
    ax.text(X_USE, y - 0.62, "Fused-Eager: all K+1 rows\nprocessed speculatively", fontsize=10, va="center",
            color=MUTED)

    # ---- B. 정규화 합
    y = -ROW_H
    header(ax, y, "B", "normalizer  s = Σ_v max(p_j − q_j, 0)")
    end = chain(ax, X_SEQ, y, ["+ r₀", "+ r₁", "+ r₂", "…", "+ r_V−1"], w=0.95)
    chip(ax, end + 0.3, y, "s", w=0.5, fc=OUTC, ec=OUTC)
    arrow(ax, end, y, end + 0.3, y)
    steps(ax, X_SEQ, y - 0.62, "V dependent additions (V = 151,936)")
    tree(ax, X_PAR, y, labels=["V/T per\nthread", "warp\nshuffle", "", "block"])
    ax.text(X_PAR + 3.35, y, "→  s", fontsize=12, va="center", color=INK)
    steps(ax, X_PAR + 4.3, y + 0.15, "V/(T·VEC) loads\n+ log₂T levels")
    ax.text(X_USE, y + 0.15, "all kernels", fontsize=11.5, va="center", color=INK)
    ax.text(X_USE, y - 0.55, "Split-Lazy: G blocks,\neach a chunk of V/G", fontsize=10, va="center", color=MUTED)

    # ---- C. 역CDF
    y = -2 * ROW_H
    header(ax, y, "C", "inverse CDF  c += r_v,  stop when c > u·s")
    end = chain(ax, X_SEQ, y, ["c+=r₀", "c+=r₁", "…", "c+=r_v"], w=0.95)
    arrow(ax, end, y, end + 0.3, y)
    chip(ax, end + 0.3, y, "c > u·s → v", w=1.45, fc=OUTC, ec=OUTC)
    steps(ax, X_SEQ, y - 0.62, "up to V dependent steps")
    ys = stack(ax, X_PAR, y, ["Σ chunk 0", "Σ chunk 1", "Σ chunk 2", "Σ chunk 3"], w=1.05, h=0.28, dy=0.32)
    for yy in ys:
        arrow(ax, X_PAR + 1.08, yy, X_PAR + 1.55, y, color="#CBD5E1", lw=0.8)
    x = chip(ax, X_PAR + 1.6, y, "scan G sums", w=1.4, fc="#E0E7F1")
    arrow(ax, x, y, x + 0.3, y)
    x = chip(ax, x + 0.3, y, "chunk g", w=0.95, fc="#E0E7F1")
    arrow(ax, x, y, x + 0.3, y)
    ys = stack(ax, x + 0.3, y, ["t0", "t1", "t2", "t3"], w=0.55, h=0.28, dy=0.34)
    ax.text(x + 0.3 + 0.27, y - 0.8, "block scan\nin chunk g", fontsize=9.5, ha="center", va="top", color=MUTED)
    x2 = x + 0.3 + 0.55
    for yy in ys:
        arrow(ax, x2, yy, x2 + 0.45, y, color="#CBD5E1", lw=0.8)
    chip(ax, x2 + 0.5, y, "v", w=0.5, fc=OUTC, ec=OUTC)
    steps(ax, X_PAR, y - 0.95, "log₂G + (V/G)/(T·VEC)·log₂T")
    ax.text(X_USE, y + 0.15, "Split-Lazy (two-level)", fontsize=11.5, va="center", color=INK)
    ax.text(X_USE, y - 0.55, "Lazy, Fused-Eager, Logits-Fused:\none block scans tiles,\nstops early",
            fontsize=10, va="center", color=MUTED)

    # ---- D. softmax
    y = -3 * ROW_H
    header(ax, y, "D", "softmax normalizer from logits  (max pass, then Σexp pass)")
    end = chain(ax, X_SEQ, y + 0.28, ["max l₀", "max l₁", "…", "max l_V−1"], w=1.3)
    end = chain(ax, X_SEQ, y - 0.28, ["+e^(l₀−m)", "+e^(l₁−m)", "…", "+e^(l_V−1 − m)"], w=1.3)
    steps(ax, X_SEQ, y - 0.85, "2 passes × V, for each of 2K+1 rows")
    ys = stack(ax, X_PAR, y, ["(m₀, s₀)", "(m₁, s₁)", "(m₂, s₂)", "(m₃, s₃)"], w=1.05, h=0.3, dy=0.36)
    ax.text(X_PAR + 0.52, y - 0.95, "G blocks,\none pass", fontsize=9.5, ha="center", va="top", color=MUTED)
    mid = [(ys[0] + ys[1]) / 2, (ys[2] + ys[3]) / 2]
    for k, my in enumerate(mid):
        ax.add_patch(FancyBboxPatch((X_PAR + 1.55, my - 0.1), 0.42, 0.2, boxstyle="round,pad=0.01,rounding_size=0.05",
                                    fc=PAR, ec="#94A3B8", lw=0.7))
        for yy in ys[2 * k:2 * k + 2]:
            ax.plot([X_PAR + 1.05, X_PAR + 1.55], [yy, my], color=MUTED, lw=0.8)
        ax.plot([X_PAR + 1.97, X_PAR + 2.4], [my, y], color=MUTED, lw=0.8)
    ax.add_patch(FancyBboxPatch((X_PAR + 2.4, y - 0.1), 0.42, 0.2, boxstyle="round,pad=0.01,rounding_size=0.05",
                                fc=OUTC, ec="#94A3B8", lw=0.7))
    ax.text(X_PAR + 2.0, y - 0.95, "ms_combine", fontsize=9.5, ha="center", va="top", color=MUTED)
    ax.text(X_PAR + 3.6, y, "→  LSE = m + log s", fontsize=12, va="center", color=INK)
    steps(ax, X_PAR + 3.6, y - 0.62, "(V/G)/(T·VEC) + log₂T + log₂G")
    ax.text(X_USE, y + 0.15, "Logits-Fused", fontsize=11.5, va="center", color=INK)
    ax.text(X_USE, y - 0.55, "no FP32 probability\ntensor written", fontsize=10, va="center", color=MUTED)

    m = rp.save_figure(fig, OUT / "fig5_sequential_to_parallel", formats=("png", "pdf"), overwrite=True, dpi=240)
print(json.dumps(m, default=str)[:120])
