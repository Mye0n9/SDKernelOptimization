"""Report figures from the result CSVs (matplotlib default style, no GPU).

  python -m bench.figures          → results/figures/fig{1,2,3,4}_*.{pdf,png}

fig1  logit-fused verification time over block × G for B = 1 and B = 64 (tile sweep), colored by time / best in the panel
fig2  verification time vs B: softmax + FlashInfer, vLLM main, logit-fused verification single-block and final
fig3  one decoding step's GPU time by part vs wall time, eager vs graph loop (K = 8, FI)
fig4  end-to-end time as optimizations are added, (a) B = 1 and (b) B = 64
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "figures"

plt.style.use("default")
plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.axisbelow": True})
TAB = plt.rcParams["axes.prop_cycle"].by_key()["color"]  # tab10


def rows(path):
    return list(csv.DictReader(open(path)))


def mean(xs):
    return sum(xs) / len(xs)


def save(fig, name, tight=True):
    OUT.mkdir(parents=True, exist_ok=True)
    if tight:
        fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


# ----------------------------------------------------------------------------- fig 1: tile sweep
def fig1():
    acc = defaultdict(list)
    for r in rows(RES / "sweep/b26/sweep.csv"):
        if r["vec"] == "True":
            acc[(int(r["B"]), int(r["block"]), int(r["G"]))].append(float(r["ms"]) * 1e3)
    blocks, gs = (128, 256, 512, 1024), (1, 2, 4, 8, 16, 32)
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.6), constrained_layout=True)
    for n, (ax, B) in enumerate(zip(axes, (1, 64))):
        m = [[mean(acc[(B, b, g)]) for g in gs] for b in blocks]
        best = min(min(row) for row in m)
        im = ax.imshow([[v / best for v in row] for row in m], cmap="viridis_r", vmin=1, vmax=3, origin="lower",
                       aspect="auto")
        bi, bj = next((i, j) for i in range(len(blocks)) for j in range(len(gs)) if m[i][j] == best)
        ax.plot(bj, bi, marker="*", color="red", markersize=10, linestyle="none")
        ax.set_xticks(range(len(gs)), [str(g) for g in gs])
        ax.set_yticks(range(len(blocks)), [str(b) for b in blocks])
        ax.set_xlabel("tiles per row G")
        ax.set_ylabel("threads per block")
        ax.set_title(f"({'ab'[n]}) B = {B}")
    cb = fig.colorbar(im, ax=axes, ticks=[1, 1.5, 2, 2.5, 3])
    cb.set_label("time / best")
    save(fig, "fig1_tile_sweep", tight=False)


# ----------------------------------------------------------------------------- fig 2: verification time
def fig2():
    BS = (1, 4, 16, 64)
    t = defaultdict(list)
    for r in rows(RES / "kernel/b26/kernel.csv"):
        t[(r["impl"], int(r["B"]))].append(float(r["ms"]) * 1e3)
    for r in rows(RES / "sweep/b26/resample.csv"):  # single-block correction, old default G, same machine
        if int(r["resample_G"]) == 0 and int(r["resample_block"]) == 256:
            t[("logit-fused-single", int(r["B"]))].append(float(r["ms"]) * 1e3)
    series = [("softmax+flashinfer", "Softmax + FlashInfer"), ("vllm-main", "vLLM main"),
              ("logit-fused-single", "Logit-fused verification (single-block)"), ("logit-fused", "Logit-fused verification (final)")]
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    w = 0.2
    for i, (key, label) in enumerate(series):
        xs = [b + (i - 1.5) * w for b in range(len(BS))]
        ax.bar(xs, [mean(t[(key, B)]) for B in BS], w, label=label, color=TAB[i])
    ax.set_yscale("log")
    ax.set_xticks(range(len(BS)), [str(b) for b in BS])
    ax.set_xlabel("batch size B")
    ax.set_ylabel("time per call (µs)")
    ax.grid(True, axis="y", which="major", alpha=0.4)
    ax.legend(fontsize=7.5, loc="upper left")
    ax.set_ylim(8, 30000)
    save(fig, "fig2_verify_time")


# ----------------------------------------------------------------------------- fig 3: decoding loop
def fig3():
    parts = {(int(r["B"]), r["loop"], int(r["K"]), r["strategy"]): r
             for r in rows(RES / "e2e/b28/x6_ablation_parts_n10.csv")}
    fig, a = plt.subplots(figsize=(4.8, 2.6))

    # step breakdown, K = 8, softmax + FlashInfer
    segs = [("draft forwards", TAB[0]), ("target forward", TAB[1]), ("verify + update", TAB[2]),
            ("GPU idle", TAB[7])]
    cats = [(1, "dynamic"), (1, "graph"), (64, "dynamic"), (64, "graph")]
    walls = {}
    for y, (B, loop) in enumerate(cats):
        r = parts[(B, loop, 8, "softmax+flashinfer")]
        wall = float(r["wall_step_ms"])
        vals = [float(r["draft_ms"]), float(r["target_ms"]), float(r["verify_ms"]) + float(r["update_ms"])]
        vals.append(max(0.0, wall - sum(vals)))
        left = 0.0
        for v, (lab, col) in zip(vals, segs):
            a.barh(y, v, 0.6, left=left, color=col, label=lab if y == 0 else None)
            left += v
        walls[(B, loop)] = wall
        txt = f"{wall:.0f} ms"
        if loop == "graph":  # change vs the eager step at the same B
            txt += f"  (−{1 - wall / walls[(B, 'dynamic')]:.0%})"
        a.text(max(wall, left) + 4, y, txt, va="center", fontsize=8)
    a.set_xlim(0, 360)
    a.set_yticks(range(len(cats)), [f"B={B} {'eager' if l == 'dynamic' else 'graph'}" for B, l in cats])
    a.invert_yaxis()
    a.set_xlabel("step time (ms)")
    a.grid(True, axis="x", alpha=0.4)
    a.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)
    save(fig, "fig3_step")


def fig4():
    summ = {(int(r["B"]), r["label"]): float(r["wall_mean_s"])
            for r in rows(RES / "e2e/b28/x6_ablation_e2e_n10_summary.csv")}
    fig, (b, c) = plt.subplots(1, 2, figsize=(7.2, 2.4))

    # end-to-end as optimizations are added
    for ax, B, conf, tag in ((b, 1, [("HF", "HF"), ("dyn-K8-FI", "eager"), ("graph-K8-FI", "+graph"),
                                      ("graph-K2-FI", "+K=2"), ("graph-K2-logit-fused", "+logit-fused")], "(a) B = 1"),
                             (c, 64, [("dyn-K8-FI", "eager"), ("graph-K8-FI", "+graph"), ("graph-K2-FI", "+K=2"),
                                      ("graph-K2-logit-fused", "+logit-fused")], "(b) B = 64")):
        vals = [summ[(B, k)] for k, _ in conf]
        ax.barh(range(len(conf)), vals, 0.6, color=[TAB[0]] * (len(conf) - 1) + [TAB[3]])
        for y, (v, (_, lab)) in enumerate(zip(vals, conf)):
            txt = f"{v:.2f} s"
            if lab.startswith("+"):  # change vs the bar above (previous configuration)
                txt += f"  (−{1 - v / vals[y - 1]:.0%})"
            ax.text(v + max(vals) * 0.02, y, txt, va="center", fontsize=8)
        ax.set_xlim(0, max(vals) * 1.55)
        ax.set_yticks(range(len(conf)), [l for _, l in conf])
        ax.invert_yaxis()
        ax.set_xlabel("end-to-end time (s)")
        ax.grid(True, axis="x", alpha=0.4)
        ax.set_title(tag)
    save(fig, "fig4_e2e")


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    fig4()
