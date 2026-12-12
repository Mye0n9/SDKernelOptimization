"""발표용 결과 그림 (11/30). research-loop 플러그인 없이 matplotlib만 쓴다.

python figures/src/fig_results_1130.py   → figures/out/r1130_*.png / .pdf

색: 검증된 기본 팔레트를 고정 순서로 엔티티에 붙인다(그림마다 같은 엔티티 = 같은 색).
기준선(FlashInfer, HF, 기존 loop)은 중립 회색. 서버에 한글 글꼴이 없어 그림 글자는 영어.
"""
from __future__ import annotations

import csv
import glob
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "figures" / "out"
R = ROOT / "results"

# 팔레트 (references/palette.md 기본값, light)
TEXT, TEXT2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
BASE = "#9a9a9a"          # 기준선(중립)
BASE_DARK = "#6b6b6b"
C = {"s4": "#257de0", "s3": "#f47230", "s2": "#00b894", "s1": "#f2a600"}  # 엔티티 고정
NAME = {"s1": "S1 Fused-Eager", "s2": "S2 Lazy", "s3": "S3 Split-Lazy", "s4": "S4 Logits-Fused"}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": TEXT, "axes.titlelocation": "left",
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
    "legend.frameon": False, "legend.fontsize": 9, "savefig.bbox": "tight", "savefig.dpi": 200,
})


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def pick(stem):
    """n회 반복본(_n10)이 있으면 그것을, 없으면 기존 파일."""
    p = glob.glob(str(R / f"framework_gaps/*/{stem}_n10.csv")) or glob.glob(str(R / f"framework_gaps/*/{stem}.csv"))
    return p[0] if p else None


def pick_summary(stem):
    p = glob.glob(str(R / f"framework_gaps/*/{stem}_n10_summary.csv")) or glob.glob(str(R / f"framework_gaps/*/{stem}_summary.csv"))
    return p[0] if p else None


def mean_or_median(r):
    """(wall, wall std, 배율, 배율 std): n회본은 평균 ± 표준편차, 기존본은 median."""
    if "wall_mean_s" in r:
        return float(r["wall_mean_s"]), float(r["wall_std_s"]), float(r["x_mean"]), float(r["x_std"])
    return float(r["wall_s"]), float("nan"), float(r["x_vs_base"]), float("nan")


def save(fig, name, note, y=-0.02):
    import textwrap
    fig.text(0.0, y, "\n".join(textwrap.wrap(note.strip(), 120)), fontsize=7.5, color=TEXT2, ha="left", va="top")
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"r1130_{name}.{ext}")
    plt.close(fig)
    print("wrote", OUT / f"r1130_{name}.png")


def bar_labels(ax, bars, fmt, color=TEXT, pad=3, size=8.5):
    for b in bars:
        h = b.get_height()
        ax.annotate(fmt(h), (b.get_x() + b.get_width() / 2, h), xytext=(0, pad), textcoords="offset points",
                    ha="center", va="bottom", fontsize=size, color=color)


# ----------------------------------------------------------------------------- F1 커널 배율 vs B
def f1_kernel_speedup():
    rs = []
    for p in glob.glob(str(R / "spec_workloads/b*/sw_v1_*compare_summary.csv")):
        rs += [r for r in rows(p) if r["kind"] == "dense" and r["K"] == "8" and r["l2"] == "cold"]
    Bs = [1, 4, 16, 64]
    geo = {s: [] for s in C}
    for B in Bs:
        per = {}
        for r in rs:
            if int(r["B"]) == B:
                per.setdefault(r["workload"], {}).setdefault(r["strategy"], []).append(float(r["median_ms"]))
        for s in C:
            base = "softmax+flashinfer" if s == "s4" else "flashinfer"
            x = [np.median(d[base]) / np.median(d[s]) for d in per.values() if s in d and base in d]
            geo[s].append(float(np.exp(np.mean(np.log(x)))))
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    ax.axhline(1, color=BASE_DARK, lw=1, ls="--")
    ax.text(20, 0.93, "baseline = 1x", color=TEXT2, fontsize=8, va="top")
    for s in ["s4", "s3", "s2", "s1"]:
        ax.plot(Bs, geo[s], color=C[s], lw=2, marker="o", ms=6, label=NAME[s])
        ax.annotate(f"{NAME[s]}  {geo[s][-1]:.2f}x", (Bs[-1], geo[s][-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=TEXT)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(Bs, [str(b) for b in Bs])
    ax.set_yticks([0.2, 0.5, 1, 2, 5, 10], ["0.2x", "0.5x", "1x", "2x", "5x", "10x"])
    ax.set_xlabel("batch size B")
    ax.set_ylabel("speedup vs baseline (log)")
    ax.set_title("Verification kernel speedup (real draft workloads, geomean of 8)")
    ax.legend(loc="lower left")
    ax.set_xlim(0.8, 64 * 3.2)
    save(fig, "f1_kernel_speedup", "RTX 3090, K=8, V=151936, cold L2, CUDA Graph time. S1-S3 vs FlashInfer; S4 vs Softmax + FlashInfer. "
         "Source: results/spec_workloads/")


# ----------------------------------------------------------------------------- F2 검증 단계 분해
def f2_verify_breakdown():
    d = {}
    for r in rows(R / "overhead/b01/breakdown.csv"):
        if r["K"] == "8" and r["V"] == "151936":
            d[(int(r["B"]), r["strategy"])] = float(r["graph_us"])
    Bs = [1, 4, 16, 64]
    tot = np.array([d[(B, "softmax+flashinfer")] for B in Bs])
    smp = np.array([d[(B, "flashinfer")] for B in Bs])
    sm = tot - smp
    s4 = np.array([d[(B, "s4")] for B in Bs])
    x = np.arange(len(Bs))
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    w = 0.36
    b1 = ax.bar(x - w / 2 - 0.01, sm, w, color=BASE_DARK, label="softmax (prob. tensors)")
    ax.bar(x - w / 2 - 0.01, smp, w, bottom=sm + tot.max() * 0.004, color=BASE, label="sampler (FlashInfer)")
    b3 = ax.bar(x + w / 2 + 0.01, s4, w, color=C["s4"], label=NAME["s4"])
    for i in range(len(Bs)):
        ax.annotate(f"softmax {sm[i] / tot[i] * 100:.0f}%", (x[i] - w / 2, tot[i]), xytext=(0, 3),
                    textcoords="offset points", ha="center", fontsize=8, color=TEXT)
        ax.annotate(f"{tot[i] / s4[i]:.1f}x", (x[i] + w / 2, s4[i]), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=8.5, color=TEXT, weight="bold")
    ax.set_yscale("log")
    ax.set_xticks(x, [f"B={b}" for b in Bs])
    ax.set_ylabel("time per verification (µs, log)")
    ax.set_title("Where verification time goes: softmax dominates")
    ax.legend(loc="upper left")
    save(fig, "f2_verify_breakdown", "RTX 3090, K=8, V=151936, CUDA Graph replay time. Left bar: Softmax + FlashInfer split into softmax and sampler; "
         "right bar: S4 (logits in, no probability tensors). Source: results/overhead/b01/")


# ----------------------------------------------------------------------------- F3 ncu
def f3_ncu():
    d = {(r["strategy"], int(r["B"])): r for r in rows(R / "framework_gaps/b19/x2_ncu_summary.csv")}
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.7), gridspec_kw={"wspace": 0.35})
    names = [("flashinfer", "FlashInfer", BASE), ("s2", NAME["s2"], C["s2"]), ("s3", NAME["s3"], C["s3"])]
    v = [float(d[(s, 1)]["sm_active_pct"]) for s, _, _ in names]
    t = [float(d[(s, 1)]["time_us"]) for s, _, _ in names]
    bars = a.bar(range(3), v, color=[c for *_, c in names], width=0.6)
    for i, br in enumerate(bars):
        a.annotate(f"{v[i]:.1f}%\n{t[i]:.0f} µs\ngrid {d[(names[i][0], 1)]['main_grid']}", (br.get_x() + br.get_width() / 2, v[i]),
                   xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, color=TEXT)
    a.set_xticks(range(3), [n for _, n, _ in names], fontsize=8.5)
    a.set_ylim(0, 75)
    a.set_ylabel("SM active (% of peak)")
    a.set_title("B=1: FlashInfer uses 1 of 82 SMs")
    names2 = [("vllm", "vLLM (5689c27)", BASE), ("flashinfer", "FlashInfer", BASE), ("s3", NAME["s3"], C["s3"]),
              ("softmax+flashinfer", "Softmax+FlashInfer", BASE_DARK), ("s4", NAME["s4"], C["s4"])]
    rd = [float(d[(s, 64)]["dram_read_mib"]) for s, _, _ in names2]
    wr = [float(d[(s, 64)]["dram_write_mib"]) for s, _, _ in names2]
    tot = np.array(rd) + np.array(wr)
    xs = [0, 1, 2, 3.4, 4.4]
    bars = b.bar(xs, tot, color=[c for *_, c in names2], width=0.65)
    bar_labels(b, bars, lambda h: f"{h:,.0f}")
    b.set_yscale("log")
    b.set_ylim(30, 12000)
    b.set_xticks(xs, [n for _, n, _ in names2], fontsize=8, rotation=20, ha="right")
    b.set_ylabel("DRAM read + write (MiB, log)")
    b.set_title("B=64: DRAM traffic per verification")
    b.text(1, 6500, "probability input", ha="center", fontsize=8, color=TEXT2)
    b.text(3.9, 6500, "logits input", ha="center", fontsize=8, color=TEXT2)
    save(fig, "f3_ncu", y=-0.1, note="Nsight Compute on RTX 3090 (base clocks, cache flushed), K=8, V=151936, synthetic inputs. "
         "Source: results/framework_gaps/b19/x2_ncu_summary.csv")


# ----------------------------------------------------------------------------- F4 step 시간 분해 (HF 구조 loop)
def f4_step_breakdown():
    rs = [r for r in rows(R / "decode_e2e/e2e_v1_summary.csv")
          if r["pair"] == "0.5b-1.5b" and r["attn"] == "sdpa" and r["K"] == "8" and r["strategy"] == "softmax+flashinfer"]
    parts = [("kernel_draft_ms", "draft (8 forwards)", "#7f9cc4"), ("kernel_target_ms", "target", "#c4a37f"),
             ("kernel_verify_ms", "verification", C["s4"]), ("wait", "GPU idle (CPU launch)", "#d9d9d9")]
    fig, ax = plt.subplots(figsize=(7.6, 2.6))
    ys = []
    for j, B in enumerate([1, 64]):
        r = next(r for r in rs if int(r["B"]) == B)
        vals = {k: float(r[k]) for k, *_ in parts if k != "wait"}
        vals["wait"] = float(r["step_ms"]) - float(r["kernel_step_ms"])
        left = 0
        for k, lab, c in parts:
            ax.barh(j, vals[k], left=left, color=c, height=0.55, label=lab if j == 0 else None, edgecolor=SURF, linewidth=1.5)
            if vals[k] > 12 or k == "kernel_verify_ms":
                ax.annotate(f"{vals[k]:.1f}" if k != "kernel_verify_ms" else f"verify {vals[k]:.2f} ms",
                            (left + vals[k] / 2 if k != "kernel_verify_ms" else left + vals[k], j),
                            xytext=(0, 0 if k != "kernel_verify_ms" else 30), textcoords="offset points",
                            ha="center", va="center", fontsize=8, color=TEXT)
            left += vals[k]
        ax.annotate(f"{left:.0f} ms", (left, j), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8.5, color=TEXT)
        ys.append(f"B={B}")
    ax.set_yticks([0, 1], ys)
    ax.invert_yaxis()
    ax.set_xlabel("one decoding step (ms)")
    ax.set_title("HF-style loop: verification is a sliver, the GPU mostly waits", pad=30)
    ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8.5)
    ax.grid(axis="y", visible=False)
    save(fig, "f4_step_breakdown", y=-0.08, note="Qwen2.5 0.5B -> 1.5B, K=8, sdpa, Softmax + FlashInfer. Segment times = GPU kernel time per phase (profiler); "
         "idle = wall - kernel sum. Source: results/decode_e2e/e2e_v1_summary.csv")


# ----------------------------------------------------------------------------- F5 K sweep
def f5_k_sweep():
    rs = [r for r in rows(R / "decode_graph/graph_k_v1_summary.csv") if r["pair"] == "0.5b-1.5b" and r["strategy"] == "s4"]
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.5), gridspec_kw={"wspace": 0.3})
    Ks = [2, 3, 4, 6, 8]
    for ax, B in zip(axs, [1, 64]):
        for m, lab, c in (("dynamic", "HF-style loop", BASE), ("graph", "whole-step CUDA Graph", C["s4"])):
            y = [float(next(r for r in rs if r["mode"] == m and int(r["B"]) == B and int(r["K"]) == K)["tps_eq"]) for K in Ks]
            ax.plot(Ks, y, color=c, lw=2, marker="o", ms=6, label=lab)
            k = int(np.argmax(y))
            ax.annotate(f"best K={Ks[k]}: {y[k]:,.0f}", (Ks[k], y[k]), xytext=(6, 6), textcoords="offset points",
                        fontsize=8.5, color=TEXT)
        ax.set_xticks(Ks)
        ax.set_xlabel("draft length K")
        ax.set_ylabel("tokens / s")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
        ax.set_title(f"B={B}")
    axs[0].legend(loc="center left", bbox_to_anchor=(0.02, 0.45))
    fig.suptitle("Fewer drafts win: ~60% of K=8 drafts are rejected", x=0.06, ha="left", fontsize=11, weight="bold", y=1.03)
    save(fig, "f5_k_sweep", "Qwen2.5 0.5B -> 1.5B, S4 verification, tokens/s with acceptance length pooled across strategies. "
         "Source: results/decode_graph/graph_k_v1_summary.csv")


# ----------------------------------------------------------------------------- F6 누적 ladder
def f6_ladder():
    d = {(int(r["B"]), r["label"]): r for r in rows(R / "decode_graph/ladder_v1_summary.csv")}
    steps = [("L0", "HF-style loop\nK=8, Softmax+FI"), ("L1", "+ S4"), ("L2", "+ step\nCUDA Graph"), ("L3", "+ best K\n(K=2)")]
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw={"wspace": 0.28})
    for ax, B in zip(axs, [1, 64]):
        y = [float(d[(B, s)]["x_tps_vs_L0"]) for s, _ in steps]
        lo = [float(d[(B, s)]["x_tps_ci_low"]) if s != "L0" else 1 for s, _ in steps]
        hi = [float(d[(B, s)]["x_tps_ci_high"]) if s != "L0" else 1 for s, _ in steps]
        cols = [BASE] + [C["s4"]] * 3
        bars = ax.bar(range(4), y, color=cols, width=0.6,
                      yerr=[np.array(y) - np.array(lo), np.array(hi) - np.array(y)], ecolor=TEXT2, capsize=3, error_kw={"lw": 1})
        for i, br in enumerate(bars):
            tps = float(d[(B, steps[i][0])]["tokens_per_s"])
            ax.annotate(f"{y[i]:.2f}x\n{tps:,.0f} tok/s", (br.get_x() + br.get_width() / 2, hi[i]), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=8, color=TEXT)
        ax.set_xticks(range(4), [l for _, l in steps], fontsize=8.5)
        ax.set_ylabel("throughput vs L0")
        ax.set_ylim(0, max(hi) * 1.3)
        ax.set_title(f"B={B}")
    fig.suptitle("Cumulative gains: the loop matters more than the kernel", x=0.06, ha="left", fontsize=11, weight="bold", y=1.03)
    save(fig, "f6_ladder", "Qwen2.5 0.5B -> 1.5B, 10 sessions, same-session ratio vs L0, bootstrap 95% CI. "
         "Source: results/decode_graph/ladder_v1_summary.csv")


# ----------------------------------------------------------------------------- F7 전체 decoding 시간
def f7_e2e():
    src = pick_summary("x5_e2e")
    d = {(int(r["B"]), r["label"]): r for r in rows(src)}
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw={"wspace": 0.3, "width_ratios": [4, 3]})
    sets = {1: [("HF", "HF assisted\ngenerate (K=8)", BASE), ("dyn-K8-FI", "our HF-style\nloop (K=8)", BASE),
                ("graph-K8-S4", "graph + S4\n(K=8)", C["s4"]), ("graph-K2-S4", "graph + S4\n(K=2)", C["s4"])],
            64: [("dyn-K8-FI", "our HF-style\nloop (K=8)", BASE), ("graph-K8-S4", "graph + S4\n(K=8)", C["s4"]),
                 ("graph-K2-S4", "graph + S4\n(K=2)", C["s4"])]}
    for ax, B in zip(axs, [1, 64]):
        items = sets[B]
        st = [mean_or_median(d[(B, k)]) for k, _, _ in items]
        y, ye = [a[0] for a in st], [a[1] for a in st]
        bars = ax.bar(range(len(items)), y, color=[c for *_, c in items], width=0.6)
        if not np.isnan(ye).all():
            ax.errorbar(range(len(items)), y, yerr=ye, fmt="none", color=TEXT, capsize=4, lw=1.1)
        for i, br in enumerate(bars):
            w, we, x, xe = st[i]
            txt = f"{w:.2f} s\n{x:.2f}x" if np.isnan(we) else f"{w:.2f}±{we:.2f} s\n" + ("base" if xe == 0 else f"{x:.2f}±{xe:.2f}x")
            ax.annotate(txt, (br.get_x() + br.get_width() / 2, w + (0 if np.isnan(we) else we)), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=8, color=TEXT)
        ax.set_xticks(range(len(items)), [l for _, l, _ in items], fontsize=8)
        ax.set_ylabel("time for 128 new tokens (s)")
        ax.set_ylim(0, max(y) * 1.28)
        ax.set_title(f"B={B}" + ("  (HF supports batch 1 only)" if B == 64 else ""))
    fig.suptitle("End-to-end decoding time per request (prefill included)", x=0.06, ha="left", fontsize=11, weight="bold", y=1.03)
    n = d[(1, "HF")]["sessions"]
    save(fig, "f7_e2e_time", f"Qwen2.5 0.5B -> 1.5B, T=1, {n} sessions (different prompts each), mean ± std; ratio = per-session "
         "ratio vs B=1: HF assisted generate, B=64: our HF-style loop, mean ± std. Graph capture excluded (one-time setup). "
         f"Source: {Path(src).relative_to(R.parent)}")


# ----------------------------------------------------------------------------- F8 메모리
def f8_memory():
    rs = [r for r in rows(R / "framework_gaps/b19/x3_verify_memory.csv") if r["kind"] == "dense" and r["K"] == "8"]
    Bs = sorted({int(r["B"]) for r in rs})
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for s, lab, c, ls in (("softmax+vllm", "Softmax + vLLM", BASE_DARK, "-"), ("softmax+flashinfer", "Softmax + FlashInfer", BASE, "-"),
                          ("s4", NAME["s4"], C["s4"], "-")):
        y = [float(next(r for r in rs if r["strategy"] == s and int(r["B"]) == B)["extra_peak_mib"]) / 1024 for B in Bs]
        ax.plot(Bs, y, color=c, lw=2, marker="o", ms=6, ls=ls, label=lab)
        ax.annotate(f"{lab}  {y[-1]:.2f} GiB", (Bs[-1], y[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=8.5, color=TEXT)
    th = [float(next(r for r in rs if r["strategy"] == "softmax+flashinfer" and int(r["B"]) == B)["fp32_prob_tensors_mib_theory"]) / 1024 for B in Bs]
    ax.plot(Bs, th, color=TEXT2, lw=1, ls="--", label="FP32 q,p tensors (theory)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(Bs, [str(b) for b in Bs])
    ax.set_xlim(0.8, Bs[-1] * 4)
    ax.set_xlabel("batch size B")
    ax.set_ylabel("extra GPU memory per verification (GiB)")
    ax.set_title("S4 needs no probability tensors")
    ax.legend(loc="upper left")
    save(fig, "f8_memory", "RTX 3090, K=8, V=151936. Peak memory during one verification call minus inputs. "
         "Source: results/framework_gaps/b19/x3_verify_memory.csv")


def f22_verify_swap():
    """같은 Graph loop·같은 K에서 검증만 교체(FlashInfer -> S4): step 구성 누적 막대 (x6_ablation_parts_n10, §5.12)."""
    import math
    rr = [r for r in rows(R / "framework_gaps" / "b28" / "x6_ablation_parts_n10.csv") if r["loop"] == "graph"]
    if not rr:
        print("x6_ablation_parts_n10 없음 → F22 건너뜀")
        return
    T = {(int(r["B"]), int(r["K"]), r["strategy"]): r for r in rr}
    PART = [("draft_ms", "draft forwards", "#7f9cc4"), ("target_ms", "target forward", "#c4a37f"),
            ("verify_ms", "verification", None), ("update_ms", "state update", "#bdbdbd")]
    VC = {"softmax+flashinfer": "#ec4647", "s4": C["s4"]}
    LAB = {"softmax+flashinfer": "softmax + FlashInfer", "s4": "S4 (ours)"}
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 6.6), gridspec_kw={"hspace": 0.55})
    for ax, B in zip(axes, (1, 64)):
        ylab, y = [], 0
        xmax = max(sum(float(T[(B, k, s)][p]) for p, _, _ in PART) for k in (2, 8) for s in VC)
        for K in (2, 8):
            fi, s4 = T[(B, K, "softmax+flashinfer")], T[(B, K, "s4")]
            for strat, r in (("softmax+flashinfer", fi), ("s4", s4)):
                left = 0.0
                for key, name, col in PART:
                    v = float(r[key])
                    ax.barh(y, v, left=left, height=0.62, color=col or VC[strat], edgecolor="white", lw=0.6)
                    left += v
                wall = float(r["wall_mean_ms"])
                ax.text(left + xmax * 0.012, y, f"measured step {wall:.2f} ms", va="center", fontsize=8.5, color=TEXT)
                ylab.append(f"K={K} \u00b7 {LAB[strat]}")
                y += 1
            # 차이와 95% CI (Welch, 반복 10회)
            a, b = float(fi["wall_mean_ms"]), float(s4["wall_mean_ms"])
            sa, sb = float(fi["wall_std_ms"]), float(s4["wall_std_ms"])
            na, nb = int(fi["repeats"]), int(s4["repeats"])
            se = math.sqrt(sa ** 2 / na + sb ** 2 / nb)
            h = 2.10 * se
            d = a - b
            vf, vs = float(fi["verify_ms"]), float(s4["verify_ms"])
            ax.text(xmax * 1.25, y - 1.5,
                    f"verification {vf:.3f} -> {vs:.3f} ms ({vf / vs:.1f}x)\n"
                    f"step {100 * d / a:.1f}% faster  (95% CI {100 * (d - h) / a:.1f} to {100 * (d + h) / a:.1f}%)",
                    va="center", fontsize=8.6, color=TEXT, linespacing=1.4)
            y += 0.5
        ax.set_yticks([0, 1, 2.5, 3.5], ylab, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlim(0, xmax * 1.22)
        ax.set_xlabel("time per step (ms)")
        ax.set_title(f"B={B}", fontsize=10.5)
        ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    hs = [Patch(color=c, label=n) for _, n, c in PART if c] + [Patch(color=VC["softmax+flashinfer"], label="verification: softmax + FlashInfer"),
                                                               Patch(color=VC["s4"], label="verification: S4")]
    axes[0].legend(handles=hs, ncol=5, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.12))
    fig.suptitle("Same CUDA Graph loop, same K: swapping only the verifier shrinks the verification bar 5-10x, "
                 "the step by 0-2.6%", x=0.0, ha="left", fontsize=11.5, weight="bold", y=1.04)
    save(fig, "f22_verify_swap", y=-0.03, note="RTX 3090, Qwen2.5 0.5B->1.5B, ShareGPT, T=1. Bars: GPU time of each part "
         "of one step, timed separately inside the same step-graph loop (their sum slightly exceeds the replayed step). "
         "Label: measured step time (CUDA Graph replay), mean of 10 repeats; 95% CI of the step difference by Welch t.  End to end (128 tokens, 10 paired sessions, same loop, K=2): FlashInfer/S4 time ratio 1.057 "
         "(95% CI 0.96-1.15) at B=1, 1.023 (0.996-1.050) at B=64. Sources: results/framework_gaps/b28/"
         "x6_ablation_parts_n10.csv, b06/x9_hfswap_n10.csv (PROGRESS 5.12, 5.17)")


if __name__ == "__main__":
    f22_verify_swap()
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (f1_kernel_speedup, f2_verify_breakdown, f3_ncu, f4_step_breakdown, f5_k_sweep, f6_ladder, f7_e2e, f8_memory):
        f()


# ----------------------------------------------------------------------------- F9·F10 ablation (11/30 보강 측정)
ABL_ORDER = [("dyn-K8-FI", "baseline loop\nK=8, Softmax+FI"), ("dyn-K8-S4", "+ S4 only"),
             ("graph-K8-FI", "+ Graph only"), ("dyn-K2-FI", "+ K=2 only"),
             ("graph-K8-S4", "Graph + S4"), ("graph-K2-FI", "Graph + K=2"), ("dyn-K2-S4", "S4 + K=2"),
             ("graph-K2-S4", "all three")]


def _abl_color(label):
    n = sum(x in label for x in ("graph", "S4")) + ("K2" in label)
    return {0: BASE, 1: "#9cc3ee", 2: "#5a9ee6", 3: C["s4"]}[n]


def f9_ablation_e2e():
    src = pick_summary("x6_ablation_e2e")
    if not src:
        print("x6_ablation_e2e summary 없음 → F9 건너뜀")
        return
    d = {(int(r["B"]), r["label"]): r for r in rows(src)}
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"wspace": 0.22})
    for ax, B in zip(axs, [1, 64]):
        items = ([("HF", "HF assisted\ngenerate (K=8)")] if (B, "HF") in d else []) + ABL_ORDER
        st = [mean_or_median(d[(B, k)]) for k, _ in items]
        y, ye = [a[0] for a in st], [a[1] for a in st]
        base = y[[k for k, _ in items].index("dyn-K8-FI")]
        cols = [BASE_DARK if k == "HF" else _abl_color(k) for k, _ in items]
        bars = ax.bar(range(len(items)), y, color=cols, width=0.68)
        if not np.isnan(ye).all():
            ax.errorbar(range(len(items)), y, yerr=ye, fmt="none", color=TEXT, capsize=3, lw=1)
        for i, br in enumerate(bars):
            top = y[i] + (0 if np.isnan(ye[i]) else ye[i])
            ax.annotate(f"{y[i]:.2f}s\n{base / y[i]:.2f}x", (br.get_x() + br.get_width() / 2, top), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=7.5, color=TEXT)
        ax.set_xticks(range(len(items)), [l for _, l in items], fontsize=7.2, rotation=35, ha="right")
        ax.set_ylim(0, max(a + (0 if np.isnan(e) else e) for a, e in zip(y, ye)) * 1.25)
        ax.set_ylabel("time for 128 new tokens (s)")
        ax.set_title(f"B={B}" + ("   (HF: batch 1 only)" if B == 64 else "") + "   ratio = mean time vs baseline loop")
    fig.suptitle("Ablation: each method alone and combined (end-to-end, prefill included)", x=0.06, ha="left",
                 fontsize=11, weight="bold", y=1.02)
    n = d[(1, "HF")]["sessions"]
    save(fig, "f9_ablation_e2e", y=-0.12, note=f"Qwen2.5 0.5B -> 1.5B, 128 new tokens per request, {n} sessions, same job; "
         "bar = mean, error bar = std (per-session spread: see f11). "
         "Color depth = number of methods on (gray: none, light: one, mid: two, blue: all three). Source: " + str(Path(src).relative_to(R.parent)))


def f10_ablation_parts():
    src = pick("x6_ablation_parts")
    if not src:
        print("x6_ablation_parts 없음 → F10 건너뜀")
        return
    rs = rows(src)
    # 토큰당 시간 = step 시간 / (수락 길이 + 1). 수락 길이는 J1(세션 5회·여러 요청)의 (B, K)별 평균을 모든 조합에 공통으로 쓴다
    # (이 profile은 16 step·요청 1개라 B=1에서 조합마다 수락 길이가 1.2–2.6개로 흔들림. 기대값은 조합과 무관)
    accs = {(int(r["B"]), int(r["K"])): float(r["mean_accept_pooled"])
            for r in rows(R / "decode_graph/graph_k_v1_summary.csv") if r["pair"] == "0.5b-1.5b"}
    # B=1의 wall: 같은 job의 전체 시간 측정(세션 5회, prompt 처리 제외, 128토큰)에서 토큰당 시간.
    # (파트별 측정의 dynamic+S4 K=8 B=1 wall은 n=10에서도 225 vs 180 ms로 재현(std 1 ms) — 이 harness의 측정 순서에서만 생김.
    #  K=2·B=64·전체 시간 n=10에서는 FI와 같거나 빠름 → S4 자체가 아니라 harness 영향으로 보고 쓰지 않음)
    e2e = {r["label"]: r for r in rows(pick_summary("x6_ablation_e2e")) if r["B"] == "1"}
    e2e_label = {("dynamic", 8, "softmax+flashinfer"): "dyn-K8-FI", ("dynamic", 8, "s4"): "dyn-K8-S4",
                 ("graph", 8, "softmax+flashinfer"): "graph-K8-FI", ("graph", 8, "s4"): "graph-K8-S4", ("graph", 2, "s4"): "graph-K2-S4"}
    key = {("dynamic", 8, "softmax+flashinfer"): "baseline\nK=8, Softmax+FI", ("dynamic", 8, "s4"): "+ S4",
           ("graph", 8, "softmax+flashinfer"): "+ Graph", ("graph", 8, "s4"): "Graph + S4",
           ("graph", 2, "s4"): "Graph + S4\n+ K=2"}
    parts_ = [("draft_ms", "draft", "#7f9cc4"), ("target_ms", "target", "#c4a37f"), ("verify_ms", "verification", C["s4"]),
              ("update_ms", "update", "#b5b5b5"), ("idle_ms", "GPU idle (CPU launch / sync)", "#e3e3e3")]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.0), gridspec_kw={"wspace": 0.22})
    for ax, B in zip(axs, [1, 64]):
        sel = [(lab, k3, next(r for r in rs if int(r["B"]) == B and r["loop"] == k3[0] and int(r["K"]) == k3[1]
                               and r["strategy"] == k3[2])) for k3, lab in key.items()]
        for i, (lab, k3, r) in enumerate(sel):
            bottom = 0.0
            tok = accs[(B, int(r["K"]))] + 1
            if B == 1:
                er = e2e[e2e_label[k3]]
                wall_pt = (mean_or_median(er)[0] - float(er["prefill_ms"]) / 1e3) / 128 * 1e3
            else:
                wall_pt = float(r["wall_step_ms"]) / tok
            kern_pt = sum(float(r[k]) for k, *_ in parts_[:4]) / tok
            for k, name, c in parts_:
                v = (max(wall_pt - kern_pt, 0.0) if k == "idle_ms" else float(r[k]) / tok)  # 생성 토큰당 ms
                ax.bar(i, v, bottom=bottom, color=c, width=0.62, edgecolor=SURF, linewidth=1, label=name if i == 0 else None)
                if k == "verify_ms":
                    ax.annotate(f"verify {v:.2f}", (i + 0.33, bottom + v / 2), fontsize=7, color=C["s4"], va="center")
                bottom += v
            ax.annotate(f"{bottom:.1f} ms/token", (i, bottom), xytext=(0, 3), textcoords="offset points", ha="center",
                        fontsize=7.8, color=TEXT)
        ax.set_xticks(range(len(sel)), [l for l, *_ in sel], fontsize=8)
        ax.set_ylabel("ms per generated token")
        ax.set_title(f"B={B}")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    axs[0].legend(loc="upper right", fontsize=8)
    fig.suptitle("Where each method saves time (per generated token)", x=0.06, ha="left", fontsize=11, weight="bold", y=1.02)
    save(fig, "f10_ablation_parts", y=-0.06, note="Qwen2.5 0.5B -> 1.5B. Segments = GPU kernel time per phase (profiler, graph configs profiled "
         "without the graph, same kernels), divided by tokens per step (accepted + 1, mean acceptance per (B, K) from the K sweep). "
         "Idle = wall - kernel sum (clipped at 0); wall per token: B=1 from the 10-session end-to-end run (mean, prefill excluded), "
         "B=64 from the profiling run (median of 10x16 steps, std < 1%; the end-to-end B=64 time also includes waiting for the slowest "
         "request). Source: " + str(Path(src).relative_to(R.parent)))


# ----------------------------------------------------------------------------- F11·F12 n회 반복: 평균 ± 표준편차 (일관성)
def _consistency(src, name, title, order, note):
    p = glob.glob(str(R / f"framework_gaps/*/{src}.csv"))
    if not p:
        print(f"{src}.csv 없음 → {name} 건너뜀")
        return
    det = rows(p[0])
    summ = {(int(r["B"]), r["label"]): r for r in rows(p[0].replace(".csv", "_summary.csv"))}
    fig, axs = plt.subplots(1, 2, figsize=(13.5, 4.6), gridspec_kw={"wspace": 0.16})
    for ax, B in zip(axs, [1, 64]):
        items = [(k, l) for k, l in order(B) if (B, k) in summ]
        base_label = "HF" if (B, "HF") in summ else "dyn-K8-FI"  # B=1: HF 공식(편차 작음), B=64: 기준 loop
        base = summ[(B, base_label)]
        for i, (k, _) in enumerate(items):
            w = np.array([float(r["wall_s"]) for r in det if int(r["B"]) == B and r["label"] == k])
            sm = summ[(B, k)]
            col = BASE_DARK if k == "HF" else ("#9b8fd6" if k.startswith("ngram") else _abl_color(k))
            ax.bar(i, w.mean(), color=col, width=0.66, alpha=0.9)
            ax.errorbar(i, w.mean(), yerr=w.std(ddof=1), color=TEXT, capsize=4, lw=1.2, zorder=3)
            jit = (np.random.default_rng(i).random(len(w)) - 0.5) * 0.36
            ax.scatter(i + jit, w, s=9, color=TEXT, alpha=0.55, zorder=4, linewidths=0)
            # 배율: 같은 세션(같은 prompt)의 기준 loop 대비 → 세션별 비율의 평균 ± 표준편차
            xb = np.array([float(b["wall_s"]) / float(r["wall_s"]) for r in det if int(r["B"]) == B and r["label"] == k
                           for b in det if int(b["B"]) == B and b["label"] == base_label and b["session"] == r["session"]])
            top = max(w.max(), w.mean() + w.std(ddof=1))
            ax.annotate(f"{w.mean():.2f}±{w.std(ddof=1):.2f}s", (i, top), xytext=(0, 16), textcoords="offset points",
                        ha="center", fontsize=6.6, color=TEXT)
            ax.annotate(f"CV {100 * w.std(ddof=1) / w.mean():.0f}%", (i, top), xytext=(0, 8), textcoords="offset points",
                        ha="center", fontsize=6.2, color=TEXT2)
            ax.annotate("base" if k == base_label else f"{xb.mean():.2f}±{xb.std(ddof=1):.2f}x", (i, top), xytext=(0, 26),
                        textcoords="offset points", ha="center", fontsize=6.8, color=C["s4"], weight="bold")
        ax.set_xticks(range(len(items)), [l for _, l in items], fontsize=7.2, rotation=35, ha="right")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
        ax.set_ylabel("time for 128 new tokens (s)")
        ax.set_title(f"B={B}  (n={base['sessions']} sessions, blue ratio vs "
                     + ("HF assisted generate)" if base_label == "HF" else "baseline loop; HF is batch 1 only)"), fontsize=9.5)
    fig.suptitle(title, x=0.06, ha="left", fontsize=11, weight="bold", y=1.02)
    save(fig, name, y=-0.13, note=note + f" Source: {Path(p[0]).relative_to(R.parent)}")


def f11_ablation_consistency():
    _consistency("x6_ablation_e2e_n10", "f11_ablation_consistency",
                 "Ablation over 10 sessions: mean ± std (end-to-end, prefill included)",
                 lambda B: ([("HF", "HF assisted\ngenerate (K=8)")] if B == 1 else []) + ABL_ORDER,
                 "Qwen2.5 0.5B -> 1.5B, 128 new tokens per request. Each session uses different prompts (B=1: 1 prompt, B=64: 64) "
                 "and runs every configuration in random order. Bar = mean, error bar = sample std, dots = sessions. "
                 "CV = std / mean. Blue ratio = per-session wall(reference) / wall(config), mean ± std (B=1: HF, B=64: baseline loop).")


def f12_e2e_consistency():
    def order(B):
        labs = {r["label"] for r in rows(pick_summary("x5_e2e")) if int(r["B"]) == B}
        kn = next((l.split("-")[1] for l in labs if l.startswith("ngram")), "K4")
        o = [("HF", "HF assisted\ngenerate (K=8)"), ("dyn-K8-FI", "baseline loop\nK=8, Softmax+FI"),
             ("graph-K8-S4", "Graph + S4\n(K=8)"), ("graph-K2-FI", "Graph + K=2\n(Softmax+FI)"),
             ("graph-K2-S4", "all three\n(Graph + S4 + K=2)"),
             (f"ngram-{kn}-FI", f"n-gram draft\nGraph, {kn}, FI"), (f"ngram-{kn}-S4", f"n-gram draft\nGraph, {kn}, S4")]
        return [x for x in o if x[0] in labs]
    _consistency("x5_e2e_n10", "f12_e2e_consistency", "Full methods over 10 sessions: mean ± std (end-to-end, prefill included)",
                 order, "Qwen2.5 0.5B -> 1.5B (n-gram: prompt lookup draft, no draft model), 128 new tokens per request. "
                 "Bar = mean, error bar = sample std, dots = sessions. CV = std / mean. Blue ratio = per-session wall(reference) / wall(config), mean ± std (B=1: HF, B=64: baseline loop).")


# ----------------------------------------------------------------------------- F13–F15 (12/04): 데이터셋 일반화, K 선택, SonicSampler
DATASETS = [("sharegpt", "ShareGPT (chat)"), ("humaneval", "HumanEval (code)"), ("gsm8k", "GSM8K (math)")]


def _ds_summary(ds, kind):
    """kind: ablation | kselect | ngram. ShareGPT의 ablation은 x6_ablation_e2e_n10, n-gram은 x5_e2e_n10(K=4)."""
    if ds == "sharegpt":
        stem = {"ablation": "x6_ablation_e2e_n10_summary.csv", "ngram": "x5_e2e_n10_summary.csv"}.get(kind)
        p = glob.glob(str(R / f"framework_gaps/*/{stem}")) if stem else []
    else:
        p = glob.glob(str(R / f"framework_gaps/*/data_{ds}/x8_{kind}_n10_summary.csv"))
    return {(int(r["B"]), r["label"]): r for r in rows(p[0])} if p else {}


def f13_datasets():
    cfgs = [("graph-K8-FI", "Graph only", "#9cc3ee"), ("dyn-K2-FI", "K=2 only", "#c9def5"),
            ("dyn-K8-S4", "S4 only", "#e3eefb"), ("graph-K2-S4", "all three", C["s4"])]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.0), gridspec_kw={"wspace": 0.2})
    w = 0.2
    for ax, B in zip(axs, [1, 64]):
        for j, (lab, name, col) in enumerate(cfgs):
            ys, es = [], []
            for ds, _ in DATASETS:
                r = _ds_summary(ds, "ablation").get((B, lab))
                if B == 1 and r is not None:  # B=1은 기준 loop 대비로 통일(HF 대비는 별도 표기)
                    base = _ds_summary(ds, "ablation")[(1, "dyn-K8-FI")]
                    ys.append(float(base["wall_mean_s"]) / float(r["wall_mean_s"]))
                    es.append(ys[-1] * ((float(r["wall_std_s"]) / float(r["wall_mean_s"])) ** 2
                                        + (float(base["wall_std_s"]) / float(base["wall_mean_s"])) ** 2) ** 0.5)
                else:
                    ys.append(float(r["x_mean"]) if r else np.nan)
                    es.append(float(r["x_std"]) if r else np.nan)
            xs = np.arange(len(DATASETS)) + (j - 1.5) * w
            ax.bar(xs, ys, w, yerr=es, capsize=3, color=col, edgecolor=SURF, label=name, error_kw={"lw": 1})
            for x, y in zip(xs, ys):
                ax.annotate(f"{y:.2f}", (x, y), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=6.8)
        if B == 1:
            for i, (ds, _) in enumerate(DATASETS):
                r = _ds_summary(ds, "ablation")[(1, "graph-K2-S4")]
                ax.annotate(f"vs HF: {float(r['x_mean']):.2f}±{float(r['x_std']):.2f}x", (i + 1.5 * w, 0.3),
                            ha="center", fontsize=6.8, color="white", weight="bold", rotation=90)
        ax.axhline(1, color=TEXT2, lw=0.8, ls="--")
        ax.set_xticks(range(len(DATASETS)), [l for _, l in DATASETS])
        ax.set_ylabel("speedup vs baseline loop (x)")
        ax.set_title(f"B={B}" + ("  (ratio of mean times; white: all three vs HF, paired)" if B == 1
                                 else "  (paired per-session ratio, mean ± std)"), fontsize=9.5)
    axs[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Same gains on chat, code and math prompts (10 sessions each, end-to-end, 128 tokens)", x=0.06,
                 ha="left", fontsize=11, weight="bold", y=1.03)
    save(fig, "f13_datasets", y=-0.05, note="Qwen2.5 0.5B -> 1.5B, T=1. HumanEval/GSM8K prompts: few-shot examples prepended so "
         "each prompt is the last 256 tokens with the target problem at the end (GSM8K: 641/641 distinct, HumanEval: 604/641, "
         "164 problems cycled). HumanEval and GSM8K jobs ran concurrently on one node (b09, separate GPUs). Sources: "
         "results/framework_gaps/b28/x6_ablation_e2e_n10*, results/framework_gaps/b09/data_*/x8_ablation_n10*")


def f14_kselect():
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"wspace": 0.22})
    cols = {"sharegpt": BASE_DARK, "humaneval": C["s3"], "gsm8k": C["s2"]}
    for ax, B in zip(axs, [1, 64]):
        for di, (ds, name) in enumerate(DATASETS):
            d = _ds_summary(ds, "kselect") or _ds_summary(ds, "ablation")
            ks = sorted(int(l.split("-")[1][1:]) for (b, l) in d if b == B and l.startswith("graph-") and l.endswith("-S4"))
            if not ks:
                continue
            m = [float(d[(B, f"graph-K{k}-S4")]["wall_mean_s"]) for k in ks]
            e = [float(d[(B, f"graph-K{k}-S4")]["wall_std_s"]) for k in ks]
            ax.errorbar(ks, m, yerr=e, marker="o", ms=4, capsize=3, color=cols[ds], label=name + ("" if len(ks) > 2 else " (K=2, 8 only)"))
            kb = ks[int(np.argmin(m))]
            ax.annotate(f"{name.split()[0]}: best K={kb}", (0.98, 0.30 - 0.08 * di), xycoords="axes fraction", ha="right",
                        fontsize=7.5, color=cols[ds], weight="bold")
        ax.set_xlabel("draft length K")
        ax.set_ylabel("time for 128 new tokens (s)")
        ax.set_title(f"B={B}, Graph + S4 (mean ± std, 10 sessions)", fontsize=9.5)
    axs[0].legend(fontsize=8)
    fig.suptitle("K selection: K=2-3 is best on every dataset", x=0.06, ha="left", fontsize=11, weight="bold", y=1.03)
    save(fig, "f14_kselect", "Higher acceptance on code/math moves the optimum only from K=2 to K=3 at B=64, and that "
         "difference is within one std. Sources: results/framework_gaps/b09/data_*/x8_kselect_n10*, ShareGPT from the ablation run.")


def f15_sonic():
    p = glob.glob(str(R / "sonic_compare/*/sonic.csv"))
    if not p:
        print("sonic.csv 없음 → F15 건너뜀")
        return
    d = Path(p[0]).parent
    rs = list(csv.DictReader((d / "ours.csv").open())) + list(csv.DictReader((d / "sonic.csv").open()))
    w = "sharegpt__model-qwen0.5b-1.5b__T1"
    t = {(int(r["B"]), r["strategy"]): float(r["ms"]) * 1e3 for r in rs if r["workload"] == w and r["impl"] != "stats"}
    Bs = [1, 4, 16, 64]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.0), gridspec_kw={"wspace": 0.28, "width_ratios": [3, 2]})
    lines = [("softmax+flashinfer", None, "Softmax + FlashInfer (exact)", BASE, "-"),
             ("sonic +draft softmax", "noise refresh", "SonicSampler + draft softmax + noise refresh", "#9b8fd6", "--"),
             ("sonic kernel", "noise refresh", "SonicSampler kernel + noise refresh", "#9b8fd6", "-"),
             ("sonic kernel", None, "SonicSampler kernel only (draft probs given)", "#c9c1ee", ":"),
             ("s4", None, "S4 Logits-Fused (ours, exact)", C["s4"], "-")]
    for k1, k2, lab, c, ls in lines:
        y = [t[(B, k1)] + (t[(B, k2)] if k2 else 0) for B in Bs]
        a.plot(Bs, y, marker="o", ms=4, color=c, ls=ls, label=lab)
    for B in Bs:
        r = (t[(B, "sonic kernel")] + t[(B, "noise refresh")]) / t[(B, "s4")]
        a.annotate(f"{r:.1f}x", (B, t[(B, "s4")]), xytext=(9, -10), textcoords="offset points", ha="left", fontsize=7.5,
                   color=C["s4"])
    a.set_xscale("log", base=2)
    a.set_yscale("log")
    a.set_xticks(Bs, [str(x) for x in Bs])
    a.set_xlabel("batch size B")
    a.set_ylabel("verification time per call (us)")
    a.set_title("ShareGPT, K=8, V=151,936 (blue: Sonic kernel + refresh / S4)", fontsize=9.5)
    a.legend(fontsize=7.3, loc="upper left")
    st = {r["workload"]: dict(kv.split("=") for kv in r["extra"].split(";")) for r in rs if r["impl"] == "stats"}
    names = [("sharegpt__model-qwen0.5b-1.5b__T1", "ShareGPT"), ("humaneval__model-qwen0.5b-1.5b__T1", "HumanEval"),
             ("gsm8k__model-qwen0.5b-1.5b__T1", "GSM8K"), ("sharegpt__ngram-qwen1.5b__T1", "ShareGPT\nn-gram")]
    x = np.arange(len(names))
    mean = [100 * float(st[n]["mean"]) for n, _ in names]
    frac = [100 * float(st[n]["frac>1e-2"]) for n, _ in names]
    b.bar(x - 0.18, mean, 0.36, color="#9b8fd6", label="mean dropped mass (%)")
    b.bar(x + 0.18, frac, 0.36, color="#d9d3f3", label="positions dropping > 1% (%)")
    for i in range(len(names)):
        b.annotate(f"{mean[i]:.1f}", (i - 0.18, mean[i]), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=7.5)
        b.annotate(f"{frac[i]:.0f}", (i + 0.18, frac[i]), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=7.5)
    b.set_xticks(x, [l for _, l in names], fontsize=8)
    b.set_ylabel("%")
    b.set_title("SonicSampler keeps only the top-128 target tokens (T=1)", fontsize=9.5)
    b.legend(fontsize=7.5)
    fig.suptitle("vs SonicSampler (official code, RTX 3090): S4 is 2.4-4.6x faster and exact", x=0.06, ha="left",
                 fontsize=11, weight="bold", y=1.03)
    save(fig, "f15_sonic", y=-0.05, note="SonicSampler github.com/tachyontrails/sonic-sampler @cf51dd8 (v1.0.0), Python 3.12, "
         "Triton 3.5.1. RTX 3090 (sm_86) is not an officially supported target: sm90 dispatch table borrowed, PDL off. "
         "Same dumped logits, same CUDA-Graph timer, same node. Noise refresh = per-step Gumbel [B,K+1,V] bf16 + uniform "
         "(our kernels draw randoms inside, so S4 time includes them). Sonic renormalizes the target over its top-128 "
         "candidates (ops/multistep.py:215); dropped mass measured on the dumps. Source: " + str(d.relative_to(R.parent)))


def f16_wagner():
    p = glob.glob(str(R / "wagner_compare/*/wagner_compare.csv"))
    if not p:
        print("wagner_compare.csv 없음 → F16 건너뜀")
        return
    rs = rows(p[0])
    impls = [("hf _speculative_sampling", "HF\n_speculative_sampling", BASE),
             ("wagner exact (fp32)", "Wagner'24\nexact (fp32)", "#9b8fd6"),
             ("softmax+flashinfer", "Softmax +\nFlashInfer", BASE_DARK),
             ("s4", "S4 Logits-Fused\n(ours)", C["s4"])]
    lat = {(r["workload"], r["impl"]): r for r in rs if r["timing"].startswith("latency")}
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.0), gridspec_kw={"wspace": 0.25})
    w = "sharegpt__model-qwen0.5b-1.5b__T1"
    x = np.arange(len(impls))
    parts = [("gpu_softmax_ms", "softmax", "#c9c9c9"), ("gpu_sampling_kernel_ms", "Wagner sampling_kernel", "#9b8fd6"),
             ("gpu_other_ms", "other kernels", "#7f7f7f")]
    bottom = np.zeros(len(impls))
    for key, lab, c in parts:
        v = np.array([float(lat[(w, k)].get(key) or 0) * 1e3 for k, _, _ in impls])
        a.bar(x, v, 0.6, bottom=bottom, color=c, label=lab)
        bottom += v
    a.bar([x[-1]], [bottom[-1]], 0.6, color=C["s4"])
    for i, (k, _, _) in enumerate(impls):
        ms = float(lat[(w, k)]["ms"]) * 1e3
        a.annotate(f"GPU {bottom[i]:.0f} us\n(latency {ms:.0f})", (i, bottom[i]), xytext=(0, 3), textcoords="offset points",
                   ha="center", fontsize=7.5)
    a.set_xticks(x, [l for _, l, _ in impls], fontsize=8)
    a.set_ylabel("GPU kernel time per call (us)")
    a.set_ylim(0, bottom.max() * 1.25)
    a.set_title("ShareGPT, B=1, K=8, V=151,936: GPU time by kernel", fontsize=9.5)
    a.legend(fontsize=7.5, loc="upper right")
    names = [("sharegpt__model-qwen0.5b-1.5b__T1", "ShareGPT"), ("humaneval__model-qwen0.5b-1.5b__T1", "HumanEval"),
             ("gsm8k__model-qwen0.5b-1.5b__T1", "GSM8K")]
    xs = np.arange(len(names))
    wd = 0.2
    for j, (k, lab, c) in enumerate(impls):
        v = [float(lat[(n, k)]["ms"]) * 1e3 for n, _ in names]
        bars = b.bar(xs + (j - 1.5) * wd, v, wd, color=c, label=lab.replace("\n", " "))
        if k == "s4":
            for i, n in enumerate(names):
                r = float(lat[(n[0], "wagner exact (fp32)")]["ms"]) / float(lat[(n[0], "s4")]["ms"])
                b.annotate(f"{r:.0f}x", (bars[i].get_x() + wd / 2, v[i]), xytext=(0, 2), textcoords="offset points",
                           ha="center", fontsize=7.5, color=C["s4"])
    b.set_xticks(xs, [l for _, l in names], fontsize=8.5)
    b.set_ylabel("latency per call, synced (us)")
    b.set_title("Latency across datasets (blue label: Wagner / S4)", fontsize=9.5)
    b.legend(fontsize=7.3, loc="upper left", ncol=2)
    b.set_ylim(0, 1300)
    fig.suptitle("vs Wagner et al. 2024 (official code, RTX 3090, B=1): S4 is 15-18x faster; Wagner is slower than HF here",
                 x=0.06, ha="left", fontsize=11, weight="bold", y=1.03)
    save(fig, "f16_wagner", y=-0.05, note="Wagner github.com/dwgnr/optimized-speculative-sampling @823428f, "
         "speculative_sampling_fp32.cu built with torch cpp_extension (sm_86, -O3). Its internal cudaDeviceSynchronize/.item() "
         "prevent CUDA Graph capture and it supports B=1 only, so all impls are timed per call with sync (median of 300) and "
         "GPU time from the torch profiler. fp32 logits inputs for Wagner/HF (conversion not timed). Mean accepted length "
         "is statistically equal (e.g. ShareGPT 2.905 vs 2.896, SE 0.062). Source: " + str(Path(p[0]).relative_to(R.parent)))



def f17_vs_ar():
    import statistics as st
    fg = R / "framework_gaps"

    def load(pat):
        out = []
        for q in glob.glob(str(fg / pat)):
            out += rows(q)
        return out
    r15 = load("*/x9_baselines_n10.csv")
    r7 = load("*/x9_baselines_0.5b-7b_*_n10.csv")
    rs = load("*/x9_sonic_n10.csv")
    if not (r15 and r7 and rs):
        print("x9 결과 없음 → F17 건너뜀")
        return

    def paired(rr, B, num, den):
        w = {(r["label"], r["session"]): float(r["wall_s"]) for r in rr if int(r["B"]) == B}
        x = [w[(den, s)] / w[(num, s)] for (l, s) in w if l == num and (den, s) in w]
        return st.mean(x), st.stdev(x)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"wspace": 0.25, "width_ratios": [1.1, 1]})
    groups = [("0.5B->1.5B\nB=1", r15, 1, "graph-K2-S4", "K=2"), ("0.5B->1.5B\nB=64", r15, 64, "graph-K2-S4", "K=2"),
              ("0.5B->7B\nB=1", r7, 1, "graph-K4-S4", "K=4"), ("0.5B->7B\nB=64", r7, 64, "graph-K2-S4", "K=2")]
    x = np.arange(len(groups))
    ours = [paired(rr, B, lab, "AR-graph") for _, rr, B, lab, _ in groups]
    arhf = [paired(rr, B, "AR-HF", "AR-graph") for _, rr, B, _, _ in groups]
    bo = a.bar(x + 0.18, [m for m, _ in ours], 0.36, yerr=[e for _, e in ours], capsize=3, color=C["s4"],
               label="our SD (step graph + S4, best K)")
    a.bar(x - 0.18, [m for m, _ in arhf], 0.36, yerr=[e for _, e in arhf], capsize=3, color=BASE, label="target only, HF generate")
    hf = paired(r15, 1, "HF", "AR-graph")
    a.scatter([0 - 0.18], [hf[0]], marker="v", color=BASE_DARK, zorder=3, label=f"HF assisted SD ({hf[0]:.2f}x)")
    for i, ((m, e), (_, _, _, _, k)) in enumerate(zip(ours, groups)):
        a.annotate(f"{m:.2f}x\n{k}", (x[i] + 0.18, m + e), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8,
                   color=C["s4"])
    a.axhline(1.0, color=TEXT2, lw=1, ls="--")
    a.text(1.45, 1.02, "target only, CUDA Graph = 1", fontsize=7.5, color=TEXT2, ha="center", va="bottom")
    a.set_xticks(x, [g[0] for g in groups], fontsize=8.5)
    a.set_ylabel("speedup vs target-only decoding (CUDA Graph)")
    a.set_ylim(0, 1.95)
    a.set_title("Is SD faster than not using SD? (128 tokens, n=10)", fontsize=9.5)
    a.legend(fontsize=7.3, loc="upper left")
    items = [("Wagner\nK=2", r15, 1, "dyn-K2-Wagner", "dyn-K2-S4", "#9b8fd6"),
             ("Wagner\nK=8", r15, 1, "dyn-K8-Wagner", "dyn-K8-S4", "#9b8fd6"),
             ("HF\nK=2", r15, 1, "dyn-K2-HFspec", "dyn-K2-S4", BASE),
             ("FI\nK=2", r15, 1, "dyn-K2-FI", "dyn-K2-S4", BASE_DARK),
             ("Sonic\nB1 K2", rs, 1, "graph-K2-Sonic", "graph-K2-S4", "#c9c1ee"),
             ("Sonic\nB1 K8", rs, 1, "graph-K8-Sonic", "graph-K8-S4", "#c9c1ee"),
             ("Sonic\nB64 K2", rs, 64, "graph-K2-Sonic", "graph-K2-S4", "#c9c1ee"),
             ("Sonic\nB64 K8", rs, 64, "graph-K8-Sonic", "graph-K8-S4", "#c9c1ee")]
    xs = np.arange(len(items))
    v = [paired(rr, B, den, num) for _, rr, B, num, den, _ in items]  # 세션별 (그 구현 시간 / S4 시간)의 평균
    b.bar(xs, [m for m, _ in v], 0.6, yerr=[e for _, e in v], capsize=3, color=[it[5] for it in items])
    for i, (m, e) in enumerate(v):
        b.annotate(f"{m:.2f}", (i, m + e), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=7.5)
    b.axhline(1.0, color=C["s4"], lw=1.2)
    b.text(7.4, 0.62, "S4 = 1 (same loop)", fontsize=7.5, color=C["s4"], ha="right")
    b.axvline(3.5, color=GRID, lw=1)
    b.text(1.5, 1.55, "dynamic loop (no graph), B=1", ha="center", fontsize=8, color=TEXT2)
    b.text(5.5, 1.55, "step-graph loop", ha="center", fontsize=8, color=TEXT2)
    b.set_xticks(xs, [it[0] for it in items], fontsize=7.5)
    b.set_ylim(0.6, 1.65)
    b.set_ylabel("end-to-end time / S4 time (paired sessions)")
    b.set_title("Swapping only the verifier: end-to-end effect (0.5B->1.5B)", fontsize=9.5)
    fig.suptitle("End-to-end: SD pays off only for the 7B target at B=1; verifier choice moves end-to-end time by a few %",
                 x=0.06, ha="left", fontsize=11, weight="bold", y=1.03)
    save(fig, "f17_vs_ar", y=-0.05, note="RTX 3090, ShareGPT, T=1, 128 new tokens, 10 sessions with different prompts; "
         "bars = mean of per-session paired ratios, error bars = std. Target-only CUDA Graph = bench.decode_graph.ARDecoder "
         "(same StaticCache, 1 token per replay). HF assisted generation refuses the 7B/0.5B pair (vocab 152064 vs 151936). "
         "7B B=64 target-only and SD ran as separate jobs (memory), same prompts and seeds. Sonic runs in its own env "
         "(torch 2.9.1); S4 and target-only re-measured there agree within 1-3%. Sources: results/framework_gaps/*/x9_*_n10.csv")


def f18_summary():
    """결론용 결과 요약 표. 숫자 출처: PROGRESS §5.12–5.16 (모두 RTX 3090, n=10 또는 같은 timer)."""
    fig = plt.figure(figsize=(13, 7.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 40)
    ax.set_ylim(0, 25)
    ax.axis("off")
    ax.text(0.2, 24.6, "Results at a glance (RTX 3090, Qwen2.5, T=1, exact)", fontsize=13, weight="bold", color=TEXT, va="top")
    G, R_ = "#008a17", "#ec4647"
    secs = [
        ("1  Verification kernel (S4 vs others, same inputs)", [
            ("vs softmax + FlashInfer", "5.6x (B=1)  /  9.9x (B=64)", "extra memory 0.96 GiB -> 0", G),
            ("vs SonicSampler (official code)", "2.4x (B=1)  /  4.6x (B=64)", "Sonic not exact: drops 4.2% prob. mass", G),
            ("vs Wagner et al. (official code)", "15-18x (B=1 only)", "Wagner cannot be graph-captured", G)]),
        ("2  End-to-end decoding, 0.5B->1.5B, 128 tokens (n=10, mean +- std)", [
            ("vs HF assisted generation (B=1)", "3.65 s -> 1.01 s  =  3.6 +- 0.4x", "min 3.3x over 10 sessions", G),
            ("vs baseline loop (B=64)", "15.2 s -> 7.4 s  =  2.0 +- 0.2x", "HF supports only B=1", G),
            ("other datasets (B=1 / B=64)", "HumanEval 3.7x / 1.8x,  GSM8K 3.9x / 1.9x", "gain does not depend on data", G)]),
        ("3  Ablation (each fix alone, vs baseline loop, B=1 / B=64)", [
            ("whole-step CUDA Graph", "3.77x / 1.36x", "GPU idle 74% -> 0 (B=1)", G),
            ("choose K (8 -> 2)", "1.77x / 1.94x", "fewer wasted draft forwards", G),
            ("S4 kernel", "1.05x / 1.04x", "verify 5-10x faster, but small share of a step", TEXT2),
            ("all three", "6.52x / 2.04x", "", G)]),
        ("4  Limitations", [
            ("vs target-only decoding (CUDA Graph)", "1.5B: 0.91x / 0.30x;  7B: 1.51x / 0.48x", "SD pays off only for 7B, B=1", R_),
            ("verifier swapped, same loop", "Wagner/HF/FI 0.98-1.02,  Sonic 1.02-1.10", "kernel gain -> a few % end to end", R_),
            ("scope", "HF research loop, one GPU type, chain only", "no serving engine (vLLM), no tree", R_)]),
    ]
    y = 23.0
    widths = [11.5, 15.0, 13.0]
    for title, rws in secs:
        ax.text(0.2, y, title, fontsize=10.5, weight="bold", color=TEXT, va="top")
        y -= 1.25
        for a, b, c, col in rws:
            ax.plot([0.2, 39.7], [y - 1.0, y - 1.0], color=GRID, lw=0.8)
            ax.text(0.5, y - 0.5, a, fontsize=9.2, color=TEXT, va="center")
            ax.text(0.5 + widths[0], y - 0.5, b, fontsize=9.6, color=col, va="center", weight="bold")
            ax.text(0.5 + widths[0] + widths[1], y - 0.5, c, fontsize=8.8, color=TEXT2, va="center")
            y -= 1.0
        y -= 0.55
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"r1130_f18_summary.{ext}")
    plt.close(fig)
    print("wrote", OUT / "r1130_f18_summary.png")


def f19_kernel_vs_all():
    """검증 커널 통합 비교: S4 vs softmax+FlashInfer, SonicSampler, Wagner, HF (ShareGPT, 같은 입력)."""
    so = glob.glob(str(R / "sonic_compare/*/sonic.csv"))
    wa = glob.glob(str(R / "wagner_compare/b16/wagner_compare.csv")) or glob.glob(str(R / "wagner_compare/*/wagner_compare.csv"))
    if not (so and wa):
        print("sonic/wagner 결과 없음 → F19 건너뜀")
        return
    d = Path(so[0]).parent
    w = "sharegpt__model-qwen0.5b-1.5b__T1"
    rs = rows(d / "ours.csv") + rows(d / "sonic.csv")
    t = {(int(r["B"]), r["strategy"]): float(r["ms"]) * 1e3 for r in rs if r["workload"] == w and r["impl"] != "stats"}
    wr = {r["impl"]: r for r in rows(wa[0]) if r["workload"] == w and r["timing"].startswith("latency")}
    gpu = {k: float(wr[k]["gpu_total_ms"]) * 1e3 for k in ("wagner exact (fp32)", "hf _speculative_sampling", "s4")}
    Bs = [1, 4, 16, 64]
    fi = [t[(B, "softmax+flashinfer")] for B in Bs]
    s4 = [t[(B, "s4")] for B in Bs]
    sn = [t[(B, "sonic kernel")] + t[(B, "noise refresh")] for B in Bs]
    WAG, HFC, SON = "#9b8fd6", BASE_DARK, "#c9c1ee"
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"wspace": 0.5, "width_ratios": [1.15, 1]})
    a.plot(Bs, fi, marker="o", ms=4, color=BASE, label="Softmax + FlashInfer (exact)")
    a.plot(Bs, sn, marker="o", ms=4, color=WAG, ls="--", label="SonicSampler + noise refresh (top-128, not exact)")
    a.plot(Bs, s4, marker="o", ms=5, color=C["s4"], lw=2.2, label="S4 Logits-Fused (ours, exact)")
    a.scatter([1], [gpu["wagner exact (fp32)"]], marker="D", s=46, color="#6c5bb8", zorder=4,
              label="Wagner et al. 2024 (exact, B=1 only)*")
    a.scatter([1], [gpu["hf _speculative_sampling"]], marker="s", s=40, color=HFC, zorder=4, label="HF _speculative_sampling (B=1 only)*")
    for B, f_, s_, n_ in zip(Bs, fi, s4, sn):
        if B in (1, 64):
            a.annotate(f"{s_:.0f} us", (B, s_), xytext=(0, -13), textcoords="offset points", ha="center", fontsize=7.5, color=C["s4"])
    a.set_xscale("log", base=2)
    a.set_yscale("log")
    a.set_xticks(Bs, [str(x) for x in Bs])
    a.set_xlim(0.7, 90)
    a.set_xlabel("batch size B")
    a.set_ylabel("verification time per call (us, log)")
    a.set_title("Verification time, ShareGPT, K=8, V=151,936", fontsize=9.5)
    a.legend(fontsize=7, loc="upper left")
    bars = [("Wagner 2024, B=1*", gpu["wagner exact (fp32)"] / gpu["s4"], "#6c5bb8"),
            ("HF spec. sampling, B=1*", gpu["hf _speculative_sampling"] / gpu["s4"], HFC),
            ("Softmax+FlashInfer, B=1", fi[0] / s4[0], BASE),
            ("Softmax+FlashInfer, B=64", fi[-1] / s4[-1], BASE),
            ("SonicSampler, B=1", sn[0] / s4[0], WAG),
            ("SonicSampler, B=64", sn[-1] / s4[-1], WAG)]
    y = np.arange(len(bars))[::-1]
    hb = b.barh(y, [v for _, v, _ in bars], 0.62, color=[c for _, _, c in bars])
    for yy, (_, v, _) in zip(y, bars):
        b.annotate(f"{v:.1f}x", (v, yy), xytext=(4, 0), textcoords="offset points", va="center", fontsize=9, weight="bold",
                   color=C["s4"])
    b.set_yticks(y, [l for l, _, _ in bars], fontsize=8.5)
    b.set_xscale("log")
    b.set_xlim(1, 40)
    b.set_xticks([1, 2, 5, 10, 20], ["1x", "2x", "5x", "10x", "20x"])
    b.axvline(1, color=TEXT2, lw=1)
    b.set_xlabel("S4 speedup over each baseline (same inputs, same GPU)")
    b.set_title("S4 is faster than every verifier we could run", fontsize=9.5)
    b.grid(axis="y", visible=False)
    fig.suptitle("Verification kernel vs all baselines (RTX 3090, official code of each method)", x=0.06, ha="left",
                 fontsize=11, weight="bold", y=1.03)
    save(fig, "f19_kernel_vs_all", y=-0.05, note="Same dumped Qwen2.5 0.5B->1.5B logits (ShareGPT, T=1). Lines: CUDA-Graph replay time. "
         "*Wagner and HF synchronize with the CPU inside (.item / cudaDeviceSynchronize), so they cannot be graph-captured and "
         "run at B=1 only: their points and bars use GPU kernel time from the profiler, compared with S4's GPU time "
         f"({gpu['s4']:.0f} us). Sonic includes the per-step Gumbel/uniform noise refresh its engine must do (S4 draws randoms "
         "inside); Sonic keeps only the top-128 target tokens. Sources: results/sonic_compare/b04, results/wagner_compare/b16.")


def f20_e2e_vs_all():
    """전체 decoding 시간 통합 비교: HF loop에 검증만 교체(Wagner·S4) vs 우리 loop(FlashInfer·Sonic·S4)."""
    import statistics as st
    h = glob.glob(str(R / "framework_gaps/*/x9_hfswap_n10.csv"))
    so = glob.glob(str(R / "framework_gaps/*/x9_sonic_n10.csv"))
    if not (h and so):
        print("x9_hfswap / x9_sonic 없음 → F20 건너뜀")
        return
    h, so = rows(h[0]), rows(so[0])

    def pr(rr, B, num, den):  # 세션별 (den 시간 / num 시간) = num의 속도 배율
        w = {(r["label"], r["session"]): float(r["wall_s"]) for r in rr if int(r["B"]) == B}
        x = [w[(den, s_)] / w[(num, s_)] for (l, s_) in w if l == num and (den, s_) in w]
        return st.mean(x), st.stdev(x)

    def sec(rr, B, lab):
        v = [float(r["wall_s"]) for r in rr if int(r["B"]) == B and r["label"] == lab]
        return st.mean(v)

    def derived(base, ratio):  # Sonic: 이 job의 S4 배율 × (Sonic job 안의 S4시간/Sonic시간)
        m = base[0] * ratio[0]
        return m, m * ((base[1] / base[0]) ** 2 + (ratio[1] / ratio[0]) ** 2) ** 0.5
    WAG, SON, FIC = "#6c5bb8", "#c9c1ee", BASE_DARK
    s4_1, s4_64 = pr(h, 1, "graph-K2-S4", "HF"), pr(h, 64, "graph-K2-S4", "dyn-K8-FI")
    b1 = [("HF assisted\ngeneration", (1.0, 0.0), BASE, None, sec(h, 1, "HF")),
          ("HF + Wagner\nkernel", pr(h, 1, "HF+Wagner", "HF"), WAG, None, sec(h, 1, "HF+Wagner")),
          ("HF + S4\nkernel", pr(h, 1, "HF+S4", "HF"), C["s4"], None, sec(h, 1, "HF+S4")),
          ("ours +\nFlashInfer", pr(h, 1, "graph-K2-FI", "HF"), FIC, None, sec(h, 1, "graph-K2-FI")),
          ("ours +\nSonicSampler", derived(s4_1, pr(so, 1, "graph-K2-Sonic", "graph-K2-S4")), SON, "//", None),
          ("ours + S4\n(full method)", s4_1, C["s4"], None, sec(h, 1, "graph-K2-S4"))]
    b64 = [("baseline loop\n(K=8, no graph)", (1.0, 0.0), BASE, None, sec(h, 64, "dyn-K8-FI")),
           ("ours +\nFlashInfer", pr(h, 64, "graph-K2-FI", "dyn-K8-FI"), FIC, None, sec(h, 64, "graph-K2-FI")),
           ("ours +\nSonicSampler", derived(s4_64, pr(so, 64, "graph-K2-Sonic", "graph-K2-S4")), SON, "//", None),
           ("ours + S4\n(full method)", s4_64, C["s4"], None, sec(h, 64, "graph-K2-S4"))]
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"wspace": 0.18, "width_ratios": [1.45, 1]})
    for ax, bars, ylab, top in ((a, b1, "speedup vs HF assisted generation", 4.4), (b, b64, "speedup vs baseline loop", 2.7)):
        x = np.arange(len(bars))
        for i, (lab, (m, e), c, hatch, secs) in enumerate(bars):
            ax.bar(i, m, 0.62, yerr=e if e else None, capsize=3, color=c, hatch=hatch, edgecolor=TEXT2 if hatch else c, lw=0.6)
            ax.annotate(f"{m:.2f}x" + (f"\n{secs:.2f} s" if secs else "\n(derived)"), (i, m + e), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=8, color=TEXT)
        ax.set_xticks(x, [l for l, *_ in bars], fontsize=8)
        ax.set_ylabel(ylab)
        ax.set_ylim(0, top)
        ax.axhline(1, color=TEXT2, lw=0.8, ls="--")
    a.axvline(2.5, color=GRID, lw=1.2)
    a.text(1.0, 4.15, "HF loop, swap only the verifier", ha="center", fontsize=8.5, color=TEXT2)
    a.text(4.0, 4.15, "our loop (step CUDA Graph, K=2)", ha="center", fontsize=8.5, color=TEXT2)
    a.set_title("B=1, 0.5B->1.5B, 128 tokens, n=10", fontsize=9.5)
    b.set_title("B=64 (HF and Wagner: batch 1 only)", fontsize=9.5)
    fig.suptitle("End-to-end vs Wagner and SonicSampler: swapping the verifier moves a few %, the loop gives 3.5x",
                 x=0.06, ha="left", fontsize=11, weight="bold", y=1.03)
    save(fig, "f20_e2e_vs_all", y=-0.05, note="RTX 3090, ShareGPT, T=1, 10 sessions with different prompts; bars = mean of "
         "per-session paired speedups, error bars = std. 'HF + Wagner' replaces transformers' _speculative_sampling with "
         "Wagner's official kernel inside HF assisted generation (the integration used in their paper); 'HF + S4' does the same "
         "with S4. SonicSampler needs its own env (torch 2.9.1), so its bar (hatched) = S4 speedup here x paired S4/Sonic time "
         "ratio from the Sonic-env job (same prompts and seeds). Sources: results/framework_gaps/*/x9_hfswap_n10.csv, "
         "x9_sonic_n10.csv")


def f21_draft_size():
    """7B target에서 draft 크기(0.5B·1.5B) 비교: K별 target 단독 대비 배율(B=1), batch별 배율."""
    import statistics as st

    def L(pat):
        out = []
        for q in glob.glob(str(R / "framework_gaps" / pat)):
            out += rows(q)
        return out

    def pr(rr, B, num, den="AR-graph"):
        w = {(r["label"], r["session"]): float(r["wall_s"]) for r in rr if int(r["B"]) == B}
        x = [w[(den, s_)] / w[(num, s_)] for (l, s_) in w if l == num and (den, s_) in w]
        return (st.mean(x), st.stdev(x)) if x else (float("nan"), 0.0)

    def tps(rr, B, lab):
        v = [int(r["steps"]) for r in rr if int(r["B"]) == B and r["label"] == lab]
        return 128 / st.mean(v)
    P = {"0.5b-7b": ("draft 0.5B", C["s4"]), "1.5b-7b": ("draft 1.5B", "#f47230")}
    data = {k: L(f"*/x9_pair7b_{k}_*_n10.csv") for k in P}
    if not all(data.values()):
        print("x9_pair7b 없음 → F21 건너뜀")
        return
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 4.4), gridspec_kw={"wspace": 0.25})
    Ks = [2, 3, 4, 6]
    for i, (k, (lab, c)) in enumerate(P.items()):
        m = [pr(data[k], 1, f"graph-K{K}-S4") for K in Ks]
        xs = np.array(Ks) + (i - 0.5) * 0.12
        a.errorbar(xs, [v for v, _ in m], yerr=[e for _, e in m], marker="o", ms=5, color=c, capsize=3, label=lab)
        for x_, K, (v, e) in zip(xs, Ks, m):
            up = i == 0
            a.annotate(f"{v:.2f}x\n{tps(data[k], 1, f'graph-K{K}-S4'):.1f} tok/step", (x_, v + e if up else v - e),
                       xytext=(0, 4 if up else -4), textcoords="offset points", ha="center",
                       va="bottom" if up else "top", fontsize=7, color=c)
    a.axhline(1, color=TEXT2, lw=1, ls="--")
    a.text(1.8, 0.98, "target only (CUDA Graph) = 1", fontsize=7.5, color=TEXT2, ha="left", va="top")
    a.set_xticks(Ks, [f"K={K}" for K in Ks])
    a.set_ylim(0.5, 1.9)
    a.set_ylabel("speedup vs target-only decoding")
    a.set_title("B=1: larger draft accepts more but is slower overall", fontsize=9.5)
    a.legend(fontsize=8, loc="upper right")
    groups = [("B=1\n(best K)", 1), ("B=32\n(K=2)", 32), ("B=64\n(K=2)", 64)]
    x = np.arange(len(groups))
    for i, (k, (lab, c)) in enumerate(P.items()):
        vals = []
        for g, B in groups:
            if B == 1:
                vals.append(max((pr(data[k], 1, f"graph-K{K}-S4") for K in Ks), key=lambda t: t[0]))
            else:
                vals.append(pr(data[k], B, "graph-K2-S4"))
        for j, (v, e) in enumerate(vals):
            xx = x[j] + (i - 0.5) * 0.36
            if np.isnan(v):
                b.text(xx, 0.08, "OOM\n(24 GB)", ha="center", fontsize=8, color="#ec4647", weight="bold")
                continue
            b.bar(xx, v, 0.34, yerr=e, capsize=3, color=c, label=lab if j == 0 else None)
            b.annotate(f"{v:.2f}x", (xx, v + e), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    b.axhline(1, color=TEXT2, lw=1, ls="--")
    b.set_xticks(x, [g for g, _ in groups])
    b.set_ylim(0, 2.0)
    b.set_ylabel("speedup vs target-only decoding")
    b.set_title("SD pays off only at small batch", fontsize=9.5)
    b.legend(fontsize=8, loc="upper right")
    fig.suptitle("7B target: draft 0.5B vs 1.5B (our loop: step CUDA Graph + S4), 128 tokens, n=10", x=0.06, ha="left",
                 fontsize=11, weight="bold", y=1.03)
    save(fig, "f21_draft_size", y=-0.05, note="RTX 3090, ShareGPT, T=1, 10 sessions; speedup = per-session paired ratio vs "
         "target-only decoding with the same StaticCache + CUDA Graph (2.76-2.78 s at B=1). HF assisted generation refuses "
         "both pairs (vocab 152064 vs 151936). B=32/64: target-only and SD ran as separate jobs (memory), same prompts and "
         "seeds. 1.5B->7B at B=64 runs out of memory in prefill on a 24 GB GPU. Sources: results/framework_gaps/*/x9_pair7b_*")


if __name__ == "__main__":
    f21_draft_size()
    f20_e2e_vs_all()
    f19_kernel_vs_all()
    f18_summary()
    f17_vs_ar()
    f16_wagner()
    f13_datasets()
    f14_kselect()
    f15_sonic()
    f9_ablation_e2e()
    f10_ablation_parts()
    f11_ablation_consistency()
    f12_e2e_consistency()
