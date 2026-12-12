"""발표용 개념도 (11/30): speculative decoding 개요, 기존 loop의 순차적인 부분, 세 가지 개선의 전후.

python figures/src/fig_concepts_1130.py   → figures/out/c1130_*.png / .pdf
수치는 측정값에서 옮겼다(12/04: n=10 측정 PROGRESS §5.12 x6_ablation_parts_n10·x5_e2e_n10으로 갱신). 그림 글자는 영어(서버에 한글 글꼴 없음).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "figures" / "out"
TEXT, TEXT2, LINE, SURF = "#191919", "#666666", "#bdbdbd", "#ffffff"
DRAFT, TARGET, VERIFY, IDLE, MEM = "#7f9cc4", "#c4a37f", "#257de0", "#e3e3e3", "#9a9a9a"
ACC, REJ, CORR = "#008a17", "#ec4647", "#f47230"
OURS = "#257de0"

plt.rcParams.update({"font.size": 10, "figure.facecolor": SURF, "savefig.bbox": "tight", "savefig.dpi": 200})


def box(ax, x, y, w, h, text, fc, tc=TEXT, ec=None, fs=9, bold=False, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.06", fc=fc, ec=ec or fc, lw=1.2, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, weight="bold" if bold else None)


def arrow(ax, x0, y0, x1, y1, color=TEXT2, lw=1.2):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, shrinkA=0, shrinkB=0))


def blank(ax, x0, x1, y0, y1):
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.axis("off")


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"c1130_{name}.{ext}")
    plt.close(fig)
    print("wrote", OUT / f"c1130_{name}.png")


# ----------------------------------------------------------------------------- c1 개요
def c1_overview():
    fig, ax = plt.subplots(figsize=(11, 4.2))
    blank(ax, 0, 22, 0, 9)
    ax.text(0, 8.6, "Speculative decoding: a small draft model guesses K tokens, the large target model checks them in one pass",
            fontsize=11.5, weight="bold", color=TEXT, va="top")
    # 1) draft
    ax.text(0.2, 7.2, "1  Draft (small model, K sequential forwards)", fontsize=10, weight="bold", color=TEXT)
    box(ax, 0.2, 5.6, 1.6, 1.0, "context\n\"The cat\"", "#f2f2f2", fs=8.5)
    toks = ["sat", "on", "a", "mat"]
    for i, t in enumerate(toks):
        x = 2.4 + i * 1.7
        arrow(ax, x - 0.55, 6.1, x - 0.05, 6.1)
        box(ax, x, 5.6, 1.3, 1.0, f"d{i + 1}\n\"{t}\"", DRAFT, tc=SURF, fs=8.5)
    ax.text(2.4, 5.2, "each draft token needs one more draft forward  ->  K steps in a row", fontsize=8.5, color=TEXT2)
    # 2) target
    ax.text(10.0, 7.2, "2  Target (large model, ONE forward over K+1 positions)", fontsize=10, weight="bold", color=TEXT)
    box(ax, 10.0, 5.6, 6.3, 1.0, "target forward on [x, d1..d4]\n-> logits for K+1 = 5 positions", TARGET, tc=SURF, fs=8.5)
    arrow(ax, 9.0, 6.1, 9.95, 6.1)
    # 3) verify
    ax.text(0.2, 4.0, "3  Verification (logits -> tokens, exact: output distribution = target model)", fontsize=10, weight="bold", color=TEXT)
    steps = [("d1 \"sat\"", "accept\np/q >= u", ACC), ("d2 \"on\"", "accept", ACC), ("d3 \"a\"", "reject", REJ),
             ("d4 \"mat\"", "not checked", "#cfcfcf")]
    for i, (t, r, c) in enumerate(steps):
        x = 0.2 + i * 2.6
        box(ax, x, 2.3, 2.2, 1.2, f"{t}\n{r}", c, tc=SURF if c != "#cfcfcf" else TEXT2, fs=8.5)
        if i < 3:
            arrow(ax, x + 2.2, 2.9, x + 2.6, 2.9)
    box(ax, 10.9, 2.3, 3.4, 1.2, "correction token\nfrom max(p - q, 0)", CORR, tc=SURF, fs=8.5)
    arrow(ax, 10.2, 2.9, 10.85, 2.9, color=CORR)
    ax.text(0.2, 1.75, "first rejection stops the chain; if all K accepted, one bonus token is sampled from p", fontsize=8.5, color=TEXT2)
    # 결과
    box(ax, 15.2, 2.3, 6.6, 1.2, "output: \"sat on\" + correction\n= 3 tokens for 1 target forward", "#f2f2f2", fs=8.8, bold=True)
    arrow(ax, 14.45, 2.9, 15.15, 2.9)
    ax.text(15.2, 1.75, "speed-up comes from fewer target forwards", fontsize=8.5, color=TEXT2)
    ax.text(0.2, 0.5, "This project: make step 3 (verification) and the whole step loop fast on the GPU, without changing the output distribution.",
            fontsize=9.5, color=TEXT, style="italic")
    save(fig, "c1_sd_overview")


# ----------------------------------------------------------------------------- c2 기존 loop의 순차적인 부분
def c2_sequential():
    fig = plt.figure(figsize=(11.5, 6.2))
    ax = fig.add_axes([0.0, 0.42, 1.0, 0.55])
    blank(ax, -3.5, 240, -0.4, 4.2)
    ax.text(-3.5, 4.15, "Baseline loop (HF-style, K=8, B=1): one step = 180 ms, but the GPU computes only 47 ms of it",
            fontsize=11.5, weight="bold", color=TEXT, va="top")
    # GPU 행: draft 8개 + target + verify, 사이사이 idle (n=10 측정 x6_ablation_parts_n10: draft 37.5, target 9.3, verify 0.19, idle 132.9 ms)
    segs = [("draft", 37.5 / 8, DRAFT)] * 8 + [("target", 9.3, TARGET), ("verify", 0.6, VERIFY)]
    idle_each = 132.9 / len(segs)
    x = 0
    ax.text(-0.5, 2.35, "GPU", ha="right", va="center", fontsize=9.5, weight="bold", color=TEXT)
    ax.text(-0.5, 1.15, "CPU", ha="right", va="center", fontsize=9.5, weight="bold", color=TEXT)
    for i, (name, w, c) in enumerate(segs):
        ax.add_patch(plt.Rectangle((x, 2.0), idle_each, 0.7, fc=IDLE, ec=SURF, lw=1))
        x += idle_each
        ax.add_patch(plt.Rectangle((x, 2.0), w, 0.7, fc=c, ec=SURF, lw=0.6))
        if name == "draft":
            ax.text(x + w / 2, 2.9, f"d{i + 1}", ha="center", fontsize=8, color=TEXT)
        elif name == "target":
            ax.text(x + w / 2, 2.9, "target", ha="center", fontsize=8, color=TEXT)
        else:
            ax.text(x + w / 2, 2.9, "verify", ha="center", fontsize=8, color=VERIFY, weight="bold")
        x += w
        # CPU: 그 구간 동안 kernel을 하나씩 launch (빗금 대신 촘촘한 눈금)
    ax.add_patch(plt.Rectangle((0, 0.8), x, 0.7, fc="#f6f6f6", ec=LINE, lw=0.8))
    for t in range(0, int(x), 2):
        ax.plot([t, t], [0.85, 1.45], color="#9a9a9a", lw=0.6)
    ax.text(x / 2, 0.45, "CPU launches ~11,000 kernels one by one (1,459 per generated token) and syncs 6-7 times per token",
            ha="center", fontsize=8.8, color=TEXT2)
    ax.annotate("GPU idle (waiting for CPU): 133 ms = 74%", (45, 2.0), xytext=(45, 3.55), fontsize=9, color=TEXT, ha="center",
                arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.8))
    ax.text(x + 2, 2.35, f"{x:.0f} ms", va="center", fontsize=9, color=TEXT)
    # 아래: 세 가지 순차적인 부분
    ax2 = fig.add_axes([0.0, 0.0, 1.0, 0.4])
    blank(ax2, 0, 30, 0, 10)
    cards = [
        ("Sequential part 1: the step loop", DRAFT,
         ["K draft forwards must run one after another", "each forward = ~1,200 small kernels,", "launched one by one from Python (CPU-bound)",
          "-> fixed by: whole-step CUDA Graph"]),
        ("Sequential part 2: verification", VERIFY,
         ["softmax writes FP32 p, q for all 2K+1 rows,", "then the sampler reads them back:", "accept loop -> first rejection -> residual scan",
          "-> fixed by: Logits-Fused kernel (S4)"]),
        ("Wasted sequential work: K", ACC,
         ["with K=8 only ~2.8 drafts are accepted:", "65% of the sequential draft forwards", "are thrown away every step",
          "-> fixed by: choosing K (K=2)"]),
    ]
    for i, (title, c, lines) in enumerate(cards):
        x0 = 0.3 + i * 10
        ax2.add_patch(FancyBboxPatch((x0, 0.3), 9.3, 9.0, boxstyle="round,pad=0,rounding_size=0.25", fc="#fafafa", ec=c, lw=1.6))
        ax2.text(x0 + 0.4, 8.4, title, fontsize=10, weight="bold", color=TEXT, va="top")
        for j, l in enumerate(lines):
            ax2.text(x0 + 0.4, 6.6 - j * 1.5, l, fontsize=9, color=TEXT if j < 3 else c, weight="bold" if j == 3 else None,
                     va="top")
    save(fig, "c2_sequential_parts")


# ----------------------------------------------------------------------------- c3 세 가지 개선 전후
def c3_fixes():
    fig = plt.figure(figsize=(12, 8.2))
    # (a) CUDA Graph
    ax = fig.add_axes([0.0, 0.66, 1.0, 0.33])
    blank(ax, -40, 250, -0.2, 5)
    ax.text(-40, 4.9, "(a) Whole-step CUDA Graph: launch the step once, GPU stays busy", fontsize=11.5, weight="bold", color=TEXT, va="top")
    for y, lab, wall, busy in ((3.0, "before (B=1, K=8)", 180, 47), (1.2, "after", 41, 41)):
        ax.text(-2, y + 0.35, lab, ha="right", va="center", fontsize=9, color=TEXT)
        ax.add_patch(plt.Rectangle((0, y), wall, 0.7, fc=IDLE if wall != busy else VERIFY, ec=SURF))
        if wall != busy:
            n = 10
            for i in range(n):
                ax.add_patch(plt.Rectangle((i * wall / n + wall / n - busy / n, y), busy / n, 0.7, fc=VERIFY, ec=SURF, lw=0.4))
        ax.text(wall + 3, y + 0.35, f"{wall} ms" + ("  (GPU busy 47 ms)" if wall != busy else "  = 4.4x faster step"),
                va="center", fontsize=9, color=TEXT)
    ax.text(0, 0.35, "CPU: 1,459 kernel launches + 6.6 syncs per token  ->  0.8 launches + 0 syncs per token "
            "(all state updates stay on the GPU)", fontsize=8.8, color=TEXT2)
    # (b) Logits-Fused
    ax = fig.add_axes([0.0, 0.31, 1.0, 0.33])
    blank(ax, 0, 30, 0, 10)
    ax.text(0, 9.8, "(b) Logits-Fused verification (S4): never write probabilities", fontsize=11.5, weight="bold", color=TEXT, va="top")
    ax.text(0, 8.2, "before", fontsize=9.5, weight="bold", color=TEXT2)
    box(ax, 0, 6.2, 3.2, 1.4, "logits (bf16)\n[B, 2K+1, V]", "#f2f2f2", fs=8.5)
    box(ax, 4.2, 6.2, 3.4, 1.4, "FP32 cast + softmax\n(4 kernels)", MEM, tc=SURF, fs=8.5)
    box(ax, 8.6, 6.2, 4.4, 1.4, "FP32 p, q written to DRAM\n0.96 GiB extra (B=64)", "#d9d9d9", fs=8.5, ec=REJ, ls="--")
    box(ax, 14.0, 6.2, 3.6, 1.4, "sampler re-reads\n(FlashInfer)", MEM, tc=SURF, fs=8.5)
    box(ax, 18.6, 6.2, 2.4, 1.4, "tokens", "#f2f2f2", fs=8.5)
    for x0, x1 in ((3.2, 4.2), (7.6, 8.6), (13.0, 14.0), (17.6, 18.6)):
        arrow(ax, x0, 6.9, x1, 6.9)
    ax.text(21.6, 6.9, "4.47 ms, DRAM 3,575 MiB\n(B=64, K=8, in the loop)", va="center", fontsize=9, color=TEXT)
    ax.text(0, 4.6, "after", fontsize=9.5, weight="bold", color=OURS)
    box(ax, 0, 2.6, 3.2, 1.4, "logits (bf16)\n[B, 2K+1, V]", "#f2f2f2", fs=8.5)
    box(ax, 4.2, 2.6, 12.8, 1.4, "1 fused kernel: chunked online softmax (max, sum-exp)\n-> log-domain accept -> sample only row j",
        OURS, tc=SURF, fs=8.5)
    box(ax, 18.6, 2.6, 2.4, 1.4, "tokens", "#f2f2f2", fs=8.5)
    arrow(ax, 3.2, 3.3, 4.2, 3.3)
    arrow(ax, 17.0, 3.3, 18.6, 3.3)
    ax.text(21.6, 3.3, "0.45 ms (9.9x), DRAM 371 MiB\n0 extra memory", va="center", fontsize=9, color=TEXT, weight="bold")
    ax.text(0, 1.2, "Small B: the probability-input kernel also splits the one rejected row across many blocks "
            "(Split-Lazy, S3): FlashInfer uses 1 of 82 SMs at B=1 (96 µs) vs S3 50% SM active (10.5 µs).",
            fontsize=8.8, color=TEXT2)
    # (c) K
    ax = fig.add_axes([0.0, 0.0, 1.0, 0.29])
    blank(ax, 0, 30, 0, 10)
    ax.text(0, 9.8, "(c) Choosing K: stop paying for drafts that get rejected", fontsize=11.5, weight="bold", color=TEXT, va="top")
    for y, K, acc, lab in ((6.2, 8, 2.8, "K=8"), (2.6, 2, 1.35, "K=2")):
        ax.text(0, y + 0.7, lab, fontsize=10, weight="bold", color=TEXT, va="center")
        for i in range(K):
            ok = i < int(round(acc))
            box(ax, 1.6 + i * 1.5, y, 1.3, 1.4, "acc" if ok else "waste", ACC if ok else "#d9d9d9",
                tc=SURF if ok else TEXT2, fs=8)
        ax.text(1.6 + K * 1.5 + 0.4, y + 0.7, f"avg accepted {acc}  ->  {acc + 1:.2g} tokens / step", va="center", fontsize=9, color=TEXT)
    ax.text(21.5, 6.9, "graph loop, B=1:  80 tokens/s (1.63 s / 128 tok)", va="center", fontsize=9.5, color=TEXT)
    ax.text(21.5, 3.3, "graph loop, B=1:  127 tokens/s (1.01 s, 1.6x)", va="center", fontsize=9.5, color=OURS, weight="bold")
    ax.text(0, 1.0, "Acceptance follows alpha(1 - alpha^K)/(1 - alpha) with alpha = 0.77: shorter K loses few accepted tokens "
            "but saves many draft forwards. (n=10 sessions, ShareGPT, graph + S4)", fontsize=8.8, color=TEXT2)
    save(fig, "c3_three_fixes")


def _table(ax, x0, y_top, widths, header, rows, row_h=1.0, head_h=1.1, fs=8.6, hl=None, colors=None):
    """간단한 표: header는 회색 띠, hl 행 번호는 파란 테두리(우리 방법). colors[(r, c)] = 글자 색."""
    x = x0
    for w, h in zip(widths, header):
        ax.add_patch(plt.Rectangle((x, y_top - head_h), w, head_h, fc="#efefef", ec=SURF, lw=1.5))
        ax.text(x + 0.15, y_top - head_h / 2, h, va="center", fontsize=fs, weight="bold", color=TEXT)
        x += w
    y = y_top - head_h
    for i, row in enumerate(rows):
        y -= row_h
        x = x0
        if hl is not None and i in hl:
            ax.add_patch(plt.Rectangle((x0, y), sum(widths), row_h, fc="#eaf2fc", ec=OURS, lw=1.4))
        else:
            ax.plot([x0, x0 + sum(widths)], [y, y], color=LINE, lw=0.6)
        for j, (w, t) in enumerate(zip(widths, row)):
            c = (colors or {}).get((i, j), TEXT)
            ax.text(x + 0.15, y + row_h / 2, t, va="center", fontsize=fs, color=c,
                    weight="bold" if (hl is not None and i in hl) or j == 0 else None)
            x += w
    return y


def c4_related():
    """관련 연구 비교 표 (PROGRESS §5.14–5.16, 3090 같은 조건 재측정)."""
    fig = plt.figure(figsize=(13, 5.8))
    ax = fig.add_axes([0, 0, 1, 1])
    blank(ax, 0, 40, 5.6, 24)
    ax.text(0.2, 23.6, "Related work: where our method sits", fontsize=13, weight="bold", color=TEXT, va="top")
    ax.text(0.2, 22.1, "(a) Verification kernels (same RTX 3090, same dumped Qwen2.5 logits, re-measured from official code)",
            fontsize=10.5, weight="bold", color=TEXT, va="top")
    Y, N = "yes", "no"
    widths = [7.4, 6.2, 5.4, 4.4, 4.0, 6.2, 6.0]
    header = ["method", "exact (T=1, full V)", "input", "CUDA Graph", "batch > 1", "kernel time vs S4", "end-to-end vs S4*"]
    rows = [["HF _speculative_sampling", Y, "logits -> softmax", "no (.item)", "no", "6.4x slower (GPU)", "0.98 (same)"],
            ["Wagner et al. 2024", Y, "fp32 logits -> softmax", "no (sync)", "no", "15-18x slower", "0.98 (same)"],
            ["FlashInfer chain sampling", Y, "FP32 probabilities", Y, Y, "5.6-9.9x slower", "0.99-1.02"],
            ["SonicSampler 2026", "no: top-128 (4.2% mass)", "logits + draft probs", Y, Y, "2.4-4.6x slower", "1.02-1.10"],
            ["S4 Logits-Fused (ours)", Y, "bf16 logits", Y, Y, "-", "-"]]
    col = {}
    for i, r in enumerate(rows):
        for j, t in enumerate(r):
            if t.startswith("no"):
                col[(i, j)] = REJ
            elif t == Y:
                col[(i, j)] = ACC
    y = _table(ax, 0.2, 21.0, widths, header, rows, hl={4}, colors=col)
    ax.text(0.2, y - 0.6, "* end-to-end time ratio (other / S4) in the same decoding loop, 0.5B->1.5B, 10 paired sessions: HF/Wagner in the "
            "dynamic loop\n(they cannot be graph-captured), FlashInfer/Sonic in the step-graph loop. Kernel gains shrink to a few % end to end.",
            fontsize=8, color=TEXT2, va="top")
    ax.text(0.2, y - 2.6, "(b) Step execution and configuration (system level)", fontsize=10.5, weight="bold", color=TEXT, va="top")
    widths2 = [9.8, 14.0, 15.8]
    header2 = ["work", "what they do", "relation to us"]
    rows2 = [["uSmith 2026, TensorRT-LLM", "whole serving step in one CUDA Graph", "idea exists; we bring it to the HF research loop (B>1, 0 syncs)"],
             ["SmartSpec, SpecSearch, MineDraft", "choose K / whether to speculate per load", "we apply it; our K=2-3 on 3 datasets agrees with them"],
             ["Lossless but Not Free 2026", "dissects SD on consumer HW (MPS, B=1)", "same finding (overhead dominates) on CUDA, batch > 1"]]
    _table(ax, 0.2, y - 3.7, widths2, header2, rows2)
    save(fig, "c4_related")


def c5_objective():
    """연구 목적: 한 줄 주제 + 문제 -> 방법 3쌍 (발표 04). 색은 c7과 같게(검증 빨강, loop 보라)."""
    VER, LOOP = "#d62728", "#7b3fa0"
    fig = plt.figure(figsize=(13, 4.4))
    ax = fig.add_axes([0, 0, 1, 1])
    blank(ax, 0, 40, 0.6, 13.6)
    ax.text(0.3, 13.3, "Research objective", fontsize=13, weight="bold", color=TEXT, va="top")
    ax.text(0.3, 11.7, "Make exact speculative decoding fast where the time actually goes:", fontsize=12, color=TEXT, va="top")
    ax.text(0.3, 10.6, "the verifier and the loop around it, without changing the output distribution.",
            fontsize=12, color=TEXT, va="top", weight="bold")
    ax.text(0.3, 8.7, "Problem", fontsize=10.5, weight="bold", color=TEXT2)
    ax.text(21.3, 8.7, "Our method", fontsize=10.5, weight="bold", color=OURS)
    rows = [(VER, "A  Verification", "probabilities round-trip through memory", "S4 Logits-Fused verifier",
             "verify straight from logits in one kernel"),
            (LOOP, "B  Loop", "CPU launches every kernel, GPU idle 74%", "Whole-step CUDA Graph",
             "the step runs on the GPU, 0 CPU syncs"),
            (LOOP, "B  Loop", "K=8 throws away 65% of drafts", "Choose K by tokens/s",
             "not by accepted length")]
    y = 6.4
    for c, tag, prob, meth, sub in rows:
        box(ax, 0.3, y, 4.6, 1.7, tag, c, tc=SURF, fs=10, bold=True)
        ax.text(5.4, y + 0.85, prob, fontsize=10.5, va="center", color=TEXT)
        arrow(ax, 18.6, y + 0.85, 20.8, y + 0.85, color=TEXT2, lw=1.6)
        box(ax, 21.3, y, 18.3, 1.7, "", "#eaf2fc", ec=OURS)
        ax.text(21.7, y + 0.85, meth, fontsize=10.8, va="center", weight="bold", color=TEXT)
        ax.text(30.6, y + 0.85, sub, fontsize=9.8, va="center", color=TEXT2)
        y -= 2.3
    save(fig, "c5_objective")


def c6_significance():
    """연구 의의: 기여, 한계(정직하게), 다음 단계 (발표 09)."""
    fig = plt.figure(figsize=(13, 5.6))
    ax = fig.add_axes([0, 0, 1, 1])
    blank(ax, 0, 40, 2.6, 21)
    ax.text(0.2, 20.9, "Significance", fontsize=13, weight="bold", color=TEXT, va="top")
    def block(x, w, title, items, color, top=18.4):
        box(ax, x, top, w, 1.2, title, color, tc=SURF, fs=10.5, bold=True)
        y = top - 0.5
        for head, body in items:
            ax.text(x + 0.2, y, head, fontsize=9.4, weight="bold", color=TEXT, va="top")
            ax.text(x + 0.2, y - 0.85, body, fontsize=8.6, color=TEXT2, va="top", linespacing=1.35)
            y -= 3.55
    block(0.2, 13.0, "What we contribute", [
        ("1. A verifier that meets all five conditions", "exact, bf16 logits in, CUDA-Graph-safe, batched,\n0 extra memory; "
         "2.4-18x faster than every\nverifier we re-measured (same GPU, same inputs)"),
        ("2. An exact SD loop 3.5-3.6x faster than HF", "same output distribution as HF assisted generation;\n2.0x at batch 64 "
         "(HF supports batch 1 only);\nholds on ShareGPT, HumanEval, GSM8K"),
        ("3. Where the time actually goes", "loop structure (3.8x) > K choice (1.8x) > kernel (1.05x):\n"
         "swapping only the kernel inside HF does nothing\n(Wagner 0.97x, S4 0.96x) - fix the loop first"),
        ("4. Fair, reproducible comparison", "official code of 4 baselines on one GPU, 10 paired\nsessions, "
         "all scripts and CSVs in the repository")], OURS)
    block(13.6, 13.0, "What it does not show (limitations)", [
        ("SD itself is not always a win", "vs target-only decoding with the same CUDA Graph:\n"
         "7B target B=1 1.51x, but 1.5B target 0.91x,\nand batch >= 32 0.45-0.59x"),
        ("A bigger draft does not help", "1.5B draft accepts 10-15% more tokens but costs ~3x:\n"
         "1.31x vs 1.51x (7B target, B=1); OOM at B=64"),
        ("Kernel gain shrinks end to end", "verification is a small share of a step:\n5-10x kernel -> a few % overall"),
        ("Scope", "HF-based research loop, one GPU type (RTX 3090),\nchain verification only; no serving engine")], REJ)
    block(27.0, 12.8, "Next steps", [
        ("Serving engine", "integrate S4 + step graph into vLLM / SGLang\nand measure with continuous batching"),
        ("Tree verification", "extend the logits-fused idea to\nEAGLE / Medusa token trees"),
        ("Batch-aware SD", "turn speculation off (or K=1) when the batch\nalready fills the GPU"),
        ("Other GPUs", "A100 / H100: different memory bandwidth\nchanges the kernel vs loop balance")], "#666666")
    save(fig, "c6_significance")


def c7_flow_problems():
    """참고 그림(out/ref/speculative_decoding_flow.png) 배치를 따라 그린 SD 한 step + 문제 위치 표시 (발표 03 후보)."""
    from matplotlib.patches import FancyArrow, FancyArrowPatch, Rectangle, Circle
    PROP, ACCC, BON, BLUE = "#dae3f3", "#e2f0d9", "#fbe5d6", "#4472c4"
    VER, LOOP = "#d62728", "#7b3fa0"
    X0, X1, Y0, Y1 = -0.3, 21.4, -4.1, 7.0
    W = 15.5
    fig = plt.figure(figsize=(W, W * (Y1 - Y0) / (X1 - X0)))
    ax = fig.add_axes([0, 0, 1, 1])
    blank(ax, X0, X1, Y0, Y1)
    cw, ch, y0 = 0.9, 0.5, 2.0
    rows = [r"$x_1$", r"$x_2$", r"$x_3$", r"$x_4$"]

    def cell(x, y, fc, hatch=None):
        ax.add_patch(Rectangle((x, y), cw, ch, fc=fc, ec="#222222", lw=0.8, hatch=hatch))

    def labels(x):
        for r, t in enumerate(rows):
            y = y0 + (3 - r) * ch
            ax.add_patch(Rectangle((x, y), 0.6, ch, fc="white", ec="#222222", lw=0.8))
            ax.text(x + 0.3, y + ch / 2, t, ha="center", va="center", fontsize=12)

    def block_arrow(x):
        ax.add_patch(FancyArrow(x, y0 + 1.0, 0.45, 0, width=0.28, head_width=0.5, head_length=0.25,
                                length_includes_head=True, fc=BLUE, ec=BLUE))

    def badge(x, y, n, c):
        ax.add_patch(Circle((x, y), 0.26, fc=c, ec="white", lw=1.5, zorder=6))
        ax.text(x, y, n, ha="center", va="center", fontsize=10.5, color="white", weight="bold", zorder=7)

    def title(x, t1, t2):
        ax.text(x, 5.3, t1, ha="center", fontsize=12, weight="bold")
        ax.text(x, 4.75, t2, ha="center", fontsize=11.5)

    # request pool
    ax.add_patch(Rectangle((0, 1.6), 3.1, 2.8, fc="white", ec="#222222", lw=1))
    ax.text(0.2, 4.1, "Request Pool", fontsize=11.5, va="center")
    for i in range(4):
        xx, yy = 0.2 + (i % 2) * 1.5, 3.2 - (i // 2) * 0.95
        ax.text(xx, yy, f"R{i + 1}", fontsize=11, va="center")
        ax.add_patch(Rectangle((xx + 0.45, yy - 0.25), 0.8, 0.5, fc="white", ec="#222222", lw=0.8))
        ax.text(xx + 0.85, yy, rf"$x_{i + 1}$", ha="center", va="center", fontsize=12)
    block_arrow(3.3)
    # draft
    title(6.4, "Propose autoregressively", "Draft Model")
    labels(4.0)
    dx = [4.6, 6.3, 8.0]
    for x in dx:
        for r in range(4):
            cell(x, y0 + r * ch, PROP)
    for a_, b_ in ((dx[0], dx[1]), (dx[1], dx[2])):
        ax.add_patch(FancyArrowPatch((a_ + cw / 2, y0 - 0.05), (b_ + cw / 2, y0 - 0.05), connectionstyle="arc3,rad=0.6",
                                     arrowstyle="-|>", mutation_scale=14, color=BLUE, lw=2.2))
    block_arrow(9.15)
    # target
    title(11.6, "Scoring in a single forward pass", "Target Model")
    labels(9.85)
    marks = [["ok", "ok", "ok"], ["ok", "no", "-"], ["ok", "ok", "no"], ["ok", "ok", "no"]]
    for r, row in enumerate(marks):
        y = y0 + (3 - r) * ch
        rej = False
        for c, m in enumerate(row):
            x = 10.45 + c * cw
            rej = rej or m != "ok"
            cell(x, y, PROP, hatch="////" if rej else None)
            if m != "-":
                ax.text(x + cw / 2, y + ch / 2, "✓" if m == "ok" else "✗", ha="center", va="center", fontsize=17)
    block_arrow(13.3)
    # accept
    title(16.1, "Accept Tokens", "Rejection Sampler")
    labels(14.0)
    for r, n in enumerate([3, 1, 2, 2]):
        y = y0 + (3 - r) * ch
        for c in range(n):
            cell(14.6 + c * cw, y, ACCC)
        cell(14.6 + n * cw, y, BON)
    # legend
    for i, (fc, h, t) in enumerate(((PROP, None, "Proposed Tokens"), (ACCC, None, "Accepted Tokens"),
                                    (BON, None, "Bonus Tokens"), (PROP, "////", "Wasted drafts"))):
        y = 3.75 - i * 0.7
        ax.add_patch(Rectangle((18.95, y), 0.45, 0.35, fc=fc, ec="#222222", lw=0.8, hatch=h))
        ax.text(19.55, y + 0.17, t, va="center", fontsize=9.5)

    # problem B: loop (purple), drawn as a return path above the titles
    yl = 6.25
    ax.plot([16.8, 16.8, 1.55, 1.55], [5.85, yl, yl, 4.65], color=LOOP, lw=2.2, ls=(0, (5, 3)))
    ax.annotate("", (1.55, 4.45), (1.55, 4.75), arrowprops=dict(arrowstyle="-|>", color=LOOP, lw=2.2, mutation_scale=18))
    ax.text(9.2, yl + 0.3, "repeat every step (one step = 1 .. K+1 tokens per request)", ha="center", va="bottom",
            fontsize=10.5, color=LOOP, weight="bold")
    badge(4.0, yl, "1", LOOP)
    badge(7.15, 0.95, "2", LOOP)
    badge(12.7, 1.45, "3", LOOP)
    # problem A: verification (red)
    ax.add_patch(FancyBboxPatch((13.3, 1.6), 5.25, 2.85, boxstyle="round,pad=0.05", fc="none", ec=VER, lw=2.2, ls="--"))
    badge(13.3, 4.45, "4", VER)
    badge(18.55, 1.6, "5", VER)

    # callouts
    ax.add_patch(Rectangle((-0.2, -3.6), 10.0, 3.55, fc="#f6f1f9", ec=LOOP, lw=1.2))
    ax.add_patch(Rectangle((10.0, -3.6), 11.3, 3.55, fc="#fdf0f0", ec=VER, lw=1.2))
    ax.text(0.05, -0.4, "Problem B: the decoding loop", fontsize=12, weight="bold", color=LOOP, va="center")
    ax.text(10.25, -0.4, "Problem A: verification (rejection sampler)", fontsize=12, weight="bold", color=VER, va="center")
    itemsB = [("1", "The whole step is driven from the CPU, kernel by kernel: ~1,500 launches\nper token. Step 180 ms, GPU busy only 47 ms (74% idle)."),
              ("2", "K draft forwards run one after another (autoregressive),\nso launch overhead grows with K."),
              ("3", "Drafts after the first rejection are thrown away:\n65% of drafted tokens at K=8.")]
    itemsA = [("4", "Target outputs logits, but samplers take probabilities: softmax writes FP32\np, q [B, K+1, V] to DRAM and reads them back\n(0.96 GiB extra at B=64; 64-96% of verification time)."),
              ("5", "Accepted length differs per request (x1: 3, x2: 1). HF and Wagner read it\non the CPU (.item) -> batch 1 only, cannot be CUDA-Graph-captured.")]
    for k, (n, t) in enumerate(itemsB):
        y = -1.15 - k * 0.92
        badge(0.25, y, n, LOOP)
        ax.text(0.7, y, t, fontsize=9.4, va="center", linespacing=1.3)
    for k, (n, t) in enumerate(itemsA):
        y = (-1.4, -2.8)[k]
        badge(10.45, y, n, VER)
        ax.text(10.9, y, t, fontsize=9.4, va="center", linespacing=1.3)
    ax.text(10.55, -3.8, "Numbers: RTX 3090, Qwen2.5 0.5B->1.5B, HF-style loop, B=1, K=8 (memory at B=64). "
            "Layout follows a common SD flow illustration.", fontsize=8, color=TEXT2, ha="center", va="top")
    save(fig, "c7_flow_problems")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    c1_overview()
    c2_sequential()
    c3_fixes()
    c4_related()
    c5_objective()
    c6_significance()
    c7_flow_problems()
