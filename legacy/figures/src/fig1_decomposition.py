"""Fig 1: 요청 하나의 데이터([2K+1, V])를 각 기법이 어떤 CUDA block으로 나눠 읽는지 (schematic).

K=4, V는 16칸으로 축약, 후보 x_i는 점, 첫 거부 위치 j=2. 색 = thread block 하나, 흰 칸 = 읽지 않음.
- prob: vLLM(eager, 여러 kernel) / Fused-Eager / Lazy(FlashInfer와 같은 분할) / Split-Lazy
- logit: Softmax + FlashInfer / Logits-Fused
block 수와 kernel 수는 kernels.cu의 grid와 results/overhead/n05/kernels.csv(CUPTI)의 호출당 kernel 수에서 왔다.
Usage: python <render_guard.py> figures/src/fig1_decomposition.py <research-plot skill dir> figures/out
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DARK, helper  # noqa: E402

rp = helper(sys.argv[1])
OUT = Path(sys.argv[2])

K, NV, J = 4, 16, 2
X = [5, 11, 2, 8]  # 후보 token 위치
SAMPLED = 6  # 거부 행에서 뽑힌 위치 (Split-Lazy에서 chunk 1)
G = 4
BLK = ["#2563B9", "#C97212", "#2E9E8F", "#7652AF", "#B8436B"]
PALE = "#D5DCE5"
ROWS = [f"q{i}" for i in range(K)] + [f"p{i}" for i in range(K + 1)]


def y_of(r):  # q 행 위, p 행 아래(간격 0.6)
    return -(r + (0.6 if r >= K else 0))


def cell(ax, r, c, color, alpha=0.85):
    ax.add_patch(Rectangle((c, y_of(r)), 1, -0.86, facecolor=color, edgecolor="white", lw=0.6, alpha=alpha))


def outline(ax, r, c0, c1, color, lw=2.2):
    ax.add_patch(Rectangle((c0 - 0.05, y_of(r) + 0.05), c1 - c0 + 0.1, -0.96, fill=False, edgecolor=color, lw=lw))


def frame(ax, title, badge, rowlabels=True):
    for r in range(2 * K + 1):
        for c in range(NV):
            ax.add_patch(Rectangle((c, y_of(r)), 1, -0.86, facecolor="white", edgecolor="#E3E8EF", lw=0.6))
        if rowlabels:
            ax.text(-0.4, y_of(r) - 0.43, ROWS[r], ha="right", va="center", fontsize=12)
    ax.set_xlim(-1.6 if rowlabels else -0.3, NV + 0.3)
    ax.set_ylim(y_of(2 * K) - 2.3, 0.9)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=14, fontweight="bold")
    ax.text(0, y_of(2 * K) - 1.35, badge, ha="left", va="center", fontsize=12, color="#334155")


def dots(ax, upto):
    for i in range(upto + 1):
        for r in (i, K + i):
            ax.plot(X[i] + 0.5, y_of(r) - 0.43, "o", ms=4.5, color="#1F2937", zorder=5)


def prob_figure():
    with rp.style_context():
        fig, axs = plt.subplots(2, 2, figsize=(12.5, 9.2), layout="constrained")
        a, b, c, d = axs.flat

        frame(a, "(a) Baseline: vLLM (eager)", "every row read  ·  10 kernels / call")
        for r in range(2 * K + 1):
            for x in range(NV):
                cell(a, r, x, PALE, 1)
        dots(a, K - 1)

        frame(b, "(b) Fused-Eager", "(K+1)·B blocks  ·  1 kernel  ·  every row read", rowlabels=False)
        for i in range(K):
            for x in range(NV):
                cell(b, i, x, BLK[i])
                cell(b, K + i, x, BLK[i])
        for x in range(NV):
            cell(b, 2 * K, x, BLK[K])
        dots(b, K - 1)

        frame(c, "(c) Lazy  (FlashInfer: same 1-block split)", "B blocks  ·  1 kernel  ·  rows of j only")
        for i in range(J):
            cell(c, i, X[i], BLK[0])
            cell(c, K + i, X[i], BLK[0])
        for x in range(NV):
            cell(c, J, x, BLK[0])
            cell(c, K + J, x, BLK[0])
        dots(c, J)

        frame(d, "(d) Split-Lazy", "G·B blocks  ·  1 kernel  ·  rows of j split into G chunks", rowlabels=False)
        for i in range(J):
            cell(d, i, X[i], DARK)
            cell(d, K + i, X[i], DARK)
        w = NV // G
        for x in range(NV):
            cell(d, J, x, BLK[x // w])
            cell(d, K + J, x, BLK[x // w])
        g = SAMPLED // w
        for r in (J, K + J):
            outline(d, r, g * w, (g + 1) * w, "#1F2937")
        dots(d, J)

        handles = [Patch(facecolor=BLK[0], label="one color = one thread block"),
                   Patch(facecolor=PALE, label="PyTorch / multi-kernel pipeline"),
                   Patch(facecolor=DARK, label="read by every block (acceptance)"),
                   Patch(facecolor="white", edgecolor="#1F2937", lw=2, label="last block: sample in 1 chunk"),
                   plt.Line2D([], [], marker="o", ls="", color="#1F2937", label="candidate x_i")]
        fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=12, frameon=False)
        return rp.save_figure(fig, OUT / "fig1a_decomposition_prob", formats=("png", "pdf"), overwrite=True)


def logit_figure():
    with rp.style_context():
        fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 5.4), layout="constrained")
        frame(a, "(e) Baseline: Softmax + FlashInfer",
              "softmax writes FP32 p, q (all rows)  ·  7 kernels / call")
        for r in range(2 * K + 1):
            for x in range(NV):
                cell(a, r, x, PALE, 1)
        for r in (J, K + J):
            outline(a, r, 0, NV, DARK)
        dots(a, J)

        frame(b, "(f) Logits-Fused", "B·(2K+1)·G blocks  ·  1 kernel  ·  no probability tensor", rowlabels=False)
        w = NV // G
        for r in range(2 * K + 1):
            for x in range(NV):
                cell(b, r, x, BLK[x // w], 0.55)
        for r in (J, K + J):
            outline(b, r, 0, NV, "#1F2937")
        dots(b, J)

        handles = [Patch(facecolor=BLK[0], alpha=0.55, label="chunk block: partial (max, Σexp)"),
                   Patch(facecolor=PALE, label="softmax over logits → FP32 probs"),
                   Patch(facecolor="white", edgecolor=DARK, lw=2, label="baseline: FlashInfer re-reads row j"),
                   Patch(facecolor="white", edgecolor="#1F2937", lw=2,
                         label="last block: LSE merge → accept → sample row j"),
                   plt.Line2D([], [], marker="o", ls="", color="#1F2937", label="candidate x_i")]
        fig.legend(handles=handles, loc="outside lower center", ncol=2, fontsize=12, frameon=False)
        return rp.save_figure(fig, OUT / "fig1b_decomposition_logits", formats=("png", "pdf"), overwrite=True)


print(json.dumps([prob_figure(), logit_figure()], default=str))
