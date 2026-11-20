"""Fig 3, Fig 4: 실측 (K=8, V=151936, L2 cold, CUDA Graph replay 기준 GPU 시간).

Fig 3: 호출당 지연 시간 vs B. 실제 Qwen2.5 logits (draft 0.5B → target 1.5B, ShareGPT 64 요청).
       행 = GPU, 열 = 확률 입력 / logits 입력. 같은 열은 y축을 공유한다.
Fig 4: 기준선 대비 배율(= 기준선 시간 / 기법 시간, 1보다 크면 빠름) vs B.
       기준선: 확률 입력 FlashInfer, logits 입력 Softmax + FlashInfer.
       실선 = 실제 Qwen logits (음영 = 세션 paired bootstrap 95% CI), 점선·빈 marker = 합성 입력(λ=0.5).
데이터: results/qwen_logits/{n02,n05}/qwen_v1_compare_summary.csv, results/percall/{a6000,pro6000}_v2_compare_summary.csv
Usage: python <render_guard.py> figures/src/fig3_measured.py <research-plot skill dir> figures/out
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BS, GPU_LABEL, LOGIT, PROB, STYLE, helper, label, real, synthetic  # noqa: E402

rp = helper(sys.argv[1])
OUT = Path(sys.argv[2])
K, L2 = 8, "cold"
GPUS = ["A6000", "PRO6000"]
UNITS = [("A", PROB, "flashinfer", "probability input"), ("B", LOGIT, "softmax+flashinfer", "logits input")]


def series(data, unit, name, field):
    return [float(data[(unit, B, K, L2, name)][field]) for B in BS]


def fig_latency():
    with rp.style_context():
        fig, axs = plt.subplots(2, 2, figsize=(13, 9.5), layout="constrained", sharex=True, sharey="col")
        for r, gpu in enumerate(GPUS):
            d = real(gpu)
            for c, (unit, names, _, title) in enumerate(UNITS):
                ax = axs[r, c]
                for n in names:
                    col, m, ls = STYLE[n]
                    ax.plot(BS, [v * 1e3 for v in series(d, unit, n, "median_ms")], color=col, marker=m, ls=ls,
                            lw=2.2, ms=7, label=label(n))
                ax.set(xscale="log", yscale="log", title=f"{GPU_LABEL[gpu]} · {title}")
                ax.set_xticks(BS, [str(b) for b in BS])
                if c == 0:
                    ax.set_ylabel("latency per call (µs, ↓)")
                if r == 1:
                    ax.set_xlabel("batch B (requests)")
                rp.style_axes(ax, grid="y")
        h0, l0 = axs[0, 0].get_legend_handles_labels()
        h1, l1 = axs[0, 1].get_legend_handles_labels()
        fig.legend(h0 + h1, l0 + l1, loc="outside lower center", ncol=4, fontsize=12, frameon=False)
        return rp.save_figure(fig, OUT / "fig3_latency_qwen", formats=("png", "pdf"), overwrite=True)


def fig_speedup():
    with rp.style_context():
        fig, axs = plt.subplots(2, 2, figsize=(13, 9.5), layout="constrained", sharex=True, sharey=True)
        for r, gpu in enumerate(GPUS):
            dr, ds = real(gpu), synthetic(gpu)
            for c, (unit, names, base, title) in enumerate(UNITS):
                ax = axs[r, c]
                ax.axhline(1, color="#334155", lw=1)
                for n in names:
                    if n == base:
                        continue
                    col, m, _ = STYLE[n]
                    ax.plot(BS, series(dr, unit, n, "speedup"), color=col, marker=m, ls="-", lw=2.2, ms=7,
                            label=f"{label(n)}")
                    ax.fill_between(BS, series(dr, unit, n, "ci_low"), series(dr, unit, n, "ci_high"),
                                    color=col, alpha=0.18, lw=0)
                    ax.plot(BS, series(ds, unit, n, "speedup"), color=col, marker=m, ls=(0, (4, 3)), lw=1.6,
                            ms=7, mfc="white")
                ax.set(xscale="log", yscale="log", title=f"{GPU_LABEL[gpu].split(' (')[0]} · vs {label(base)}")
                ax.set_xticks(BS, [str(b) for b in BS])
                ax.set_yticks([0.1, 0.3, 1, 3, 10], ["0.1", "0.3", "1", "3", "10"])
                if c == 0:
                    ax.set_ylabel("speedup over baseline (×, ↑)")
                if r == 1:
                    ax.set_xlabel("batch B (requests)")
                rp.style_axes(ax, grid="y")
        h0, l0 = axs[0, 0].get_legend_handles_labels()
        h1, l1 = axs[0, 1].get_legend_handles_labels()
        extra = [plt.Line2D([], [], color="#334155", lw=2.2, label="real Qwen logits (band: 95% CI)"),
                 plt.Line2D([], [], color="#334155", lw=1.6, ls=(0, (4, 3)), marker="o", mfc="white",
                            label="synthetic (λ=0.5)")]
        fig.legend(h0 + h1 + extra, l0 + l1 + [e.get_label() for e in extra], loc="outside lower center", ncol=4,
                   fontsize=12, frameon=False)
        return rp.save_figure(fig, OUT / "fig4_speedup_real_vs_synthetic", formats=("png", "pdf"), overwrite=True)


print(json.dumps([fig_latency(), fig_speedup()], default=str)[:300])
