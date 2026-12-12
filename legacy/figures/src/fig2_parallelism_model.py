"""Fig 2: 기법별 병렬도와 읽는 양의 분석 모델 (K=8, V=151936). 측정값이 아니라 grid 설정과 바이트 계산이다.

(a) 호출 하나가 띄우는 thread block 수 vs B. GPU SM 수(가로선)보다 적으면 GPU 일부만 일한다.
    Fused-Eager (K+1)·B / Lazy·FlashInfer B / Split-Lazy G3(B)·B / Logits-Fused (2K+1)·G4(B)·B
    G3 = specsamp.kernels.auto_row_split, G4 = auto_lse_split (SM 수에 따라 달라짐: 실선 PRO 6000, 점선 A6000)
(b) 호출 하나가 DRAM에서 읽고 쓰는 최소 바이트 (FP32 확률 4 B, bf16 logits 2 B, 한 번씩만 읽는다고 가정)
    Fused-Eager B(2K+1)V·4 / Lazy, Split-Lazy B·2V·4 / Softmax+FlashInfer B(2K+1)V·(2+4) + B·2V·4
    Logits-Fused B(2K+1)V·2 + B·2V·2
(c) 가장 오래 걸리는 block 하나가 혼자 읽는 바이트 (critical path, 조기 종료 없는 최악의 경우)
    한 행 쌍(p_j, q_j)을 합계 1회 + 누적합 1회 읽는다: Lazy, Fused-Eager 2·2V·4 / Split-Lazy 2·2V·4/G3
    Logits-Fused: 구간 block V·2/G4 다음 마지막 block이 행 j를 2·2V·2
Usage: python <render_guard.py> figures/src/fig2_parallelism_model.py <research-plot skill dir> figures/out
"""
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import QWEN_V, SMS, STYLE, helper, label  # noqa: E402

rp = helper(sys.argv[1])
OUT = Path(sys.argv[2])
K, V = 8, QWEN_V
BS = [1, 2, 4, 8, 16, 32, 64, 128]


def g3(B, sms):  # specsamp.kernels.auto_row_split (block=256)
    g = min(max(math.ceil(4.0 * sms / B), 16), 128)
    return max(1, min(g, V // 256, 256))


def g4(B, sms):  # specsamp.kernels.auto_lse_split (block=1024)
    return max(1, min(math.ceil(2.0 * sms / (B * (2 * K + 1))), V // 16384))


def line(ax, key, xs, ys, ls=None, lab=True, **kw):
    c, m, l0 = STYLE[key]
    name = {"s2": "Lazy / FlashInfer"}.get(key, label(key))
    ax.plot(xs, ys, color=c, marker=m, ls=ls or l0, ms=6, lw=2, label=name if lab else None, **kw)


with rp.style_context():
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(16, 5.4), layout="constrained")

    for gpu, ls in (("PRO6000", "-"), ("A6000", ":")):
        sms = SMS[gpu]
        first = gpu == "PRO6000"
        if first:
            line(a, "s1", BS, [(K + 1) * B for B in BS])
            line(a, "s2", BS, BS)
        line(a, "s3", BS, [g3(B, sms) * B for B in BS], ls=ls, lab=first)
        line(a, "s4", BS, [(2 * K + 1) * g4(B, sms) * B for B in BS], ls=ls, lab=first)
        a.axhline(sms, color="#334155", lw=1, ls=ls)
        a.text(BS[-1] if first else BS[0], sms * (1.1 if first else 0.72), f"{'PRO 6000' if first else 'A6000'}: {sms} SMs",
               fontsize=11, color="#334155", ha="right" if first else "left")
    a.plot([], [], color="#334155", ls=":", label="dotted: A6000 auto G")
    a.set(xscale="log", yscale="log", xlabel="batch B (requests)", ylabel="thread blocks per call",
          title="(a) parallelism")
    a.set_xticks(BS, [str(x) for x in BS])

    MB = 1 / 2**20
    line(b, "s1", BS, [B * (2 * K + 1) * V * 4 * MB for B in BS])
    line(b, "s2", BS, [B * 2 * V * 4 * MB for B in BS])
    line(b, "s3", BS, [B * 2 * V * 4 * MB for B in BS], ls=(0, (6, 3)))
    line(b, "softmax+flashinfer", BS, [(B * (2 * K + 1) * V * 6 + B * 2 * V * 4) * MB for B in BS])
    line(b, "s4", BS, [(B * (2 * K + 1) * V * 2 + B * 2 * V * 2) * MB for B in BS])
    b.set(xscale="log", yscale="log", xlabel="batch B (requests)", ylabel="DRAM traffic per call (MiB)",
          title="(b) total bytes")
    b.set_xticks(BS, [str(x) for x in BS])

    KB = 1 / 2**10
    for gpu, ls in (("PRO6000", "-"), ("A6000", ":")):
        sms = SMS[gpu]
        first = gpu == "PRO6000"
        if first:
            line(c, "s1", BS, [2 * 2 * V * 4 * KB] * len(BS), lab=False)
            line(c, "s2", BS, [2 * 2 * V * 4 * KB] * len(BS), lab=False, ls=(0, (6, 3)))
        line(c, "s3", BS, [2 * 2 * V * 4 / g3(B, sms) * KB for B in BS], ls=ls, lab=False)
        line(c, "s4", BS, [(V * 2 / g4(B, sms) + 2 * 2 * V * 2) * KB for B in BS], ls=ls, lab=False)
    c.text(BS[0], 2 * 2 * V * 4 * KB * 1.15, "Fused-Eager = Lazy / FlashInfer", fontsize=11, color="#334155")
    c.text(BS[0], 1.3e3 * 0.78, "Logits-Fused (last block)", fontsize=11, color="#334155", va="top")
    c.text(BS[0], 18.5 * 1.25, "Split-Lazy", fontsize=11, color="#334155")
    b.text(BS[-1], 15, "Lazy = Split-Lazy", fontsize=11, color="#334155", ha="right")
    c.set(xscale="log", yscale="log", xlabel="batch B (requests)", ylabel="bytes read by the slowest block (KiB)",
          title="(c) critical path per block")
    c.set_xticks(BS, [str(x) for x in BS])

    for ax in (a, b, c):
        rp.style_axes(ax, grid="y")
    handles, labels = [], []
    for ax in (a, b):
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    fig.legend(handles, labels, loc="outside lower center", ncol=6, fontsize=12, frameon=False)
    m = rp.save_figure(fig, OUT / "fig2_parallelism_model", formats=("png", "pdf"), overwrite=True)
print(json.dumps(m, default=str))
