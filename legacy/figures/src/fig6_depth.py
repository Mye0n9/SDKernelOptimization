"""Fig 6: 순차 단계 수 → 병렬 critical path 단계 수 (work-depth 모델) + 실측 시간. 요청 1개(B=1), K=8, V=151936.

단계 단위: thread 하나가 순서대로 해야 하는 일 1회(원소 VEC개 load·연산 1회, 또는 트리/scan 한 단계, 또는 순차 루프 1회).
설정은 커널 기본값(PRO 6000, B=1): Lazy·Fused-Eager T=1024 VEC=4 / Split-Lazy T=256 VEC=4 G=128 /
Logits-Fused T=1024 VEC=8(bf16) G=9. scan 단계 = tile 수 × (1 + log2 T), tile = T·VEC 원소.
- worst: 누적합 탐색이 행 끝까지 감 (조기 종료 없음)
- typical: 실제 Qwen logits에서 뽑힌 token 위치 중앙값 2.2%·V에서 멈춤 (results/qwen_logits/*/qwen_v1_input_stats.csv)
          순차 수락 루프는 평균 수락 길이 2.9 + 1회
순차 기준(1 thread): 수락 루프 + 합 V + 누적합. logits 입력은 그 앞에 행 2K+1개마다 max·Σexp 2회 순회.
(c)는 실측: RTX PRO 6000, 실제 Qwen logits(0.5B→1.5B), L2 cold, CUDA Graph replay 중앙값.
Usage: python <render_guard.py> figures/src/fig6_depth.py <research-plot skill dir> figures/out
"""
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import STYLE, helper, label, real  # noqa: E402

rp = helper(sys.argv[1])
OUT = Path(sys.argv[2])
V, K = 151936, 8
STOP = 0.022  # 실제 Qwen: 뽑힌 token id / V 중앙값
ACC = 2.9     # 실제 Qwen: 평균 수락 길이 (K=8)
lg = math.log2
cd = lambda a, b: math.ceil(a / b)  # noqa: E731


def scan(n_elems, T, vec):
    return cd(n_elems, T * vec) * (1 + lg(T))


def phases(typical: bool):
    """기법 -> [(단계 이름, 단계 수)], 동시에 일하는 thread 수."""
    stop = STOP if typical else 1.0
    out = {}
    T, vec = 1024, 4
    red = cd(V, T * vec) + lg(T)
    out["s2"] = ([("accept", 3), ("reduce Σ", red), ("scan", scan(stop * V, T, vec))], T)
    out["s1"] = ([("accept", 1), ("reduce Σ", red), ("scan", scan(stop * V, T, vec)), ("merge", K)], (K + 1) * T)
    T3, G3 = 256, 128
    ch = cd(V, G3)
    out["s3"] = ([("accept", 3), ("reduce Σ", cd(ch, T3 * vec) + lg(T3)), ("merge", 1 + lg(T3)),
                  ("scan", scan(ch, T3, vec))], G3 * T3)
    T4, v4, G4 = 1024, 8, 9
    out["s4"] = ([("LSE", cd(cd(V, G4), T4 * v4) + lg(T4)), ("merge", G4), ("accept", 3),
                  ("reduce Σ", cd(V, T4 * v4) + lg(T4)), ("scan", scan(stop * V, T4, v4))], (2 * K + 1) * G4 * T4)
    seq_acc = (ACC + 1) if typical else K
    out["seq_prob"] = ([("accept", seq_acc), ("reduce Σ", V), ("scan", stop * V)], 1)
    out["seq_logit"] = ([("LSE", 2 * (2 * K + 1) * V), ("accept", seq_acc), ("reduce Σ", V), ("scan", stop * V)], 1)
    return out


PH_COLOR = {"accept": "#94A3B8", "LSE": "#7652AF", "reduce Σ": "#2563B9", "merge": "#2E9E8F", "scan": "#C97212"}
ORDER = [("seq_prob", "Sequential (prob)"), ("s1", None), ("s2", None), ("s3", None),
         ("seq_logit", "Sequential (logits)"), ("s4", None)]

with rp.style_context():
    fig, axd = plt.subplot_mosaic([["a", "c"], ["b", "b"]], figsize=(15, 10), layout="constrained",
                                  gridspec_kw={"width_ratios": [1.35, 1], "height_ratios": [1, 1.05]})
    worst, typ = phases(False), phases(True)

    # (a) critical path 단계 수 (log)
    a = axd["a"]
    names = [n or label(k) for k, n in ORDER]
    ypos = list(range(len(ORDER)))[::-1]
    for y, (k, _) in zip(ypos, ORDER):
        w = sum(s for _, s in worst[k][0])
        t = sum(s for _, s in typ[k][0])
        col = STYLE.get(k, ("#5B6675",))[0]
        a.plot([t, w], [y, y], color=col, lw=2.5)
        a.plot(w, y, "o", color=col, ms=9)
        a.plot(t, y, "o", color=col, ms=9, mfc="white", mew=2)
        a.text(w * 1.35, y, f"{w:,.0f}", va="center", fontsize=11.5, color="#334155")
    a.set_yticks(ypos, names)
    a.set_xscale("log")
    a.set_xlim(10, 6e7)
    a.set_xlabel("steps on the critical path (↓, log)")
    a.set_title("(a) sequential steps → parallel depth", loc="left")
    a.plot([], [], "o", color="#334155", ms=8, label="worst (scan to row end)")
    a.plot([], [], "o", color="#334155", ms=8, mfc="white", mew=2, label="typical (real Qwen)")
    a.legend(loc="lower right", fontsize=11, frameon=False)
    rp.style_axes(a, grid="x")

    # (b) 병렬 기법의 단계 구성 (typical, 선형)
    b = axd["b"]
    par = ["s1", "s2", "s3", "s4"]
    yb = list(range(len(par)))[::-1]
    seen = set()
    for y, k in zip(yb, par):
        x0 = 0
        ph, thr = typ[k]
        for name, s in ph:
            b.barh(y, s, left=x0, height=0.55, color=PH_COLOR[name], edgecolor="white", lw=1,
                   label=name if name not in seen else None)
            seen.add(name)
            if s >= 6:
                b.text(x0 + s / 2, y, f"{s:.0f}", ha="center", va="center", fontsize=10.5, color="white")
            x0 += s
        tail = {"s1": " → 1 (select j)", "s3": " → 256 (last block)", "s4": " → 1,024 (last block)"}.get(k, "")
        b.text(x0 + 1.5, y, f"{x0:.0f} steps  ·  threads at once: {thr:,}{tail}", va="center", fontsize=11.5,
               color="#334155")
    b.set_yticks(yb, [label(k) for k in par])
    b.set_xlim(0, 140)
    b.set_xlabel("steps on the critical path, typical case (↓)")
    b.set_title("(b) where the parallel depth goes", loc="left")
    b.legend(loc="upper right", ncol=5, fontsize=11, frameon=False)
    rp.style_axes(b, grid="x")

    # (c) 실측 (B=1, PRO 6000, real Qwen, cold)
    c = axd["c"]
    d = real("PRO6000")
    meas = [("flashinfer", "A"), ("s1", "A"), ("s2", "A"), ("s3", "A"), ("softmax+flashinfer", "B"), ("s4", "B")]
    yc = list(range(len(meas)))[::-1]
    for y, (k, u) in zip(yc, meas):
        v = float(d[(u, 1, K, "cold", k)]["median_ms"]) * 1e3
        c.barh(y, v, height=0.55, color=STYLE[k][0])
        c.text(v + 2, y, f"{v:.1f}", va="center", fontsize=11.5, color="#334155")
    c.set_yticks(yc, [label(k) for k, _ in meas])
    c.set_xlim(0, 175)
    c.set_xlabel("measured latency per call (µs, ↓)")
    c.set_title("(c) measured, B=1 · PRO 6000", loc="left")
    rp.style_axes(c, grid="x")

    m = rp.save_figure(fig, OUT / "fig6_depth_model_vs_measured", formats=("png", "pdf"), overwrite=True,
                       dpi=240)
print(json.dumps(m, default=str)[:120])
