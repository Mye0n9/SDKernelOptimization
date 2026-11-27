"""decode_e2e loop의 draft/target forward를 profiler로 분해한다 (forward 최적화 지점 분석용).

Usage: python -m bench.forward_profile

출력: 단계(draft/target/verify/update)별 GPU kernel 시간을 kernel 종류로 나눈 표, kernel 수, CPU 시간,
이론 최소 시간(weight·KV 읽기 바이트 / 대역폭).
"""
import bisect
import collections
import re
import time

import torch
from torch.profiler import ProfilerActivity, profile

from bench import decode_e2e as E

CATS = [
    ("attention", r"fmha|flash_fwd|attention_kernel|AttentionKernel|mem_eff|_scaled_dot|softmax_warp"),
    ("gemm", r"gemm|gemv|cutlass|sm80_xmma|cublas|Kernel2|splitK"),
    ("cat/copy (KV cache, mask)", r"CatArrayBatchedCopy|cat_|copy_|Memcpy|direct_copy|elementwise_kernel.*copy"),
    ("norm (RMSNorm)", r"rsqrt|norm|pow_|mean"),
    ("rope", r"rotary|rope|cos|sin"),
    ("mask build", r"where|masked_fill|bitwise|compare|logical|arange|ge_|le_|lt_|gt_|eq_"),
    ("activation (SiLU·mul)", r"silu|swish|mul"),
    ("sampling", r"multinomial|softmax|exponential|argmax|distribution"),
]


def cat_of(name):
    n = name.lower()
    for c, pat in CATS:
        if re.search(pat, n, re.I):
            return c
    return "other elementwise"


def main(pair, B, K=8, steps=4):
    dname, tname = E.PAIRS[pair]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tname)
    draft, target = E.load_model(dname), E.load_model(tname)
    V = min(draft.config.vocab_size, target.config.vocab_size)
    prompt = E.load_prompts(tok, B).cuda()
    dec = E.Decoder(draft, target, V, K)
    verify = E.make_verify("softmax+flashinfer")
    dec.prefill(prompt)
    gd = torch.Generator(device="cuda").manual_seed(0)
    gv = torch.Generator(device="cuda").manual_seed(1)
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
    for _ in range(3):
        dec.step(verify, gd, gv, ev)
    torch.cuda.synchronize()
    # CPU 쪽: forward 1회 호출(제출만)의 시간 vs GPU 완료까지
    dec.prof = True
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        t0 = time.perf_counter()
        for _ in range(steps):
            dec.step(verify, gd, gv, ev)
        torch.cuda.synchronize()
        wall = (time.perf_counter() - t0) / steps
    dec.prof = False
    evs = prof.events()
    spans = sorted((e.time_range.start, e.time_range.end, e.name[6:]) for e in evs
                   if e.device_type == torch.autograd.DeviceType.CUDA and e.name.startswith("phase:"))
    starts = [a for a, _, _ in spans]
    tab = collections.defaultdict(lambda: collections.defaultdict(float))
    cnt = collections.defaultdict(int)
    names = collections.defaultdict(lambda: collections.defaultdict(float))
    busy = 0.0
    for e in evs:
        if e.device_type != torch.autograd.DeviceType.CUDA or e.name.startswith("phase:"):
            continue
        d = (e.time_range.end - e.time_range.start) / 1e3
        i = bisect.bisect_right(starts, e.time_range.start) - 1
        ph = spans[i][2] if i >= 0 and e.time_range.start < spans[i][1] else "?"
        c = cat_of(e.name)
        tab[ph][c] += d / steps
        cnt[ph] += 1
        names[ph][e.name] += d / steps
        busy += d
    # CPU 쪽 phase 길이(record_function CPU 구간)
    cpu_ph = collections.defaultdict(float)
    for e in evs:
        if e.device_type == torch.autograd.DeviceType.CPU and e.name.startswith("phase:"):
            cpu_ph[e.name[6:]] += (e.time_range.end - e.time_range.start) / 1e3 / steps
    ops = sorted(((e.key, e.self_device_time_total / 1e3 / steps, e.count / steps) for e in prof.key_averages()
                  if e.self_device_time_total > 0 and not e.key.startswith("phase:")), key=lambda x: -x[1])
    ctx = int(dec.P[0].item())
    print(f"\n#### {pair} B={B} K={K} ctx≈{ctx}  wall/step={wall * 1e3:.1f} ms (profiler 켬)  GPU busy/step={busy / steps:.1f} ms")
    for ph in ["draft", "target", "verify", "update"]:
        tot = sum(tab[ph].values())
        print(f"[{ph}] GPU {tot:.2f} ms, kernels/step {cnt[ph] / steps:.0f}, CPU 구간 {cpu_ph[ph]:.1f} ms")
        for c, v in sorted(tab[ph].items(), key=lambda x: -x[1]):
            print(f"    {c:28s} {v:8.3f} ms  {v / tot * 100:5.1f}%")
        if ph in ("draft", "target"):
            for n, v in sorted(names[ph].items(), key=lambda x: -x[1])[:10]:
                print(f"      · {v:7.3f} ms  {n[:220]}")
    print("aten op별 GPU 시간/step (상위 15)")
    for k, v, c in ops[:15]:
        print(f"    {v:8.3f} ms  호출 {c:6.0f}/step  {k[:100]}")
    # 이론 최소: weight 1회 읽기 + KV cache 읽기 (bf16), 3090 936 GB/s
    def nbytes(m):
        return sum(p.numel() * p.element_size() for p in m.parameters())
    for name, m, nf in (("draft", draft, K), ("target", target, 1)):
        cfg = m.config
        kv = 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * (cfg.hidden_size // cfg.num_attention_heads) * 2
        L = dec.d_mask.shape[1] if name == "draft" else dec.t_mask.shape[1]
        b = nbytes(m) + B * L * kv
        print(f"이론 {name}: weight {nbytes(m) / 1e9:.2f} GB + KV {B * L * kv / 1e9:.3f} GB (slot {L}) → "
              f"forward 1회 ≥ {b / 936e9 * 1e3:.2f} ms × {nf}회 = {b / 936e9 * 1e3 * nf:.2f} ms")
    del draft, target
    torch.cuda.empty_cache()


if __name__ == "__main__":
    for B in (1, 64):
        main("0.5b-1.5b", B)
