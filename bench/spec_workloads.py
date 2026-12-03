"""여러 speculative decoding 방식에서 나오는 검증 입력으로 우리 커널을 측정한다 (1단계: 커널은 그대로, 입력만 바꿈).

workload = (데이터셋, draft 방식, temperature). 이름: <dataset>__<source>__T<temp>, 예) humaneval__ngram-qwen1.5b__T1.0

draft 방식 (source)
- model-<pair>   : 독립 draft 모델 (Leviathan et al.). q = draft softmax. → dense 입력 (cand, d, t)
- ngram-<target> : prompt lookup decoding (PLD). 문맥에서 마지막 n-gram(n=3..1)의 가장 최근 등장 뒤를 후보로 쓴다.
                   draft 확률이 없다(q = one-hot) → one-hot 입력 (cand, t). n-gram / Lookahead 계열을 대표한다.
- external       : 다른 곳(DFlash, EAGLE 등 자체 코드가 필요한 draft)에서 만든 입력 파일을 그대로 측정한다.
                   형식: torch.save({"cand": [N,K] int64, "t": [N,K+1,V] bf16, "d": [N,K,V] bf16 또는 없음,
                   "temperature": float}, path). --external name=path 로 등록한다.
                   draft 확률이 없는(결정적) draft는 source 이름을 onehot-<이름>으로 지어 one-hot으로 측정한다.
                   예) --external sharegpt__dflash-qwen3-8b__T1.0=/path/dflash.pt
temperature
- T > 0 : 생성·후보 sampling을 T로 하고, logits를 1/T배 해서 저장한다(커널은 T=1 logits를 받는다).
- T = 0 : greedy. 후보 = draft argmax(모델) 또는 PLD, 검증 = target argmax 일치 (greedy_verify).

측정 (bench.percall과 같은 방법: CUDA Graph replay, cold/warm L2, 세션 5회, paired bootstrap 배율)
- dense   : 단위 A(확률) FlashInfer, vLLM, Fused-Eager, Lazy, Split-Lazy / 단위 B(logits) Softmax+FlashInfer,
            Softmax+vLLM, Logits-Fused
- one-hot : 위와 같은 구성 + 우리 커널의 one-hot 경로(*_onehot). dense 경로에는 one-hot q를 만들어 넘긴다.
            FlashInfer도 one-hot q가 필요하고, vLLM은 원본 NO_DRAFT_PROBS 경로를 쓴다.
- greedy  : 단위 B(logits) vLLM greedy(argmax + Triton), 우리 greedy_verify
정확성: 측정 전에 모든 요청에서 FP64 reference(greedy는 torch.argmax 기준)와 token을 비교해 기록한다.

Usage:
  python -m bench.spec_workloads list
  python -m bench.spec_workloads dump    [--workloads a,b] [--shard i/n]
  python -m bench.spec_workloads measure --tag sw_v1_ [--workloads a,b] [--shard i/n]
  python -m bench.spec_workloads report  RTX3090 RTX4090 --tag sw_v1_     (GPU 이름으로 host 폴더를 자동으로 찾음)
  python -m bench.spec_workloads report  A6000=<host> PRO6000=<host> --tag sw_v1_   (host 직접 지정)
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import socket
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "spec_workloads"
RES = ROOT / "results" / "spec_workloads"
N_REQ, KMAX, PREFIX, MAX_PROMPT = 64, 8, 32, 384
BS, KS = [1, 4, 16, 64], [4, 8]

MODELS = {
    "qwen0.5b": "Qwen/Qwen2.5-0.5B", "qwen1.5b": "Qwen/Qwen2.5-1.5B", "qwen3b": "Qwen/Qwen2.5-3B",
    "qwen7b": "Qwen/Qwen2.5-7B", "smol135m": "HuggingFaceTB/SmolLM2-135M", "smol360m": "HuggingFaceTB/SmolLM2-360M",
    "smol1.7b": "HuggingFaceTB/SmolLM2-1.7B",
}
PAIRS = {  # draft-target 쌍 (같은 tokenizer)
    "qwen0.5b-1.5b": ("qwen0.5b", "qwen1.5b"), "qwen0.5b-7b": ("qwen0.5b", "qwen7b"),
    "qwen1.5b-7b": ("qwen1.5b", "qwen7b"), "smol135m-1.7b": ("smol135m", "smol1.7b"),
    "smol360m-1.7b": ("smol360m", "smol1.7b"),
}


@dataclass(frozen=True)
class Workload:
    dataset: str  # sharegpt | humaneval | gsm8k | external
    source: str   # model-<pair> | ngram-<target> | external
    temp: float

    @property
    def name(self) -> str:
        return f"{self.dataset}__{self.source}__T{self.temp:g}"

    @property
    def kind(self) -> str:
        """dense | onehot | greedy: 측정할 전략 구성과 정확성 기준을 정한다."""
        if self.temp == 0:
            return "greedy"
        return "onehot" if self.source.startswith(("ngram-", "onehot-")) else "dense"

    @classmethod
    def parse(cls, name: str) -> "Workload":
        ds, src, t = name.split("__")
        return cls(ds, src, float(t[1:]))


# 1단계 기본 workload. DFlash/EAGLE은 external로 추가한다(자체 추론 코드 필요).
DEFAULT = [
    Workload("sharegpt", "model-qwen0.5b-1.5b", 1.0),   # 기존 qwen_v1과 같은 설정 (연속성)
    Workload("sharegpt", "model-qwen0.5b-7b", 1.0),
    Workload("sharegpt", "model-qwen1.5b-7b", 1.0),
    Workload("sharegpt", "model-smol135m-1.7b", 1.0),   # 다른 vocab (V=49152)
    Workload("sharegpt", "model-qwen0.5b-1.5b", 0.6),   # 낮은 temperature
    Workload("sharegpt", "model-qwen0.5b-1.5b", 0.0),   # greedy
    Workload("sharegpt", "ngram-qwen1.5b", 1.0),        # prompt lookup, one-hot
    Workload("sharegpt", "ngram-qwen1.5b", 0.0),        # prompt lookup + greedy
    Workload("humaneval", "model-qwen0.5b-1.5b", 1.0),  # 코드
    Workload("humaneval", "ngram-qwen1.5b", 1.0),
    Workload("gsm8k", "model-qwen0.5b-1.5b", 1.0),      # 수학
    Workload("gsm8k", "ngram-qwen1.5b", 1.0),
]


# ----------------------------------------------------------------------------- datasets
def _hf_file(repo: str, filename: str) -> Path:
    """HF 캐시에 있으면 그것을, 없으면 내려받는다 (repo_type=dataset)."""
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset"))


def _parquet(path: Path) -> list[dict]:
    try:
        import pyarrow.parquet as pq
    except ImportError as ex:  # environment.yml에 포함. 예전 환경이면 설치 필요
        raise SystemExit("pyarrow가 필요합니다: pip install pyarrow") from ex
    return pq.read_table(path).to_pylist()


def prompts(dataset: str, n: int, seed: int = 0) -> list[str]:
    rng = random.Random(seed)
    if dataset == "sharegpt":
        convs = json.loads(_hf_file("Aeala/ShareGPT_Vicuna_unfiltered",
                                    "ShareGPT_V4.3_unfiltered_cleaned_split.json").read_text())
        rng.shuffle(convs)
        out = []
        for c in convs:
            turns = c.get("conversations") or []
            if turns and turns[0].get("from") == "human" and 32 <= len(turns[0]["value"].strip()) <= 4000:
                out.append(f"User: {turns[0]['value'].strip()}\n\nAssistant:")
            if len(out) == n:
                return out
        raise RuntimeError("not enough ShareGPT prompts")
    if dataset == "humaneval":  # 164문제. 코드 완성: prompt(시그니처 + docstring)를 그대로 이어 쓴다.
        rows = _parquet(_hf_file("openai_humaneval", "openai_humaneval/test-00000-of-00001.parquet"))
        rng.shuffle(rows)
        return [r["prompt"] for r in rows[:n]]
    if dataset == "gsm8k":
        rows = _parquet(_hf_file("openai/gsm8k", "main/test-00000-of-00001.parquet"))
        rng.shuffle(rows)
        return [f"Question: {r['question']}\nAnswer:" for r in rows[:n]]
    raise ValueError(dataset)


def fewshot_token_prompts(dataset: str, n: int, tok, L: int, seed: int = 0) -> tuple[list[list[int]], int]:
    """HumanEval·GSM8K는 문제 하나가 L(256) 토큰보다 짧으므로 few-shot 예시를 앞에 붙여 L 토큰 이상으로 만든 뒤
    마지막 L 토큰을 쓴다(대상 문제는 항상 끝에 온다).

    - gsm8k: test 문제(섞음) 앞에 train의 "Question/Answer"(풀이 포함) 예시를 붙인다. 대상 "Question: q\nAnswer:".
    - humaneval: 대상 문제 prompt 앞에 다른 문제의 prompt + 정답 코드를 붙인다. 164문제라 n > 164면 순환하고,
      순환 회차마다 다른 예시를 붙인다(마지막 L 토큰이 대상 문제만으로 채워지면 같은 prompt가 됨).
    반환: (토큰 id 목록 n개, 서로 다른 prompt 수)
    """
    rng = random.Random(seed)
    if dataset == "gsm8k":
        test = _parquet(_hf_file("openai/gsm8k", "main/test-00000-of-00001.parquet"))
        train = _parquet(_hf_file("openai/gsm8k", "main/train-00000-of-00001.parquet"))
        rng.shuffle(test)
        targets = [f"Question: {r['question']}\nAnswer:" for r in test]
        shots = [f"Question: {r['question']}\nAnswer: {r['answer']}\n\n" for r in train]
    elif dataset == "humaneval":
        rows = _parquet(_hf_file("openai_humaneval", "openai_humaneval/test-00000-of-00001.parquet"))
        rng.shuffle(rows)
        targets = [r["prompt"] for r in rows]
        shots = [r["prompt"] + r["canonical_solution"] + "\n\n" for r in rows]
    else:
        raise ValueError(dataset)
    out = []
    for i in range(n):
        t = targets[i % len(targets)]
        r = random.Random(seed * 1000003 + i)
        ctx = ""
        while len(tok(ctx + t).input_ids) < L:
            sh = shots[r.randrange(len(shots))]
            if sh.startswith(t):  # humaneval: 대상 문제 자신의 정답은 예시로 쓰지 않음
                continue
            ctx = sh + ctx
        out.append(tok(ctx + t).input_ids[-L:])
    return out, len({tuple(x) for x in out})


# ----------------------------------------------------------------------------- draft sources
def prompt_lookup(tokens: list[int], k: int, max_n: int = 3) -> tuple[list[int], bool]:
    """PLD: 마지막 n-gram(n=max_n..1)이 앞에서 가장 최근에 나온 곳 뒤의 token을 후보로 쓴다.

    후보가 k개보다 짧으면 후보를 문맥에 붙이고 다시 찾는다(연속 lookup). 한 번도 못 찾으면
    마지막 token을 반복한다(결정적 fallback). 반환: (후보 k개, 처음 lookup이 성공했는지).
    """
    ctx, out, matched = list(tokens), [], None
    while len(out) < k:
        cont = []
        for n in range(max_n, 0, -1):
            if len(ctx) <= n:
                continue
            pat = ctx[-n:]
            for s in range(len(ctx) - n - 1, -1, -1):
                if ctx[s:s + n] == pat:
                    cont = ctx[s + n:s + n + k - len(out)]
                    break
            if cont:
                break
        if matched is None:
            matched = bool(cont)
        if not cont:
            cont = [ctx[-1]] * (k - len(out))
        out += cont
        ctx += cont
    return out[:k], bool(matched)


def _load_model(name: str):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(MODELS[name], dtype=torch.bfloat16,
                                                attn_implementation="sdpa").cuda().eval()


@torch.inference_mode()
def dump(w: Workload):
    from transformers import AutoTokenizer
    kind, arg = w.source.split("-", 1)
    if kind == "model":
        dname, tname = PAIRS[arg]
    elif kind == "ngram":
        dname, tname = None, arg
    else:
        raise ValueError(f"dump이 지원하지 않는 source: {w.source} (external은 파일을 직접 만든다)")
    tok = AutoTokenizer.from_pretrained(MODELS[tname])
    target = _load_model(tname)
    draft = _load_model(dname) if dname else None
    V = target.config.vocab_size if draft is None else min(target.config.vocab_size, draft.config.vocab_size)
    assert len(tok) <= V, (len(tok), V)
    greedy, T = w.temp == 0, w.temp

    def scale(logit):  # 저장·sampling에 쓰는 logits (T=1로 정규화)
        return logit.float() if greedy else logit.float() / T

    cand = torch.empty(N_REQ, KMAX, dtype=torch.long)
    d_all = torch.empty(N_REQ, KMAX, V, dtype=torch.bfloat16) if (draft is not None and not greedy) else None
    t_all = torch.empty(N_REQ, KMAX + 1, V, dtype=torch.bfloat16)
    ctx_len, matched, dropped = [], [], []
    t0 = time.time()
    for i, text in enumerate(prompts(w.dataset, N_REQ)):
        ids = tok(text, return_tensors="pt").input_ids[:, -MAX_PROMPT:].cuda()
        torch.manual_seed(i)
        gen = dict(do_sample=False) if greedy else dict(do_sample=True, temperature=T, top_k=0, top_p=1.0)
        seq = target.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=PREFIX, min_new_tokens=PREFIX,
                              pad_token_id=tok.eos_token_id, **gen)
        L = seq.shape[1]
        g = torch.Generator(device="cuda").manual_seed(10_000 + i)
        if draft is not None:
            for k in range(KMAX):
                logit = scale(draft(seq).logits[0, -1][:V])
                if d_all is not None:
                    d_all[i, k] = logit.bfloat16().cpu()
                nxt = logit.argmax()[None] if greedy else torch.multinomial(torch.softmax(logit, -1), 1, generator=g)
                cand[i, k] = nxt.item()
                seq = torch.cat([seq, nxt.view(1, 1)], dim=1)
        else:
            c, ok = prompt_lookup(seq[0].tolist(), KMAX)
            cand[i] = torch.tensor(c)
            matched.append(ok)
            seq = torch.cat([seq, cand[i].view(1, -1).cuda()], dim=1)
        tl = target(seq).logits[0, L - 1:L + KMAX].float()
        dropped.append(1.0 - torch.softmax(tl, -1)[:, :V].sum(-1).min().item())
        t_all[i] = scale(tl[:, :V]).bfloat16().cpu()
        ctx_len.append(L)
        if i % 16 == 0:
            print(f"{w.name} req {i}/{N_REQ} ctx={L} {time.time() - t0:.0f}s", flush=True)
    DATA.mkdir(parents=True, exist_ok=True)
    blob = {"cand": cand, "t": t_all, "temperature": T}
    if d_all is not None:
        blob["d"] = d_all
    torch.save(blob, DATA / f"{w.name}.pt")
    meta = {"workload": w.name, "kind": w.kind, "dataset": w.dataset, "source": w.source, "temperature": T,
            "draft": MODELS.get(dname) if dname else None, "target": MODELS[tname], "V": V, "n_req": N_REQ,
            "kmax": KMAX, "prefix": PREFIX, "max_prompt": MAX_PROMPT, "ctx_len": ctx_len,
            "ngram_first_lookup_hit": (sum(matched) / len(matched)) if matched else None,
            "target_mass_dropped_max": max(dropped), "logits_dtype": "bfloat16", "logits_scaled_by_1_over_T": not greedy,
            "host": socket.gethostname(), "gpu": torch.cuda.get_device_name(0)}
    RES.mkdir(parents=True, exist_ok=True)
    (RES / f"dump_{w.name}.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {DATA / f'{w.name}.pt'} ({time.time() - t0:.0f}s)", flush=True)
    del draft, target
    torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- measure
def load(w: Workload, K: int, external: dict[str, str]):
    path = Path(external[w.name]) if w.name in external else DATA / f"{w.name}.pt"
    z = torch.load(path)
    cand = z["cand"][:, :K].contiguous().cuda()
    t = z["t"][:, :K + 1].contiguous().cuda()
    d = z["d"][:, :K].contiguous().cuda() if z.get("d") is not None else None
    return cand, d, t


def correctness(kind: str, cand, d, t) -> dict:
    """요청 전체 × uniform 16세트로 우리 커널과 기준의 불일치 요청 수."""
    from bench.graphable import onehot_q
    from specsamp import kernels
    from specsamp.inputs import make_uniforms
    from specsamp.reference import reference_chain_sampling
    B, K = cand.shape
    V = t.shape[-1]
    bad = defaultdict(int)
    if kind == "greedy":
        am = t.argmax(-1)
        acc = (cand == am[:, :K]).long().cumprod(-1).sum(-1)
        ref = torch.full((B, K + 1), -1, dtype=torch.long, device=t.device)
        for b in range(B):
            j = acc[b].item()
            ref[b, :j] = cand[b, :j]
            ref[b, j] = am[b, j]
        out, n = kernels.greedy_verify(cand, t)
        bad["greedy"] = ((out != ref).any(-1) | (n.long() != acc)).sum().item()
        return {f"mismatch_{k}": v for k, v in bad.items()} | {"checked_requests": B}
    pf, pd = torch.softmax(t.float(), -1), torch.softmax(t.double(), -1)
    if kind == "onehot":
        qf, qd = onehot_q(cand, V), onehot_q(cand, V, torch.float64)
    else:
        qf, qd = torch.softmax(d.float(), -1), torch.softmax(d.double(), -1)
    for s in range(16):
        ua, us = make_uniforms(B, K, seed=100 + s)
        ua, us = ua.float(), us.float()
        ref_p = reference_chain_sampling(cand, qf, pf, ua.double(), us.double())
        ref_l = reference_chain_sampling(cand, qd, pd, ua.double(), us.double())
        mism = lambda o, n, r: ((o != r.out_tokens).any(-1) | (n.long() != r.accepted_len)).sum().item()  # noqa: E731
        for name, fn in (("s1", kernels.s1_eager), ("s2", kernels.s2_lazy), ("s3", kernels.s3_multiblock)):
            bad[name] += mism(*fn(cand, qf, pf, ua, us), ref_p)
        if kind == "onehot":
            for name, fn in (("s1_onehot", kernels.s1_eager_onehot), ("s2_onehot", kernels.s2_lazy_onehot),
                             ("s3_onehot", kernels.s3_multiblock_onehot)):
                bad[name] += mism(*fn(cand, pf, ua, us), ref_p)
            bad["s4_onehot"] += mism(*kernels.s4_logits_onehot(cand, t, ua, us), ref_l)
        else:
            bad["s4"] += mism(*kernels.s4_logits(cand, d, t, ua, us), ref_l)
    return {f"mismatch_{k}": v for k, v in bad.items()} | {"checked_requests": 16 * B}


def stats(kind: str, cand, d, t) -> dict:
    """수락 길이, 보정 token 위치, entropy 등 (bench.qwen_logits.input_stats). greedy는 argmax 일치 기준."""
    from bench.graphable import onehot_q
    from bench.qwen_logits import input_stats
    K = cand.shape[1]
    p = torch.softmax(t.float(), -1)
    if kind == "greedy":
        acc = (cand == t.argmax(-1)[:, :K]).long().cumprod(-1).sum(-1).double()
        return {"mean_accept": acc.mean().item(), "all_accept": (acc == K).double().mean().item(),
                "reject_at0": (acc == 0).double().mean().item(), "p_top1": p.amax(-1).mean().item()}
    q = onehot_q(cand, t.shape[-1]) if kind == "onehot" else torch.softmax(d.float(), -1)
    return input_stats(cand, q, p)


def measure_all(tag: str, workloads: list[Workload], external: dict[str, str], shard: str | None = None):
    import bench.stages as st
    from bench.graphable import FIXED, FIXED_GREEDY, FIXED_ONEHOT
    from bench.percall import N_SEEDS, measure
    from bench.qwen_logits import WarmTimer, graphs_over_subsets, subset_args, subsets
    from specsamp import kernels

    kernels.ext()
    host = socket.gethostname().split(".")[0]
    out_dir = RES / host
    out_dir.mkdir(parents=True, exist_ok=True)
    if shard:  # 같은 host에 shard 두 개가 와도 결과 파일이 겹치지 않게 한다
        i, n = map(int, shard.split("/"))
        tag = f"{tag}shard{i}of{n}_"
    timer = WarmTimer()
    lines, rows = [], []

    def accept(fn, args, B):
        n = []
        for k, idx in enumerate(subsets(args[0].shape[0], B, N_SEEDS)):
            idx = idx.to(args[0].device)
            n.append(fn(*(a.index_select(0, idx) for a in args), k)[1].float())
        n = torch.cat(n)
        return n.mean().item(), (n == args[0].shape[1]).float().mean().item()

    for w in workloads:
        for K in KS:
            cand, d, t = load(w, K, external)
            V = t.shape[-1]
            rows.append({"host": host, "workload": w.name, "kind": w.kind, "K": K, "V": V,
                         **stats(w.kind, cand, d, t), **correctness(w.kind, cand, d, t)})
            print(json.dumps(rows[-1]), flush=True)
            if w.kind == "greedy":
                units = [("B", FIXED_GREEDY["B"], (cand, t), "vllm_greedy",
                          lambda c, tt, s: kernels.greedy_verify(c, tt))]
            else:
                fx = FIXED_ONEHOT if w.kind == "onehot" else FIXED
                p = torch.softmax(t.float(), -1)
                a_args = (cand, p) if w.kind == "onehot" else (cand, torch.softmax(d.float(), -1), p)
                b_args = (cand, t) if w.kind == "onehot" else (cand, d, t)
                a_acc = ((lambda c, pp, s: kernels.s2_lazy_onehot(c, pp, seed=1000 + s)) if w.kind == "onehot"
                         else (lambda c, q, pp, s: kernels.s2_lazy(c, q, pp, seed=1000 + s)))
                b_acc = ((lambda c, tt, s: kernels.s4_logits_onehot(c, tt, seed=1000 + s)) if w.kind == "onehot"
                         else (lambda c, dd, tt, s: kernels.s4_logits(c, dd, tt, seed=1000 + s)))
                units = [("A", fx["A"], a_args, "flashinfer", a_acc),
                         ("B", fx["B"], b_args, "softmax+flashinfer", b_acc)]
            for B in BS:
                cond = {"workload": w.name, "kind": w.kind, "B": B, "K": K, "V": V}
                for unit, strats, args, base, acc_fn in units:
                    subs = subset_args(args, B)
                    strat = {n: graphs_over_subsets(prep, subs) for n, prep in strats.items()}
                    lines += measure(timer, cond, strat, base, out_dir, tag + "compare", unit, accept(acc_fn, args, B))
                    del strat, subs
                    torch.cuda.empty_cache()
            del cand, d, t
            torch.cuda.empty_cache()
    st.write_csv(out_dir / f"{tag}compare_summary.csv", lines)
    st.write_csv(out_dir / f"{tag}input_stats.csv", rows)
    print(f"wrote {out_dir}", flush=True)


# ----------------------------------------------------------------------------- report
OURS = {"dense": [("A", "s2"), ("A", "s3"), ("B", "s4")],
        "onehot": [("A", "s2"), ("A", "s2_onehot"), ("A", "s3"), ("A", "s3_onehot"), ("B", "s4"), ("B", "s4_onehot")],
        "greedy": [("B", "greedy")]}


def _summaries(gpu: str, host: str | None, tag: str) -> list[Path]:
    """GPU 하나의 compare_summary 파일들. host를 주면 그 폴더만, 아니면 모든 host 폴더에서
    {tag}compare.jsonl의 gpu 이름이 GPU 이름(공백·대소문자 무시)을 포함하는 것을 고른다(shard 포함)."""
    pattern = f"{tag}compare_summary.csv", f"{tag}shard*_compare_summary.csv"
    dirs = [RES / host] if host else sorted(d for d in RES.iterdir() if d.is_dir())
    key = gpu.replace(" ", "").lower()
    found = []
    for d in dirs:
        for pat in pattern:
            for path in sorted(d.glob(pat)):
                if not host:
                    meta = path.with_name(path.name.replace("compare_summary.csv", "compare.jsonl"))
                    name = json.loads(meta.open().readline())["gpu"] if meta.exists() else ""
                    if key not in name.replace(" ", "").lower():
                        continue
                found.append(path)
    return found


def report(hosts: dict[str, str | None], tag: str):
    """hosts: {GPU 이름: host 또는 None(자동)}. 워크로드별 기준 대비 배율(K=8) 표를 출력하고 CSV로 쓴다."""
    import bench.stages as st
    from specsamp.names import label
    out = []
    for gpu, host in hosts.items():
        paths = _summaries(gpu, host, tag)
        if not paths:
            print(f"{gpu}: {tag}*compare_summary.csv 없음 (host={host or '자동'})")
            continue
        print(f"{gpu}: " + ", ".join(str(p.relative_to(RES)) for p in paths))
        data = [r for path in paths for r in csv.DictReader(path.open())]
        for r in data:
            if int(r["K"]) != 8:
                continue
            ours = {s for _, s in OURS[r["kind"]]}
            if r["strategy"] in ours:
                out.append({"gpu": gpu, "workload": r["workload"], "kind": r["kind"], "B": int(r["B"]), "l2": r["l2"],
                            "unit": r["unit"], "strategy": label(r["strategy"]), "base": label(r["base"].split(":")[1]),
                            "us": float(r["median_ms"]) * 1e3, "speedup": float(r["speedup"]),
                            "ci_low": float(r["ci_low"]), "ci_high": float(r["ci_high"])})
    for r in sorted(out, key=lambda r: (r["gpu"], r["workload"], r["l2"], r["strategy"], r["B"])):
        if r["l2"] == "cold":
            print(f"{r['gpu']:8s} {r['workload']:40s} B={r['B']:<3d} {r['strategy']:24s} {r['us']:9.1f} us "
                  f"x{r['speedup']:.2f} vs {r['base']}")
    if out:
        st.write_csv(RES / f"{tag}report.csv", out)
        print(f"wrote {RES / f'{tag}report.csv'}")


# ----------------------------------------------------------------------------- main
def select(names: str | None, shard: str | None) -> list[Workload]:
    ws = [Workload.parse(n) for n in names.split(",")] if names else list(DEFAULT)
    if shard:
        i, n = map(int, shard.split("/"))
        ws = ws[i::n]
    return ws


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["list", "dump", "measure", "report"])
    ap.add_argument("hosts", nargs="*", help="report: GPU 이름(host 자동) 또는 GPU=host")
    ap.add_argument("--workloads", default=None, help="쉼표로 구분한 workload 이름 (기본: DEFAULT 전체)")
    ap.add_argument("--shard", default=None, help="'i/n': workload 목록을 n개로 나눈 i번째")
    ap.add_argument("--external", action="append", default=[], help="name=path (external workload 입력 파일)")
    ap.add_argument("--tag", default="sw_v1_")
    a = ap.parse_args()
    ws = select(a.workloads, a.shard)
    external = dict(x.split("=", 1) for x in a.external)
    if a.mode == "list":
        for w in ws:
            print(f"{w.name:45s} {w.kind}")
    elif a.mode == "dump":
        for w in ws:
            if (DATA / f"{w.name}.pt").exists():
                print(f"skip {w.name} (이미 있음)")
                continue
            dump(w)
    elif a.mode == "measure":
        measure_all(a.tag, ws + [Workload.parse(n) for n in external if Workload.parse(n) not in ws], external,
                    a.shard)
    else:
        report({x.split("=", 1)[0]: (x.split("=", 1)[1] if "=" in x else None) for x in a.hosts}, a.tag)


if __name__ == "__main__":
    main()
