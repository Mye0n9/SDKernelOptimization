"""검증 입력 dump: 실제 Qwen2.5 draft(0.5B)·target(1.5B) logits를 데이터셋마다 요청 64개씩 저장한다.

  python -m bench.dump                       # 3개 데이터셋 모두 (GPU 1장, 데이터셋당 수 분)
  python -m bench.dump --datasets sharegpt
  python -m bench.dump --pair 0.5b-7b        # target 7B (bf16 약 15 GB)

요청마다: prompt(마지막 384토큰) → target이 32토큰 생성(T=1) → draft가 후보 8개를 T=1로 샘플링 →
target이 후보를 한 번에 forward. 저장: data/spec_workloads/<dataset>__model-qwen<pair>__T1.pt
  {"cand": [64,8] int64, "d": [64,8,V] bf16, "t": [64,9,V] bf16, "temperature": 1.0}, V = 151936
메타데이터(문맥 길이, GPU 등)는 results/dumps/<이름>.json.
"""
from __future__ import annotations

import argparse
import json
import random
import socket
import time
from pathlib import Path

import torch

from bench.common import DATA, DATASETS, PAIRS, RES, workload
N_REQ, KMAX, PREFIX, MAX_PROMPT = 64, 8, 32, 384


# ----------------------------------------------------------------------------- datasets (HF Hub에서 내려받음)
def _hf_file(repo: str, filename: str) -> Path:
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset"))


def _parquet(path: Path) -> list[dict]:
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pylist()


def prompts(dataset: str, n: int, seed: int = 0) -> list[str]:
    """데이터셋에서 prompt n개 (seed로 섞은 순서)."""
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


def load_model(name: str):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()


@torch.inference_mode()
def dump(dataset: str, pair: str = "0.5b-1.5b"):
    from transformers import AutoTokenizer
    DRAFT, TARGET = PAIRS[pair]
    name = workload(dataset, pair)
    tok = AutoTokenizer.from_pretrained(TARGET)
    target, draft = load_model(TARGET), load_model(DRAFT)
    V = min(target.config.vocab_size, draft.config.vocab_size)
    cand = torch.empty(N_REQ, KMAX, dtype=torch.long)
    d_all = torch.empty(N_REQ, KMAX, V, dtype=torch.bfloat16)
    t_all = torch.empty(N_REQ, KMAX + 1, V, dtype=torch.bfloat16)
    ctx_len = []
    t0 = time.time()
    for i, text in enumerate(prompts(dataset, N_REQ)):
        ids = tok(text, return_tensors="pt").input_ids[:, -MAX_PROMPT:].cuda()
        torch.manual_seed(i)
        seq = target.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=PREFIX, min_new_tokens=PREFIX,
                              pad_token_id=tok.eos_token_id, do_sample=True, temperature=1.0, top_k=0, top_p=1.0)
        L = seq.shape[1]
        g = torch.Generator(device="cuda").manual_seed(10_000 + i)
        for k in range(KMAX):
            logit = draft(seq).logits[0, -1][:V].float()
            d_all[i, k] = logit.bfloat16().cpu()
            nxt = torch.multinomial(torch.softmax(logit, -1), 1, generator=g)
            cand[i, k] = nxt.item()
            seq = torch.cat([seq, nxt.view(1, 1)], dim=1)
        t_all[i] = target(seq).logits[0, L - 1:L + KMAX, :V].bfloat16().cpu()
        ctx_len.append(L)
        if i % 16 == 0:
            print(f"{name} req {i}/{N_REQ} ctx={L} {time.time() - t0:.0f}s", flush=True)
    DATA.mkdir(parents=True, exist_ok=True)
    torch.save({"cand": cand, "d": d_all, "t": t_all, "temperature": 1.0}, DATA / f"{name}.pt")
    meta = {"workload": name, "dataset": dataset, "draft": DRAFT, "target": TARGET, "V": V, "n_req": N_REQ,
            "kmax": KMAX, "prefix": PREFIX, "max_prompt": MAX_PROMPT, "ctx_len": ctx_len, "logits_dtype": "bfloat16",
            "host": socket.gethostname(), "gpu": torch.cuda.get_device_name(0)}
    (RES / "dumps").mkdir(parents=True, exist_ok=True)
    (RES / "dumps" / f"{name}.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {DATA / f'{name}.pt'} ({time.time() - t0:.0f}s)", flush=True)
    del target, draft
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    ap.add_argument("--pair", default="0.5b-1.5b", choices=list(PAIRS))
    a = ap.parse_args()
    for ds in a.datasets:
        dump(ds, a.pair)


if __name__ == "__main__":
    main()
