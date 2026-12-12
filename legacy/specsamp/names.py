"""실험(구현 단계)의 키워드 이름. 그림, 표, 보고서에서는 이 이름을 쓴다.

결과 파일(csv/jsonl)의 strategy 값과 커널 함수명은 기존 id(s1–s4)를 그대로 둔다.
이미 기록한 결과와 호환을 유지하기 위해서이며, 표시할 때만 label()로 바꾼다.

| id | 키워드        | 핵심 기법                                                            |
|----|---------------|----------------------------------------------------------------------|
| s0 | Baseline      | 기존 구현: FlashInfer, vLLM (logits 입력이면 PyTorch softmax를 앞에 붙임) |
| s1 | Fused-Eager   | 한 커널, (요청, 위치)마다 block 1개. 모든 위치의 보정 분포를 미리 계산      |
| s2 | Lazy          | 요청마다 block 1개. 첫 거부 위치를 찾은 뒤 그 행 하나만 읽음               |
| s3 | Split-Lazy    | Lazy + 거부 행 하나를 G개 block이 나눠 읽음 (last-block 병합)             |
| s4 | Logits-Fused  | logits에서 바로: online softmax(LSE)를 G개 구간으로 나눠 계산, 확률 텐서 없음 |

- `<id>_onehot` (예: s2_onehot → "Lazy (one-hot)"): draft가 결정적(n-gram, prompt lookup)일 때 q 텐서 없이 동작하는 경로
- greedy → "Greedy-Verify": temperature 0 검증(행별 argmax를 G개 구간으로 나눠 계산)
"""
from __future__ import annotations

KEYWORDS = {
    "s0": "Baseline",
    "s1": "Fused-Eager",
    "s2": "Lazy",
    "s3": "Split-Lazy",
    "s4": "Logits-Fused",
}

BASELINES = {
    "flashinfer": "FlashInfer",
    "vllm": "vLLM",
    "vllm_greedy": "vLLM greedy",
    "greedy": "Greedy-Verify",
    "softmax+flashinfer": "Softmax + FlashInfer",
    "softmax+vllm": "Softmax + vLLM",
    "reference": "FP64 reference",
}


def label(strategy: str) -> str:
    """'s3', 's3/b256/G32', 'cold:s2' 같은 결과 strategy 값을 키워드 이름으로 바꾼다."""
    prefix = ""
    if ":" in strategy:
        prefix, strategy = strategy.split(":", 1)
        prefix += ":"
    head, _, rest = strategy.partition("/")
    onehot = head.endswith("_onehot")
    head = head.removesuffix("_onehot")
    name = (KEYWORDS.get(head) or BASELINES.get(head) or head) + (" (one-hot)" if onehot else "")
    return prefix + name + (f"/{rest}" if rest else "")
