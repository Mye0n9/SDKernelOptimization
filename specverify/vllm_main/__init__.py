"""vLLM main의 확률적 rejection sampler(Model Runner V2) 발췌본.

출처: vllm-project/vllm @ b338d2085f78c39e0085b80daf79ba70f7021fc0 (2026-12-06, Apache-2.0)
  vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py (rejection_sample, 수정 없음)
  vllm/v1/worker/gpu/sample/gumbel.py, sample/watermark.py, spec_decode/fly.py,
  vllm/v1/watermarking/prfs/{philox,base}.py (수정 없음, import 경로만)
  vllm/v1/worker/gpu/spec_decode/draft_logits.py (draft_logits_row + replicated DraftLogitsCache만)
logits 기반: vocab block(8192)마다 max·Σexp → 수락 판정 → 거부 위치만 1024 block 단위 Gumbel 재샘플.
"""
