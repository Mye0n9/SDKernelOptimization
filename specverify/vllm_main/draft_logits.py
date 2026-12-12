# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# vLLM vllm/v1/worker/gpu/spec_decode/draft_logits.py 발췌 (draft_logits_row, replicated DraftLogitsCache만).
import torch

from .triton_utils import tl, triton


@triton.jit
def draft_logits_row(req_state_idx, row_mapping_ptr):
    """Row of a request in this rank's draft logits cache, or -1 if no row.

    `row_mapping_ptr` is None for a replicated cache, which is indexed by request
    state. Otherwise it is `DraftLogitsCache.row_mapping`.
    """
    row = req_state_idx
    if row_mapping_ptr is not None:
        row = tl.load(
            row_mapping_ptr + req_state_idx, mask=req_state_idx >= 0, other=-1
        )
    return row.to(tl.int64)



class DraftLogitsCache:
    """replicated cache: values[req_state_idx, step, V_draft], row_mapping=None."""

    def __init__(self, values: torch.Tensor):
        self.row_mapping = None
        self.values = values
