"""SM120 prefill attention over a global layer's q4_gs32_zpf16 KV pool: the BF16-KV attention plan's q4 mode.

``helion._testing.q4_kv_attention.q4_kv_prefill_attention`` is the segmented BF16-KV pool attention source
(``bf16_kv_attention_sm120``) over a global layer's flat history, line for line, with each K and V tile decoded from
the pool's packed q4_gs32_zpf16 rows (``q4_gs32_zpf16_proof.decoded_tile``).  ``bf16_kv_attention_sm120`` proves it beside
the BF16 source and plans it as the BF16-KV plan with ``kv_format`` ``KV_FORMAT_Q4_GS32_ZPF16``, whose launch copies the packed rows and decodes
each block into the BF16 tiles its compute reads (``sm120_bf16_kv_attention_runtime``'s ``Q4``): the values
ExecuTorch's ``triton::kv_scratch`` decodes, bit for bit, so the output is the BF16-KV plan's over the decoded pool.

``plan_q4_kv_attention_sm120`` is that plan for a kernel the q4 proof took; a caller (ExecuTorch's attention swap)
probes for this module and name to know that Helion serves q4_gs32_zpf16 storage.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .bf16_kv_attention_sm120 import KV_FORMAT_Q4_GS32_ZPF16
from .bf16_kv_attention_sm120 import plan_bf16_kv_attention_sm120

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..device_ir import GraphInfo
    from .bf16_kv_attention_sm120 import Bf16KvAttentionPlan


def plan_q4_kv_attention_sm120(
    graphs: Sequence[GraphInfo],
) -> Bf16KvAttentionPlan | None:
    """The BF16-KV plan of a proved ``q4_kv_prefill_attention`` (``KV_FORMAT_Q4_GS32_ZPF16``), or None."""
    plan = plan_bf16_kv_attention_sm120(graphs)
    if plan is None or plan.match.kv_format != KV_FORMAT_Q4_GS32_ZPF16:
        return None
    return plan


__all__ = ["KV_FORMAT_Q4_GS32_ZPF16", "plan_q4_kv_attention_sm120"]
