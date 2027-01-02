"""SM100, SM103 and SM12x prefill attention over a global layer's NVFP4 KV pool: the BF16-KV attention plan's NVFP4 mode.

``helion._testing.nvfp4_pool_attention.nvfp4_pool_prefill_attention`` is the segmented BF16-KV pool attention source
(``bf16_kv_attention``) over a global layer's flat history, line for line, with each K and V tile decoded from
the pool's packed NVFP4 rows (``nvfp4_pool_proof.decoded_tile``: E2M1 codes times their block's E4M3 scale, rounded to
BF16).  ``bf16_kv_attention`` proves it beside the BF16 and q4_gs32_zpf16 sources and plans it as the BF16-KV
plan with ``kv_format`` ``KV_FORMAT_NVFP4``, whose launch copies the packed rows and decodes each block into the BF16
tiles its compute reads (``bf16_kv_attention_runtime``, ``nvfp4_pool.decode_chunk``): the values ExecuTorch's
``triton::kv_scratch`` decodes, bit for bit, so the output is the BF16-KV plan's over the decoded pool.  As for the q4
mode, the launch takes the codes views only, Helion's generated host code checks the scales views against them in every
call (``helion.runtime.cute.q4_kv_views.checked_nvfp4_kv_views``), and a binding traced at concrete storage offsets is
bound again at symbolic ones (``q4_kv_attention.check_q4_views_follow_their_storage``).

``plan_nvfp4_pool_attention`` is that plan for a kernel the NVFP4 proof took; a caller (ExecuTorch's attention
swap) probes for this module and name to know that Helion serves NVFP4 storage.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .bf16_kv_attention import KV_FORMAT_NVFP4
from .bf16_kv_attention import NVFP4_POOL_CAPABILITIES
from .bf16_kv_attention import plan_bf16_kv_attention

PLAN_CAPABILITIES = NVFP4_POOL_CAPABILITIES

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..device_ir import GraphInfo
    from .bf16_kv_attention import Bf16KvAttentionPlan


def plan_nvfp4_pool_attention(
    graphs: Sequence[GraphInfo],
) -> Bf16KvAttentionPlan | None:
    """The BF16-KV plan of a proved ``nvfp4_pool_prefill_attention`` (``KV_FORMAT_NVFP4``), or None."""
    plan = plan_bf16_kv_attention(graphs)
    if plan is None or plan.match.kv_format != KV_FORMAT_NVFP4:
        return None
    return plan


__all__ = [
    "KV_FORMAT_NVFP4",
    "PLAN_CAPABILITIES",
    "plan_nvfp4_pool_attention",
]
