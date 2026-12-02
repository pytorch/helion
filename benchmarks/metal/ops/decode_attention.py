"""decode_attention: grouped-query attention of the newest query rows against
a KV cache, as an LLM decodes (one row) or verifies drafted tokens (a few).

q [1, HQ, T, D], k and v [1, HKV, L, D] fp16; query row t sits at position
L - T + t and attends to the keys at or before it (every key when T = 1).

- helion: flash decoding in two Python kernels: ``gqa_attention_partial``
  splits the keys into chunks (a fixed L / 256 of them, at most 64), each
  writing a normalized partial output and its log-sum-exp, and
  ``gqa_attention_combine`` merges them.
- mlx: ``mx.fast.scaled_dot_product_attention`` (its vector kernels for
  few query rows; ``mask="causal"`` for T > 1).
- torch_eager: ``F.scaled_dot_product_attention`` with ``enable_gqa`` and a
  boolean mask for T > 1; torch_compile compiles the same.

The reference runs in float64 on the host, a KV head at a time.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from ._llm_kernels import gqa_attention_combine
from ._llm_kernels import gqa_attention_partial

if TYPE_CHECKING:
    import mlx.core as mx

    from ..manifest import Case

MODE = "fwd"
HELION_KERNELS = (gqa_attention_partial, gqa_attention_combine)
KEYS_PER_CHUNK = 256
MAX_CHUNKS = 64


def inputs(case: Case, gen: torch.Generator) -> dict[str, torch.Tensor]:
    hq, hkv, t, keys, d = (case.params[key] for key in ("HQ", "HKV", "T", "L", "D"))
    rows = torch.arange(keys - t, keys)[:, None]
    return {
        "q": torch.randn(1, hq, t, d, generator=gen).to(torch.float16),
        "k": torch.randn(1, hkv, keys, d, generator=gen).to(torch.float16),
        "v": torch.randn(1, hkv, keys, d, generator=gen).to(torch.float16),
        # True = attend; [T, L].
        "mask": torch.arange(keys)[None, :] <= rows,
    }


def _scale(q: torch.Tensor) -> float:
    return q.shape[-1] ** -0.5


def reference(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    hq, hkv = q.shape[1], k.shape[1]
    group = hq // hkv
    out = torch.empty(q.shape, dtype=torch.float64)
    for g in range(hkv):
        kg, vg = k[0, g].double(), v[0, g].double()
        qg = q[0, g * group : (g + 1) * group].double()  # [group, T, D]
        s = (qg @ kg.T) * _scale(q)
        s = s.masked_fill(~mask[None], float("-inf"))
        out[0, g * group : (g + 1) * group] = torch.softmax(s, -1) @ vg
    return out


def eager(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    attn_mask = None if q.shape[2] == 1 else mask
    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=attn_mask, scale=_scale(q), enable_gqa=True
    )


def helion(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    _, hq, t, d = q.shape
    hkv, keys = k.shape[1], k.shape[2]
    # [HKV, group * T, D]: row j * T + t of a KV head is its query head j's
    # row t, so row r reads mask row r % T.
    qg = q.view(hkv, hq // hkv * t, d)
    chunks = max(1, min(MAX_CHUNKS, keys // KEYS_PER_CHUNK))
    o, lse = gqa_attention_partial(qg, k[0], v[0], mask, _scale(q), chunks)
    return gqa_attention_combine(o, lse, qg).view(q.shape)


def mlx(q: mx.array, k: mx.array, v: mx.array, mask: mx.array) -> mx.array:
    import mlx.core as mx

    return mx.fast.scaled_dot_product_attention(
        q,
        k,
        v,
        scale=q.shape[-1] ** -0.5,
        mask=None if q.shape[2] == 1 else "causal",
    )
