"""The proof of the Helion sources' one spelling of a q4_gs32_zpf16 tile's decode
(``helion._testing.q4_kv_attention.q4_gs32_zpf16_tile``, inlined by the tracer), so every q4-KV proof checks the same
expression: host analysis of the q4_gs32_zpf16 format (``q4_gs32_zpf16``, its layout and its device decode), apart from
that device module, which imports cutlass, since the plans' analysis runs without it.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from ...language import memory_ops
from ...language import view_ops
from .analysis.match_common import MatchFailure
from .fx_matcher import node_calling
from .fx_matcher import operand
from .fx_matcher import require_same
from .kv_attention_proof import CONVERT
from .kv_attention_proof import commuted
from .kv_attention_proof import expanded
from .kv_attention_proof import require_index

_aten = torch.ops.aten

# Elements per (scale, offset) group (``q4_gs32_zpf16.GROUP``).
GROUP = 32


class DecodedLoads(NamedTuple):
    """The loads of a proved tile decode (``decoded_tile``): its codes (uint8 ``[BN, D/2]``) and its groups' scales
    and offsets (fp16 ``[BN, D/32]``), for the caller to name and to check their common index."""

    codes: torch.fx.Node
    scales: torch.fx.Node
    offsets: torch.fx.Node


def _broadcast(value: object, block: object, head_dim: int, what: str) -> torch.fx.Node:
    """The load of ``value = load.to(torch.float32).unsqueeze(2).expand(BN, D // 32, 16).reshape(BN, D // 2)``: one
    value per 32 elements over the packed code bytes (16 bytes per group)."""
    view = node_calling(value, _aten.view.default, 2, f"{what}: their reshape")
    require_index(view.args[1], [block, head_dim // 2], f"{what}: their shape")
    fp32 = operand(
        expanded(
            view.args[0],
            [block, head_dim // GROUP, GROUP // 2],
            f"{what}: their expand",
        ),
        _aten.unsqueeze.default,
        f"{what}: their new axis",
        2,
    )
    return node_calling(
        operand(fp32, CONVERT, f"{what}: their fp32", torch.float32),
        memory_ops.load,
        4,
        f"{what}: their load",
    )


def decoded_tile(
    value: object, block: object, head_dim: int, what: str
) -> DecodedLoads:
    """The loads of ``value = q4_gs32_zpf16_tile(codes, scales, offsets, BN, D)``, op for op::

        c = codes.to(torch.int32)
        s = scales.to(torch.float32).unsqueeze(2).expand(BN, D // 32, 16).reshape(BN, D // 2)
        o = offsets.to(torch.float32).unsqueeze(2).expand(BN, D // 32, 16).reshape(BN, D // 2)
        lo = (((c & 15).to(torch.float32) + o) * s).to(torch.bfloat16)
        hi = (((c >> 4).to(torch.float32) + o) * s).to(torch.bfloat16)
        hl.join(lo, hi).reshape(BN, D)

    with ``codes``, ``scales`` and ``offsets`` loads (``block`` the KV loop's block size, ``head_dim`` D), allowing
    only the operand order of the sum and the product; else raises ``MatchFailure`` naming ``what``."""
    view = node_calling(value, _aten.view.default, 2, f"{what}: its reshape")
    require_index(view.args[1], [block, head_dim], f"{what}: its shape")
    low, high = node_calling(view.args[0], view_ops.join, 2, f"{what}: the join").args
    found = []
    last = MatchFailure(what)
    for half, target, constant in (
        (low, _aten.bitwise_and.Scalar, 15),
        (high, _aten.__rshift__.Scalar, 4),
    ):
        part = f"{what}: the {'low' if target is _aten.bitwise_and.Scalar else 'high'} nibbles"
        product = operand(half, CONVERT, f"{part}' bf16 rounding", torch.bfloat16)
        for total, scale in commuted(product, _aten.mul.Tensor, f"{part}' scaling"):
            try:
                for code, offset in commuted(
                    total, _aten.add.Tensor, f"{part}' offset"
                ):
                    try:
                        packed = operand(
                            operand(
                                code, CONVERT, f"{part}' fp32 codes", torch.float32
                            ),
                            target,
                            f"{part}' nibble",
                            constant,
                        )
                        found.append(
                            (
                                packed,
                                _broadcast(scale, block, head_dim, f"{part}' scales"),
                                _broadcast(offset, block, head_dim, f"{part}' offsets"),
                            )
                        )
                        break
                    except MatchFailure as error:
                        last = error
                        continue
                else:
                    raise last
                break
            except MatchFailure as error:
                last = error
                continue
        else:
            raise last
    (packed, scales, offsets), (packed_high, scales_high, offsets_high) = found
    require_same(packed_high, packed, what)
    require_same(scales_high, scales, what)
    require_same(offsets_high, offsets, what)
    codes = node_calling(
        operand(packed, CONVERT, what, torch.int32), memory_ops.load, 4, what
    )
    return DecodedLoads(codes, scales, offsets)
