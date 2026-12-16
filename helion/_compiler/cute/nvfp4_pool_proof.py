"""The proof of the Helion sources' one spelling of an NVFP4 pool tile's decode
(``helion._testing.nvfp4_pool_attention.nvfp4_tile``, inlined by the tracer), so every NVFP4-pool proof checks the
same expression: host analysis of the NVFP4 pool format, apart from the device decode, which imports cutlass, since
the plans' analysis runs without it.  ``e2m1_code`` is also the E2M1 decode of ``nvfp4_kv_attention``'s source (its
``_e2m1``, spelled as ``e2m1_value``).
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
from .fx_matcher import same_constant
from .kv_attention_proof import CONVERT
from .kv_attention_proof import commuted
from .kv_attention_proof import expanded
from .kv_attention_proof import require_index

_aten = torch.ops.aten

# Elements per E4M3 scale (``nvfp4_pool_attention.BLOCK``).
BLOCK = 16


class DecodedLoads(NamedTuple):
    """The loads of a proved tile decode (``decoded_tile``): its codes (uint8 ``[BN, D/2]``) and its blocks' scales
    (float8_e4m3fn ``[BN, D/16]``), for the caller to name and to check their common index."""

    codes: torch.fx.Node
    scales: torch.fx.Node


def e2m1_code(value: object, what: str) -> object:
    """``code`` of ``value = e2m1_value(code)`` (``helion._testing.nvfp4_pool_attention.e2m1_value``, the spelling of
    ``helion._testing.nvfp4_kv_attention._e2m1`` too, whose plan ``nvfp4_attention_sm120`` proves it with this
    matcher), op for op: the fp32 value of the E2M1 code in the low four bits of ``code``::

        magnitude = code & 7
        exponent = magnitude >> 1
        mantissa = (magnitude & 1).to(torch.float32)
        value = torch.where(
            exponent == 0,
            mantissa * 0.5,
            (1 << exponent).to(torch.float32) * 0.5 * (mantissa * 0.5 + 1.0),
        )
        torch.where((code & 8) != 0, -value, value)

    allowing only the operand order of the product of the normal branch."""
    sign_test, negative, positive = node_calling(value, _aten.where.self, 3, what).args
    # torch.where((code & 8) != 0, -value, value)
    code = operand(
        operand(sign_test, _aten.ne.Scalar, what, 0), _aten.bitwise_and.Scalar, what, 8
    )
    require_same(operand(negative, _aten.neg.default, what), positive, what)
    # value = torch.where(exponent == 0, mantissa * 0.5, (1 << exponent).to(f32) * 0.5 * (mantissa * 0.5 + 1.0))
    subnormal, small, normal = node_calling(positive, _aten.where.self, 3, what).args
    exponent = operand(subnormal, _aten.eq.Scalar, what, 0)
    # exponent = magnitude >> 1, magnitude = code & 7
    magnitude = operand(exponent, _aten.__rshift__.Scalar, what, 1)
    require_same(operand(magnitude, _aten.bitwise_and.Scalar, what, 7), code, what)
    # mantissa = (magnitude & 1).to(torch.float32)
    mantissa = operand(small, _aten.mul.Tensor, what, 0.5)
    bit = operand(mantissa, CONVERT, what, torch.float32)
    require_same(operand(bit, _aten.bitwise_and.Scalar, what, 1), magnitude, what)
    for power, fraction in commuted(normal, _aten.mul.Tensor, what):
        try:
            shifted = operand(
                operand(power, _aten.mul.Tensor, what, 0.5),
                CONVERT,
                what,
                torch.float32,
            )
            one, shift = node_calling(
                shifted, _aten.bitwise_left_shift.Scalar_Tensor, 2, what
            ).args
            if not same_constant(one, 1):
                raise MatchFailure(what)
            require_same(shift, exponent, what)
            half = operand(
                operand(fraction, _aten.add.Tensor, what, 1.0),
                _aten.mul.Tensor,
                what,
                0.5,
            )
            require_same(half, mantissa, what)
            return code
        except MatchFailure:
            continue
    raise MatchFailure(what)


def _broadcast(value: object, block: object, head_dim: int, what: str) -> torch.fx.Node:
    """The load of ``value = load.to(torch.float32).unsqueeze(2).expand(BN, D // 16, 8).reshape(BN, D // 2)``: one
    scale per 16 elements over the packed code bytes (8 bytes per scale)."""
    view = node_calling(value, _aten.view.default, 2, f"{what}: their reshape")
    require_index(view.args[1], [block, head_dim // 2], f"{what}: their shape")
    fp32 = operand(
        expanded(
            view.args[0],
            [block, head_dim // BLOCK, BLOCK // 2],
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
    """The loads of ``value = nvfp4_tile(codes, scales, BN, D)``, op for op::

        c = codes.to(torch.int32)
        s = scales.to(torch.float32).unsqueeze(2).expand(BN, D // 16, 8).reshape(BN, D // 2)
        lo = (e2m1_value(c & 15) * s).to(torch.bfloat16)
        hi = (e2m1_value(c >> 4) * s).to(torch.bfloat16)
        hl.join(lo, hi).reshape(BN, D)

    with ``codes`` and ``scales`` loads (``block`` the KV loop's block size, ``head_dim`` D) and ``e2m1_value`` as
    ``e2m1_code`` proves it, allowing only the operand order of the products; else raises ``MatchFailure`` naming
    ``what``."""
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
        for decoded, scale in commuted(product, _aten.mul.Tensor, f"{part}' scaling"):
            try:
                packed = operand(
                    e2m1_code(decoded, f"{part}' E2M1 decode"),
                    target,
                    f"{part}' nibble",
                    constant,
                )
                found.append(
                    (packed, _broadcast(scale, block, head_dim, f"{part}' scales"))
                )
                break
            except MatchFailure as error:
                last = error
                continue
        else:
            raise last
    (packed, scales), (packed_high, scales_high) = found
    require_same(packed_high, packed, what)
    require_same(scales_high, scales, what)
    codes = node_calling(
        operand(packed, CONVERT, what, torch.int32), memory_ops.load, 4, what
    )
    return DecodedLoads(codes, scales)
