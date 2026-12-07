"""Kernels and render helpers for the generated tcgen05 epilogue tests.

Every kernel is a batched BF16 GEMM followed by an epilogue.  ``reference``
is written in the index idiom the thread-local planner has always accepted
(rank-3 tiles, index tensors).  ``dist_fresh`` and ``dist_caller`` are the
Dist-MoE W13 epilogue in its ordinary source form (a unit leading tile used
as a scalar, a rank-2 accumulator), with a kernel-allocated and a
caller-owned destination; their constexpr arguments each select one
construct, so a test names the construct it checks.  ``dist_value`` and
``gate_rows`` are the same epilogue as two kernels, ``torch_epilogue`` is it
in torch.  The remaining kernels are programs the planner declines, or the
same rules on other programs.
"""

from __future__ import annotations

import contextlib
import re
from typing import TYPE_CHECKING
from typing import Annotated
from typing import NamedTuple

import torch

from .. import _compat
from .. import runtime
from .._compiler.cute import target_facts
from .._compiler.cute import thread_budget
from .._compiler.cute.target_facts import B200
from .._compiler.cute.target_facts import GB300
from .._compiler.cute.tcgen05 import search_plan
from . import cpu_render_target
from . import default_cute_mma_support
import helion
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Generator

ALPHA, LIMIT = 1.702, 7.0
FRAGMENT_LOOP = "for tcgen05_epi_position"


def gate(x: torch.Tensor, y: torch.Tensor, activation: str) -> torch.Tensor:
    """The gated product of the paired halves, in float32."""
    if activation == "swiglu":
        sig = 1.0 / (1.0 + torch.exp(-x))
        return (x * sig) * y
    if activation == "clamped":
        x = torch.where(x < LIMIT, x, LIMIT)
        lo = torch.where(y > -LIMIT, y, -LIMIT)
        y = torch.where(lo < LIMIT, lo, LIMIT) + 1.0
        sig = 1.0 / (1.0 + torch.exp(-(ALPHA * x)))
        return (x * sig) * y
    if activation == "situ":
        tg = torch.tanh(x / 4.0)
        sig = 0.5 + tg / (1.0 + tg * tg)
        return ((4.0 * tg) * sig) * (25.0 * torch.tanh(y / 25.0))
    if activation == "tanh_log1p":
        return torch.tanh(x) * torch.log1p(y.abs())
    raise ValueError(activation)


@helion.kernel(backend="cute", static_shapes=True, fast_math=False)
def reference(
    a: torch.Tensor,
    w: torch.Tensor,
    row_scale: torch.Tensor,
    post: torch.Tensor,
    activation: Annotated[str, hl.constexpr],
) -> torch.Tensor:
    e_, m, k = a.shape
    n = w.shape[2]
    out = torch.empty([e_, m, n // 2], dtype=a.dtype, device=a.device)
    for bi, mi, ni in hl.tile([e_, m, n], block_size=[1, None, None]):
        acc = hl.zeros([bi, mi, ni], dtype=torch.float32)
        for ki in hl.tile(k):
            acc = torch.baddbmm(acc, a[bi, mi, ki], w[bi, ki, ni])
        value = (
            (acc * row_scale[bi.index[:, None, None], mi.index[None, :, None]])
            * post[bi.index[:, None, None]]
        ).to(torch.bfloat16)
        panels = value.reshape(
            bi.block_size, mi.block_size, ni.block_size // 16, 2, 8
        ).permute(0, 1, 2, 4, 3)
        x, y = hl.split(panels)
        x = x.reshape(bi.block_size, mi.block_size, ni.block_size // 2).float()
        y = y.reshape(bi.block_size, mi.block_size, ni.block_size // 2).float()
        result = gate(x, y, activation).to(torch.bfloat16)
        gate_col = hl.split(ni.index.view(ni.block_size // 16, 2, 8).permute(0, 2, 1))[
            0
        ].reshape(ni.block_size // 2)
        cols = gate_col // 16 * 8 + gate_col % 16
        out[bi.index[:, None, None], mi.index[None, :, None], cols[None, None, :]] = (
            result
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, fast_math=False)
def dist_fresh(
    a: torch.Tensor,
    w: torch.Tensor,
    row_scale: torch.Tensor,
    post: torch.Tensor,
    edges: torch.Tensor,
    value: Annotated[str, hl.constexpr],
    activation: Annotated[str, hl.constexpr],
    columns: Annotated[str, hl.constexpr],
    mask: Annotated[str, hl.constexpr],
    group: Annotated[int, hl.constexpr],
) -> torch.Tensor:
    out = torch.empty(
        [a.shape[0], a.shape[1], w.shape[2] // 2], dtype=a.dtype, device=a.device
    )
    for batch, m, n in hl.tile(
        (a.shape[0], a.shape[1], w.shape[2]), block_size=(1, None, None)
    ):
        e = batch.begin
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.shape[2]):
            acc = torch.addmm(acc, a[e, m, k], w[e, k, n])
        if value == "scaled":
            v = ((acc * row_scale[e, m].unsqueeze(1)) * post[e]).to(torch.bfloat16)
        elif value == "rounded":
            v = acc.to(torch.bfloat16)
        elif value == "overrun":
            v = (acc * post[e + 1]).to(torch.bfloat16)
        else:
            v = acc
        panels = v.reshape(m.block_size, n.block_size // (2 * group), 2, group).permute(
            0, 1, 3, 2
        )
        x, y = hl.split(panels)
        x = x.reshape(m.block_size, n.block_size // 2).float()
        y = y.reshape(m.block_size, n.block_size // 2).float()
        result = gate(x, y, activation).to(torch.bfloat16)
        if columns == "index":
            gate_col = hl.split(
                n.index.view(n.block_size // (2 * group), 2, group).permute(0, 2, 1)
            )[0].reshape(n.block_size // 2)
            cols = gate_col // (2 * group) * group + gate_col % (2 * group)
        elif columns == "shifted":
            cols = n.begin // 2 + 1 + hl.arange(n.block_size // 2)
        elif columns == "wrapped":
            # Over the integers ``lane`` is the destination column; in Int32
            # its product wraps.
            lane = hl.arange(n.block_size // 2, dtype=torch.int32)
            lane = ((lane + 1_000_000_000) * 3) // 3 - 1_000_000_000
            cols = n.begin // 2 + lane % (n.block_size // 2)
        elif columns == "zero_remainder":
            # A remainder by a tile's begin, which is 0 in the first tile.
            lane = hl.arange(n.block_size // 2, dtype=torch.int32)
            cols = n.begin // 2 + lane % (n.begin // 2)
        elif columns == "wide":
            # The same arithmetic in Int64, where the product does not wrap.
            lane = hl.arange(n.block_size // 2, dtype=torch.int64)
            lane = ((lane + 1_000_000_000) * 3) // 3 - 1_000_000_000
            cols = n.begin // 2 + lane % (n.block_size // 2)
        elif columns == "narrow":
            # Over the integers ``third`` is 42 and ``lane`` the destination
            # column; an int8 holds 128 as -128, and its third is -43.
            third = hl.arange(128, 129, dtype=torch.int8) // 3
            lane = hl.arange(n.block_size // 2, dtype=torch.int32) + third - 42
            cols = n.begin // 2 + lane % (n.block_size // 2)
        elif columns == "modulus":
            # Over the integers ``seven`` is 7; an int8 holds 129 as -127,
            # and 7 % -127 is -120.
            seven = hl.arange(7, 8, dtype=torch.int8) % 129
            lane = hl.arange(n.block_size // 2, dtype=torch.int32) + seven - 7
            cols = n.begin // 2 + lane % (n.block_size // 2)
        elif columns == "quotient":
            # Over the integers ``zero`` is 0; in int8 7 // -127 is -1.
            zero = hl.arange(7, 8, dtype=torch.int8) // 129
            lane = hl.arange(n.block_size // 2, dtype=torch.int32) + zero
            cols = n.begin // 2 + lane % (n.block_size // 2)
        elif columns == "fitting":
            # The same arithmetic with a divisor an int8 holds.
            seven = hl.arange(7, 8, dtype=torch.int8) % 100
            lane = hl.arange(n.block_size // 2, dtype=torch.int32) + seven - 7
            cols = n.begin // 2 + lane % (n.block_size // 2)
        elif columns == "modulus_0d":
            # The divisor as a tensor without dims: type promotion takes it
            # for a scalar, so the remainder is int8 and holds 129 as -127.
            divisor = hl.arange(129, 130, dtype=torch.int64).reshape(())
            seven = hl.arange(7, 8, dtype=torch.int8) % divisor
            lane = hl.arange(n.block_size // 2, dtype=torch.int32) + seven - 7
            cols = n.begin // 2 + lane % (n.block_size // 2)
        elif columns == "quotient_0d":
            divisor = hl.arange(129, 130, dtype=torch.int64).reshape(())
            zero = hl.arange(7, 8, dtype=torch.int8) // divisor
            lane = hl.arange(n.block_size // 2, dtype=torch.int32) + zero
            cols = n.begin // 2 + lane % (n.block_size // 2)
        elif columns == "modulus_1d":
            # A divisor of one element has a dim: the remainder is int64,
            # where 7 % 129 is 7.
            divisor = hl.arange(129, 130, dtype=torch.int64)
            seven = hl.arange(7, 8, dtype=torch.int8) % divisor
            lane = hl.arange(n.block_size // 2, dtype=torch.int32) + seven - 7
            cols = n.begin // 2 + lane % (n.block_size // 2)
        elif columns == "quotient_1d":
            divisor = hl.arange(129, 130, dtype=torch.int64)
            zero = hl.arange(7, 8, dtype=torch.int8) // divisor
            lane = hl.arange(n.block_size // 2, dtype=torch.int32) + zero
            cols = n.begin // 2 + lane % (n.block_size // 2)
        elif columns == "fitting_0d":
            # A divisor without dims that an int8 holds.
            divisor = hl.arange(100, 101, dtype=torch.int64).reshape(())
            seven = hl.arange(7, 8, dtype=torch.int8) % divisor
            lane = hl.arange(n.block_size // 2, dtype=torch.int32) + seven - 7
            cols = n.begin // 2 + lane % (n.block_size // 2)
        elif columns == "widened_square":
            # An int32 square under an int64 remainder: the operation widens
            # it, which changes no value, and its remainder by 1 is 0.
            lane = hl.arange(n.block_size // 2, dtype=torch.int32)
            one = hl.arange(1, 2, dtype=torch.int64)
            cols = n.begin // 2 + lane + (lane * lane) % one
        else:
            cols = n.begin // 2 + hl.arange(n.block_size // 2)
        if mask == "live":
            live = edges[e + 1] - edges[e]
            hl.store(out, [e, m, cols], result, extra_mask=(m.index < live)[:, None])
        else:
            hl.store(out, [e, m, cols], result)
    return out


@helion.kernel(backend="cute", static_shapes=True, fast_math=False)
def dist_caller(
    a: torch.Tensor,
    w: torch.Tensor,
    row_scale: torch.Tensor,
    post: torch.Tensor,
    edges: torch.Tensor,
    out: torch.Tensor,
    value: Annotated[str, hl.constexpr],
    activation: Annotated[str, hl.constexpr],
    mask: Annotated[str, hl.constexpr],
) -> torch.Tensor:
    for batch, m, n in hl.tile(
        (a.shape[0], a.shape[1], w.shape[2]), block_size=(1, None, None)
    ):
        e = batch.begin
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.shape[2]):
            acc = torch.addmm(acc, a[e, m, k], w[e, k, n])
        if value == "scaled":
            v = ((acc * row_scale[e, m].unsqueeze(1)) * post[e]).to(torch.bfloat16)
        else:
            v = acc.to(torch.bfloat16)
        panels = v.reshape(m.block_size, n.block_size // 16, 2, 8).permute(0, 1, 3, 2)
        x, y = hl.split(panels)
        x = x.reshape(m.block_size, n.block_size // 2).float()
        y = y.reshape(m.block_size, n.block_size // 2).float()
        result = gate(x, y, activation).to(torch.bfloat16)
        cols = n.begin // 2 + hl.arange(n.block_size // 2)
        if mask == "live":
            live = edges[e + 1] - edges[e]
            hl.store(out, [e, m, cols], result, extra_mask=(m.index < live)[:, None])
        elif mask == "window":
            first = edges[e]
            last = edges[e + 1]
            hl.store(
                out,
                [e, m, cols],
                result,
                extra_mask=((m.index >= first) & (m.index < last))[:, None],
            )
        elif mask == "overrun":
            live = edges[e + 2] - edges[e]
            hl.store(out, [e, m, cols], result, extra_mask=(m.index < live)[:, None])
        elif mask == "squared":
            # Arithmetic on the row number, in the dtype of ``tile.index``.
            row = m.index
            rows = (row * row < edges[e + 1])[:, None]
            hl.store(out, [e, m, cols], result, extra_mask=rows)
        elif mask == "leading":
            live = edges[e + 1] - edges[e]
            rows = (m.index < live)[None, :, None]
            hl.store(out, [e, m, cols], result, extra_mask=rows)
        elif mask == "far_arange":
            # Row numbers counted from 2**31, in int64.
            far = hl.arange(
                m.begin + 2**31, m.begin + 2**31 + m.block_size, dtype=torch.int64
            )
            live = edges[e + 1] - edges[e] + 2**31
            hl.store(out, [e, m, cols], result, extra_mask=(far < live)[:, None])
        elif mask == "far_operand":
            far = hl.arange(m.block_size, dtype=torch.int64) + (m.begin + 2**31)
            live = edges[e + 1] - edges[e] + 2**31
            hl.store(out, [e, m, cols], result, extra_mask=(far < live)[:, None])
        elif mask == "far_load":
            # An index inside ``edges`` computed through 2**31.
            live = edges[((e * 2**31) % (2**31 + 1)) % 4]
            hl.store(out, [e, m, cols], result, extra_mask=(m.index < live)[:, None])
        elif mask == "zero_divisor":
            # A quotient by tile begins, which are 0 in the first tile.
            far = hl.arange(m.block_size) + (n.begin + 64) // (m.begin + e)
            live = edges[e + 1] - edges[e]
            hl.store(out, [e, m, cols], result, extra_mask=(far < live)[:, None])
        elif mask == "element":
            hl.store(out, [e, m, cols], result, extra_mask=result > 0)
        elif mask == "columns":
            reach = m.index[:, None] + cols[None, :]
            hl.store(out, [e, m, cols], result, extra_mask=reach < edges[e + 1])
        elif mask == "twice":
            hl.store(out, [e, m, cols], result)
            hl.store(out, [e, m, cols], result)
        else:
            hl.store(out, [e, m, cols], result)
    return out


@helion.kernel(backend="cute", static_shapes=True, fast_math=False)
def dist_value(
    a: torch.Tensor, w: torch.Tensor, row_scale: torch.Tensor, post: torch.Tensor
) -> torch.Tensor:
    """The contraction of ``dist_fresh`` and ``dist_caller`` storing its scaled
    and rounded value at full width, in their source forms: no view moves
    elements between threads, so the generic lowering compiles it."""
    out = torch.empty(
        [a.shape[0], a.shape[1], w.shape[2]], dtype=a.dtype, device=a.device
    )
    for batch, m, n in hl.tile(
        (a.shape[0], a.shape[1], w.shape[2]), block_size=(1, None, None)
    ):
        e = batch.begin
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.shape[2]):
            acc = torch.addmm(acc, a[e, m, k], w[e, k, n])
        out[e, m, n] = ((acc * row_scale[e, m].unsqueeze(1)) * post[e]).to(
            torch.bfloat16
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, fast_math=False)
def index_value(
    a: torch.Tensor, w: torch.Tensor, row_scale: torch.Tensor, post: torch.Tensor
) -> torch.Tensor:
    """The contraction of ``reference`` storing its scaled and rounded value
    at full width, in the index idiom: the first kernel of the two-kernel
    form, whose second is ``gate_rows``."""
    e_, m, k = a.shape
    n = w.shape[2]
    out = torch.empty([e_, m, n], dtype=a.dtype, device=a.device)
    for bi, mi, ni in hl.tile([e_, m, n], block_size=[1, None, None]):
        acc = hl.zeros([bi, mi, ni], dtype=torch.float32)
        for ki in hl.tile(k):
            acc = torch.baddbmm(acc, a[bi, mi, ki], w[bi, ki, ni])
        out[bi, mi, ni] = (
            (acc * row_scale[bi.index[:, None, None], mi.index[None, :, None]])
            * post[bi.index[:, None, None]]
        ).to(torch.bfloat16)
    return out


@helion.kernel(backend="cute", static_shapes=True, fast_math=False)
def gate_rows(
    value: torch.Tensor, out: torch.Tensor, activation: Annotated[str, hl.constexpr]
) -> torch.Tensor:
    """The pairing and activation of the epilogue as a kernel of its own: the
    interleaved groups of eight columns of [R, N] rows into [R, N // 2]."""
    r, f = out.shape
    for tr, tf in hl.tile([r, f]):
        col = tf.index
        gate_col = col // 8 * 16 + col % 8
        x = value[tr, gate_col].float()
        y = value[tr, gate_col + 8].float()
        out[tr, tf] = gate(x, y, activation).to(torch.bfloat16)
    return out


def torch_epilogue(
    a: torch.Tensor,
    w: torch.Tensor,
    row_scale: torch.Tensor,
    post: torch.Tensor,
    activation: str,
    value: str = "scaled",
) -> torch.Tensor:
    """The epilogue of ``dist_fresh`` in torch: [E, M, N // 2] BF16 from the
    FP32 product, scaled and rounded as ``value`` says."""
    product = torch.bmm(a.float(), w.float())
    if value == "scaled":
        product = (product * row_scale[:, :, None]) * post[:, None, None]
    if value != "raw":
        product = product.to(torch.bfloat16).float()
    panels = product.reshape(*product.shape[:2], -1, 2, 8)
    x, y = (half.reshape(*product.shape[:2], -1) for half in panels.unbind(3))
    return gate(x, y, activation).to(torch.bfloat16)


@helion.kernel(backend="cute", static_shapes=True, fast_math=False)
def window_reduce(a: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """The gate normalized by the peak of each 32-column window."""
    out = torch.empty(
        [a.shape[0], a.shape[1], w.shape[2] // 2], dtype=a.dtype, device=a.device
    )
    for batch, m, n in hl.tile(
        (a.shape[0], a.shape[1], w.shape[2]), block_size=(1, None, None)
    ):
        e = batch.begin
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.shape[2]):
            acc = torch.addmm(acc, a[e, m, k], w[e, k, n])
        v = acc.to(torch.bfloat16)
        panels = v.reshape(m.block_size, n.block_size // 16, 2, 8).permute(0, 1, 3, 2)
        x, y = hl.split(panels)
        x = x.reshape(m.block_size, n.block_size // 2).float()
        y = y.reshape(m.block_size, n.block_size // 2).float()
        h = gate(x, y, "swiglu")
        peak = h.reshape(m.block_size, n.block_size // 64, 32).abs().amax(dim=2)
        result = (
            (h.reshape(m.block_size, n.block_size // 64, 32) / peak[:, :, None])
            .reshape(m.block_size, n.block_size // 2)
            .to(torch.bfloat16)
        )
        cols = n.begin // 2 + hl.arange(n.block_size // 2)
        hl.store(out, [e, m, cols], result)
    return out


@helion.kernel(backend="cute", static_shapes=True, fast_math=False)
def masked_same_shape(
    a: torch.Tensor, w: torch.Tensor, edges: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """A row-masked activation at full width: no compaction."""
    for batch, m, n in hl.tile(
        (a.shape[0], a.shape[1], w.shape[2]), block_size=(1, None, None)
    ):
        e = batch.begin
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.shape[2]):
            acc = torch.addmm(acc, a[e, m, k], w[e, k, n])
        v = acc.to(torch.bfloat16).float()
        result = (v * torch.sigmoid(v)).to(torch.bfloat16)
        live = edges[e + 1] - edges[e]
        hl.store(out, [e, m, n], result, extra_mask=(m.index < live)[:, None])
    return out


@helion.kernel(backend="cute", static_shapes=True, fast_math=False)
def quarter(a: torch.Tensor, w: torch.Tensor, stripes: torch.Tensor) -> torch.Tensor:
    """Four adjacent columns into one, scaled by ``stripes[2 * e + 1]``.

    Not the Dist form: another compaction ratio, another side-load index.
    """
    out = torch.empty(
        [a.shape[0], a.shape[1], w.shape[2] // 4], dtype=a.dtype, device=a.device
    )
    for batch, m, n in hl.tile(
        (a.shape[0], a.shape[1], w.shape[2]), block_size=(1, None, None)
    ):
        e = batch.begin
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.shape[2]):
            acc = torch.addmm(acc, a[e, m, k], w[e, k, n])
        groups = (acc * stripes[2 * e + 1]).reshape(
            m.block_size, n.block_size // 4, 2, 2
        )
        left, right = hl.split(groups)
        x0, x2 = hl.split(left)
        x1, x3 = hl.split(right)
        result = (x0 + 2.0 * x1 - 3.0 * x2 + 4.0 * x3).to(torch.bfloat16)
        cols = n.begin // 4 + hl.arange(n.block_size // 4)
        hl.store(out, [e, m, cols], result)
    return out


@helion.kernel(backend="cute", static_shapes=True, fast_math=False)
def arange_address(
    a: torch.Tensor, w: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    """The gate scaled by ``table[row, output column]`` through a flat address
    built from ``tile.begin`` and ``hl.arange``: index arithmetic the
    epilogue evaluates per element, not only proves."""
    width = w.shape[2] // 2
    out = torch.empty([a.shape[0], a.shape[1], width], dtype=a.dtype, device=a.device)
    for batch, m, n in hl.tile(
        (a.shape[0], a.shape[1], w.shape[2]), block_size=(1, None, None)
    ):
        e = batch.begin
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.shape[2]):
            acc = torch.addmm(acc, a[e, m, k], w[e, k, n])
        v = acc.to(torch.bfloat16)
        panels = v.reshape(m.block_size, n.block_size // 16, 2, 8).permute(0, 1, 3, 2)
        x, y = hl.split(panels)
        x = x.reshape(m.block_size, n.block_size // 2).float()
        y = y.reshape(m.block_size, n.block_size // 2).float()
        cols = n.begin // 2 + hl.arange(n.block_size // 2)
        address = m.index[:, None] * width + cols[None, :]
        result = (gate(x, y, "swiglu") * table[address]).to(torch.bfloat16)
        hl.store(out, [e, m, cols], result)
    return out


@helion.kernel(backend="cute", static_shapes=True, fast_math=False)
def column_pairs(
    a: torch.Tensor, w: torch.Tensor, column_scale: torch.Tensor
) -> torch.Tensor:
    """The difference of two adjacent columns, each scaled by
    ``column_scale[source column]``: destination column ``c`` loads the
    elements ``2 * c`` and ``2 * c + 1``, a product of the lane coordinate.
    The pairs are split off a view of the tile's columns in fours."""
    out = torch.empty(
        [a.shape[0], a.shape[1], w.shape[2] // 2], dtype=a.dtype, device=a.device
    )
    for batch, m, n in hl.tile(
        (a.shape[0], a.shape[1], w.shape[2]), block_size=(1, None, None)
    ):
        e = batch.begin
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.shape[2]):
            acc = torch.addmm(acc, a[e, m, k], w[e, k, n])
        v = (acc * column_scale[n][None, :]).to(torch.bfloat16)
        x, y = hl.split(v.reshape(m.block_size, n.block_size // 4, 2, 2))
        x = x.reshape(m.block_size, n.block_size // 2)
        y = y.reshape(m.block_size, n.block_size // 2)
        result = (x.float() - y.float()).to(torch.bfloat16)
        cols = n.begin // 2 + hl.arange(n.block_size // 2)
        hl.store(out, [e, m, cols], result)
    return out


@helion.kernel(backend="cute", static_shapes=True, fast_math=False)
def wrapped_scale(
    a: torch.Tensor,
    w: torch.Tensor,
    post: torch.Tensor,
    step: Annotated[int, hl.constexpr],
) -> torch.Tensor:
    """The gate of the product scaled by ``post[(e + step * m.begin) % 3]``:
    a tile-uniform remainder whose dividend is negative when ``step`` is."""
    out = torch.empty(
        [a.shape[0], a.shape[1], w.shape[2] // 2], dtype=a.dtype, device=a.device
    )
    for batch, m, n in hl.tile(
        (a.shape[0], a.shape[1], w.shape[2]), block_size=(1, None, None)
    ):
        e = batch.begin
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.shape[2]):
            acc = torch.addmm(acc, a[e, m, k], w[e, k, n])
        v = (acc * post[(e + step * m.begin) % 3]).to(torch.bfloat16)
        panels = v.reshape(m.block_size, n.block_size // 16, 2, 8).permute(0, 1, 3, 2)
        x, y = hl.split(panels)
        x = x.reshape(m.block_size, n.block_size // 2).float()
        y = y.reshape(m.block_size, n.block_size // 2).float()
        cols = n.begin // 2 + hl.arange(n.block_size // 2)
        hl.store(out, [e, m, cols], gate(x, y, "swiglu").to(torch.bfloat16))
    return out


class Operands(NamedTuple):
    """CPU operands of the kernels above (uninitialized: tests only render)."""

    a: torch.Tensor  # [E, M, K] bf16
    w: torch.Tensor  # [E, K, N] bf16
    row_scale: torch.Tensor  # [E, M] f32
    post: torch.Tensor  # [E] f32
    edges: torch.Tensor  # [E + 1] i64
    out: torch.Tensor  # [E, M, N // 2] bf16
    stripes: torch.Tensor  # [2 * E] f32


def operands(experts: int = 4, rows: int = 128, k: int = 256, n: int = 512) -> Operands:
    bf16 = torch.bfloat16
    return Operands(
        torch.empty([experts, rows, k], dtype=bf16),
        torch.empty([experts, k, n], dtype=bf16),
        torch.empty([experts, rows], dtype=torch.float32),
        torch.empty([experts], dtype=torch.float32),
        torch.empty([experts + 1], dtype=torch.int64),
        torch.empty([experts, rows, n // 2], dtype=bf16),
        torch.empty([2 * experts], dtype=torch.float32),
    )


def dense_config(block_n: int = 128, **overrides: object) -> helion.Config:
    """A persistent one-CTA tcgen05 tile of 128 rows; the TMA store by default."""
    settings: dict[str, object] = {
        "block_sizes": [128, block_n, 64],
        "loop_orders": [[0, 1, 2]],
        "num_warps": 8,
        "pid_type": "persistent_interleaved",
        "tcgen05_cluster_m": 1,
        "tcgen05_ab_stages": 4,
        "tcgen05_acc_stages": 2,
        "tcgen05_c_stages": 2,
        "tcgen05_num_epi_warps": 4,
    }
    settings.update(overrides)
    return helion.Config(**settings)  # type: ignore[arg-type]


@contextlib.contextmanager
def gb300_render_target(*, forbid_native: bool = True) -> Generator[None, None, None]:
    """Bind and render on CPU for a GB300 (sm_103a, 152 SMs).

    The model gives the device's shared-memory capacity; the tcgen05 budget
    is the one the planners derive from it (the capacity less the AB
    reserve), as on the device."""
    with cpu_render_target(
        GB300,
        matmul_num_sm=152,
        mma_support=default_cute_mma_support(),
        fake_device_sm_count=152,
        reduction_smem_budget_bytes=232448,
        forbid_native=forbid_native,
    ):
        yield


@contextlib.contextmanager
def b200_render_target(*, forbid_native: bool = True) -> Generator[None, None, None]:
    """Bind and render on CPU for a B200 (sm_100a, 148 SMs).

    Every fact ``gb300_render_target`` sets is set here too, so that the
    target is a B200's inside a GB300 fixture as well: a fact left to the
    model stays what an outer target made it.  The tcgen05 budget is
    derived from the model's capacity, as there."""
    with cpu_render_target(
        B200,
        matmul_num_sm=148,
        mma_support=default_cute_mma_support(),
        fake_device_sm_count=148,
        reduction_smem_budget_bytes=232448,
        forbid_native=forbid_native,
    ):
        yield


def planner_target_facts() -> dict[str, object]:
    """The device facts the tcgen05 planners read, as the current target
    reports them (``patch_target_facts`` names the probes)."""
    device = torch.device("cuda")
    return {
        "capability": _compat.target_device_capability(),
        "num_sm": runtime.get_num_sm(device),
        "matmul_num_sm": search_plan._cuda_num_sms_or_zero(device),
        "smem_capacity_bytes": target_facts.per_cta_smem_capacity_bytes(device),
        "smem_budget_bytes": target_facts.per_cta_smem_budget_bytes(device),
        "reduction_smem_budget_bytes": thread_budget.shared_memory_budget_bytes(),
    }


def position_loops(code: str) -> list[list[str]]:
    """The statements of every position loop of a rendered fragment epilogue."""
    loops: list[list[str]] = []
    indent = -1
    for line in code.splitlines():
        depth = len(line) - len(line.lstrip())
        if FRAGMENT_LOOP in line:
            indent = depth
            loops.append([])
        elif indent >= 0 and line.strip():
            if depth > indent:
                loops[-1].append(line.strip())
            else:
                indent = -1
    return loops


def pointwise_statements(loop: list[str]) -> list[str]:
    """A loop's ``v_<k> = ...`` statements with epilogue names made anonymous."""
    return [
        re.sub(r"tcgen05_epi_\w+", "_", statement)
        for statement in loop
        if re.match(r"v_\d+ = ", statement)
    ]


def accumulator_reads(loop: list[str]) -> list[str]:
    """The accumulator register expressions a position loop reads, in order."""
    return [
        statement.split(" = ", 1)[1]
        for statement in loop
        if statement.startswith("tcgen05_epi_acc")
    ]


def row_mask_statements(code: str) -> list[list[str]]:
    """The statements of every evaluation of a store's row predicate, up to
    the one that binds it (``tcgen05_epi_row_mask...``)."""
    lines = code.splitlines()
    evaluations: list[list[str]] = []
    for end, line in enumerate(lines):
        if not re.match(r"\s*tcgen05_epi_row_mask\w* = ", line):
            continue
        depth = len(line) - len(line.lstrip())
        start = end
        while not re.match(r"\s*tcgen05_epi_coord\w* = ", lines[start]):
            start -= 1
            assert len(lines[start]) - len(lines[start].lstrip()) == depth
        evaluations.append([text.strip() for text in lines[start : end + 1]])
    return evaluations
