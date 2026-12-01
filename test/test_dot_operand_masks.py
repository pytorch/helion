"""Which ``hl.dot`` matrices keep their mask past the K tile, rendered on CPU
under the lane's backend.

A matrix whose partner is 0 past the K tile can skip its own mask there only
if its padded lanes are finite, since 0 times inf is NaN
(``node_masking._finite_past_k``).  A load's 0 fill, through casts and views
that leave the K dim alone, is finite.  A value computed from that fill, or a
load broadcast along K, may not be, unless ``fast_math`` assumes infinities
away."""

from __future__ import annotations

import re

import pytest
import torch

import helion
from helion._testing import _get_backend
from helion._testing import cpu_render_target
from helion._testing import skipIfCute
from helion._testing import skipIfMetal
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl
from helion.language import _tracing_ops
from helion.language import matmul_ops

pytestmark = [
    pytest.mark.cpu_only,
    skipIfRefEagerMark("renders code, which ref mode does not generate"),
]


def _exp2_weights(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = y.size(1)
    out = torch.empty([m, n], device=x.device, dtype=torch.float32)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            weights = torch.exp2(x[tile_m, tile_k] + 20.0).to(y.dtype)
            acc = hl.dot(weights, y[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = acc
    return out


exp2_weights = helion.kernel(static_shapes=True)(_exp2_weights)
exp2_weights_fast_math = helion.kernel(static_shapes=True, fast_math=True)(
    _exp2_weights
)


@helion.kernel(static_shapes=True)
def cast_load(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = y.size(1)
    out = torch.empty([m, n], device=x.device, dtype=torch.float32)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_m, tile_k].to(y.dtype), y[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(static_shapes=True)
def broadcast_rows(x: torch.Tensor, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = y.size(1)
    out = torch.empty([m, n], device=x.device, dtype=torch.float32)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            rows = z[tile_k][None, :].expand_as(x[tile_m, tile_k])
            acc = hl.dot(rows, y[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(static_shapes=True)
def broadcast_columns(
    x: torch.Tensor, w: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    n = y.size(1)
    out = torch.empty([m, n], device=x.device, dtype=torch.float32)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            columns = w[tile_k].unsqueeze(0).expand_as(y[tile_k, tile_n].T).T
            acc = hl.dot(x[tile_m, tile_k], columns.to(x.dtype), acc=acc)
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(static_shapes=True)
def broadcast_along_k(
    x: torch.Tensor, z: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    n = y.size(1)
    out = torch.empty([m, n], device=x.device, dtype=torch.float32)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            rows = z[tile_m][:, None].expand_as(x[tile_m, tile_k])
            acc = hl.dot(rows, y[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(static_shapes=True)
def divided_by_a_rounded_difference(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = y.size(1)
    out = torch.empty([m, n], device=x.device, dtype=torch.float32)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            a = x[tile_m, tile_k]
            weights = (a + 1.0) / ((a + 1.0001).to(torch.float16).float() - 1.0)
            acc = hl.dot(weights.to(y.dtype), y[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(static_shapes=True)
def divided_by_a_rounded_fill(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = y.size(1)
    out = torch.empty([m, n], device=x.device, dtype=torch.float32)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            a = x[tile_m, tile_k]
            fill = hl.full([tile_m, 1], 1.0001, dtype=torch.float16)
            weights = (a + 1.0) / ((a + fill) - 1.0)
            acc = hl.dot(weights.to(y.dtype), y[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(static_shapes=True)
def shifted_e4m3_bytes(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = y.size(1)
    out = torch.empty([m, n], device=x.device, dtype=torch.float32)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=32):
            x_scale = hl.full([tile_m, 1], 127, dtype=torch.uint8)
            y_scale = hl.full([tile_n, 1], 127, dtype=torch.uint8)
            acc = hl.dot_scaled(
                x[tile_m, tile_k] + 127,
                x_scale,
                "e4m3",
                y[tile_k, tile_n],
                y_scale,
                "e4m3",
                acc=acc,
            )
        out[tile_m, tile_n] = acc
    return out


def _render(
    kernel: helion.Kernel, *args: torch.Tensor, block_sizes: list[int] | None = None
) -> tuple[list[bool], str]:
    """Whether each matrix of ``kernel``'s one ``hl.dot`` or ``hl.dot_scaled``
    is masked, and the code ``kernel`` renders with 16-wide tiles (K=40 ends
    in a partial tile), bound on CPU."""
    metal = {"metal_matmul": "scalar"} if _get_backend() == "metal" else {}
    with cpu_render_target():
        bound = cpu_bind(kernel, args)
        # The user's tiles come first; a backend may add tunable block sizes.
        sizes = block_sizes or [16, 16, 16]
        default = bound.config_spec.default_config().block_sizes
        sizes = [*sizes, *default[len(sizes) :]]
        code = bound.to_code(helion.Config(block_sizes=sizes, **metal))
    (dot,) = (
        node
        for info in bound.host_function.device_ir.graphs
        for node in info.graph.nodes
        if matmul_ops.dot_operand_indices(node) is not None
    )
    indices = matmul_ops.dot_operand_indices(dot)
    assert indices is not None
    masked = [
        isinstance(dot.args[i], torch.fx.Node)
        and dot.args[i].target is _tracing_ops._mask_to
        for i in indices
    ]
    return masked, code


def _selects(code: str) -> list[str]:
    """The masks' selects in ``code``: one ``_mask_to`` assignment each."""
    return re.findall(r"^\s*(_mask_to\w* = .*)$", code, re.MULTILINE)


def _inputs() -> tuple[torch.Tensor, torch.Tensor]:
    return torch.randn(32, 40), torch.randn(40, 32, dtype=torch.float16)


def test_dot_masks_weights_computed_from_a_padded_load():
    """``exp2(x + 20)`` of the padded lanes' 0 is inf in float16, so the
    weights keep their mask though ``y`` is 0 there."""
    masked, code = _render(exp2_weights, *_inputs())
    assert masked == [True, False]
    (select,) = _selects(code)
    assert re.search(r"\bmask_\d+\b", select), select


def test_fast_math_leaves_computed_weights_unmasked():
    masked, code = _render(exp2_weights_fast_math, *_inputs())
    assert masked == [False, False]
    assert _selects(code) == []


def test_dot_reads_a_cast_load_unmasked():
    x, y = _inputs()
    masked, code = _render(cast_load, x, y)
    assert masked == [False, False]
    assert _selects(code) == []


@skipIfMetal("Metal lowers no aten.expand")
def test_dot_masks_a_broadcast_load_only_along_k():
    """A load broadcast along M or N keeps its 0 fill past the K tile, through
    the subscript, ``unsqueeze``, ``expand``, transpose and cast; one
    broadcast along K holds a real value there, which may be inf."""
    x, y = _inputs()
    x = x.to(torch.float16)
    masked, code = _render(broadcast_rows, x, torch.randn(40, dtype=x.dtype), y)
    assert masked == [False, False]
    assert _selects(code) == []
    masked, code = _render(broadcast_columns, x, torch.randn(40), y)
    assert masked == [False, False]
    assert _selects(code) == []
    masked, code = _render(broadcast_along_k, x, torch.randn(32, dtype=x.dtype), y)
    assert masked == [True, False]
    (select,) = _selects(code)
    assert re.search(r"\bmask_\d+\b", select), select


@skipIfCute("CuTe materializes these weights into a buffer, which the dot loads")
def test_dot_masks_weights_divided_by_a_rounded_difference():
    """``1.0001`` rounds to 1 in float16, so the divisor is 0 and the weights
    inf past the K tile, which bounds widened by each node's rounding see,
    a broadcast float16 fill's included."""
    for kernel in (divided_by_a_rounded_difference, divided_by_a_rounded_fill):
        masked, code = _render(kernel, *_inputs())
        assert masked == [True, False]
        assert len(_selects(code)) == 1


@skipUnlessBackends(["triton"])
def test_dot_scaled_masks_fp8_bytes_computed_from_a_padded_load():
    """fp8 bytes held as ``uint8`` are finite past the K tile only as the
    fill's 0: ``0 + 127`` there is NaN in e4m3.  (CuTe's ``hl.dot_scaled``
    takes loaded operands only.)"""
    x = torch.zeros(32, 40, dtype=torch.uint8)
    y = torch.zeros(40, 32, dtype=torch.uint8)
    masked, code = _render(shifted_e4m3_bytes, x, y, block_sizes=[16, 16])
    assert masked == [True, False]
    assert len(_selects(code)) == 1
