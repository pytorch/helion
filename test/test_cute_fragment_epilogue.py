from __future__ import annotations

import ast
import itertools
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.cute.fragment_epilogue import _has_fresh_output_allocation
from helion._compiler.cute.mma_support import get_cute_mma_support
from helion._compiler.host_function import HostFunction
from helion._testing import DEVICE
from helion._testing import cute_epilogue
import helion.language as hl
from helion.language import _tracing_ops

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("out = torch.empty((128, 64))\nreturn out", True),
        ("out = torch.empty((128, 64), out=None)\nreturn out", True),
        ("out = torch.empty((128, 64), out=x)\nreturn out", False),
        ("out = torch.empty((128, 64), out=destination)\nreturn out", False),
        ("out = torch.empty((128, 64), **options)\nreturn out", False),
        ("out = torch.empty_like(x, **options)\nreturn out", False),
        ("out = torch.empty_like(x)\nreturn out.reshape(-1)", True),
        (
            "out = torch.empty_like(x)\nfor i in hl.tile(64):\n    out[i] = x[i]\nreturn out",
            True,
        ),
        ("return out", False),
        ("out = x\nreturn out", False),
        ("out = x.reshape(128, 64)\nreturn out", False),
        ("if flag:\n    out = torch.empty_like(x)\nreturn out", False),
        (
            "out = torch.empty_like(x)\nif flag:\n    out = x\nreturn out",
            False,
        ),
        (
            "out = torch.empty_like(x)\nif flag:\n    scale = out.reshape(-1)\nreturn out",
            False,
        ),
        (
            "out = torch.empty_like(x)\nfor i in range(1):\n    scale = out\nreturn out",
            False,
        ),
    ],
)
def test_fresh_output_allocation_proof(body: str, expected: bool) -> None:
    graph = torch.fx.Graph()
    output = graph.call_function(_tracing_ops._host_tensor, ("out",))
    with patch.object(
        HostFunction,
        "current",
        return_value=SimpleNamespace(body=ast.parse(body).body),
    ):
        assert _has_fresh_output_allocation(output) is expected


@helion.kernel(backend="cute", static_shapes=True)
def _indexed_scale_matmul(
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    scale: torch.Tensor,
    residual: torch.Tensor,
    column_scale: torch.Tensor,
    offsets: torch.Tensor | None,
) -> torch.Tensor:
    batches, m, k = lhs.shape
    n = rhs.shape[2]
    groups = column_scale.numel()
    out = torch.empty_like(residual)
    for bi, mi, ni in hl.tile([batches, m, n], block_size=[1, None, None]):
        acc = hl.zeros([bi, mi, ni], dtype=torch.float32)
        for ki in hl.tile(k):
            acc = torch.baddbmm(acc, lhs[bi, mi, ki], rhs[bi, ki, ni])
        group = ni.index // (n // groups)
        if offsets is not None:
            group = offsets[ni]
        address = (
            bi.index[:, None, None] * m + mi.index[None, :, None]
        ) * groups + group[None, None, :]
        weight = torch.exp(scale[address])
        out[bi, mi, ni] = (
            acc * weight
            + residual[bi, mi, ni].float() * column_scale[group][None, None, :].float()
        ).to(residual.dtype)
    return out


@pytest.mark.skipif(
    not get_cute_mma_support().tcgen05_f16bf16,
    reason="tcgen05 F16/BF16 MMA is unavailable",
)
@pytest.mark.parametrize("n", [64, 128])
def test_fragment_epilogue_computed_broadcast_loads(n: int) -> None:
    # The flattened scale address combines all three tile axes, while the
    # column scale broadcasts a computed index into a smaller source extent.
    generator = torch.Generator(device=DEVICE).manual_seed(42)
    batches, m, k, groups = 2, 256, 64, 8

    def random(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        return (
            torch.randn(shape, device=DEVICE, dtype=dtype, generator=generator) * 0.125
        )

    lhs = random((batches, m, k), torch.bfloat16)
    rhs = random((batches, k, n), torch.bfloat16)
    scale = random((batches * m * groups,), torch.float32)
    residual = random((batches, m, n), torch.bfloat16)
    column_scale = random((groups,), torch.bfloat16)
    args = (lhs, rhs, scale, residual, column_scale, None)
    before = tuple(value.clone() for value in args[:-1])
    _indexed_scale_matmul.reset()
    bound = _indexed_scale_matmul.bind(args)
    assert bound.config_spec.tcgen05.search_enabled
    config = helion.Config(block_sizes=[128, 64, 64], pid_type="flat")
    code = bound.to_code(config)
    assert "cute.gemm(" in code
    fn = bound.compile_config(config)
    actual = fn(*args)
    group = torch.arange(n, device=DEVICE) // (n // groups)
    expected = (
        torch.bmm(lhs.double(), rhs.double())
        * torch.exp(scale.double().reshape(batches, m, groups)[:, :, group])
        + residual.double() * column_scale.double()[group]
    ).to(torch.bfloat16)
    torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.01)
    torch.testing.assert_close(actual, fn(*args), atol=0, rtol=0)
    for value, previous in zip(args[:-1], before, strict=True):
        torch.testing.assert_close(value, previous, atol=0, rtol=0)


@pytest.mark.skipif(
    not get_cute_mma_support().tcgen05_f16bf16,
    reason="tcgen05 F16/BF16 MMA is unavailable",
)
def test_fragment_epilogue_rejects_data_dependent_loads() -> None:
    args = (
        torch.empty((2, 128, 64), device=DEVICE, dtype=torch.bfloat16),
        torch.empty((2, 64, 64), device=DEVICE, dtype=torch.bfloat16),
        torch.empty((2 * 128 * 8,), device=DEVICE),
        torch.empty((2, 128, 64), device=DEVICE, dtype=torch.bfloat16),
        torch.empty((8,), device=DEVICE, dtype=torch.bfloat16),
        torch.zeros((64,), device=DEVICE, dtype=torch.int32),
    )
    _indexed_scale_matmul.reset()
    bound = _indexed_scale_matmul.bind(args)
    assert not bound.config_spec.tcgen05.search_enabled


@pytest.mark.skipif(
    not get_cute_mma_support().tcgen05_f16bf16,
    reason="tcgen05 F16/BF16 MMA is unavailable",
)
@pytest.mark.parametrize("reassign", [False, True])
def test_fragment_epilogue_rejects_computed_output_alias(reassign: bool) -> None:
    @helion.kernel(backend="cute", static_shapes=True)
    def with_output(
        lhs: torch.Tensor,
        rhs: torch.Tensor,
        scale: torch.Tensor,
        out: torch.Tensor,
        reassign: hl.constexpr,
    ) -> torch.Tensor:
        batches, m, k = lhs.shape
        n = rhs.shape[2]
        original = out
        if reassign:
            out = torch.empty_like(out)
            if original is not None:
                out = original
        for bi, mi, ni in hl.tile([batches, m, n], block_size=[1, None, None]):
            acc = hl.zeros([bi, mi, ni], dtype=torch.float32)
            for ki in hl.tile(k):
                acc = torch.baddbmm(acc, lhs[bi, mi, ki], rhs[bi, ki, ni])
            address = (bi.index[:, None, None] * m + mi.index[None, :, None]) * n + (
                ni.index[None, None, :] + 1
            ) % n
            out[bi, mi, ni] = (acc * torch.exp(scale[address])).to(out.dtype)
        return out

    output = torch.empty((2, 128, 64), device=DEVICE, dtype=torch.bfloat16)
    args = (
        torch.empty((2, 128, 64), device=DEVICE, dtype=torch.bfloat16),
        torch.empty((2, 64, 64), device=DEVICE, dtype=torch.bfloat16),
        output.reshape(-1),
        output,
        reassign,
    )
    bound = with_output.bind(args)
    assert not bound.config_spec.tcgen05.search_enabled


# ---------------------------------------------------------------------------
# The Dist-MoE W13 epilogue from ordinary source (helion._testing.cute_epilogue):
# every form against the index idiom, and the row-masked forms against the same
# epilogue run as two kernels.

_tcgen05 = pytest.mark.skipif(
    not get_cute_mma_support().tcgen05_f16bf16,
    reason="tcgen05 F16/BF16 MMA is unavailable",
)

# Two 128-row tiles per expert, two 128-column tiles, eight K tiles of 64.
EXPERTS, ROWS, REDUCTION, WIDTH = 8, 256, 512, 256
# Live rows per expert: nothing, and counts around the edges of both row tiles.
LIVE = (0, 1, 127, 128, 129, 255, 256, 64)
# Row edges whose windows [edges[e], edges[e + 1]) are empty, one row, the
# last row of a tile, the first row of the next one and whole stretches.
WINDOW_EDGES = (0, 0, 1, 127, 128, 129, 255, 256, 256)

# Compiled kernels by (kernel, constexpr arguments, store mode): one compile
# of every configuration for the module.
_EPILOGUE_KERNELS: dict[tuple[object, ...], Callable[..., torch.Tensor]] = {}


def _launch(
    kernel: helion.Kernel,
    tensors: Sequence[torch.Tensor],
    constexprs: tuple[object, ...] = (),
    *,
    store: str = "normal",
) -> torch.Tensor:
    """Run ``kernel`` with the thread-local epilogue at the 128x128 tcgen05 tile."""
    key = (kernel.name, constexprs, store)
    if key not in _EPILOGUE_KERNELS:
        bound = kernel.bind((*tensors, *constexprs))
        assert bound.config_spec.tcgen05.search_enabled
        config = cute_epilogue.dense_config(tcgen05_c_store_mode=store)
        assert cute_epilogue.FRAGMENT_LOOP in bound.to_code(config)
        _EPILOGUE_KERNELS[key] = bound.compile_config(config)
    return _EPILOGUE_KERNELS[key](*tensors, *constexprs)


def _gate_rows(value: torch.Tensor, activation: str) -> torch.Tensor:
    """The separate gate kernel over the rows of ``value`` ([E, M, N])."""
    rows = value.reshape(-1, value.shape[-1])
    out = torch.empty(
        [rows.shape[0], rows.shape[1] // 2], dtype=value.dtype, device=value.device
    )
    key = (cute_epilogue.gate_rows.name, activation)
    if key not in _EPILOGUE_KERNELS:
        bound = cute_epilogue.gate_rows.bind((rows, out, activation))
        _EPILOGUE_KERNELS[key] = bound.compile_config(
            helion.Config(block_sizes=[1, 128])
        )
    gated = _EPILOGUE_KERNELS[key](rows, out, activation)
    return gated.reshape(*value.shape[:2], -1)


def _epilogue_operands(
    seed: int, *, unit_scales: bool = False, integers: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``a`` [E, M, K], ``w`` [E, K, N], ``row_scale`` [E, M] and ``post`` [E].

    Products of order one; ``integers`` draws -1, 0 and 1 instead, mostly 0,
    so that every product sums to a small integer BF16 holds exactly.
    """
    generator = torch.Generator(device=DEVICE).manual_seed(seed)

    def matrix(*shape: int, scale: float) -> torch.Tensor:
        if integers:
            signs = torch.randint(-1, 2, shape, device=DEVICE, generator=generator)
            keep = torch.rand(shape, device=DEVICE, generator=generator) < 0.25
            return (signs * keep).to(torch.bfloat16)
        values = torch.randn(shape, device=DEVICE, generator=generator) * scale
        return values.to(torch.bfloat16)

    def scales(*shape: int) -> torch.Tensor:
        if unit_scales:
            return torch.ones(shape, device=DEVICE)
        return torch.rand(shape, device=DEVICE, generator=generator) * 0.5 + 0.75

    return (
        matrix(EXPERTS, ROWS, REDUCTION, scale=1.0),
        matrix(EXPERTS, REDUCTION, WIDTH, scale=REDUCTION**-0.5),
        scales(EXPERTS, ROWS),
        scales(EXPERTS),
    )


def _row_edges(live: Sequence[int]) -> torch.Tensor:
    """Edges that give expert ``e`` the first ``live[e]`` rows."""
    return torch.tensor([0, *itertools.accumulate(live)], device=DEVICE)


def _bits(value: torch.Tensor) -> torch.Tensor:
    return value.contiguous().view(torch.int16)


def _two_kernel_form(dense: tuple[torch.Tensor, ...], activation: str) -> torch.Tensor:
    """The GEMM storing its scaled and rounded value (the index idiom's
    ``index_value``, on the same tcgen05 tile), then the gate kernel."""
    return _gate_rows(_launch(cute_epilogue.index_value, dense), activation)


@_tcgen05
@pytest.mark.parametrize(
    ("form", "unit_scales"),
    [
        # (value, activation, columns, mask, pairing group) of ``dist_fresh``.
        # The forms that only round take unit scales, which the index idiom
        # multiplies by exactly.
        (("rounded", "swiglu", "index", "none", 8), True),
        (("rounded", "swiglu", "arange", "none", 8), True),
        (("scaled", "swiglu", "arange", "none", 8), False),
        (("scaled", "clamped", "arange", "none", 8), False),
        (("scaled", "situ", "arange", "none", 8), False),
    ],
)
def test_ordinary_source_forms_equal_the_index_idiom(
    form: tuple[object, ...], unit_scales: bool
) -> None:
    dense = _epilogue_operands(1, unit_scales=unit_scales)
    edges = _row_edges([ROWS] * EXPERTS)
    activation = str(form[1])
    reference = _launch(cute_epilogue.reference, dense, (activation,))
    actual = _launch(cute_epilogue.dist_fresh, (*dense, edges), form)
    assert torch.equal(_bits(actual), _bits(reference))
    expected = cute_epilogue.torch_epilogue(*dense, activation, str(form[0]))
    torch.testing.assert_close(actual, expected, atol=0.1, rtol=2e-2)
    assert not torch.allclose(actual.float(), torch.zeros_like(actual.float()))


@_tcgen05
def test_unrounded_form_equals_the_index_idiom_on_exact_products() -> None:
    form = ("raw", "swiglu", "arange", "none", 8)
    edges = _row_edges([ROWS] * EXPERTS)
    # The form gates the FP32 accumulator and the index idiom its BF16
    # rounding: where rounding changes nothing they agree bit for bit.
    dense = _epilogue_operands(2, unit_scales=True, integers=True)
    product = torch.bmm(dense[0].float(), dense[1].float())
    assert torch.equal(product, product.to(torch.bfloat16).float())
    assert product.count_nonzero() > product.numel() // 2
    actual = _launch(cute_epilogue.dist_fresh, (*dense, edges), form)
    reference = _launch(cute_epilogue.reference, dense, ("swiglu",))
    assert torch.equal(_bits(actual), _bits(reference))
    # Elsewhere it is the gate of the unrounded product.
    dense = _epilogue_operands(1)
    actual = _launch(cute_epilogue.dist_fresh, (*dense, edges), form)
    expected = cute_epilogue.torch_epilogue(*dense, "swiglu", "raw")
    torch.testing.assert_close(actual, expected, atol=0.1, rtol=2e-2)


@_tcgen05
@pytest.mark.parametrize(
    ("value", "activation"),
    [("scaled", "swiglu"), ("scaled", "clamped"), ("rounded", "swiglu")],
)
def test_row_masked_epilogue_equals_the_two_kernel_form(
    value: str, activation: str
) -> None:
    dense = _epilogue_operands(3, unit_scales=value == "rounded")
    before = tuple(operand.clone() for operand in dense)
    gated = _two_kernel_form(dense, activation)
    expected = cute_epilogue.torch_epilogue(*dense, activation, value)
    torch.testing.assert_close(gated, expected, atol=0.1, rtol=2e-2)
    rows = torch.arange(ROWS, device=DEVICE)
    generator = torch.Generator(device=DEVICE).manual_seed(11)
    for live in (LIVE, LIVE[::-1]):
        mask = rows[None, :] < torch.tensor(live, device=DEVICE)[:, None]
        previous = torch.randn(gated.shape, device=DEVICE, generator=generator).to(
            torch.bfloat16
        )
        out = previous.clone()
        returned = _launch(
            cute_epilogue.dist_caller,
            (*dense, _row_edges(live), out),
            (value, activation, "live"),
            store="direct",
        )
        # Bit for bit the two-kernel result on an expert's live rows, and
        # what the caller's tensor held on the rows past them.
        wanted = torch.where(mask[:, :, None], gated, previous)
        assert torch.equal(_bits(out), _bits(wanted))
        assert torch.equal(_bits(returned), _bits(wanted))
        assert not torch.equal(_bits(out), _bits(previous))
    for operand, previous_operand in zip(dense, before, strict=True):
        assert torch.equal(operand, previous_operand)


@_tcgen05
def test_row_masked_epilogue_on_an_output_at_an_odd_address() -> None:
    # The store writes 16-byte packets where the output's rows lie on 16-byte
    # addresses. The launcher compiles for the alignment of the pointer it is
    # given, so an output two bytes off is stored element by element instead.
    dense = _epilogue_operands(6)
    gated = _two_kernel_form(dense, "swiglu")
    rows = torch.arange(ROWS, device=DEVICE)
    mask = rows[None, :] < torch.tensor(LIVE, device=DEVICE)[:, None]
    storage = torch.full([gated.numel() + 1], 5.0, dtype=gated.dtype, device=DEVICE)
    out = storage[1:].view(gated.shape)
    assert out.data_ptr() % 16 == 2
    _launch(
        cute_epilogue.dist_caller,
        (*dense, _row_edges(LIVE), out),
        ("scaled", "swiglu", "live"),
        store="direct",
    )
    wanted = torch.where(mask[:, :, None], gated, torch.full_like(gated, 5.0))
    assert torch.equal(_bits(out), _bits(wanted))
    assert storage[0] == 5.0


@_tcgen05
def test_compact_direct_store_equals_the_tma_store() -> None:
    dense = _epilogue_operands(1)
    edges = _row_edges([ROWS] * EXPERTS)
    form = ("scaled", "swiglu", "arange", "none", 8)
    tma = _launch(cute_epilogue.dist_fresh, (*dense, edges), form)
    direct = _launch(cute_epilogue.dist_fresh, (*dense, edges), form, store="direct")
    assert torch.equal(_bits(direct), _bits(tma))


@_tcgen05
def test_window_masked_epilogue_keeps_the_rows_outside_the_window() -> None:
    dense = _epilogue_operands(4)
    gated = _two_kernel_form(dense, "swiglu")
    edges = torch.tensor(WINDOW_EDGES, device=DEVICE)
    rows = torch.arange(ROWS, device=DEVICE)
    mask = (rows[None, :] >= edges[:-1, None]) & (rows[None, :] < edges[1:, None])
    assert mask.sum(dim=1).tolist() == [0, 1, 126, 1, 1, 126, 1, 0]
    previous = torch.full_like(gated, -3.0)
    out = previous.clone()
    _launch(
        cute_epilogue.dist_caller,
        (*dense, edges, out),
        ("scaled", "swiglu", "window"),
        store="direct",
    )
    wanted = torch.where(mask[:, :, None], gated, previous)
    assert torch.equal(_bits(out), _bits(wanted))


@_tcgen05
def test_row_masked_fresh_output_equals_the_two_kernel_form_on_live_rows() -> None:
    # A fresh output: the kernel does not store the rows past the live count,
    # and nothing here says what torch left in them.
    dense = _epilogue_operands(5)
    gated = _two_kernel_form(dense, "swiglu")
    rows = torch.arange(ROWS, device=DEVICE)
    mask = rows[None, :] < torch.tensor(LIVE, device=DEVICE)[:, None]
    actual = _launch(
        cute_epilogue.dist_fresh,
        (*dense, _row_edges(LIVE)),
        ("scaled", "swiglu", "arange", "live", 8),
        store="direct",
    )
    assert torch.equal(_bits(actual)[mask], _bits(gated)[mask])
