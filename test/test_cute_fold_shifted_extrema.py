"""The extremum of a slice shifted by a bound of its own extremum, folded.

``helion/_compiler/cute/fold_shifted_extrema.py`` (the device-IR pass, and
why ``amax(x - c, dims)`` is ``amax(x, dims) - c`` bit for bit when ``c`` is
no less than ``amax(x, dims)``).

CPU: which traced reductions the pass folds (the statistics of a softmax
with a sink column, their ``amin`` mirror, the ``keepdim`` spelling) and
which it leaves (a shift that is no bound of the slice's own extremum, a
bound of the other extremum, a sum, another slice, a rank-0 operand).  GPU
(``cuda``): the folded kernels against themselves with the pass switched
off, bit for bit, on rows with infinities of both signs, NaNs, both zeros
and rows that are all ``-inf``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest import mock

import pytest
import torch

import helion
from helion._compiler.cute import fold_shifted_extrema
from helion._compiler.device_ir import NodeArgsGraphInfo
from helion._testing import DEVICE
from helion._testing import skipIfNotCUDA
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_native_compile
from helion._testing.cute_codegen import mock_cuda_unavailable
import helion.language as hl

if TYPE_CHECKING:
    from helion.runtime.kernel import BoundKernel

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]

_AMAX = torch.ops.aten.amax.default
_AMIN = torch.ops.aten.amin.default


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _sink_stats(
    x: torch.Tensor, sink: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The statistics of a softmax over each row of ``x`` and one more
    column, ``sink``, as Inductor's ``prepare_softmax_online`` traces them."""
    rows, _cols = x.shape
    peaks = torch.empty([rows], dtype=torch.float32, device=x.device)
    tops = torch.empty([rows], dtype=torch.float32, device=x.device)
    totals = torch.empty([rows], dtype=torch.float32, device=x.device)
    for tile in hl.tile(rows):
        row = x[tile, :].to(torch.float32)
        extra = sink[tile].to(torch.float32)
        peak = torch.maximum(torch.amax(row, dim=-1), extra)
        peaks[tile] = peak
        shifted = row - peak[:, None]
        top = torch.maximum(torch.amax(shifted, dim=-1), extra - peak)
        tops[tile] = top
        totals[tile] = torch.sum(torch.exp(shifted - top[:, None]), dim=-1)
    return peaks, tops, totals


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _floor_stats(
    x: torch.Tensor, sink: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The mirror: the minimum of a row shifted by a bound of its minimum,
    and the row shifted by its own maximum (the bound is the reduction)."""
    rows, _cols = x.shape
    lows = torch.empty([rows], dtype=torch.float32, device=x.device)
    spans = torch.empty([rows], dtype=torch.float32, device=x.device)
    for tile in hl.tile(rows):
        row = x[tile, :].to(torch.float32)
        floor = torch.minimum(sink[tile].to(torch.float32), torch.amin(row, dim=-1))
        lows[tile] = torch.amin(row - floor[:, None], dim=-1)
        spans[tile] = torch.amax(row - torch.amax(row, dim=-1)[:, None], dim=-1)
    return lows, spans


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _keepdim_stats(x: torch.Tensor) -> torch.Tensor:
    rows, _cols = x.shape
    out = torch.empty([rows, 1], dtype=torch.float32, device=x.device)
    for tile in hl.tile(rows):
        row = x[tile, :].to(torch.float32)
        peak = torch.amax(row, dim=-1, keepdim=True)
        out[tile, :] = torch.amax(row - peak, dim=-1, keepdim=True)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _unfolded(
    x: torch.Tensor, sink: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Shifted maxima the pass must leave: by a value that bounds nothing
    (``-inf`` there with a ``-inf`` element below the maximum would give NaN
    where the fold gives ``+inf``), by a bound of the other extremum, a sum
    in place of the difference, and the maximum of another slice."""
    rows, _cols = x.shape
    free = torch.empty([rows], dtype=torch.float32, device=x.device)
    other = torch.empty([rows], dtype=torch.float32, device=x.device)
    summed = torch.empty([rows], dtype=torch.float32, device=x.device)
    scaled = torch.empty([rows], dtype=torch.float32, device=x.device)
    for tile in hl.tile(rows):
        row = x[tile, :].to(torch.float32)
        extra = sink[tile].to(torch.float32)
        peak = torch.maximum(torch.amax(row, dim=-1), extra)
        free[tile] = torch.amax(row - extra[:, None], dim=-1)
        low = torch.minimum(torch.amin(row, dim=-1), extra)
        other[tile] = torch.amax(row - low[:, None], dim=-1)
        summed[tile] = torch.amax(row + peak[:, None], dim=-1)
        scaled[tile] = torch.amax(row * 2.0 - peak[:, None], dim=-1)
    return free, other, summed, scaled


def _args(device: str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty(64, 512, dtype=torch.bfloat16, device=device),
        torch.empty(64, dtype=torch.bfloat16, device=device),
    )


def _bind(kernel: helion.Kernel, args: tuple[object, ...]) -> BoundKernel:
    with mock_cuda_unavailable(), forbid_native_compile():
        return cpu_bind(kernel, args)


def _count(bound: BoundKernel, *targets: object) -> int:
    """The reductions by ``targets`` the kernel's root graphs hold (the
    rolled sweeps hold copies of them)."""
    device_ir = bound.host_function.device_ir
    return sum(
        node.op == "call_function" and node.target in targets
        for root in device_ir.root_ids
        for node in device_ir.graphs[root].graph.nodes
    )


_ROLLED = {
    "block_sizes": [2],
    "num_threads": [2, 16],
    "cute_vector_widths": [4],
    "reduction_loops": [128],
}


def test_the_shifted_maximum_of_sink_softmax_statistics_folds() -> None:
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(_sink_stats, _args())
        code = bound.to_code(helion.Config(**_ROLLED))
    # One maximum over the row is left, and one sweep per reduction: the
    # maximum and the sum of exponentials.
    assert _count(bound, _AMAX) == 1
    assert code.count("cute.arch.warp_reduction_max(") == 1
    assert code.count("cute.arch.warp_reduction_sum(") == 1
    with (
        mock.patch.object(fold_shifted_extrema, "fold_shifted_extrema", lambda ir: {}),
        mock_cuda_unavailable(),
        forbid_native_compile(),
    ):
        traced = cpu_bind(_sink_stats, _args())
        code = traced.to_code(helion.Config(**_ROLLED))
    assert _count(traced, _AMAX) == 2
    assert code.count("cute.arch.warp_reduction_max(") == 2


def test_minima_fold_alike_and_a_slice_shifted_by_its_own_maximum() -> None:
    bound = _bind(_floor_stats, _args())
    assert _count(bound, _AMIN) == 1 and _count(bound, _AMAX) == 1


def test_reductions_that_keep_their_dims_fold() -> None:
    bound = _bind(_keepdim_stats, _args()[:1])
    assert _count(bound, _AMAX) == 1


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _captured_span(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """A nested loop reads the folded extremum."""
    rows, _cols = x.shape
    out = torch.empty_like(y)
    for tile in hl.tile(rows):
        row = x[tile, :].to(torch.float32)
        top = torch.amax(row - torch.amax(row, dim=-1)[:, None], dim=-1)
        for inner in hl.tile(y.size(1)):
            out[tile, inner] = y[tile, inner] - top[:, None]
    return out


def test_a_nested_loop_reads_the_difference_that_replaced_its_argument() -> None:
    # The fold erases the reduction a nested loop takes as an argument: the
    # loop's graph must name the difference that replaced it
    # (``ir_passes._remap_node_args``, which follows what the fold returns).
    bound = _bind(_captured_span, (_args()[0], torch.empty(64, 128)))
    assert _count(bound, _AMAX) == 1
    nested = [
        info
        for info in bound.host_function.device_ir.graphs
        if isinstance(info, NodeArgsGraphInfo) and info.node_args
    ]
    assert nested
    for info in nested:
        assert all(node in node.graph.nodes for node in info.node_args)


def _reduced_span_fn(x: torch.Tensor) -> torch.Tensor:
    """The span of a row spelled with ``hl.reduce``, whose result for an
    empty row is its ``other``."""
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        row = x[tile, :].to(torch.float32)
        peak = hl.reduce(torch.maximum, row, dim=1, other=float("-inf"))
        out[tile] = hl.reduce(
            torch.maximum, row - peak[:, None], dim=1, other=float("-inf")
        )
    return out


_reduced_span = helion.kernel(
    _reduced_span_fn, backend="cute", static_shapes=True, autotune_effort="none"
)
_reduced_span_of_any_width = helion.kernel(
    _reduced_span_fn, backend="cute", static_shapes=False, autotune_effort="none"
)


@pytest.mark.parametrize(
    ("kernel", "columns", "maxima"),
    [
        (_reduced_span, 512, 1),
        (_reduced_span, 0, 2),
        (_reduced_span_of_any_width, 512, 2),
    ],
    ids=["a row of 512", "an empty row", "a row of any width"],
)
def test_an_hl_reduce_folds_only_over_a_row_that_holds_an_element(
    kernel: helion.Kernel, columns: int, maxima: int
) -> None:
    # ``hl.reduce`` of an empty row is its ``other``, ``-inf`` here, where
    # the fold would store ``-inf - -inf``.  (``torch.amax`` of an empty row
    # is an error in eager PyTorch: the kernels above have no such result
    # to keep.)  So the canonicalized ``hl.reduce`` folds over a row whose
    # extent is a number above zero, and stays where it is zero or is known
    # only when the kernel runs.
    bound = _bind(kernel, (torch.empty(64, columns, dtype=torch.bfloat16),))
    assert _count(bound, _AMAX) == maxima


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _ragged_spans(x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Per row, over the chunks of its ``lengths`` elements: ``exp`` of each
    chunk's span, in both spellings of the reductions."""
    out = torch.zeros([2, x.size(0)], dtype=torch.float32, device=x.device)
    for rows in hl.tile(x.size(0)):
        spans = hl.zeros([rows], dtype=torch.float32)
        reduced = hl.zeros([rows], dtype=torch.float32)
        for cols in hl.jagged_tile(lengths[rows]):
            chunk = x[rows, cols].to(torch.float32)
            top = torch.amax(chunk - torch.amax(chunk, dim=-1)[:, None], dim=-1)
            spans = spans + torch.exp(top)
            peak = hl.reduce(torch.maximum, chunk, dim=1, other=float("-inf"))
            low = hl.reduce(
                torch.maximum, chunk - peak[:, None], dim=1, other=float("-inf")
            )
            reduced = reduced + torch.exp(low)
        out[0, rows] = spans
        out[1, rows] = reduced
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _chunked_spans(x: torch.Tensor) -> torch.Tensor:
    """``_ragged_spans`` over whole rows, through a tile loop."""
    out = torch.zeros([2, x.size(0)], dtype=torch.float32, device=x.device)
    for rows in hl.tile(x.size(0)):
        spans = hl.zeros([rows], dtype=torch.float32)
        reduced = hl.zeros([rows], dtype=torch.float32)
        for cols in hl.tile(x.size(1)):
            chunk = x[rows, cols].to(torch.float32)
            top = torch.amax(chunk - torch.amax(chunk, dim=-1)[:, None], dim=-1)
            spans = spans + torch.exp(top)
            peak = hl.reduce(torch.maximum, chunk, dim=1, other=float("-inf"))
            low = hl.reduce(
                torch.maximum, chunk - peak[:, None], dim=1, other=float("-inf")
            )
            reduced = reduced + torch.exp(low)
        out[0, rows] = spans
        out[1, rows] = reduced
    return out


def _all_maxima(bound: BoundKernel) -> int:
    return sum(
        node.op == "call_function" and node.target is _AMAX
        for info in bound.host_function.device_ir.graphs
        for node in info.graph.nodes
    )


def test_reductions_over_a_jagged_tile_keep_their_sweeps() -> None:
    # A jagged loop runs to its longest row's end.  A trip past a shorter
    # row's end holds none of that row's elements, only padding, and the
    # row's reductions are the padding there, ``-inf``, where the fold would
    # give ``-inf - -inf``.  Both spellings keep their two maxima (the fifth
    # is the loop's bound, the longest row's end); over a tile loop, whose
    # trips each hold an element of every row, both fold.
    x = torch.empty(8, 16, dtype=torch.bfloat16)
    ragged = _bind(_ragged_spans, (x, torch.empty(8, dtype=torch.int64)))
    assert _all_maxima(ragged) == 5
    assert _all_maxima(_bind(_chunked_spans, (x,))) == 2


def test_other_shifts_and_operands_keep_their_reductions() -> None:
    bound = _bind(_unfolded, _args())
    # The four maxima of the outputs, the maximum behind ``peak`` and the
    # minimum behind ``low``.
    assert _count(bound, _AMAX) == 5 and _count(bound, _AMIN) == 1


def test_a_scalars_extremum_is_no_reduction_of_a_slice() -> None:
    # ``amax`` of a rank-0 value over its dim 0 is valid and reduces nothing:
    # the matcher declines it (it takes dims modulo the rank, which is zero).
    graph = torch.fx.Graph()
    scalar = graph.placeholder("scalar")
    scalar.meta["val"] = torch.empty([])
    for target in (_AMAX, _AMIN):
        node = graph.call_function(target, (scalar, [0]))
        node.meta["val"] = torch.empty([])
        assert fold_shifted_extrema._reduction(node) is None
        assert fold_shifted_extrema._fold(node) is None


# --------------------------------------------------------------------------
# GPU: against the pass switched off, bit for bit
# --------------------------------------------------------------------------


def _rows() -> tuple[torch.Tensor, torch.Tensor]:
    """Rows and sinks covering the cases of the pass's proof: ordinary
    values, masked (``-inf``) entries, rows of ``-inf`` only, ``+inf``
    entries, NaNs, rows of zeros of either sign and of both, each beside a
    sink that is smaller, larger, equal to the maximum, a zero of either
    sign, infinite of either sign or NaN."""
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(64, 512, generator=generator) * 3
    inf = float("inf")
    x[1::8, ::3] = -inf
    x[2::8] = -inf
    x[3::8, 5] = inf
    x[4::8, 7] = float("nan")
    x[5::8] = 0.0
    x[6::8] = -0.0
    x[7::8] = 0.0
    x[7::8, ::2] = -0.0
    x[8::16, 3] = -inf
    sinks = torch.tensor([-1.0, 9.0, 0.0, -0.0, -inf, inf, float("nan"), 0.5])
    sink = sinks.repeat_interleave(8)
    # Sinks equal to their row's maximum.
    sink[0] = x[0].to(torch.bfloat16).to(torch.float32).max()
    return x.to(torch.bfloat16), sink.to(torch.bfloat16)


def _outputs(
    kernel: helion.Kernel, args: tuple[torch.Tensor, ...], *, fold: bool
) -> list[torch.Tensor]:
    if fold:
        bound = kernel._bind_isolated(args)
    else:
        with mock.patch.object(
            fold_shifted_extrema, "fold_shifted_extrema", lambda ir: {}
        ):
            bound = kernel._bind_isolated(args)
    result = bound.compile_config(bound.config_spec.default_config())(*args)
    return list(result) if isinstance(result, tuple) else [result]


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize(
    "kernel",
    [_sink_stats, _floor_stats, _keepdim_stats],
    ids=["sink", "floor", "keepdim"],
)
def test_cuda_folded_statistics_match_the_traced_reductions_bit_for_bit(
    kernel: helion.Kernel,
) -> None:
    x, sink = _rows()
    args: tuple[torch.Tensor, ...] = (x.to(DEVICE), sink.to(DEVICE))
    if kernel is _keepdim_stats:
        args = args[:1]
    folded = _outputs(kernel, args, fold=True)
    traced = _outputs(kernel, args, fold=False)
    # The sum of exponentials reads the folded value; its own adds run in
    # the order each kernel's sweeps give them (one sweep fewer when folded).
    sums = (2,) if kernel is _sink_stats else ()
    for index, (a, b) in enumerate(zip(folded, traced, strict=True)):
        if index in sums:
            torch.testing.assert_close(a, b, rtol=1e-5, atol=0.0, equal_nan=True)
            continue
        # Bit for bit, but for a NaN's payload and sign: ``NaN - c`` and the
        # maximum of NaNs each return some NaN.
        both_nan = torch.isnan(a) & torch.isnan(b)
        same = a.view(torch.int32) == b.view(torch.int32)
        assert bool((same | both_nan).all())
    if kernel is _sink_stats:
        # The shifted maximum is zero wherever it is a number (the largest
        # entry or the sink is the peak), and NaN in the rows of the proof's
        # infinite cases.
        tops = traced[1]
        assert torch.isnan(tops).any() and (tops == 0).any()
        assert bool(((tops == 0) | torch.isnan(tops)).all())
    if kernel is _floor_stats:
        lows = traced[0]
        assert torch.isnan(lows).any() and (lows > 0).any() and (lows == 0).any()


@pytest.mark.cuda
@skipIfNotCUDA()
def test_cuda_a_jagged_row_without_an_element_is_its_padding() -> None:
    # Two rows of four finite columns, the first of length 0: the loop's one
    # trip holds padding alone for it, so both of its maxima are ``-inf`` and
    # ``exp`` of the second is 0; the second row's span is 0 and ``exp`` of
    # it 1.  Folded, the first row would be NaN.
    x = torch.arange(8, dtype=torch.float32).reshape(2, 4).to(DEVICE, torch.bfloat16)
    lengths = torch.tensor([0, 4], device=DEVICE)
    bound = _ragged_spans._bind_isolated((x, lengths))
    out = bound.compile_config(helion.Config(block_sizes=[2, 4]))(x, lengths)
    expected = torch.tensor([[0.0, 1.0], [0.0, 1.0]], device=DEVICE)
    torch.testing.assert_close(out, expected, rtol=0.0, atol=1e-6)
