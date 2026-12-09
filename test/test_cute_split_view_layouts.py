"""The thread layout under an ``hl.split`` view, under CuTe, without a GPU:
the kernels render on the CPU and the layouts that compile run thread by
thread against eager PyTorch.

A view's dim rides the lane of the view's source block.  A full-slice block
may index a sibling's thread axis instead of claiming one, which is planned
from the dims of values and accesses, where the view's dim is no dim of its
source block.  A value or a store that reads the source block's lane beside
the lane of a block on the same thread axis is refused, unless every thread
of the axis has every coordinate among its lanes.
``test_cute_split_view_consumers.py`` runs the kernels on the GPU."""

from __future__ import annotations

import inspect
import re
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion import exc
from helion._compiler.cute import view_subtile
from helion._testing import cpu_render_target
from helion._testing import skipIfRefEagerMark
from helion._testing import split_view_layout_kernels as kernels
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_thread_model import execute_thread_program

if TYPE_CHECKING:
    from helion.runtime.kernel import BoundKernel
    from helion.runtime.kernel import Kernel

pytestmark = [
    pytest.mark.cpu_only,
    skipIfRefEagerMark("renders generated code"),
]

_N = 32
_REFUSAL = (
    r"hl\.split view coordinate of block \d+ \(lane // \d+ % \d+\) meets the "
    r"(lane|view coordinate) of block \d+ on one thread axis of \d+ threads"
)
# Each kernel bound once for the module.
_BOUND: dict[str, BoundKernel] = {}


def _arguments(kernel: Kernel[object]) -> tuple[torch.Tensor, ...]:
    """``x``, and ``narrow`` for a kernel that takes both."""
    takes = len(inspect.signature(kernel.fn).parameters)
    return kernels.inputs("cpu", _N)[:takes]


def _code(
    kernel: Kernel[object], threads: list[int] | int | None = None, width: int = 1
) -> str:
    """The kernel's code with one tile of ``_N`` rows: at the default config
    (``threads`` None), or with ``num_threads`` as given (an int: every
    entry) and every vector width at ``width``."""
    name = kernel.fn.__name__
    with cpu_render_target():
        if name not in _BOUND:
            kernel.reset()
            _BOUND[name] = cpu_bind(kernel, _arguments(kernel))
        bound = _BOUND[name]
        config: dict[str, object] = {"block_sizes": [_N]}
        if threads is not None:
            entries = len(bound.config_spec.num_threads)
            config["num_threads"] = (
                [threads] * entries if isinstance(threads, int) else threads
            )
            config["cute_vector_widths"] = [width] * entries
        return bound.to_code(helion.Config(**config))


def _thread_axes(code: str) -> dict[str, str]:
    """The thread axis each block's index starts from in ``code``, by block
    id (a vector lane's base where the block has vector lanes)."""
    return dict(
        re.findall(
            r"(?:indices|reduction_lane_base)_(\d) = "
            r"cutlass\.Int32\(cute\.arch\.thread_idx\(\)\[(\d)\]\)",
            code,
        )
    )


def _run(kernel: Kernel[object], code: str) -> torch.Tensor:
    """The result of the kernel's code, thread by thread."""
    return execute_thread_program(code, _arguments(kernel)).result


def _planes(rows: torch.Tensor) -> torch.Tensor:
    return rows.expand(4, _N, 8)


@pytest.mark.parametrize(
    ("name", "threads", "width"),
    [
        # The halves' coordinate is the lane: no thread count above one has
        # every coordinate in each thread.
        ("planes_of_halves", 2, 1),
        ("planes_of_halves", 4, 1),
        ("planes_of_halves", 2, 2),
        # The pairs' is lane // 2: two threads of width 1 have it, four
        # threads or two of width 2 do not.
        ("planes_of_pairs", 4, 1),
        ("planes_of_pairs", 2, 2),
        # The view's dim beside the other block's in one value: the op that
        # combines them is refused, before any store.
        ("halves_beside_a_row", 2, 1),
        # Two views of two blocks: each thread has the halves of both rows
        # at its own lanes only.
        ("halves_beside_halves", 2, 1),
        ("halves_beside_halves", 4, 1),
    ],
)
def test_a_view_coordinate_beside_a_lane_of_its_thread_axis_is_refused(
    name: str, threads: int, width: int
) -> None:
    """With the same explicit thread count for the block of ``x``'s columns
    and for the other block (the planes' ``:``, or ``narrow``'s), the two
    index one thread axis: thread ``t`` wrote plane ``t + T * i`` at column
    ``(t + T * j) % 8`` only, and the planes' other columns stayed zero
    (half of the elements on two threads, three quarters on four).  The
    refusal names the ``num_threads`` entry to change and the count to
    avoid."""
    with pytest.raises(exc.BackendUnsupported, match=_REFUSAL) as raised:
        _code(getattr(kernels, name), threads, width)
    text = str(raised.value)
    assert f"set num_threads[2] to a count other than {threads}" in text, text
    # The store refuses the planes; the add refuses the value it builds.
    refuser = "the value add: " if "beside" in name else "store of "
    assert refuser in text, text


def test_a_covered_view_coordinate_keeps_the_shared_axis() -> None:
    """Two threads of vector width 1 each walk every pair (``lane // 2`` of
    the lanes ``t``, ``t + 2``, ...): the layout stays, and is right."""
    code = _code(kernels.planes_of_pairs, 2)
    # The block of ``x``'s columns (1) and the planes' (2) on one axis.
    axes = _thread_axes(code)
    assert axes["1"] == axes["2"], code
    x = _arguments(kernels.planes_of_pairs)[0]
    torch.testing.assert_close(
        _run(kernels.planes_of_pairs, code), _planes(x[:, 1::2]), rtol=0, atol=0
    )


def test_a_covered_view_coordinate_at_vector_width_two() -> None:
    """Two threads of vector width 2 walk the lanes ``2 * t``, ``2 * t + 1``,
    ``2 * t + 4``, ...: every other pair (refused above), and every quad
    (``lane // 4``).  The quads' layout stays; its values are checked on
    the GPU, the thread model having no vector lanes."""
    code = _code(kernels.planes_of_quads, 2, 2)
    axes = _thread_axes(code)
    assert axes["1"] == axes["2"], code


@pytest.mark.parametrize("threads", [2, 4])
def test_two_views_whose_threads_have_every_pair_between_them(threads: int) -> None:
    """The pairs of ``x``'s row beside the halves of ``narrow``'s, the two
    source blocks on one thread axis.  On two threads each has every pair;
    on four, thread ``t`` has the pairs of the parity of ``t // 2`` and the
    half element ``t % 2``, and the four threads have every combination:
    no thread holds every value of either, and the layout is right."""
    kernel = kernels.pairs_beside_halves
    code = _code(kernel, threads)
    axes = _thread_axes(code)
    assert axes["1"] == axes["2"], code
    x, narrow = _arguments(kernel)
    expected = x[:, 1::2, None] + narrow[:, None, 2:]
    torch.testing.assert_close(_run(kernel, code), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("name", "threads"),
    [
        ("planes_of_halves", None),
        # Eight threads are more than the four planes: no shared axis.
        ("planes_of_halves", 8),
        ("planes_of_pairs", None),
        ("halves_beside_a_row", None),
    ],
)
def test_layouts_without_a_shared_axis_stay_right(
    name: str, threads: int | None
) -> None:
    kernel = getattr(kernels, name)
    x, narrow = kernels.inputs("cpu", _N)
    half = kernels.halves(x)
    expected = {
        "planes_of_halves": _planes(half),
        "planes_of_pairs": _planes(x[:, 1::2]),
        "halves_beside_a_row": half[:, :, None] + narrow[:, None, :],
    }[name]
    torch.testing.assert_close(
        _run(kernel, _code(kernel, threads)), expected, rtol=0, atol=0
    )


def test_a_sum_of_the_source_row_refuses_the_default_config() -> None:
    """A reduction of the view's source block owns a thread axis at the
    default config, and the planes' block indexed it: of the 32 elements of
    a row's planes, the four of ``(t, t)`` were written.  The default config
    is refused; with one thread for the sum the kernel compiles and is
    right."""
    kernel = kernels.planes_of_scaled_halves
    with pytest.raises(exc.BackendUnsupported, match=_REFUSAL):
        _code(kernel)
    x = _arguments(kernel)[0]
    expected = _planes(kernels.halves(x) * x.sum(-1)[:, None])
    result = _run(kernel, _code(kernel, [1, 1, 4, 8]))
    torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-5)


def test_the_slice_a_coordinate_addresses_may_share_the_axis() -> None:
    """The ``:`` that the store addresses by the view's coordinate has a
    block too, and its lane is not read: it may index the thread axis of
    the view's source block, here the sum's at the default config."""
    axes = _thread_axes(_code(kernels.scaled_halves))
    assert axes["1"] == axes["2"], axes


@pytest.mark.parametrize(
    ("name", "threads", "message"),
    [
        # Two views of one row in one value: the op that combines them.
        (
            "pairs_and_halves_of_one_row",
            None,
            r"value add: .* meets the view coordinate \(lane // 1 % 8\) of the same",
        ),
        (
            "pairs_and_halves_of_one_row",
            2,
            r"meets the view coordinate \(lane // 1 % 8\) of the same block",
        ),
        # A view stored along a ``:`` of its own source block: the store.
        (
            "halves_across_their_row",
            None,
            r"store of .* meets the lane \(lane // 1 % 16\) of the same block",
        ),
    ],
)
def test_two_coordinates_of_one_block_are_refused_at_every_layout(
    name: str, threads: int | None, message: str
) -> None:
    """Two coordinates of one block ride one lane: lane ``l`` of a row holds
    pair ``l // 2`` beside half element ``l % 8``, 16 of the 64 sums of the
    row, and column ``l`` beside it, 16 of the 128 elements of a row
    repeated along its own columns, whatever the thread layout.  No config
    computes the rest."""
    with pytest.raises(exc.BackendUnsupported, match=message):
        _code(getattr(kernels, name), threads)


@pytest.mark.parametrize(
    ("first", "second", "every_pair"),
    [
        # The two dims of one split view: the pairs' and the halves'.
        ((2, 8), (1, 2), True),
        ((8, 2), (1, 8), True),
        # The pairs beside the halves, and a coordinate beside itself.
        ((2, 8), (1, 8), False),
        ((1, 8), (1, 8), False),
        # A view coordinate beside the block's own lane.
        ((2, 8), (1, 16), False),
    ],
)
def test_the_pairs_the_lanes_of_one_block_have(
    first: tuple[int, int], second: tuple[int, int], every_pair: bool
) -> None:
    answer = view_subtile._lanes_give_every_pair(16, first, second)
    assert answer is every_pair


def test_a_reduction_of_the_combined_value_is_refused() -> None:
    """The value that holds the view's dim beside another block's cannot
    reach a reduction either: reducing a value with a view dim is refused
    whatever the layout."""
    with pytest.raises(exc.BackendUnsupported, match="by block coordinates"):
        _code(kernels.halves_beside_a_row_summed)


# A coordinate as (extent, vector width, divisor, modulus): the lanes of a
# block of ``extent`` and ``lane // divisor % modulus`` of them.
_PLANES = (4, 1, 1, 4)
_HALVES = (16, 1, 1, 8)
_PAIRS = (16, 1, 2, 8)


@pytest.mark.parametrize(
    ("view", "other", "threads", "every_pair"),
    [
        # The lane itself: one coordinate per thread, beside one plane.
        (_HALVES, _PLANES, 2, False),
        (_HALVES, _PLANES, 16, False),
        # lane // 2: two threads of width 1 hold every pair, four threads or
        # two of width 2 hold every other one.
        (_PAIRS, _PLANES, 2, True),
        (_PAIRS, _PLANES, 4, False),
        ((16, 2, 2, 8), _PLANES, 2, False),
        # lane // 4 on two threads of width 2.
        ((16, 2, 4, 4), (6, 1, 1, 6), 2, True),
        # A divisor the thread count does not divide: every thread still
        # meets both halves of six lanes of three.
        ((6, 1, 3, 2), _PLANES, 2, True),
        # Two views: neither held by every thread, every pair by some.
        (_PAIRS, (4, 1, 1, 2), 4, True),
        (_HALVES, (4, 1, 1, 2), 4, False),
    ],
)
def test_the_pairs_the_threads_of_an_axis_have(
    view: tuple[int, int, int, int],
    other: tuple[int, int, int, int],
    threads: int,
    every_pair: bool,
) -> None:
    def holders(coordinate: tuple[int, int, int, int]) -> set[frozenset[int]]:
        extent, width, divisor, modulus = coordinate
        return view_subtile._coordinate_holders(
            extent, threads, width, divisor, modulus
        )

    answer = view_subtile._axis_gives_every_pair(holders(view), holders(other))
    assert answer is every_pair
