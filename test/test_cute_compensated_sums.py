"""fp64 sums of fp32 terms, taken in three fp32 registers
(``cute_compensated_sums``).

``helion/_compiler/cute/compensated_sums.py`` (the pass and the argument) and
``compensated_sums_runtime.py`` (the device helpers).

CPU: the pass on AST snippets (which loops and accumulators it takes, what
it leaves), the knob on the search surface and a render of a kernel with two
such sums.  GPU (``cuda``): that kernel with the knob on against the knob
off and against the terms' correctly rounded sums, on ordinary data, on
terms far apart in magnitude, with infinities and NaNs, with partial sums
that leave fp32, with a finite sum whose error-free addition passes through
an infinity, on terms that fall as the registers fill (where the fp64
statements are exact and the registers are not) and on rows of several
windows.
"""

from __future__ import annotations

import ast
import math
import struct
import textwrap
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.cute import compensated_sums
from helion._testing import DEVICE
from helion._testing import skipIfNotCUDA
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_render_target
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing_extensions import Self

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]

_DTYPES = {"x": "cutlass.Float32", "h": "cutlass.BFloat16", "n": "cutlass.Int32"}


def _run(source: str) -> str:
    body = ast.parse(textwrap.dedent(source)).body
    body = compensated_sums.compensated_sums(body, tensor_dtypes=_DTYPES)
    return ast.unparse(ast.Module(body=body, type_ignores=[]))


def _same(source: str) -> str:
    return ast.unparse(ast.parse(textwrap.dedent(source)))


# --------------------------------------------------------------------------
# The pass on AST snippets
# --------------------------------------------------------------------------

# A split sum as the port of a better-benchmark repro traces it: a masked
# gather, the element selected against zero, widened and added.
_SPLIT = """
total = cutlass.Float64(0.0)
for offset in range(cutlass.Int32(0), cutlass.Int32(n), cutlass.Int32(_BLOCK_SIZE_0)):
    for lane in range(4):
        index = offset + cutlass.Int32(cute.arch.thread_idx()[0]) + cutlass.Int32(lane) * 128
        mask = index < n
        total_copy = total
        keep = operator.lt(index, limit)
        element = (h.iterator + cutlass.Int32(index)).load() if keep and mask else cutlass.BFloat16(0)
        value = cutlass.Float32(element)
        zero = cutlass.Float32(0.0)
        chosen = cutlass.Float32(value) if keep else cutlass.Float32(zero)
        wide = cutlass.Float64(chosen)
        selected = cutlass.Float64(wide) if mask else cutlass.Float64(0)
        total = total_copy + selected
result = cutlass.Float32(total)
"""


def test_a_copied_accumulation_moves_to_the_registers() -> None:
    assert _run(_SPLIT) == _same(
        """
        total = cutlass.Float64(0.0)
        cs_bad = cutlass.Boolean(False)
        total_cs_keep = total
        cs_span = cute.math.max(cutlass.Int32(1), cute.math.min(cutlass.Int32(256), (cutlass.Int32(2147483647) - cute.math.max(cutlass.Int32(n), cutlass.Int32(0))) // cutlass.Int32(_BLOCK_SIZE_0))) * cutlass.Int32(_BLOCK_SIZE_0)
        for cs_window in range(cutlass.Int32(0), cutlass.Int32(n), cs_span):
            total_cs_hi = cutlass.Int32(-2147483648).bitcast(cutlass.Float32)
            total_cs_lo = cutlass.Float32(0.0)
            total_cs_ll = cutlass.Float32(0.0)
            for offset in range(cs_window, cute.math.min(cs_window + cs_span, cutlass.Int32(n)), cutlass.Int32(_BLOCK_SIZE_0)):
                for lane in range(4):
                    index = offset + cutlass.Int32(cute.arch.thread_idx()[0]) + cutlass.Int32(lane) * 128
                    mask = index < n
                    keep = operator.lt(index, limit)
                    element = (h.iterator + cutlass.Int32(index)).load() if keep and mask else cutlass.BFloat16(0)
                    value = cutlass.Float32(element)
                    zero = cutlass.Float32(0.0)
                    chosen = cutlass.Float32(value) if keep else cutlass.Float32(zero)
                    total_cs_hi, total_cs_lo, total_cs_ll = _cute_cs_add(total_cs_hi, total_cs_lo, total_cs_ll, chosen if mask else cutlass.Float32(0.0))
            cs_bad = cs_bad | _cute_cs_not_finite(total_cs_hi, total_cs_lo, total_cs_ll)
            total = total + _cute_cs_total(total_cs_hi, total_cs_lo, total_cs_ll)
        if cs_bad:
            total = total_cs_keep
            for offset_cs in range(cutlass.Int32(0), cutlass.Int32(n), cutlass.Int32(_BLOCK_SIZE_0)):
                for lane_cs in range(4):
                    index_cs = offset_cs + cutlass.Int32(cute.arch.thread_idx()[0]) + cutlass.Int32(lane_cs) * 128
                    mask_cs = index_cs < n
                    total_copy_cs = total
                    keep_cs = operator.lt(index_cs, limit)
                    element_cs = (h.iterator + cutlass.Int32(index_cs)).load() if keep_cs and mask_cs else cutlass.BFloat16(0)
                    value_cs = cutlass.Float32(element_cs)
                    zero_cs = cutlass.Float32(0.0)
                    chosen_cs = cutlass.Float32(value_cs) if keep_cs else cutlass.Float32(zero_cs)
                    wide_cs = cutlass.Float64(chosen_cs)
                    selected_cs = cutlass.Float64(wide_cs) if mask_cs else cutlass.Float64(0)
                    total = total_copy_cs + selected_cs
        result = cutlass.Float32(total)
        """
    )


def test_two_sums_of_one_loop_share_its_windows_and_its_second_run() -> None:
    code = _run(
        """
        first = cutlass.Float64(0.0)
        second = cutlass.Float64(0.0)
        for offset in range(cutlass.Int32(0), cutlass.Int32(5000)):
            value = (x.iterator + cutlass.Int32(offset)).load()
            scaled = value * weight
            first = first + cutlass.Float64(scaled)
            second = second + cutlass.Float64(value)
        out = first + second
        """
    )
    # ``weight`` is no fp32 value by its spelling: the product keeps its
    # fp64 statement, a value the loop carries like any other, and the
    # second run sums it under another name.
    assert code.count("_cute_cs_add(") == 1
    assert "    first = first + cutlass.Float64(scaled)" in code
    assert "first_cs = first\n" in code
    assert "first_cs = first_cs + cutlass.Float64(scaled_cs)" in code
    assert code.endswith("out = first + second")
    both = _run(
        """
        weight = cutlass.Float32(scale)
        first = cutlass.Float64(0.0)
        second = cutlass.Float64(0.0)
        for offset in range(cutlass.Int32(0), cutlass.Int32(5000)):
            value = (x.iterator + cutlass.Int32(offset)).load()
            scaled = value * weight
            first = first + cutlass.Float64(scaled)
            second = second + cutlass.Float64(value)
        out = first + second
        """
    )
    assert both.count("_cute_cs_add(") == 2
    assert (
        "cute.math.min(cutlass.Int32(1024), (cutlass.Int32(2147483647) - "
        "cute.math.max(cutlass.Int32(5000), cutlass.Int32(0))) // cutlass.Int32(1))) "
        "* cutlass.Int32(1)"
    ) in both
    assert (
        "first_cs_hi, first_cs_lo, first_cs_ll = _cute_cs_add(first_cs_hi, first_cs_lo, first_cs_ll, scaled)"
        in both
    )
    assert (
        "cs_bad = cs_bad | _cute_cs_not_finite(second_cs_hi, second_cs_lo, second_cs_ll)"
        in both
    )
    # One second run for both sums, from their values ahead of the loop.
    assert both.count("if cs_bad:") == 1
    assert "first = first_cs_keep" in both and "second = second_cs_keep" in both
    assert "first = first + cutlass.Float64(scaled_cs)" in both


def test_a_16_bit_term_is_widened_to_fp32_first() -> None:
    code = _run(
        """
        total = cutlass.Float64(0.0)
        for offset in range(cutlass.Int32(0), cutlass.Int32(64), cutlass.Int32(8)):
            element = (h.iterator + cutlass.Int32(offset)).load()
            total = total + cutlass.Float64(element)
        out = total
        """
    )
    assert (
        "_cute_cs_add(total_cs_hi, total_cs_lo, total_cs_ll, cutlass.Float32(element))"
        in code
    )


# The span of a window of the loop ``range(0, 64, 8)`` with one term a trip.
_SPAN_OF_64_BY_8 = (
    "cs_span = cute.math.max(cutlass.Int32(1), cute.math.min(cutlass.Int32(1024), "
    "(cutlass.Int32(2147483647) - cute.math.max(cutlass.Int32(64), cutlass.Int32(0))) "
    "// cutlass.Int32(8))) * cutlass.Int32(8)"
)


class _Int32(int):
    """A 32-bit integer whose arithmetic wraps, as the kernel's does."""

    def __new__(cls, value: int = 0) -> Self:
        low = int(value) & 0xFFFFFFFF
        return super().__new__(cls, low - (1 << 32) if low >> 31 else low)

    def __add__(self, other: int) -> _Int32:
        return _Int32(int(self) + int(other))

    __radd__ = __add__

    def __sub__(self, other: int) -> _Int32:
        return _Int32(int(self) - int(other))

    def __rsub__(self, other: int) -> _Int32:
        return _Int32(int(other) - int(self))

    def __mul__(self, other: int) -> _Int32:
        return _Int32(int(self) * int(other))

    __rmul__ = __mul__

    def __floordiv__(self, other: int) -> _Int32:
        return _Int32(int(self) // int(other))

    def bitcast(self, kind: type) -> float:
        """The fp32 number of these bits."""
        assert kind is float
        return struct.unpack("<f", struct.pack("<i", int(self)))[0]


def _counted(start: int, stop: int, step: int = 1) -> Iterator[_Int32]:
    """``range`` over 32-bit integers: a counter that would leave Int32 on
    its way to ``stop`` fails here, where the kernel's would wrap."""
    value = _Int32(start)
    while value < stop:
        yield value
        assert int(value) + int(step) < 1 << 31, "the loop's counter leaves Int32"
        value = value + step


def _trips(start: int, stop: int, step: int) -> tuple[list[int], float]:
    """The offsets that the rewritten ``range(start, stop, step)`` loads, in
    order, and the sum of one a trip, with the bounds computed in wrapping
    32-bit arithmetic."""
    code = _run(
        f"""
        total = cutlass.Float64(0.0)
        for offset in range(cutlass.Int32({start}), cutlass.Int32({stop}), cutlass.Int32({step})):
            element = (x.iterator + cutlass.Int32(offset)).load()
            total = total + cutlass.Float64(element)
        out = total
        """
    )
    assert "_cute_cs_add(" in code
    loaded: list[int] = []

    class Pointer:
        def __init__(self, offset: int = 0) -> None:
            self.offset = offset

        def __add__(self, offset: int) -> Pointer:
            return Pointer(self.offset + int(offset))

        def load(self) -> float:
            loaded.append(self.offset)
            return 1.0

    names: dict[str, object] = {
        "cutlass": SimpleNamespace(
            Int32=_Int32, Float32=float, Float64=float, Boolean=bool
        ),
        "cute": SimpleNamespace(math=SimpleNamespace(min=min, max=max)),
        "range": _counted,
        "x": SimpleNamespace(iterator=Pointer()),
        "_cute_cs_add": lambda hi, lo, ll, value: (hi + value, lo, ll),
        "_cute_cs_not_finite": lambda hi, lo, ll: False,
        "_cute_cs_total": lambda hi, lo, ll: hi + lo + ll,
    }
    exec(compile(code, "<windows>", "exec"), names)
    return loaded, float(names["out"])  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("start", "stop", "step"),
    [
        # Windows of 1024 trips, the last one partial.
        (0, 5000, 1),
        # The loop's counter ends on its stop, 1023 below the largest Int32,
        # where a window of 1024 steps is 65536 past it: windows of the 15
        # steps that fit.
        (2147481600, 2147482624, 64),
        # No multiple of the step fits behind the stop: windows of one
        # step, which are the loop's own counter values.
        (2147483000, 2147483600, 64),
        # A start far below zero: ``stop - start`` is ``2**31``.
        (-(2**30), 2**30, 2**20),
        # A step of which 1024 do not fit 32 bits: a window of the two
        # steps that do, whose span is a multiple of the step (a product
        # of a clamped step would not be, and the last trip would move).
        (-2147483647, 0, 1073741823),
    ],
    ids=[
        "ordinary",
        "ends near INT32_MAX",
        "no room for a window",
        "wide range",
        "a wide step",
    ],
)
def test_the_windows_run_the_loops_trips_once_in_32_bits(
    start: int, stop: int, step: int
) -> None:
    """The window counter, a window's end and the trips inside it are
    computed in 32 bits.  Run on integers that wrap as the kernel's do, the
    windows load the offsets of the loop as written, each once and in
    order, and no counter leaves Int32 where the loop's own does not."""
    loaded, total = _trips(start, stop, step)
    assert loaded == list(range(start, stop, step))
    assert total == len(loaded)


def test_a_windows_span_is_bound_once_ahead_of_the_windows() -> None:
    code = _run(
        """
        total = cutlass.Float64(0.0)
        for offset in range(cutlass.Int32(0), cutlass.Int32(64), cutlass.Int32(8)):
            element = (x.iterator + cutlass.Int32(offset)).load()
            total = total + cutlass.Float64(element)
        out = total
        """
    )
    assert _SPAN_OF_64_BY_8 in code
    assert "in range(cutlass.Int32(0), cutlass.Int32(64), cs_span):" in code
    assert (
        "in range(cs_window, cute.math.min(cs_window + cs_span, cutlass.Int32(64)), "
        "cutlass.Int32(8)):"
    ) in code


def test_a_loop_inside_a_loop_restarts_from_the_sums_ahead_of_it() -> None:
    code = _run(
        """
        total = cutlass.Float64(0.0)
        for row in range(cutlass.Int32(0), cutlass.Int32(rows)):
            base = row * cutlass.Int32(64)
            for offset in range(cutlass.Int32(0), cutlass.Int32(64), cutlass.Int32(8)):
                element = (x.iterator + cutlass.Int32(base) + cutlass.Int32(offset)).load()
                total = total + cutlass.Float64(element)
            (y.iterator + cutlass.Int32(row)).store(total)
        """
    )
    # The outer loop stores; the inner one is taken, and its second run
    # starts from the sum the rows ahead of it left.
    tree = ast.parse(code)
    outer = tree.body[1]
    assert isinstance(outer, ast.For)
    assert [ast.unparse(s).split("\n")[0] for s in outer.body] == [
        "base = row * cutlass.Int32(64)",
        "cs_bad = cutlass.Boolean(False)",
        "total_cs_keep = total",
        _SPAN_OF_64_BY_8,
        "for cs_window in range(cutlass.Int32(0), cutlass.Int32(64), cs_span):",
        "if cs_bad:",
        "(y.iterator + cutlass.Int32(row)).store(total)",
    ]


def test_a_value_the_loop_carries_starts_the_second_run_from_a_copy() -> None:
    # A load issued a trip ahead, and a name the statements behind the loop
    # read: the first run's names keep what it left them.
    assert _run(
        """
        ahead = (x.iterator + cutlass.Int32(0)).load()
        total = cutlass.Float64(0.0)
        for offset in range(cutlass.Int32(0), cutlass.Int32(64), cutlass.Int32(8)):
            element = cutlass.Float32(ahead)
            ahead = (x.iterator + cutlass.Int32(offset) + cutlass.Int32(8)).load()
            total = total + cutlass.Float64(element)
        out = total + cutlass.Float64(element)
        """
    ) == _same(
        """
        ahead = (x.iterator + cutlass.Int32(0)).load()
        total = cutlass.Float64(0.0)
        cs_bad = cutlass.Boolean(False)
        total_cs_keep = total
        ahead_cs = ahead
        cs_span = cute.math.max(cutlass.Int32(1), cute.math.min(cutlass.Int32(1024), (cutlass.Int32(2147483647) - cute.math.max(cutlass.Int32(64), cutlass.Int32(0))) // cutlass.Int32(8))) * cutlass.Int32(8)
        for cs_window in range(cutlass.Int32(0), cutlass.Int32(64), cs_span):
            total_cs_hi = cutlass.Int32(-2147483648).bitcast(cutlass.Float32)
            total_cs_lo = cutlass.Float32(0.0)
            total_cs_ll = cutlass.Float32(0.0)
            for offset in range(cs_window, cute.math.min(cs_window + cs_span, cutlass.Int32(64)), cutlass.Int32(8)):
                element = cutlass.Float32(ahead)
                ahead = (x.iterator + cutlass.Int32(offset) + cutlass.Int32(8)).load()
                total_cs_hi, total_cs_lo, total_cs_ll = _cute_cs_add(total_cs_hi, total_cs_lo, total_cs_ll, element)
            cs_bad = cs_bad | _cute_cs_not_finite(total_cs_hi, total_cs_lo, total_cs_ll)
            total = total + _cute_cs_total(total_cs_hi, total_cs_lo, total_cs_ll)
        if cs_bad:
            total = total_cs_keep
            for offset_cs in range(cutlass.Int32(0), cutlass.Int32(64), cutlass.Int32(8)):
                element_cs = cutlass.Float32(ahead_cs)
                ahead_cs = (x.iterator + cutlass.Int32(offset_cs) + cutlass.Int32(8)).load()
                total = total + cutlass.Float64(element_cs)
        out = total + cutlass.Float64(element)
        """
    )


def test_a_widening_the_statements_behind_the_loop_read_stays() -> None:
    code = _run(
        """
        total = cutlass.Float64(0.0)
        for offset in range(cutlass.Int32(0), cutlass.Int32(64), cutlass.Int32(8)):
            element = (x.iterator + cutlass.Int32(offset)).load()
            wide = cutlass.Float64(element)
            total = total + wide
        out = total + wide
        """
    )
    assert "_cute_cs_add(total_cs_hi, total_cs_lo, total_cs_ll, element)" in code
    assert code.count("wide = cutlass.Float64(element)") == 1
    assert code.endswith("out = total + wide")


def test_a_term_that_reads_a_name_twice_is_typed_once() -> None:
    """``v = v + v``, thirty times: each name's type is read once, where
    reading both operands of every sum anew takes 2**30 reads."""
    chain = "\n".join(f"v{i + 1} = v{i} + v{i}" for i in range(30))
    code = _run(_loop(f"v0 = element\n{chain}\ntotal = total + cutlass.Float64(v30)"))
    assert "_cute_cs_add(total_cs_hi, total_cs_lo, total_cs_ll, v30)" in code


def _loop(body: str, *, ahead: str = "", behind: str = "out = total") -> str:
    return (
        f"{ahead}\ntotal = cutlass.Float64(0.0)\n"
        "for offset in range(cutlass.Int32(0), cutlass.Int32(64), cutlass.Int32(8)):\n"
        "    element = (x.iterator + cutlass.Int32(offset)).load()\n"
        + textwrap.indent(textwrap.dedent(body).strip("\n"), "    ")
        + f"\n{behind}\n"
    )


# Loops the pass leaves: each would change a result, or cannot be proved.
_LEFT = {
    # The loop runs a second time for a thread whose sum was not finite.
    "a store": _loop(
        """
        total = total + cutlass.Float64(element)
        (y.iterator + cutlass.Int32(offset)).store(element)
        """
    ),
    "an atomic": _loop(
        """
        total = total + cutlass.Float64(element)
        seen = cute.arch.atomic_add(counter, 1)
        """
    ),
    # Calls that the threads of the second run would make alone: a reduce
    # across a warp or a block, and an inline-asm block that is not proven
    # arithmetic.  Nothing in their names says so.
    "a reduce across a warp": _loop(
        """
        total = total + cutlass.Float64(element)
        folded = _cute_grouped_reduce_warp(element, lambda a, b: a + b, 0.0, 32)
        """
    ),
    "a shuffle across a warp": _loop(
        """
        total = total + cutlass.Float64(element)
        folded = cute.arch.warp_reduction_sum(element, threads_in_group=32)
        """
    ),
    "a reduce across a block": _loop(
        """
        total = total + cutlass.Float64(element)
        folded = _cute_grouped_reduce_block(element, lambda a, b: a + b, 0.0, 128)
        """
    ),
    "an inline-asm block that is not proven arithmetic": _loop(
        """
        total = total + cutlass.Float64(element)
        other = _cute_inline_asm_elementwise((element,), asm='st.global.f32 [$1], $0;', constraints='f,l', is_pure=False)
        """
    ),
    # The bounds are read again in the windows and by the second run.
    "a bound that reduces across a warp": (
        "total = cutlass.Float64(0.0)\n"
        "for offset in range(cutlass.Int32(0), "
        "cutlass.Int32(cute.arch.warp_reduction_sum(stop)), cutlass.Int32(8)):\n"
        "    element = (x.iterator + cutlass.Int32(offset)).load()\n"
        "    total = total + cutlass.Float64(element)\n"
        "out = total\n"
    ),
    "a call of no known purity": _loop(
        """
        total = total + cutlass.Float64(element)
        other = _cute_helper_of_another_pass(element)
        """
    ),
    # More terms a trip than a window holds.
    "a lane loop longer than a window": _loop(
        """
        for lane in range(2048):
            total = total + cutlass.Float64(element)
        """
    ),
    "a branch": _loop(
        """
        if flag:
            total = total + cutlass.Float64(element)
        """
    ),
    "a loop of an unknown trip count": _loop(
        """
        for lane in range(count):
            total = total + cutlass.Float64(element)
        """
    ),
    # A value the loop may or may not carry.
    "a value bound in a branch ahead of the loop": (
        "if flag:\n"
        "    last = cutlass.Float32(0.0)\n"
        + _loop(
            """
            last = cutlass.Float32(element)
            total = total + cutlass.Float64(element)
            """
        )
    ),
    # No fp32 term: an fp64 product, an integer, a term of unknown type.
    "an fp64 term": _loop(
        """
        wide = cutlass.Float64(element)
        total = total + cutlass.Float64(wide * wide)
        """
    ),
    "an integer term": _loop(
        """
        count = (n.iterator + cutlass.Int32(offset)).load()
        total = total + cutlass.Float64(count)
        """
    ),
    "a term of no known type": _loop("total = total + cutlass.Float64(other)"),
    # The accumulator is read, or written another way, inside the loop.
    "the sum read in the loop": _loop(
        """
        total = total + cutlass.Float64(element)
        ratio = cutlass.Float32(total)
        """
    ),
    "the sum scaled in the loop": _loop(
        """
        total = total + cutlass.Float64(element)
        total = total * cutlass.Float64(2.0)
        """
    ),
    "an fp32 accumulator": _loop(
        "total = total + cutlass.Float64(element)", ahead="total = cutlass.Float32(0.0)"
    ).replace("\ntotal = cutlass.Float64(0.0)\n", "\n", 1),
    # The term is read again where the accumulation stood.
    "a mask bound again behind its select": _loop(
        """
        mask = offset < limit
        wide = cutlass.Float64(element) if mask else cutlass.Float64(0)
        mask = offset < other
        total = total + wide
        """
    ),
    "bounds the loop stores": (
        "total = cutlass.Float64(0.0)\n"
        "for offset in range(cutlass.Int32(0), cutlass.Int32(stop), cutlass.Int32(8)):\n"
        "    element = (x.iterator + cutlass.Int32(offset)).load()\n"
        "    stop = cutlass.Int32(64)\n"
        "    total = total + cutlass.Float64(element)\n"
        "out = total\n"
    ),
    "a step of unknown sign": (
        "total = cutlass.Float64(0.0)\n"
        "for offset in range(cutlass.Int32(0), cutlass.Int32(64), step):\n"
        "    element = (x.iterator + cutlass.Int32(offset)).load()\n"
        "    total = total + cutlass.Float64(element)\n"
        "out = total\n"
    ),
}


# One case a rule of the module docstring: each is a way to a wrong result
# that only its own check stands against.
@pytest.mark.parametrize("name", list(_LEFT))
def test_other_loops_stay_as_they_are(name: str) -> None:
    assert _run(_LEFT[name]) == _same(_LEFT[name])


# --------------------------------------------------------------------------
# The knob and a kernel
# --------------------------------------------------------------------------


@helion.kernel(static_shapes=True)
def _row_sums(
    x: torch.Tensor, weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per row: the fp64 sums of ``x * weight`` (an fp32 product) and of
    ``x``, an accumulator a lane of the column block."""
    rows, cols = x.shape
    dot = torch.empty([rows], dtype=torch.float64, device=x.device)
    total = torch.empty([rows], dtype=torch.float64, device=x.device)
    block = hl.register_block_size(cols)
    for tile_r in hl.tile(rows):
        w = weight[tile_r]
        acc_dot = hl.zeros([tile_r, block], dtype=torch.float64)
        acc_total = hl.zeros([tile_r, block], dtype=torch.float64)
        for tile_c in hl.tile(cols, block_size=block):
            value = x[tile_r, tile_c]
            acc_dot = acc_dot + (value * w[:, None]).to(torch.float64)
            acc_total = acc_total + value.to(torch.float64)
        dot[tile_r] = torch.sum(acc_dot, dim=1)
        total[tile_r] = torch.sum(acc_total, dim=1)
    return dot, total


@helion.kernel(static_shapes=True)
def _fp32_row_sums(x: torch.Tensor) -> torch.Tensor:
    rows, cols = x.shape
    out = torch.empty([rows], dtype=torch.float32, device=x.device)
    for tile_r in hl.tile(rows):
        out[tile_r] = x[tile_r, :].sum(-1)
    return out


@helion.kernel(static_shapes=True)
def _scaled_fold(x: torch.Tensor) -> torch.Tensor:
    """A running fp64 value that each trip scales (an online softmax's
    sum): no sum of terms."""
    rows, cols = x.shape
    out = torch.empty([rows], dtype=torch.float64, device=x.device)
    block = hl.register_block_size(cols)
    for tile_r in hl.tile(rows):
        acc = hl.zeros([tile_r], dtype=torch.float64)
        for tile_c in hl.tile(cols, block_size=block):
            acc = acc * 0.5 + torch.sum(x[tile_r, tile_c], dim=-1)
        out[tile_r] = acc
    return out


# One thread a row with one lane a trip, and with four lanes a trip; and eight
# threads a row, whose partial sums a cross-thread reduce adds in fp64.
_LAYOUTS = {
    "one_lane": {"block_sizes": [1, 64]},
    "four_lanes": {"block_sizes": [1, 64], "cute_lane_unroll": 4},
    "eight_threads": {"block_sizes": [32, 8]},
}


def _config(layout: str, on: bool = True) -> helion.Config:
    return helion.Config(**_LAYOUTS[layout], cute_compensated_sums=on)


def test_the_knob_is_offered_where_an_fp64_sum_widens_fp32_values() -> None:
    args = (torch.empty(8, 5000), torch.empty(8))
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(_row_sums, args)
        spec = bound.config_spec
        assert spec.cute_compensated_sum_sites
        assert "cute_compensated_sums" in spec._flat_fields()
        assert spec.default_config().config["cute_compensated_sums"] is False
        groups = [
            group
            for group in spec.compiler_coverage_groups
            if group.key == "cute_compensated_sums"
        ]
        # Every carrier is a compiler seed, and its witness takes both sums.
        assert len(groups) == 1 and groups[0].witnesses
        for witness in groups[0].witnesses:
            on = helion.Config.from_dict(
                witness.carrier.config | {"cute_compensated_sums": True}
            )
            assert bound.to_code(on).count("_cute_cs_add(") == 2
        # No fp64 sum, or an fp64 value that is no sum of widened terms:
        # not offered, and rejected.
        for kernel in (_fp32_row_sums, _scaled_fold):
            other = cpu_bind(kernel, (torch.empty(8, 5000),)).config_spec
            assert not other.cute_compensated_sum_sites
            assert "cute_compensated_sums" not in other._flat_fields()
            with pytest.raises(helion.exc.InvalidConfig, match="requires an fp64 sum"):
                other.normalize({"cute_compensated_sums": True})


@pytest.mark.parametrize("layout", list(_LAYOUTS))
def test_the_kernel_sums_in_fp32_registers(layout: str) -> None:
    args = (torch.empty(8, 5000), torch.empty(8))
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(_row_sums, args)
        plain = bound.to_code(_config(layout, on=False))
        code = bound.to_code(_config(layout))
    assert "_cute_cs" not in plain
    assert code.count("_cute_cs_add(") == 2
    assert (
        "from helion._compiler.cute.compensated_sums_runtime import cs_add as _cute_cs_add"
        in code
    )
    # The loop the kernel wrote stays, for the threads that need it.
    assert code.count("if cs_bad:") == 1
    assert "acc_dot = acc_dot_cs_keep" in code


@helion.kernel(static_shapes=True)
def _cute_cs_add(
    x: torch.Tensor, weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_row_sums`` under the name of one of the pass's helpers."""
    rows, cols = x.shape
    dot = torch.empty([rows], dtype=torch.float64, device=x.device)
    total = torch.empty([rows], dtype=torch.float64, device=x.device)
    block = hl.register_block_size(cols)
    for tile_r in hl.tile(rows):
        w = weight[tile_r]
        acc_dot = hl.zeros([tile_r, block], dtype=torch.float64)
        acc_total = hl.zeros([tile_r, block], dtype=torch.float64)
        for tile_c in hl.tile(cols, block_size=block):
            value = x[tile_r, tile_c]
            acc_dot = acc_dot + (value * w[:, None]).to(torch.float64)
            acc_total = acc_total + value.to(torch.float64)
        dot[tile_r] = torch.sum(acc_dot, dim=1)
        total[tile_r] = torch.sum(acc_total, dim=1)
    return dot, total


def test_a_kernel_named_as_a_helper_keeps_its_fp64_statements() -> None:
    # The generated module defines the host function, by the kernel's name,
    # after it imported the helper of that name: the device calls the pass
    # writes would reach the host function.  The pass stays out, and the
    # knob changes nothing.
    assert _cute_cs_add.name in compensated_sums.HELPER_IMPORTS
    args = (torch.empty(8, 5000), torch.empty(8))
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(_cute_cs_add, args)
        plain = bound.to_code(_config("one_lane", on=False))
        code = bound.to_code(_config("one_lane"))
    assert "_cute_cs_total(" not in code and "cs_bad" not in code
    assert code == plain


def test_an_unversioned_aot_bundle_keeps_the_fp64_statements() -> None:
    # The sums are calls of ``compensated_sums_runtime``, imports that a
    # standalone export of an unversioned AOT bundle does not take, where
    # it takes every Helion import of this kernel's code without the knob.
    # A binding whose code such a bundle may hold renders the knob-off code
    # for a config that names the knob, and so does a stage of one, which
    # is rendered in an environment of its own while the kernel's waits
    # (``CompileEnvironment.owners``: a companion root's code is the
    # kernel's).
    args = (torch.empty(8, 5000), torch.empty(8))
    runtime = "helion._compiler.cute.compensated_sums_runtime"
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(_row_sums, args)
        on = bound.to_code(_config("one_lane"))
        plain = bound.to_code(_config("one_lane", on=False))
        assert runtime in on and runtime not in plain
        held = cpu_bind(_row_sums, args)
        held.config_spec.unversioned_aot_owner = True
        assert held.config_spec.unversioned_aot_code
        assert held.to_code(_config("one_lane")) == plain
        stage = cpu_bind(_row_sums, args)
        assert not stage.config_spec.unversioned_aot_code
        with held.env, held.env.suspend():
            assert CompileEnvironment.owners() == (held.env,)
            staged = stage.to_code(_config("one_lane"))
            assert staged == stage.to_code(_config("one_lane", on=False))
        assert runtime not in staged
        assert stage.to_code(_config("one_lane")) == on


# --------------------------------------------------------------------------
# GPU: the sums
# --------------------------------------------------------------------------

_ROWS, _COLS = 8, 5000


def _families() -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    generator = torch.Generator().manual_seed(0)
    normal = torch.randn(_ROWS, _COLS, generator=generator)
    weight = torch.randn(_ROWS, generator=generator)
    # Terms 60 binades apart in one row: more than an fp64 accumulator holds.
    exponents = torch.randint(-30, 30, (_ROWS, _COLS), generator=generator)
    spread = normal * torch.pow(torch.tensor(2.0), exponents)
    # A large value and its negative around small ones: the partial sums
    # fall by 2**40.
    cancel = normal.clone()
    cancel[:, 100] = 2.0**40
    cancel[:, 3000] = -(2.0**40)
    infinite = normal.clone()
    infinite[0, 17] = float("inf")
    infinite[1, 4000] = float("-inf")
    infinite[2, 5] = float("inf")
    infinite[2, 4999] = float("-inf")
    infinite[3, 1234] = float("nan")
    # Partial sums that leave fp32 and come back: finite in fp64.  Two of
    # one sign side by side, so that a thread with every column of a row
    # overflows at its second one; a thread with fewer columns either
    # overflows too or sums multiples of one value, exactly.
    large = torch.full((_ROWS, _COLS), 3.0e38)
    large[:, 2::4] = -3.0e38
    large[:, 3::4] = -3.0e38
    # A finite sum whose error-free addition passes through an infinity:
    # ``-3 * 2**103`` and then the largest fp32 number as two terms that
    # one accumulator adds one after the other.  ``hi`` stays finite and
    # the error is a NaN.  An accumulator's terms are neighbouring columns
    # with one thread a row (rows 0 to 3) and 32 columns apart with eight
    # threads a row (rows 4 to 7); in the other layout of each half the
    # partial sums leave fp32 or stay exact.
    edge = torch.zeros(_ROWS, _COLS)
    edge[:4, 0] = -3.0 * 2.0**103
    edge[:4, 1] = torch.finfo(torch.float32).max
    edge[4:, :32] = -3.0 * 2.0**103
    edge[4:, 32:64] = torch.finfo(torch.float32).max
    # Terms that fall as the registers fill, in one window of one
    # accumulator: the registers stand at 2**-8, 2**-16 and 2**-32 when the
    # last 256 terms come, each half an ulp of the third.  The fp64
    # statements add every term exactly.
    ladder = torch.zeros(_ROWS, _COLS)
    ladder[:, 0] = 1.0
    ladder[:, 1:257] = 2.0**-24
    ladder[:, 257:513] = 2.0**-40
    ladder[:, 513] = -255.0 / 256.0
    ladder[:, 514:770] = 2.0**-56
    ones = torch.ones(_ROWS)
    return {
        "normal": (normal, weight),
        "spread": (spread, weight),
        "cancel": (cancel, ones),
        "infinite": (infinite, ones),
        "large": (large, ones),
        "edge": (edge, ones),
        "ladder": (ladder, ones),
    }


def _exact(terms: torch.Tensor) -> torch.Tensor:
    """Each row's sum of its fp32 terms, correctly rounded to fp64."""
    return torch.tensor(
        [math.fsum(row) for row in terms.double().tolist()], dtype=torch.float64
    )


def _ulps(result: torch.Tensor, exact: torch.Tensor) -> torch.Tensor:
    spacing = torch.tensor(
        [math.ulp(value) for value in exact.tolist()], dtype=torch.float64
    )
    return (result - exact).abs() / spacing


@helion.kernel(static_shapes=True)
def _seeded_row_sums(x: torch.Tensor, seed: torch.Tensor) -> torch.Tensor:
    """Per row: ``seed`` and the fp64 sum of ``x``, an accumulator that
    starts from a widened fp32 value."""
    rows, cols = x.shape
    out = torch.empty([rows], dtype=torch.float64, device=x.device)
    block = hl.register_block_size(cols)
    for tile_r in hl.tile(rows):
        acc = seed[tile_r].to(torch.float64)
        for tile_c in hl.tile(cols, block_size=block):
            acc = acc + x[tile_r, tile_c].to(torch.float64).sum(-1)
        out[tile_r] = acc
    return out


@pytest.mark.cuda
@skipIfNotCUDA()
def test_cuda_a_sum_of_negative_zeros_keeps_its_sign() -> None:
    """A sum that starts at -0.0 and adds -0.0 alone is -0.0 in the fp64
    statements, and +0.0 once a +0.0 is among the terms or two terms
    cancel.  The registers' sum starts at -0.0 and their total keeps its
    sign (``cs_total``): the same bits."""
    x = torch.full((4, 5000), -0.0)
    x[1, 77] = 0.0
    x[3, 5], x[3, 4000] = 1.5, -1.5
    seed = torch.tensor([-0.0, -0.0, 0.0, -0.0])
    args = (x.to(DEVICE), seed.to(DEVICE))
    bound = _seeded_row_sums._bind_isolated(args)
    assert "_cute_cs_add(" in bound.to_code(_config("one_lane"))
    got = bound.compile_config(_config("one_lane"))(*args).cpu()
    reference = bound.compile_config(_config("one_lane", on=False))(*args).cpu()
    assert torch.signbit(reference).tolist() == [True, False, False, False]
    assert torch.equal(got.view(torch.int64), reference.view(torch.int64))


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("layout", list(_LAYOUTS))
def test_cuda_sums_match_the_fp64_statements_and_the_exact_sums(layout: str) -> None:
    probe = (
        torch.empty(_ROWS, _COLS, device=DEVICE),
        torch.empty(_ROWS, device=DEVICE),
    )
    bound = _row_sums._bind_isolated(probe)
    assert bound.to_code(_config(layout)).count("_cute_cs_add(") == 2
    compensated = bound.compile_config(_config(layout))
    plain = bound.compile_config(_config(layout, on=False))
    for name, (x, weight) in _families().items():
        got = [v.cpu() for v in compensated(x.to(DEVICE), weight.to(DEVICE))]
        reference = [v.cpu() for v in plain(x.to(DEVICE), weight.to(DEVICE))]
        if name in ("infinite", "large", "edge"):
            # A row whose fp32 registers are not finite runs the kernel's
            # own loop: the statements' sums, bit for bit.
            for value, ref in zip(got, reference, strict=True):
                both_nan = value.isnan() & ref.isnan()
                same = value.view(torch.int64) == ref.view(torch.int64)
                assert bool((same | both_nan).all()), (name, value, ref)
            if name in ("large", "edge"):
                assert bool(torch.isfinite(got[1]).all())
            continue
        if name == "ladder":
            # Within the bound of a window, 2**-43 of its largest partial
            # sum (about 1), and not at least as accurate as the statements:
            # with one thread a row the 770 terms are one window of one
            # accumulator, whose third register rounds the last 256 away
            # (2**-48, 4096 ulps of the sum), where the statements are exact.
            # (With eight threads a row each adds a part of the terms, and
            # neither sum is exact.)
            exact = _exact(x)
            for value, ref in zip(got, reference, strict=True):
                assert float((value - exact).abs().max()) <= 2.0**-43
                assert float((ref - exact).abs().max()) <= 2.0**-43
                if layout != "eight_threads":
                    assert bool((ref == exact).all())
                    assert float(_ulps(value, exact).max()) == 4096.0
            continue
        for value, ref, terms in zip(
            got, reference, (x * weight[:, None], x), strict=True
        ):
            exact = _exact(terms)
            error = float(_ulps(value, exact).max())
            worst = float(_ulps(ref, exact).max())
            if layout == "eight_threads":
                # Each thread adds a part of the terms, and neither sum is
                # exact.  Which is the closer depends on the terms: over 40
                # seeds this one was the further off in 3 of 80 ``spread``
                # and 4 of 80 ``cancel`` results, by up to 4 times (CPU
                # ``randn`` differs between x86 and AArch64, so one seed is
                # not one input).  What holds is the windows' bound: 2**-43
                # of each one's largest partial sum, which is at most the
                # sum of its terms' magnitudes.
                limit = 2.0**-43 * terms.double().abs().sum(dim=1)
                assert bool(((value - exact).abs() <= limit).all()), (name, error)
            else:
                # Rounded twice a window and once a thread's fold, where the
                # statements round at each term past 53 bits: no further from
                # the exact sum than they are, give or take those roundings.
                assert error <= max(worst, 8.0), (name, error, worst)
            if name == "normal":
                assert bool((value == ref).all()), name
