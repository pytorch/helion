"""Ahead-of-time C export of a CuTe kernel whose one runtime size is M
(``helion.experimental.cute_export``).

The module's own tests run on CPU: the C expressions of launch values, the
checks of the ranges of M, and the symbolic arguments.  The ``cuda``-marked
tests export a dynamic kernel by ranges and dispatch its launches by M.
"""

from __future__ import annotations

import operator
import re
from typing import TYPE_CHECKING
from typing import cast

import pytest
import sympy
import torch
from torch._dynamo.source import ConstantSource
from torch._guards import detect_fake_mode
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.export import Dim
from torch.fx.experimental.symbolic_shapes import DimDynamic
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.utils._sympy.functions import CeilDiv
from torch.utils._sympy.functions import FloorDiv
from torch.utils._sympy.functions import Max
from torch.utils._sympy.functions import Min

import helion
from helion._testing import DEVICE
from helion._testing import skipIfNotCUDA
from helion.experimental import cute_export
from helion.experimental.cute_export import CuteKernelRange
import helion.language as hl
from helion.runtime.cute import _c_export_dynamic

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.cpu_only


def _run_c(text: str, m: int) -> int:
    """The value of a C expression of ``int64_t m`` (``c_expression``), read
    as Python: ``INT64_C(n)`` is ``n`` and the helpers of
    ``C_EXPRESSION_HELPERS`` are ``//``, ``max`` and ``min``."""
    python = re.sub(r"INT64_C\((-?\d+)\)", r"(\1)", text)
    helpers = {
        "helion_cute_floor_div": operator.floordiv,
        "helion_cute_max": max,
        "helion_cute_min": min,
    }
    return eval(python, {**helpers, "m": m})


def test_c_expressions_compute_the_launch_values() -> None:
    """PyTorch's C++ printer with the launcher's spellings computes each
    launch value; what the base would print with a c10 or ATen function, a
    power, or a non-integer is refused."""
    m = sympy.Symbol("s0", integer=True, positive=True)
    for expr in (
        m,
        sympy.Integer(7),
        CeilDiv(m, 64),
        FloorDiv(m + 63, 64),
        3 * CeilDiv(m, 48) + 1,
        Max(CeilDiv(m, 128), 4),
        Min(m, 140000 - m),
        sympy.Max(m, 3, FloorDiv(m, 2)),
        2 * m * FloorDiv(m, 16),
        FloorDiv(-m, 3) + 5,
    ):
        text = _c_export_dynamic.c_expression(expr, m)
        assert "c10::" not in text and "std::" not in text and "L" not in text
        for value in (2, 63, 64, 65, 1000, 4097):
            assert _run_c(text, value) == int(expr.xreplace({m: value})), (expr, text)
    # The expression the hand-written emitter this replaced printed for a
    # ceiling division, as the launchers compiled it: the same function of M.
    text = _c_export_dynamic.c_expression(FloorDiv(m + 15, 16), m)
    assert text == "helion_cute_floor_div(INT64_C(15) + m, INT64_C(16))"
    old = "helion_cute_floor_div((INT64_C(15) + m), INT64_C(16))"
    assert all(_run_c(text, v) == _run_c(old, v) for v in range(2, 300))
    for refused in (sympy.sqrt(m), m**2, m / 2, sympy.Mod(m, 4), m + sympy.Symbol("n")):
        with pytest.raises(NotImplementedError, match="in C"):
            _c_export_dynamic.c_expression(refused, m)


def test_the_ranges_of_m_cover_the_program() -> None:
    check = _c_export_dynamic._check_ranges
    check([(2, 1023), (1024, None)], 2, None)
    check([(2, 100)], 2, 100)
    check([(2, 63), (64, 4096)], 16, 4096)
    with pytest.raises(NotImplementedError, match="sizes 0 and 1"):
        check([(1, None)], 1, None)
    with pytest.raises(ValueError, match="without gaps"):
        check([(2, 100), (102, None)], 2, None)
    with pytest.raises(ValueError, match="without gaps"):
        check([(2, None), (100, None)], 2, None)
    with pytest.raises(ValueError, match="end before"):
        check([(2, 100)], 2, None)
    with pytest.raises(ValueError, match="end before"):
        check([(2, 100)], 2, 101)
    with pytest.raises(ValueError, match="leave out"):
        check([(8, None)], 2, None)
    with pytest.raises(ValueError, match="outside the program"):
        check([(2, 7), (8, None)], 16, None)
    with pytest.raises(ValueError, match="empty"):
        check([(8, 4)], 2, 4)


def test_the_largest_served_m() -> None:
    largest = _c_export_dynamic._largest_served
    assert largest(2, 2**62, lambda m: m * 64 <= 2**31 - 1) == (2**31 - 1) // 64
    assert largest(2, 100, lambda m: True) == 100
    assert largest(2, 100, lambda m: False) is None


def test_a_launch_fits_over_every_m_of_its_range() -> None:
    """A range is served up to the largest M for which the launch fits over
    every M of the range, from the values' bounds over the interval: a grid
    value that rises past CUDA's limit and falls back (in bounds at both
    ends) stops the range where it first exceeds the limit, which point
    evaluation would miss; a divisor that reaches 0 stops it too; a value
    that cannot be bounded is refused."""
    m = sympy.Symbol("s0", integer=True, positive=True)
    one = sympy.Integer(1)
    peak = Min(m, 140000 - m)  # above 65535 for M from 65536 to 74464

    def fits(grid: tuple[sympy.Expr, ...], integers: tuple[sympy.Expr, ...] = ()):
        return lambda top: _c_export_dynamic._launch_fits(
            grid, integers, [], m, 2, top, None
        )

    assert int(peak.xreplace({m: 130000})) <= 65535  # each end is in bounds
    assert _c_export_dynamic._largest_served(2, 130000, fits((one, peak, one))) == 65535
    # The x axis takes 2**31 - 1; an integer argument, int64.
    assert _c_export_dynamic._largest_served(2, 2**40, fits((m, one, one))) == 2**31 - 1
    assert (
        _c_export_dynamic._largest_served(2, 2**62, fits((one, one, one), (m * 4,)))
        == (2**63 - 1) // 4
    )
    # The tensors within the index type's reach: 64 * M elements of int32.
    layouts = [((None, 64), (64, 1), torch.float32)]
    assert (
        _c_export_dynamic._largest_served(
            2,
            2**40,
            lambda top: _c_export_dynamic._launch_fits(
                (one, one, one), (), layouts, m, 2, top, 2**31 - 1
            ),
        )
        == (2**31 - 1) // 64
    )
    # A divisor that is 0 at an M of the interval does not fit, even where an
    # outer min bounds the quotient; nor where it reaches 0 later in the range.
    for divided in (FloorDiv(100, m - 2), 1 + Min(64, FloorDiv(100, m - 2))):
        assert not _c_export_dynamic._launch_fits(
            (divided, one, one), (), [], m, 2, 128, None
        )
    later = (one, one, one)
    integer = (FloorDiv(1000, 100 - m),)
    assert _c_export_dynamic._largest_served(2, 200, fits(later, integer)) == 99
    with pytest.raises(NotImplementedError, match="cannot bound"):
        _c_export_dynamic._launch_fits(
            (sympy.Symbol("n", integer=True), one, one), (), [], m, 2, 100, None
        )


def test_symbolic_arguments_hold_one_symbol() -> None:
    """symbolic_arguments reads M from torch.export's dynamic_shapes: one
    Dim, reused wherever M appears, in a dict or a tuple per tensor."""
    x = torch.empty(40, 16)
    y = torch.empty(40, 8).t()
    M = Dim("M", min=2, max=4096)
    fakes = cute_export.symbolic_arguments((x, y, 3), ({0: M}, (None, M), None))
    fx, fy, n = fakes
    assert n == 3
    assert isinstance(fx.shape[0], torch.SymInt) and fx.shape[1] == 16
    assert fx.stride() == (16, 1) and fy.stride() == (1, 8)
    symbol, size = _c_export_dynamic._single_symbol(fakes)
    assert fy.shape[1].node.expr == symbol and size.node.hint == 40
    bounds = size.node.shape_env.bound_sympy(symbol)
    assert (int(bounds.lower), int(bounds.upper)) == (2, 4096)
    # An unset max is unbounded.
    (unbounded,) = cute_export.symbolic_arguments((x,), ({0: Dim("M", min=2)},))
    symbol, size = _c_export_dynamic._single_symbol((unbounded,))
    assert (
        _c_export_dynamic._finite(size.node.shape_env.bound_sympy(symbol).upper) is None
    )
    refusals = [
        ((x, torch.empty(8, 4)), ({0: M}, {0: M}), "differ in size"),
        ((x,), ({0: Dim("M", min=1)},), "min is 1: give min=2"),
        ((x,), ({0: Dim("M")},), "min is 0: give min=2"),
        ((x,), ({0: Dim("M", min=2, max=16)},), "lies outside"),
        ((x, x), ({0: M}, {0: Dim("N", min=2)}), "one Dim"),
        ((x,), ({0: 2 * M},), "derived dimension"),
        ((x,), ({0: Dim.AUTO},), "not the hint"),
        ((x,), ({1: Dim.STATIC},), "not the hint"),
        ((x,), (None,), "needs M"),
        ((x,), ({0: M}, None), "one dynamic_shapes entry per argument"),
        ((x, 3), ({0: M}, {0: M}), "not a tensor"),
        ((x,), ((M,),), "names 1 dimensions"),
        ((x,), ({2: M},), "no dimension 2"),
    ]
    for args, shapes, message in refusals:
        with pytest.raises(ValueError, match=message):
            cute_export.symbolic_arguments(args, shapes)
    # A dimension that is an expression of M is not one the export can check.
    (fake,) = cute_export.symbolic_arguments((x,), ({0: M},))
    with detect_fake_mode((fake,)):
        doubled = torch.cat([fake, fake])
    with pytest.raises(NotImplementedError, match="runtime size or static"):
        _c_export_dynamic._single_symbol((fake, doubled))


@helion.kernel(backend="cute", autotune_effort="none", static_shapes=False)
def _first_of(xs: list[torch.Tensor]) -> torch.Tensor:
    out = torch.empty_like(xs[0])
    for tile_m, tile_n in hl.tile(out.size()):
        out[tile_m, tile_n] = xs[0][tile_m, tile_n] + 1.0
    return out


def test_symbolic_tensors_in_a_container_are_refused(tmp_path: Path) -> None:
    """An export by ranges of M takes its tensors as direct arguments: one
    whose tensors are in a container is refused, saying so."""
    (fake,) = cute_export.symbolic_arguments(
        (torch.empty(8, 4),), ({0: Dim("M", min=2)},)
    )
    with pytest.raises(NotImplementedError, match="argument 0 holds tensors"):
        cute_export.export_cute_kernel_to_c(
            _first_of, ([fake],), None, tmp_path, "first"
        )


# --- Exports of real kernels -------------------------------------------------


@helion.kernel(backend="cute", autotune_effort="none", static_shapes=False)
def _rows(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile([m, n]):
        out[tile_m, tile_n] = x[tile_m, tile_n] * 2.0 + bias[tile_n]
    return out


_SMALL = helion.Config(block_sizes=[16, 32])
_LARGE = helion.Config(block_sizes=[64, 32])


@pytest.mark.cuda
@skipIfNotCUDA()
def test_a_dynamic_kernel_dispatches_its_ranges_by_m(tmp_path: Path) -> None:
    """One launch per config, compiled once for its ranges: the dispatch runs
    each M with the launch of its range, at that M's grid, and refuses an M
    outside every range."""
    x = torch.randn(100, 64, device=DEVICE)
    bias = torch.randn(64, device=DEVICE)
    args = cute_export.symbolic_arguments(
        (x, bias), ({0: Dim("M", min=2, max=4096)}, None)
    )
    export = cute_export.export_cute_kernel_to_c(
        _rows,
        args,
        [(2, 127, _SMALL), (128, 511, _LARGE), (512, None, _SMALL)],
        tmp_path,
        "rows",
    )
    assert export.ranges == (
        CuteKernelRange(2, 127, 0),
        CuteKernelRange(128, 511, 1),
        CuteKernelRange(512, 4096, 0),
    )
    assert export.bounds == (2, 4096)
    assert len(export.launches) == 2
    assert export.m == (0, 0) and export.scalars == ()
    assert all(launch.host_function is not None for launch in export.launches)
    assert [(t.index, t.shape, t.stride) for t in export.tensors] == [
        (0, (None, 64), (64, 1)),
        (1, (64,), (1,)),
        (2, (None, 64), (64, 1)),
    ]
    for launch in export.launches:
        files = (launch.object_path, launch.header_path)
        assert all(path.is_file() for path in files)
        holding_m = [t for t in launch.tensors if t.index in (0, 2)]
        assert all(t.runtime_layout for t in holding_m)
        for m in (2, 100, 300, 4096):
            assert tuple(_run_c(text, m) for text in launch.grid) == launch.grid_at(m)
            assert {
                index: _run_c(text, m) for index, text in launch.integer_arguments
            } == launch.integer_arguments_at(m)
    for m in (2, 17, 127, 128, 300, 512, 1000):
        a = torch.randn(m, 64, device=DEVICE)
        out = torch.empty_like(a)
        export.launch(a, bias, out)
        torch.testing.assert_close(out, a * 2.0 + bias)
    with pytest.raises(ValueError, match="outside the exported range"):
        export.launch(
            torch.randn(4097, 64, device=DEVICE),
            bias,
            torch.empty(4097, 64, device=DEVICE),
        )
    with pytest.raises(ValueError, match="layout or alignment"):
        export.launch(
            a, bias, torch.empty(1000, 64, device=DEVICE).t().contiguous().t()
        )


@helion.kernel(backend="cute", autotune_effort="none", static_shapes=False)
def _specialized_rows(x: torch.Tensor) -> torch.Tensor:
    m = hl.specialize(x.size(0))
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile([m, x.size(1)]):
        out[tile_m, tile_n] = x[tile_m, tile_n] + 1.0
    return out


@pytest.mark.cuda
@skipIfNotCUDA()
def test_a_kernel_that_specializes_m_is_refused(tmp_path: Path) -> None:
    x = torch.randn(100, 64, device=DEVICE)
    args = cute_export.symbolic_arguments((x,), ({0: Dim("M", min=2)},))
    with pytest.raises(NotImplementedError, match="keep the runtime size"):
        cute_export.export_cute_kernel_to_c(
            _specialized_rows, args, [(2, None, _SMALL)], tmp_path, "specialized"
        )


@helion.kernel(backend="cute", autotune_effort="none", static_shapes=False)
def _specialized_quotient(x: torch.Tensor) -> torch.Tensor:
    blocks = hl.specialize(x.size(0) // 64)
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile(x.size()):
        out[tile_m, tile_n] = x[tile_m, tile_n] + blocks
    return out


@helion.kernel(backend="cute", autotune_effort="none", static_shapes=False)
def _host_branch(x: torch.Tensor) -> torch.Tensor:
    extra = 1 if x.size(0) > 64 else 0
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile(x.size()):
        out[tile_m, tile_n] = x[tile_m, tile_n] + extra
    return out


@helion.kernel(backend="cute", autotune_effort="none", static_shapes=False)
def _columns_from_four(x: torch.Tensor) -> torch.Tensor:
    rest = x[:, 4:]
    out = torch.empty_like(rest)
    for tile_m, tile_n in hl.tile(rest.size()):
        out[tile_m, tile_n] = rest[tile_m, tile_n] + 1.0
    return out


@pytest.mark.cuda
@skipIfNotCUDA()
def test_code_that_rests_on_the_example_m_is_refused(tmp_path: Path) -> None:
    """A binding whose code holds for the example's M alone is refused: an
    hl.specialize of an expression of M, and a comparison of M decided at
    the example's; so is a launch tensor at an offset into an argument,
    whose alignment could change with M."""
    x = torch.randn(100, 64, device=DEVICE)
    args = cute_export.symbolic_arguments((x,), ({0: Dim("M", min=2, max=256)},))
    for kernel, message in (
        (_specialized_quotient, "specializes an expression"),
        (_host_branch, "rests on|decides"),
        (_columns_from_four, "offset"),
    ):
        with pytest.raises(NotImplementedError, match=message):
            cute_export.export_cute_kernel_to_c(
                kernel, args, [(2, None, _SMALL)], tmp_path, "refused"
            )


@pytest.mark.cuda
@skipIfNotCUDA()
def test_the_export_serves_the_program_m_at_the_stated_alignment(
    tmp_path: Path,
) -> None:
    """One config serves every M of the program, the range clipped to its
    smallest M, and a per-argument input_alignment of None is the element
    size."""
    x = torch.randn(100, 64, device=DEVICE)
    bias = torch.randn(64, device=DEVICE)
    args = cute_export.symbolic_arguments(
        (x, bias), ({0: Dim("M", min=16, max=4096)}, None)
    )
    export = cute_export.export_cute_kernel_to_c(
        _rows, args, _SMALL, tmp_path, "rows", input_alignment=[None, 16]
    )
    assert export.bounds == (16, 4096)
    assert export.ranges == (CuteKernelRange(16, 4096, 0),)
    alignments = {t.index: t.alignment for t in export.launches[0].tensors}
    assert alignments[0] == 4 and alignments[1] == 16
    with pytest.raises(ValueError, match="outside the exported range"):
        export.launch(
            torch.randn(8, 64, device=DEVICE), bias, torch.empty(8, 64, device=DEVICE)
        )
    a = torch.randn(17, 64, device=DEVICE)
    out = torch.empty_like(a)
    export.launch(a, bias, out)
    torch.testing.assert_close(out, a * 2.0 + bias)


@helion.kernel(backend="cute", autotune_effort="none", static_shapes=False)
def _masked_sum(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    assert x.size(0) == y.size(0)
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile(x.size()):
        first_row_zero = hl.load(
            x, [tile_m, tile_n], extra_mask=tile_m.index[:, None] > 0
        )
        out[tile_m, tile_n] = first_row_zero + y[tile_m, tile_n]
    return out


@pytest.mark.cuda
@skipIfNotCUDA()
def test_facts_that_hold_for_every_m_are_kept(tmp_path: Path) -> None:
    """Facts of M whose truth does not change over the served M do not
    refuse the export: a masked load's M == 0 (false throughout), and two
    arguments' M asserted equal."""
    x = torch.randn(100, 64, device=DEVICE)
    y = torch.randn(100, 64, device=DEVICE)
    M = Dim("M", min=2, max=512)
    args = cute_export.symbolic_arguments((x, y), ({0: M}, {0: M}))
    export = cute_export.export_cute_kernel_to_c(
        _masked_sum, args, [(2, None, _SMALL)], tmp_path, "masked"
    )
    for m in (2, 37, 512):
        a = torch.randn(m, 64, device=DEVICE)
        b = torch.randn(m, 64, device=DEVICE)
        out = torch.empty_like(a)
        export.launch(a, b, out)
        expected = a + b
        expected[0] = b[0]
        torch.testing.assert_close(out, expected)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_a_program_guard_on_m_refuses_the_export(tmp_path: Path) -> None:
    """A comparison of M the program's shape environment already decided
    holds at the example's M alone: the export refuses it."""
    x = torch.randn(100, 64, device=DEVICE)
    bias = torch.randn(64, device=DEVICE)
    args = cute_export.symbolic_arguments(
        (x, bias), ({0: Dim("M", min=2, max=256)}, None)
    )
    size = cast("torch.Tensor", args[0]).size(0)
    # An earlier get_axioms() caches the axioms the guard below adds to.
    assert isinstance(size, torch.SymInt)
    size.node.shape_env.get_axioms()
    assert bool(size != 64)
    with pytest.raises(NotImplementedError, match="shape environment decides"):
        cute_export.export_cute_kernel_to_c(
            _rows, args, [(2, None, _SMALL)], tmp_path, "guarded"
        )
    # A deferred runtime assert, as torch.export records a torch._check.
    shape_env = ShapeEnv(prefer_deferred_runtime_asserts_over_guards=True)
    symbol = shape_env.create_symbol(
        100, ConstantSource("m"), dynamic_dim=DimDynamic.DYNAMIC
    )
    shape_env.constrain_symbol_range(symbol, compiler_min=2, compiler_max=256)
    m = shape_env.create_symintnode(symbol, hint=100)
    shape_env.get_axioms()
    torch._check(m != 64)
    with FakeTensorMode(shape_env=shape_env):
        checked = (
            torch.empty_strided((m, 64), (64, 1), device=DEVICE),
            torch.empty(64, device=DEVICE),
        )
    with pytest.raises(NotImplementedError, match="shape environment decides"):
        cute_export.export_cute_kernel_to_c(
            _rows, checked, [(2, None, _SMALL)], tmp_path, "checked"
        )
