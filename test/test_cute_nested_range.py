"""CPU checks for the native CuTe induction type of nested grid and tile loops."""

from __future__ import annotations

import ast
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch

pytest.importorskip("cutlass")

import helion
from helion._testing import skipIfRefEagerMark
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_offline import compile_offline
from helion._testing.cute_thread_simulator import execute_pointwise_thread_program
from helion.autotuner.config_fragment import IntegerFragment
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

pytestmark = [
    pytest.mark.cpu_only,
    pytest.mark.cpu_render,
    skipIfRefEagerMark("checks native CuTe loop widths"),
]


def _render(kernel: helion.Kernel, *args: object) -> str:
    return cpu_bind(kernel, args).to_code(helion.Config(block_sizes=[]))


def _range_guard(code: str) -> Callable[[int | float], bool]:
    """Evaluate the single-bound trap predicate before the emitted range."""
    device = next(n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef))
    guard = next(
        n for n in device.body if isinstance(n, ast.If) and "trap;" in ast.unparse(n)
    )
    assert guard.lineno < next(n.lineno for n in device.body if isinstance(n, ast.For))
    (operand,) = {n.id for n in ast.walk(guard.test) if isinstance(n, ast.Name)} - {
        "cutlass"
    }
    predicate = compile(ast.Expression(guard.test), "<device-range>", "eval")
    dsl = SimpleNamespace(Float64=float, Uint64=lambda v: int(v) % (2**64))
    return lambda value: eval(predicate, {operand: value, "cutlass": dsl})


@helion.kernel(backend="cute")
def loaded_bound(bounds, x, out):
    for row in hl.grid(2):
        for tile in hl.tile(bounds[0], block_size=4):
            out[row, tile] = torch.gather(
                x[row, tile], 0, (tile.index - tile.begin).to(torch.int64)
            )
    return out


def test_nested_range_uses_the_unsigned_value_of_a_loaded_bound() -> None:
    out = torch.empty(2, 4)
    x = torch.empty_like(out)
    code = _render(loaded_bound, torch.tensor([4], dtype=torch.uint64), x, out)
    fails = _range_guard(code)
    # The DSL loads PyTorch uint64 storage through its signed Int64 carrier.
    assert not fails(4) and fails(2**31) and fails(-(2**63)) and fails(-1)
    assert "trap;" not in _render(
        loaded_bound, torch.tensor([4], dtype=torch.int32), x, out
    )


def test_nested_range_keeps_float_conversion_toward_zero() -> None:
    x = torch.arange(1, 9, dtype=torch.float32).reshape(2, 4)
    out = torch.zeros_like(x)
    code = _render(loaded_bound, torch.tensor([4.0], dtype=torch.float64), x, out)
    fails = _range_guard(code)
    assert not any(fails(v) for v in (4.5, 2**31 - 0.5, -(2**31) - 0.5))
    assert all(fails(v) for v in (2**31, -(2**31) - 1, float("inf"), float("nan")))

    got, _ = execute_pointwise_thread_program(
        code, (torch.tensor([3.5], dtype=torch.float64), x, out), expected_writes=6
    )
    torch.testing.assert_close(
        got, torch.tensor([[1.0, 2.0, 3.0, 0.0], [5.0, 6.0, 7.0, 0.0]])
    )


def test_nested_range_proves_only_an_input_dimension_fits() -> None:
    @helion.kernel(backend="cute")
    def local_bound(x, out, n):
        local = x.new_empty((0, n + 1))
        for row in hl.grid(2):
            for tile in hl.tile(local.size(1), block_size=4):
                out[row, tile] = torch.gather(
                    x[row, tile], 0, (tile.index - tile.begin).to(torch.int64)
                )
        return out

    @helion.kernel(backend="cute")
    def input_bound(x, out):
        _, cols = out.size()
        for row in hl.grid(2):
            for tile in hl.tile(cols, block_size=4):
                out[row, tile] = torch.gather(
                    x[row, tile], 0, (3 - (tile.index - tile.begin)).to(torch.int64)
                )
        return out

    out = torch.empty(2, 4)
    code = _render(local_bound, out, out, 3)
    fails = _range_guard(code)
    assert not fails(4) and fails(2**31)
    x = torch.arange(8, dtype=torch.float32).reshape_as(out)
    input_code = _render(input_bound, x, out)
    assert "trap;" not in input_code
    got, _ = execute_pointwise_thread_program(input_code, (x, out))
    torch.testing.assert_close(got, x.flip(1))


def test_nested_step_requires_a_representable_magnitude() -> None:
    @helion.kernel(backend="cute")
    def literal(out, step: hl.constexpr):
        for row in hl.grid(2):
            for col in hl.grid(1, 0, step=step):
                out[row, col] = 9
        return out

    @helion.kernel(backend="cute")
    def dynamic(x, out, step):
        for row in hl.grid(2):
            for col in hl.grid(1, 0, step=step):
                for tile in hl.tile(4, block_size=4):
                    out[row, tile] = torch.gather(
                        x[col, tile], 0, (tile.index - tile.begin).to(torch.int64)
                    )
        return out

    out = torch.empty(2, 4)
    with pytest.raises(helion.exc.BackendUnsupported, match="magnitude of the step"):
        _render(literal, out, -(2**31))
    assert "trap;" not in _render(literal, out, -3)
    fails = _range_guard(_render(dynamic, out, out.clone(), -3))
    assert fails(0) and fails(-(2**31))
    assert not fails(-(2**31) + 1) and not fails(-3)


def test_plain_nested_dynamic_range_keeps_its_existing_lowering() -> None:
    @helion.kernel(backend="cute")
    def fill(out, lo, hi):
        for row in hl.grid(2):
            for tile in hl.tile(lo, hi, block_size=4):
                out[row, tile.index - tile.begin] = 7
        return out

    args = (torch.zeros(2, 4), 4, 8)
    code = _render(fill, *args)
    assert "trap;" not in code
    result, _ = execute_pointwise_thread_program(code, args)
    torch.testing.assert_close(result, torch.full_like(result, 7))


def test_gather_nested_steps_cannot_wrap_the_final_increment() -> None:
    @helion.kernel(backend="cute")
    def stepped(x, out, lo, hi, step):
        for row in hl.grid(2):
            for col in hl.grid(lo, hi, step=step):
                for t in hl.tile(4, block_size=4):
                    ids = (t.index - t.begin).to(torch.int64)
                    out[row, t] = torch.gather(x[row, t], 0, ids) + col
        return out

    limit = 2**31 - 1
    x = torch.arange(8, dtype=torch.int32).reshape(2, 4)
    out = torch.full_like(x, -1)
    code = _render(stepped, x, out, 1, 3, limit)
    device = next(n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef))
    guard = next(
        n for n in device.body if isinstance(n, ast.If) and "trap;" in ast.unparse(n)
    )
    counter = next(n for n in device.body if isinstance(n, ast.For))
    # Python's range does not model an overflowing CuTe backedge. Verify its
    # actual induction type as well as executing the emitted coordinates.
    assert guard.lineno < counter.lineno and "cutlass.Int64(0)" in ast.unparse(
        counter.iter
    )
    reject = compile(ast.Expression(guard.test), "<gather-bounds>", "eval")
    assert eval(reject, {"lo": 1, "hi": limit + 1, "step": limit})
    for lo, hi, step in ((1, 3, limit), (3, 1, -limit), (3, 1, limit), (1, 3, -limit)):
        nonempty = bool(range(lo, hi, step))
        got, _ = execute_pointwise_thread_program(
            code,
            (x, out.clone(), lo, hi, step),
            expected_writes=x.numel() if nonempty else 0,
        )
        torch.testing.assert_close(got, x + lo if nonempty else out)


def test_gather_tile_near_int32_stop_keeps_its_implicit_step() -> None:
    @helion.kernel(backend="cute")
    def tiled(x, out, sibling_out, lo, hi):
        for row in hl.grid(2):
            for t in hl.tile(lo, hi, block_size=4):
                position = t.index - t.begin
                out[row, position] = torch.gather(
                    x[row, t], 0, (position * 0).to(torch.int64)
                )
            # Widen the shared thread axis so each gather thread owns one lane.
            for sibling in hl.tile(128, block_size=128):
                sibling_out[row, sibling] = sibling.index + 1
        return out

    x = torch.tensor([[7], [9]], dtype=torch.int32)
    out = torch.zeros(2, 4, dtype=torch.int32)
    sibling_out = torch.empty(2, 128, dtype=torch.int32)
    args = (x, out, sibling_out, 2**31 - 3, 2**31 - 1)
    code = _render(tiled, *args)
    device = next(n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef))
    counter = next(n for n in device.body if isinstance(n, ast.For))
    assert "cutlass.Int64(" in ast.unparse(counter.iter)
    got, _ = execute_pointwise_thread_program(code, args, expected_writes=260)
    torch.testing.assert_close(
        got, torch.tensor([[7, 7, 0, 0], [9, 9, 0, 0]], dtype=torch.int32)
    )
    torch.testing.assert_close(
        sibling_out, torch.arange(1, 129, dtype=x.dtype).expand(2, -1)
    )


def test_loaded_nested_begin_uses_the_native_counter_for_its_mask() -> None:
    @helion.kernel(backend="cute", index_dtype=torch.int32)
    def fill(bounds, out):
        for row in hl.grid(2):
            for tile in hl.tile(bounds[0], bounds[1], block_size=4):
                out[row, 1 + (tile.index & 3)] = 7
        return out

    bounds = torch.tensor([2**32, 2**32 + 4])
    out = torch.full((2, 6), -11, dtype=torch.int32)
    got, _ = execute_pointwise_thread_program(
        _render(fill, bounds, out), (bounds, out), expected_writes=8
    )
    torch.testing.assert_close(
        got, torch.tensor([[-11, 7, 7, 7, 7, -11]] * 2, dtype=out.dtype)
    )


@pytest.mark.parametrize("threads", [1, 4])
def test_uint32_nested_tile_masks_lanes_at_the_signed_boundary(threads: int) -> None:
    @helion.kernel(backend="cute", index_dtype=torch.uint32)
    def fill(begin, out):
        for row in hl.grid(2):
            for tile in hl.tile(begin[0], 2**31 - 1):
                out[row, tile.index & 3] = 7
        return out

    args = (torch.tensor([2**31 - 2], dtype=torch.int32), torch.full((2, 4), -11))
    code = cpu_bind(fill, args).to_code(
        helion.Config(block_sizes=[4], num_threads=[threads])
    )
    # Python range visits just the first tile. Model its signed serial lane
    # addition at the native width; the cooperative layout adds a Uint32 tid.
    with np.errstate(over="ignore"):
        got, _ = execute_pointwise_thread_program(
            code, args, int32=np.int32, expected_writes=2
        )
    torch.testing.assert_close(got, torch.tensor([[-11, -11, 7, -11]] * 2))


def test_static_nested_range_requires_a_representable_last_increment() -> None:
    """The Int32 counter of a nested range takes one more step after the last
    iteration.  A static range of several iterations is refused when that
    step passes Int32: the counter would wrap below the stop, and the loop
    would not end there.  A range of one iteration has no counter to step."""

    @helion.kernel(backend="cute", static_shapes=True)
    def fill(out, lo: hl.constexpr, hi: hl.constexpr):
        for row in hl.grid(2):
            for tile in hl.tile(lo, hi, block_size=4):
                out[row, tile.index - tile.begin] = 7
        return out

    @helion.kernel(backend="cute", static_shapes=True)
    def stepped(x, out, lo: hl.constexpr, hi: hl.constexpr, step: hl.constexpr):
        for row in hl.grid(x.size(0)):
            for col in hl.grid(lo, hi, step=step):
                out[row, col] = x[row, col] + 1
        return out

    top = 2**31
    # Two tiles: the counter leaves the second one at 2**31 + 2.
    with pytest.raises(
        helion.exc.BackendUnsupported, match="increment after its last iteration"
    ):
        _render(fill, torch.empty(2, 4), top - 6, top - 1)
    # One tile, which the counter leaves at 2**31 - 1, the stop itself.
    args = (torch.full((2, 4), -1.0), top - 5, top - 1)
    code = _render(fill, *args)
    assert f"range(cutlass.Int32({top - 5}), cutlass.Int32({top - 1})," in code
    result, _ = execute_pointwise_thread_program(code, args)
    torch.testing.assert_close(result, torch.full((2, 4), 7.0))
    # One padded tile, whose step would pass Int32, is no loop in the device
    # code: the DSL compiles a single static iteration to its body.
    code = _render(fill, torch.empty(2, 4), top - 2, top - 1)
    assert f"range(cutlass.Int32({top - 2}), cutlass.Int32({top - 1})," in code
    # A bool is the integer it stands for.
    with pytest.raises(
        helion.exc.BackendUnsupported,
        match=rf"range\(0, {top - 1}, 4\): the counter's increment after",
    ):
        _render(fill, torch.empty(2, 4), False, top - 1)

    # One byte of storage stands in for a row of 2**31 - 1 columns.
    x = torch.zeros((1, 1), dtype=torch.int8).expand(1, top - 1)
    # CuTe walks a descending range as an ascending one from its stop, so
    # the counter of the second range passes Int32 at the range's start.
    for lo, hi, step in ((0, top - 1, 3), (top - 2, -1, -3)):
        with pytest.raises(
            helion.exc.BackendUnsupported, match="increment after its last iteration"
        ):
            _render(stepped, x, x, lo, hi, step)
    # The counters of these end at 2**31 - 2 and 2**31 - 3.
    for lo, hi, step in ((0, top - 2, 3), (top - 3, -1, -3)):
        code = _render(stepped, x, x, lo, hi, step)
        assert (
            f"range(cutlass.Int32({lo}), cutlass.Int32({hi}), cutlass.Int32({step}))"
            in code
        )


def test_nested_block_size_must_fit_int32() -> None:
    """A block size is the step of its range.  Past Int32 it is another step
    once narrowed, Int32(2**31) being -2**31: the range is walked downwards
    and the tiles it should run are skipped, whatever its bounds.  A range
    that is known to be empty is left alone."""

    @helion.kernel(backend="cute", static_shapes=True)
    def one_tile(out, lo: hl.constexpr, hi: hl.constexpr, block: hl.constexpr):
        for row in hl.grid(2):
            for tile in hl.tile(lo, hi, block_size=block):
                out[row] = tile.begin + 7
        return out

    @helion.kernel(backend="cute", static_shapes=True)
    def runtime_end(out, n, block: hl.constexpr):
        for row in hl.grid(2):
            for tile in hl.tile(0, n, block_size=block):
                out[row] = tile.begin + 7
        return out

    @helion.kernel(backend="cute", static_shapes=True)
    def tunable_block(out):
        width = hl.register_tunable("width", IntegerFragment(0, 2**31, 4))
        for row in hl.grid(2):
            for tile in hl.tile(0, 1, block_size=width):
                out[row] = tile.begin + 7
        return out

    @helion.kernel(backend="cute", static_shapes=True)
    def tunable_gather(x, ids, out):
        width = hl.register_tunable("width", IntegerFragment(1, 2**31, 4))
        for row in hl.grid(2):
            for tile in hl.tile(0, 1, block_size=width):
                out[row, tile.index - tile.begin] = torch.gather(
                    x[row, tile], 0, ids[row, tile]
                )
        return out

    top = 2**31
    marks = torch.zeros(2, dtype=torch.int32)
    refused = pytest.raises(
        helion.exc.BackendUnsupported, match="magnitude of the step must fit"
    )
    # The second begins below zero, where the counter's own step would fit.
    for lo, hi in ((0, 1), (-1, 0)):
        with refused:
            _render(one_tile, marks, lo, hi, top)
        assert "cutlass.Int32(_BLOCK_SIZE_1)" in _render(
            one_tile, marks, lo, hi, top - 1
        )
    with refused:
        _render(runtime_end, marks, 1, top)
    assert "cutlass.Int32(_BLOCK_SIZE_1)" in _render(runtime_end, marks, 1, top - 1)
    # No tile to run, with any step.
    assert "cutlass.Int32(_BLOCK_SIZE_1)" in _render(one_tile, marks, 0, 0, top)

    # A block size that the kernel takes from a tunable is an expression of
    # the config, not a number: it is refused where it is resolved, and so
    # is a value of zero, which would not advance the counter.
    bound = cpu_bind(tunable_block, (marks,))
    for width in (top, 0):
        with pytest.raises(
            helion.exc.BackendUnsupported, match="the step must be nonzero"
        ):
            bound.to_code(helion.Config(block_sizes=[], width=width))
    assert "cutlass.Int32(_BLOCK_SIZE_1)" in bound.to_code(
        helion.Config(block_sizes=[], width=4)
    )
    # A gather narrows such a block size as the range does.
    bound = cpu_bind(
        tunable_gather,
        (
            torch.tensor([[7.0], [9.0]]),
            torch.tensor([[0], [0]]),
            torch.full((2, 4), -1.0),
        ),
    )
    with refused:
        bound.to_code(helion.Config(block_sizes=[], width=top))
    assert "gather_step = cutlass.Int64(cutlass.Int32(_BLOCK_SIZE_1))" in (
        bound.to_code(helion.Config(block_sizes=[], width=4))
    )


def _loops_back(ptx: str) -> bool:
    """Whether a branch of ``ptx`` goes to a label above it."""
    labels: set[str] = set()
    for line in ptx.splitlines():
        words = line.strip().rstrip(";").split()
        if len(words) == 1 and words[0].endswith(":"):
            labels.add(words[0][:-1])
        elif any(w.startswith("bra") for w in words) and words[-1] in labels:
            return True
    return False


@pytest.mark.cpu_render(forbid_native=False)
def test_single_static_iteration_compiles_without_a_loop(tmp_path: Path) -> None:
    """What the refusal above exempts a range of one iteration for: compiled
    the way a launch compiles it, offline, its tile is stored once and
    nothing branches back, although the counter's step would pass Int32."""

    @helion.kernel(backend="cute", static_shapes=True)
    def fill(out, lo: hl.constexpr, hi: hl.constexpr):
        for row in hl.grid(2):
            for tile in hl.tile(lo, hi, block_size=4):
                out[row, tile.index - tile.begin] = 7
        return out

    args = (torch.empty(2, 4), 2**31 - 2, 2**31 - 1)
    bound = cpu_bind(fill, args)
    source = bound.to_code(helion.Config(block_sizes=[]))
    ptx = compile_offline(bound, args, source, tmp_path).ptx
    assert "st.global" in ptx and "ret;" in ptx
    assert not _loops_back(ptx)
    assert _loops_back("$L__BB0_1:\n\tadd.s32 \t%r5, %r5, 4;\n\tbra.uni \t$L__BB0_1;")


def test_nested_range_fixed_by_the_config_is_checked_as_a_literal_is() -> None:
    """A tunable is a constant in the device code, like a literal: a range
    with one is refused for the config whose value a literal would be
    refused for."""

    @helion.kernel(backend="cute", static_shapes=True)
    def fill(out, lo: hl.constexpr):
        hi = hl.register_tunable("hi", IntegerFragment(1, 2**31, 2**31 - 1))
        for row in hl.grid(2):
            for tile in hl.tile(lo, hi, block_size=4):
                out[row, tile.index - tile.begin] = 7
        return out

    @helion.kernel(backend="cute", static_shapes=True)
    def stepped(out):
        step = hl.register_tunable("step", IntegerFragment(0, 2**31, 1))
        for row in hl.grid(2):
            for col in hl.grid(0, 4, step=step):
                out[row, col] = 1
        return out

    top = 2**31
    two_tiles = cpu_bind(fill, (torch.empty(2, 4), top - 6))
    with pytest.raises(
        helion.exc.BackendUnsupported,
        match=rf"range\({top - 6}, {top - 1}, 4\): the counter's increment after",
    ):
        two_tiles.to_code(helion.Config(block_sizes=[], hi=top - 1))
    # A stop past Int32, which would narrow to -2**31.
    with pytest.raises(helion.exc.BackendUnsupported, match="bounds and the magnitude"):
        two_tiles.to_code(helion.Config(block_sizes=[], hi=top))
    # Whole tiles under another value of the tunable, and one tile.
    code = two_tiles.to_code(helion.Config(block_sizes=[], hi=top - 2))
    assert f"range(cutlass.Int32({top - 6}), cutlass.Int32(cutlass.Int32(hi))," in code
    one_tile = cpu_bind(fill, (torch.empty(2, 4), top - 5))
    code = one_tile.to_code(helion.Config(block_sizes=[], hi=top - 1))
    assert f"range(cutlass.Int32({top - 5}), cutlass.Int32(cutlass.Int32(hi))," in code

    bound = cpu_bind(stepped, (torch.empty(2, 4),))
    for step in (0, top):
        with pytest.raises(
            helion.exc.BackendUnsupported, match="the step must be nonzero"
        ):
            bound.to_code(helion.Config(block_sizes=[], step=step))
    assert "cutlass.Int32(cutlass.Int32(step))" in bound.to_code(
        helion.Config(block_sizes=[], step=3)
    )


def test_nested_range_that_never_runs_is_not_refused() -> None:
    """The refusal is for a counter that is stepped.  A range inside a loop
    that is known to have no iteration is not entered: the launcher starts
    no CTA for an empty root, and the DSL drops an empty nested loop with
    what is in it."""

    @helion.kernel(backend="cute", static_shapes=True)
    def under_root(out, lo: hl.constexpr, hi: hl.constexpr):
        for row in hl.grid(out.size(0)):
            for tile in hl.tile(lo, hi, block_size=4):
                out[row, tile.index - tile.begin] = 7
        return out

    @helion.kernel(backend="cute", static_shapes=True)
    def under_tunable_root(out, lo: hl.constexpr, hi: hl.constexpr):
        rows = hl.register_tunable("rows", IntegerFragment(0, 2, 2))
        for row in hl.grid(rows):
            for tile in hl.tile(lo, hi, block_size=4):
                out[row, tile.index - tile.begin] = 7
        return out

    @helion.kernel(backend="cute", static_shapes=True)
    def under_shifted_root(out, lo: hl.constexpr, hi: hl.constexpr):
        rows = hl.register_tunable("rows", IntegerFragment(1, 3, 3))
        for row in hl.grid(1, rows):
            for tile in hl.tile(lo, hi, block_size=4):
                out[row, tile.index - tile.begin] = 7
        return out

    @helion.kernel(backend="cute", static_shapes=True)
    def under_nested(out, n: hl.constexpr, lo: hl.constexpr, hi: hl.constexpr):
        for row in hl.grid(2):
            for outer in hl.grid(n):
                for tile in hl.tile(lo, hi, block_size=4):
                    out[row, tile.index - tile.begin] = outer
        return out

    @helion.kernel(backend="cute", static_shapes=True)
    def two_axes(out, n: hl.constexpr, lo: hl.constexpr, hi: hl.constexpr):
        for row in hl.grid(2):
            for outer, col in hl.grid([0, lo], [n, hi], [1, 4]):
                out[row, col - lo] = outer
        return out

    top = 2**31
    lo, hi = top - 6, top - 1  # Two tiles of four.
    refused = pytest.raises(
        helion.exc.BackendUnsupported, match="increment after its last iteration"
    )
    header = f"range(cutlass.Int32({lo}), cutlass.Int32({hi}),"
    assert header in _render(under_root, torch.empty(0, 4), lo, hi)
    with refused:
        _render(under_root, torch.empty(2, 4), lo, hi)
    # A root whose extent the config sets.
    bound = cpu_bind(under_tunable_root, (torch.empty(2, 4), lo, hi))
    assert header in bound.to_code(helion.Config(block_sizes=[], rows=0))
    with refused:
        bound.to_code(helion.Config(block_sizes=[], rows=2))
    # A count that the host computes at launch is not known here: the range
    # is refused although this root starts no CTA either.
    bound = cpu_bind(under_shifted_root, (torch.empty(4, 4), lo, hi))
    with refused:
        bound.to_code(helion.Config(block_sizes=[], rows=1))
    assert header in _render(under_nested, torch.empty(2, 4), 0, lo, hi)
    with refused:
        _render(under_nested, torch.empty(2, 4), 1, lo, hi)
    # The first axis of a nested grid is its outer loop.
    assert header in _render(two_axes, torch.empty(2, 8), 0, lo, hi)
    with refused:
        _render(two_axes, torch.empty(2, 8), 1, lo, hi)
    # With the axes exchanged the wrapping counter is the outer one: it is
    # stepped around an inner loop of no iteration.
    with refused:
        cpu_bind(two_axes, (torch.empty(2, 8), 0, lo, hi)).to_code(
            helion.Config(block_sizes=[], loop_orders=[[1, 0]])
        )


@pytest.mark.cpu_render(reduction_smem_budget_bytes=232448)
def test_nested_tile_block_must_end_its_extent_inside_int32() -> None:
    """Whether a nested tile loop over a static extent near 2**31 can end
    depends on its block size: the last tile's end, the extent rounded up to
    whole blocks, is where the Int32 counter leaves the loop."""

    @helion.kernel(backend="cute", static_shapes=True)
    def row_sums(x):
        m, n = x.size()
        out = torch.empty([m], dtype=torch.float32, device=x.device)
        for tile_m in hl.tile(m):
            acc = hl.zeros([tile_m], dtype=torch.float32)
            for tile_n in hl.tile(n):
                acc = acc + x[tile_m, tile_n].to(torch.float32).sum(-1)
            out[tile_m] = acc
        return out

    top = 2**31
    # One byte of storage stands in for the row.
    byte = torch.zeros((1, 1), dtype=torch.int8)
    longest = cpu_bind(row_sums, (byte.expand(1, top - 1),))
    whole_blocks = cpu_bind(row_sums, (byte.expand(1, top - 64),))
    with pytest.raises(
        helion.exc.BackendUnsupported,
        match=rf"range\(0, {top - 1}, 64\): the counter's increment after",
    ):
        longest.to_code(helion.Config(block_sizes=[1, 64]))
    # A block of one ends at the extent itself, and 2**31 - 64 is 64s.
    for bound, extent, block in ((longest, top - 1, 1), (whole_blocks, top - 64, 64)):
        code = bound.to_code(helion.Config(block_sizes=[1, block]))
        assert (
            f"for tile_offset_1 in range(cutlass.Int32(0), cutlass.Int32({extent})"
            in code
        )


@pytest.mark.parametrize("single_step", [False, True])
def test_grid_step_is_not_a_coordinate_for_an_independent_range(
    single_step: bool,
) -> None:
    @helion.kernel(backend="cute", static_shapes=True)
    def gather(
        x: torch.Tensor, out: torch.Tensor, end: hl.constexpr, step: hl.constexpr
    ) -> torch.Tensor:
        for rows in hl.tile(x.size(0)):
            acc = hl.zeros([rows, 32], dtype=x.dtype)
            for start in hl.grid(0, end, step):
                acc = acc + x[rows, hl.arange(32) * 8 + start]
            out[rows, hl.arange(32)] = acc
        return out

    x = torch.arange(8 * 512, dtype=torch.float32).view(8, 512)
    out = torch.zeros_like(x)
    # The extent matches the range in one case, the step is a multiple
    # of the range in the other.
    end, step = (32, 32) if single_step else (512, 256)
    code = cpu_bind(gather, (x, out, end, step)).to_code(helion.Config(block_sizes=[8]))
    actual, _ = execute_pointwise_thread_program(
        code, (x, out, end, step), expected_writes=8 * 32
    )
    expected = x[:, :256:8] if single_step else x[:, :256:8] + x[:, 256::8]
    torch.testing.assert_close(actual[:, :32], expected)


def test_gather_widens_a_static_range_whose_last_increment_passes_int32() -> None:
    """The range that an ordinary nested loop is refused for compiles around
    a gather, which gives its loop an Int64 counter."""

    @helion.kernel(backend="cute", static_shapes=True)
    def gather(x, ids, out, lo: hl.constexpr, hi: hl.constexpr):
        for row in hl.grid(2):
            for tile in hl.tile(lo, hi, block_size=4):
                out[row, tile.index - tile.begin] = torch.gather(
                    x[row, tile], 0, ids[row, tile]
                )
        return out

    top = 2**31
    code = _render(
        gather,
        torch.tensor([[7.0], [9.0]]),
        torch.tensor([[0], [3]]),
        torch.full((2, 4), -1.0),
        top - 6,
        top - 1,
    )
    assert (
        f"for gather_counter in range(cutlass.Int64(cutlass.Int32({top - 6})), "
        f"cutlass.Int64(cutlass.Int32({top - 1})), 4):" in code
    )
    assert "tile_offset_1 = cutlass.Int32(gather_counter)" in code
