"""CPU codegen tests: the Int32 loop bounds of a rolled reduction.

A rolled reduction walks its row in chunks, ``range(Int32(0), Int32(stop),
Int32(chunk))``, and indexes the row in Int32 whatever the kernel's index
type is.  The counter leaves the loop at the stop rounded up to whole chunks,
and the load pipeliner's prefetch forms the indexes of one more chunk on the
last trip, so that stop and one more chunk have to end at 2**31 or below:

- a stop of 2**31 or more wraps modulo 2**32 (``cutlass.Int32(2**31)`` is
  ``-2**31``, without an error), and the loop runs no trip, or the trips of
  the part of the row that is left of the stop;
- a stop below 2**31 whose last chunk crosses it wraps the counter where it
  should leave the loop, and the loop does not end;
- with a chunk that is no power of two the last chunk can end below 2**31
  where the prefetch of the next one does not, and a wrapped index passes
  the prefetch's guard.

The chunk is ``reduction_loops`` rounded up to whole lanes of the threads:
1024 elements on 128 threads, 1056 on 96.

A static extent is refused when the kernel is compiled, and so is the cluster
split of a dynamic one, whose binding is keyed on the extent.  Another
dynamic extent is the host function's to check at each launch, since a
binding can serve more than one extent.  An extent that depends on a block
size is an integer under the config for a static row, and the host function
checks a dynamic one where it has its value: under the host variable that
names the extent, or with the config's values in the place of its block
size and of a config value written inline.
"""

from __future__ import annotations

import ast
import functools
from typing import TYPE_CHECKING

import pytest
import torch
from torch._inductor.codecache import PyCodeCache

import helion
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_codegen import roll_loops
from helion.autotuner import EnumFragment
from helion.autotuner import IntegerFragment
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only

# ``reduction_loops`` of every config.  128 threads walk it in 8 lanes, and
# the longest row whose roll fits ends with the last whole chunk below 2**31.
_CHUNK = 1024
_THREADS = 128
_LAST_FIT = 2**31 - _CHUNK
# 96 threads walk it in 11 lanes, a chunk of 1056 elements.  The last whole
# chunk below 2**31 ends at 2**31 - 992, where the counter fits and the
# indexes of one more chunk do not, so the longest row is one chunk shorter.
_ODD_THREADS = 96
_ODD_CHUNK = 1056
_ODD_LAST_FIT = (2**31 // _ODD_CHUNK - 1) * _ODD_CHUNK


def row_sum(x: torch.Tensor) -> torch.Tensor:
    rows, columns = x.size()
    out = torch.empty([rows], dtype=torch.float32, device=x.device)
    for row in hl.tile(rows):
        out[row] = torch.sum(x[row, :].to(torch.float32), dim=-1)
    return out


def _row(columns: int) -> torch.Tensor:
    """One row of ``columns`` elements over one byte of storage: the tests
    render and call the host function, and nothing reads the row."""
    return torch.zeros((1, 1), dtype=torch.int8).expand(1, columns)


@functools.cache
def _bound(columns: int, static: bool) -> BoundKernel[object]:
    kernel = helion.kernel(
        row_sum, backend="cute", static_shapes=static, autotune_effort="none"
    )
    with cpu_target():
        return cpu_bind(kernel, (_row(columns),))


@functools.cache
def _render(
    columns: int, static: bool, threads: int = _THREADS, cluster: int = 1
) -> str:
    """The row sum bound with ``columns`` elements, rolled on ``threads``."""
    config = helion.Config(
        block_sizes=[1],
        num_threads=[1, threads],
        reduction_loops=[_CHUNK],
        cute_cluster_n=cluster,
    )
    with cpu_target():
        return _bound(columns, static).to_code(config)


def block_sized_rows(x: torch.Tensor) -> torch.Tensor:
    """Rows of ``ceil(n / block)`` partial sums, each less its row's maximum:
    a roll in two sweeps whose extent depends on a block size."""
    m, n = x.size()
    block = hl.register_block_size(n)
    columns = (n + block - 1) // block
    partial = torch.zeros([m, columns], dtype=torch.float32, device=x.device)
    out = torch.empty([m, columns], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n], block_size=[None, block]):
        partial[tile_m, tile_n.id] = x[tile_m, tile_n].to(torch.float32).sum(-1)
    hl.barrier()
    for row in hl.tile(m):
        out[row, :] = partial[row, :] - partial[row, :].amax(-1)[:, None]
    return out


def block_sliced_rows(x: torch.Tensor) -> torch.Tensor:
    """The sum of the first ``(n - trim) // block`` columns of each row, for
    a config value ``trim`` written inline: a roll whose extent over a block
    size the loop computes, so that no host variable names it or ``trim``."""
    m, n = x.size()
    block = hl.register_block_size(n)
    trimmed = n - hl.register_tunable("trim", IntegerFragment(1, 2, 1))
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for row in hl.tile(m):
        out[row] = x[row, : trimmed // block].to(torch.float32).sum(-1)
    return out


def float_sliced_rows(x: torch.Tensor) -> torch.Tensor:
    """``block_sliced_rows`` with a float ``trim`` made an integer, which
    stays a symbol of the extent under the config."""
    m, n = x.size()
    block = hl.register_block_size(n)
    trim = torch.sym_int(hl.register_tunable("trim", EnumFragment((1.0, 2.0))))
    trimmed = n - trim
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for row in hl.tile(m):
        out[row] = x[row, : trimmed // block].to(torch.float32).sum(-1)
    return out


@functools.cache
def _block_sized_bound(
    fn: Callable[[torch.Tensor], torch.Tensor], columns: int, static: bool
) -> BoundKernel[object]:
    kernel = helion.kernel(
        fn, backend="cute", static_shapes=static, autotune_effort="none"
    )
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        return cpu_bind(kernel, (_row(columns),))


@functools.cache
def _block_sized_render(
    fn: Callable[[torch.Tensor], torch.Tensor], columns: int, static: bool, block: int
) -> str:
    """``fn`` bound with ``columns`` elements, its registered block size
    ``block``, every other block one element and a ``trim`` of 1."""
    bound = _block_sized_bound(fn, columns, static)
    others = len(bound.config_spec.default_config().block_sizes) - 1
    config = helion.Config(
        block_sizes=[block, *([1] * others)], reduction_loops=[_CHUNK]
    )
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        return bound.to_code(config)


def _launch_check(code: str, name: str) -> tuple[str, Callable[..., None]]:
    """The one check of a roll's bounds in host function ``name`` of
    ``code``: its test, and the check to run over host values."""
    host = next(
        node
        for node in ast.parse(code).body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )
    (check,) = [
        node
        for node in ast.walk(host)
        if isinstance(node, ast.If) and "CuTe rolled reduction" in ast.unparse(node)
    ]
    compiled = compile(ast.Module(body=[check], type_ignores=[]), "<check>", "exec")
    return ast.unparse(check.test), lambda **values: exec(compiled, values)


def _roll_range(code: str) -> str:
    (loop,) = roll_loops(code)
    return ast.unparse(loop.iter)


def _host(code: str) -> tuple[Callable[[int], None], list[int]]:
    """The host function of ``code`` over a row of that many elements, and
    the trip counts of the launches it made."""
    kernel = next(
        node
        for node in ast.parse(code).body
        if isinstance(node, ast.FunctionDef) and node.name == "_helion_row_sum"
    )
    trips = [argument.arg for argument in kernel.args.args].index("_REDUCTION_TRIPS_1")
    launches: list[int] = []

    def record(entry: object, grid: object, *args: int, **kwargs: object) -> None:
        launches.append(args[trips])

    host = PyCodeCache.load(code).row_sum
    return lambda columns: host(_row(columns), _launcher=record), launches


@pytest.mark.parametrize(
    "columns,threads", [(_LAST_FIT, _THREADS), (_ODD_LAST_FIT, _ODD_THREADS)]
)
def test_static_roll_takes_the_longest_row_that_fits(
    columns: int, threads: int
) -> None:
    assert _roll_range(_render(columns, static=True, threads=threads)) == (
        f"range(cutlass.Int32(0), cutlass.Int32({columns}), "
        "cutlass.Int32(_REDUCTION_BLOCK_1))"
    )


@pytest.mark.parametrize(
    "columns,threads,chunk",
    [
        # The stop fits Int32, but the counter crosses it after the last chunk.
        (_LAST_FIT + 1, _THREADS, _CHUNK),
        # The stop does not fit.
        (2**31, _THREADS, _CHUNK),
        # The counter fits where it leaves the loop, at the stop rounded up
        # to whole chunks; the indexes of one more chunk do not.
        (_ODD_LAST_FIT + 1, _ODD_THREADS, _ODD_CHUNK),
    ],
)
def test_static_roll_past_int32_is_refused(
    columns: int, threads: int, chunk: int
) -> None:
    with pytest.raises(
        helion.exc.BackendUnsupported,
        match=(
            f"a rolled reduction over {columns} elements in chunks of {chunk}: "
            "its loop bounds exceed Int32"
        ),
    ):
        _render(columns, static=True, threads=threads)


def test_dynamic_cluster_split_past_int32_is_refused() -> None:
    # A cluster of two splits the row in halves of 2**30 elements, and the
    # second half stops at the extent.  The binding is keyed on that extent.
    with pytest.raises(
        helion.exc.BackendUnsupported,
        match=f"a rolled reduction over {2**31} elements.*bounds exceed Int32",
    ):
        _render(2**31, static=False, cluster=2)


@pytest.mark.parametrize(
    "bound_columns,threads,chunk,last_fit",
    [
        (4 * _CHUNK, _THREADS, _CHUNK, _LAST_FIT),
        (4 * _CHUNK, _ODD_THREADS, _ODD_CHUNK, _ODD_LAST_FIT),
        # A kernel compiles for a row that does not fit: its host function
        # launches the rows that do.
        (_LAST_FIT + 32, _THREADS, _CHUNK, _LAST_FIT),
    ],
)
def test_dynamic_roll_checks_each_launch(
    bound_columns: int, threads: int, chunk: int, last_fit: int
) -> None:
    code = _render(bound_columns, static=False, threads=threads)
    assert _roll_range(code) == (
        "range(cutlass.Int32(0), "
        "cutlass.Int32(_REDUCTION_TRIPS_1 * _REDUCTION_BLOCK_1), "
        "cutlass.Int32(_REDUCTION_BLOCK_1))"
    )
    # The generated host function, called with rows of other lengths than
    # the one it was rendered for.
    with cpu_target():
        launch, launches = _host(code)
        for columns in (4 * chunk, last_fit - 1, last_fit):
            launch(columns)
        for columns in (last_fit + 1, last_fit + chunk, 2**31, 2**32 + 1):
            with pytest.raises(RuntimeError) as raised:
                launch(columns)
            assert type(raised.value) is RuntimeError
            assert str(raised.value) == (
                f"CuTe rolled reduction over {columns} elements in chunks of "
                f"{chunk}: its loop bounds exceed Int32"
            )
    # The refused rows launched nothing.
    assert launches == [4, last_fit // chunk, last_fit // chunk]


@pytest.mark.parametrize("block", [1, 2])
def test_static_roll_over_a_block_size_past_int32_is_refused(block: int) -> None:
    # ``ceil(n / block)`` columns: the binding and the config's block fix
    # the extent.
    with pytest.raises(
        helion.exc.BackendUnsupported,
        match=(
            f"a rolled reduction over {_LAST_FIT + 1} elements in chunks of "
            f"{_CHUNK}: its loop bounds exceed Int32"
        ),
    ):
        _block_sized_render(block_sized_rows, block * (_LAST_FIT + 1), True, block)


@pytest.mark.parametrize("block", [1, 2])
def test_dynamic_roll_over_a_block_size_checks_each_launch(block: int) -> None:
    code = _block_sized_render(block_sized_rows, 4 * _CHUNK, False, block)
    # No trip count: the stop of the two sweeps is a kernel argument.
    sweep = (
        "range(cutlass.Int32(0), cutlass.Int32(columns), "
        "cutlass.Int32(_REDUCTION_BLOCK_3))"
    )
    assert [ast.unparse(loop.iter) for loop in roll_loops(code, "roffset_3")] == [
        sweep,
        sweep,
    ]
    # One check for the two sweeps, under the host variable that names the
    # extent, whatever the block.
    test, check = _launch_check(code, "block_sized_rows")
    assert test == (
        "((columns + _REDUCTION_BLOCK_3 - 1) // _REDUCTION_BLOCK_3 + 1) * "
        "_REDUCTION_BLOCK_3 > 2147483648"
    )
    check(columns=_LAST_FIT, _REDUCTION_BLOCK_3=_CHUNK)
    with pytest.raises(RuntimeError) as raised:
        check(columns=_LAST_FIT + 1, _REDUCTION_BLOCK_3=_CHUNK)
    assert str(raised.value) == (
        f"CuTe rolled reduction over {_LAST_FIT + 1} elements in chunks of "
        f"{_CHUNK}: its loop bounds exceed Int32"
    )


def test_static_roll_over_an_unnamed_block_sized_extent_is_refused() -> None:
    # (n - 1) // 4 columns under the config's block of 4 and trim of 1.
    with pytest.raises(
        helion.exc.BackendUnsupported,
        match=(
            f"a rolled reduction over {_LAST_FIT + 1} elements in chunks of "
            f"{_CHUNK}: its loop bounds exceed Int32"
        ),
    ):
        _block_sized_render(block_sliced_rows, 4 * (_LAST_FIT + 1) + 1, True, 4)


@pytest.mark.parametrize("fn", [block_sliced_rows, float_sliced_rows])
def test_dynamic_roll_over_an_unnamed_block_sized_extent_checks_each_launch(
    fn: Callable[[torch.Tensor], torch.Tensor],
) -> None:
    code = _block_sized_render(fn, 8 * _CHUNK, False, 4)
    # The stop is a device value that no host variable names: the host
    # checks the extent with the config's block of 4 and trim of 1 in the
    # place of their symbols.
    test, _check = _launch_check(code, fn.__name__)
    if fn is block_sliced_rows:
        assert test == (
            "((min(n, (-1 + n) // 4) + _REDUCTION_BLOCK_2 - 1) // "
            "_REDUCTION_BLOCK_2 + 1) * _REDUCTION_BLOCK_2 > 2147483648"
        )
    else:
        # The float trim is printed as its literal.
        assert "math.trunc(1.0)" in test
    # The generated host function itself, with the names its module imports.
    launches = []

    def record(*args: object, **kwargs: object) -> None:
        launches.append(args)

    with cpu_render_target(reduction_smem_budget_bytes=232448):
        host = getattr(PyCodeCache.load(code), fn.__name__)
        host(_row(4 * _LAST_FIT + 1), _launcher=record)
        with pytest.raises(RuntimeError) as raised:
            host(_row(4 * (_LAST_FIT + 1) + 1), _launcher=record)
    assert str(raised.value) == (
        f"CuTe rolled reduction over {_LAST_FIT + 1} elements in chunks of "
        f"{_CHUNK}: its loop bounds exceed Int32"
    )
    assert len(launches) == 1
