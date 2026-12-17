"""An atomic runs on one thread of every launch axis it does not vary along.

A CuTe atomic's leader guard (``_cute_unindexed_leader_axes`` in
``cute/atomic_ops.py``) restricted the axes of the loops around it and of the
loops emitted before it.  An axis whose loop comes later in the tile body (a
row reduction after the atomic) or belongs to another root loop sharing the
launch ran the atomic on every one of its threads: 1024 additions per element
beside a 1024-thread row sum.  So did the axis of a free ``hl.arange`` dim
emitted after the atomic, which codegen claims only when it reaches it
(``guard_atomics_on_later_thread_axes``).
"""

from __future__ import annotations

import ast
import re

import pytest
import torch

import helion
from helion import exc
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import onlyBackends
from helion._testing import skipIfNotCUDA
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion.autotuner import EnumFragment
import helion.language as hl

pytestmark = pytest.mark.cpu_only


def _add_then_sum(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    sums = torch.empty([y.size(0)], dtype=torch.float32, device=y.device)
    for tile in hl.tile(y.size(0)):
        hl.atomic_add(out, [tile], x[tile])
        sums[tile] = y[tile, :].sum(-1)
    return sums


def _add_beside_sum(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    sums = torch.empty([y.size(0)], dtype=torch.float32, device=y.device)
    for tile_m in hl.tile(x.size(0)):
        hl.atomic_add(out, [tile_m], x[tile_m])
    for tile_r in hl.tile(y.size(0)):
        sums[tile_r] = y[tile_r, :].sum(-1)
    return sums


def _old_values_then_sum(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    old = torch.empty_like(x)
    sums = torch.empty([y.size(0)], dtype=torch.float32, device=y.device)
    for tile in hl.tile(y.size(0)):
        old[tile] = hl.atomic_add(out, [tile], x[tile])
        sums[tile] = y[tile, :].sum(-1)
    return old, sums


def _add_ahead_of_arange(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    doubled = torch.empty_like(y)
    for tile in hl.tile(x.size(0)):
        hl.atomic_add(out, [tile], x[tile])
        cols = hl.arange(y.size(1))
        doubled[tile, cols] = y[tile, cols] * 2
    return doubled


def _acquire_add_ahead_of_arange(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    doubled = torch.empty_like(y)
    for tile in hl.tile(x.size(0)):
        hl.atomic_add(out, [tile], x[tile], sem="acquire")
        cols = hl.arange(y.size(1))
        doubled[tile, cols] = y[tile, cols] * 2
    return doubled


def _acq_rel_add_ahead_of_arange(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    doubled = torch.empty_like(y)
    for tile in hl.tile(x.size(0)):
        hl.atomic_add(out, [tile], x[tile], sem="acq_rel")
        cols = hl.arange(y.size(1))
        doubled[tile, cols] = y[tile, cols] * 2
    return doubled


# The atomic ahead of the hl.arange in each memory order whose result goes
# unused: acquire and acq_rel atomics are emitted with their barriers.
_ARANGE_ADDS = [
    _add_ahead_of_arange,
    _acquire_add_ahead_of_arange,
    _acq_rel_add_ahead_of_arange,
]


def _old_values_ahead_of_arange(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    old = torch.empty_like(x)
    doubled = torch.empty_like(y)
    for tile in hl.tile(x.size(0)):
        old[tile] = hl.atomic_add(out, [tile], x[tile])
        cols = hl.arange(y.size(1))
        doubled[tile, cols] = y[tile, cols] * 2
    return old, doubled


# Each kernel, its block sizes, the row counts of x and y, and the launch:
# the atomic ahead of a row sum in its tile body, and in a root loop beside
# another root's row sum, at one row per tile (the sum's 1024 threads on axis
# 0) and at 16-row tiles (the sum's 64 threads per row on axis 0 beside 16
# rows on axis 1).  The sums of 4096 columns roll in 1024-column chunks; a
# persistent sum's block is on the grid state, which kept the atomic on axis
# 0's leader.
_CASES = [
    (_add_then_sum, [1], 64, 64, "(1024, 1, 1)"),
    (_add_beside_sum, [1, 1], 1024, 64, "(1024, 1, 1)"),
    (_add_beside_sum, [16, 16], 1024, 64, "(64, 16, 1)"),
]


def _add_at_offsets_of_the_tile(hits: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    for tile_r, tile_c in hl.tile([x.size(0), x.size(1)]):
        hl.atomic_add(hits, [tile_r.begin + 3, tile_c.begin + 1], 1.0)
    return hits


def _add_at_a_host_scalar(hits: torch.Tensor, x: torch.Tensor, k: int) -> torch.Tensor:
    for _tile_r, _tile_c in hl.tile([x.size(0), x.size(1)]):
        hl.atomic_add(hits, [k, 0], 1.0)
    return hits


def _add_a_column_at_offsets_of_the_tile(
    hits: torch.Tensor, x: torch.Tensor
) -> torch.Tensor:
    for tile_r, tile_c in hl.tile([x.size(0), x.size(1)]):
        hl.atomic_add(
            hits, [tile_r.begin + 3, tile_c.begin + 1], x[tile_r, tile_c.begin]
        )
    return hits


def _add_a_column_beside_a_tile_begin(
    hits: torch.Tensor, x: torch.Tensor
) -> torch.Tensor:
    for tile_r, tile_c in hl.tile([x.size(0), x.size(1)]):
        hl.atomic_add(hits, [tile_r.begin, tile_c.begin + 1], x[tile_r, tile_c.begin])
    return hits


def _add_a_host_scalar_at_offsets_of_the_tile(
    hits: torch.Tensor, x: torch.Tensor, k: int
) -> torch.Tensor:
    for tile_r, tile_c in hl.tile([x.size(0), x.size(1)]):
        hl.atomic_add(hits, [tile_r.begin + 3, tile_c.begin + 1], k)
    return hits


def _add_at_a_tunable_of_the_loop(hits: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    for _tile_r, _tile_c in hl.tile([x.size(0), x.size(1)]):
        column = hl.register_tunable("column", EnumFragment((2, 3)))
        hl.atomic_add(hits, [0, column], 1.0)
    return hits


# The kernels whose atomic names one element and adds one number a tile, and
# those that add a column of the tile.
_OFFSET_NUMBERS = [
    _add_at_offsets_of_the_tile,
    _add_at_a_host_scalar,
    _add_a_host_scalar_at_offsets_of_the_tile,
    _add_at_a_tunable_of_the_loop,
]
_OFFSET_COLUMNS = [
    _add_a_column_at_offsets_of_the_tile,
    _add_a_column_beside_a_tile_begin,
]
_WITH_A_HOST_SCALAR = (_add_at_a_host_scalar, _add_a_host_scalar_at_offsets_of_the_tile)


def _offset_args(fn: object, device: torch.device | str) -> tuple[object, ...]:
    """A target with room for the offsets, and 16 x 32 values in 4 x 4
    tiles of 4 x 8."""
    x = (torch.arange(16 * 32, device=device) % 7 + 1.0).reshape(16, 32)
    hits = torch.zeros(20, 36, device=device)
    return (hits, x, 2) if fn in _WITH_A_HOST_SCALAR else (hits, x)


def _offset_expected(fn: object, x: torch.Tensor) -> torch.Tensor:
    """What one application a tile, or one an element of the column, leaves."""
    expected = torch.zeros(20, 36)
    for row in range(0, 16, 4):
        for col in range(0, 32, 8):
            column = float(x[row : row + 4, col].sum())
            if fn is _add_at_a_host_scalar:
                expected[2, 0] += 1.0
            elif fn is _add_at_a_tunable_of_the_loop:
                expected[0, 2] += 1.0
            elif fn is _add_at_offsets_of_the_tile:
                expected[row + 3, col + 1] += 1.0
            elif fn is _add_a_host_scalar_at_offsets_of_the_tile:
                expected[row + 3, col + 1] += 2.0
            elif fn is _add_a_column_at_offsets_of_the_tile:
                expected[row + 3, col + 1] += column
            else:
                expected[row, col + 1] += column
    return expected


def _offset_configs(fn: object) -> list[helion.Config]:
    tunables = {"column": 2} if fn is _add_at_a_tunable_of_the_loop else {}
    return [
        helion.Config(block_sizes=[4, 8], **tunables),
        helion.Config(block_sizes=[4, 8], num_threads=[1, 4], **tunables),
    ]


def _kernel(fn: object) -> helion.Kernel:
    return helion.kernel(fn, backend="cute", static_shapes=True, autotune_effort="none")


def _config(blocks: list[int]) -> helion.Config:
    return helion.Config(block_sizes=blocks, reduction_loops=[1024])


def _atomic_conditions(code: str) -> list[set[str]]:
    """The conditions of the ``if`` statements around each atomic, each
    operand of an ``and`` on its own."""
    tree = ast.parse(code)
    parents = {
        child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)
    }
    conditions = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and ast.unparse(node.func).endswith("atomic_add"):
            guards = set()
            child, parent = node, parents.get(node)
            while parent is not None:
                if isinstance(parent, ast.If) and child in parent.body:
                    test = parent.test
                    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
                        guards.update(ast.unparse(value) for value in test.values)
                    else:
                        guards.add(ast.unparse(test))
                child, parent = parent, parents.get(parent)
            conditions.append(guards)
    return conditions


@pytest.mark.parametrize(("fn", "blocks", "rows", "sum_rows", "launch"), _CASES)
def test_an_atomic_runs_on_one_thread_of_a_later_loops_axis(
    fn: object, blocks: list[int], rows: int, sum_rows: int, launch: str
) -> None:
    """The row sum's threads on axis 0 run every statement of the tile
    body, and of the other root's body, including the atomic emitted before
    the sum's loop: only thread 0 of the axis issues it."""
    args = (torch.randn(rows), torch.randn(sum_rows, 4096), torch.zeros(rows))
    with mock_cuda_unavailable():
        code = cpu_bind(_kernel(fn), args).to_code(_config(blocks))
    assert f"block={launch}" in code, code
    (guards,) = _atomic_conditions(code)
    assert "cute.arch.thread_idx()[0] == 0" in guards, code


def test_an_atomic_result_ahead_of_a_later_loop_reaches_every_thread() -> None:
    """The row sum's axis is part of the launch the strategies lay out when
    the atomic is emitted: thread 0 of it issues the atomic and shares the
    old value through shared memory."""
    args = (torch.randn(64), torch.randn(64, 4096), torch.zeros(64))
    with mock_cuda_unavailable():
        code = cpu_bind(_kernel(_old_values_then_sum), args).to_code(_config([1]))
    (guards,) = _atomic_conditions(code)
    assert "cute.arch.thread_idx()[0] == 0" in guards, code
    assert "_atomic_prev_smem" in code, code


def _arange_args(
    device: str = "cpu", rows: int = 64, cols: int = 128
) -> tuple[torch.Tensor, ...]:
    return (
        torch.randn(rows, device=device),
        torch.randn(rows, cols, device=device),
        torch.randn(rows, device=device),
    )


@pytest.mark.parametrize("fn", _ARANGE_ADDS, ids=["relaxed", "acquire", "acq_rel"])
def test_an_atomic_runs_on_one_thread_of_a_later_arange_axis(fn: object) -> None:
    """The ``hl.arange`` dim after the atomic gets thread axis 0 (128
    threads) only when codegen reaches it, after the atomic: once codegen is
    done, the atomic runs on thread 0 of it, also with the barriers of an
    acquire or acq_rel atomic whose result nothing reads."""
    with mock_cuda_unavailable():
        code = cpu_bind(_kernel(fn), _arange_args()).to_code(
            helion.Config(block_sizes=[1])
        )
    assert "block=(128, 1, 1)" in code, code
    (guards,) = _atomic_conditions(code)
    assert "cute.arch.thread_idx()[0] == 0" in guards, code


# 64 rows on 16 and on 4 threads walk lanes beside the hl.arange's 128
# columns, and the passes simplify a lane-walking tile's bounds against the
# launch shape they prove.
_LANE_TILES = {16: "(16, 64, 1)", 4: "(4, 128, 1)"}


@pytest.mark.parametrize("threads", list(_LANE_TILES))
def test_a_lane_walking_tile_keeps_the_leader_of_a_later_arange_axis(
    threads: int,
) -> None:
    """The proven launch shape leaves out the axis of the hl.arange claimed
    after the atomic, so the bounds passes cannot drop the atomic's leader
    test on it ("[cutedsl] Keep a free hl.arange axis out of the proven launch
    shape")."""
    with mock_cuda_unavailable():
        code = cpu_bind(_kernel(_add_ahead_of_arange), _arange_args()).to_code(
            helion.Config(block_sizes=[64], num_threads=[threads])
        )
    assert f"block={_LANE_TILES[threads]}" in code, code
    (guards,) = _atomic_conditions(code)
    assert "cute.arch.thread_idx()[1] == 0" in guards, code


def test_a_later_axis_leader_joins_the_atomic_mask_guard() -> None:
    """A partial tile's atomic is already under its mask: the leader test
    of the hl.arange axis claimed after it joins that ``if``."""
    with mock_cuda_unavailable():
        code = cpu_bind(
            _kernel(_add_ahead_of_arange), _arange_args(rows=60, cols=32)
        ).to_code(helion.Config(block_sizes=[16]))
    assert "block=(16, 32, 1)" in code, code
    assert re.search(
        r"if mask_0 and cute\.arch\.thread_idx\(\)\[1\] == 0:\n\s+cute\.arch\.atomic_add\(",
        code,
    ), code


def test_an_atomic_result_ahead_of_an_arange_axis_declines() -> None:
    """Only thread 0 of the arange's axis may issue the atomic, and the old
    value it returns would not reach the axis's other threads."""
    with (
        mock_cuda_unavailable(),
        pytest.raises(exc.BackendUnsupported, match="ahead of an hl.arange dim"),
    ):
        cpu_bind(_kernel(_old_values_ahead_of_arange), _arange_args()).to_code(
            helion.Config(block_sizes=[1])
        )


def _doubled_rows_then_added_rows(
    x: torch.Tensor, y: torch.Tensor, first: torch.Tensor, second: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        first[tile, :] = x[tile, :] * 2
    for tile in hl.tile(y.size(0)):
        hl.atomic_add(second, [tile, slice(None)], y[tile, :])
    return first


def _added_rows_then_doubled_rows(
    x: torch.Tensor, y: torch.Tensor, first: torch.Tensor, second: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        hl.atomic_add(first, [tile, slice(None)], x[tile, :])
    for tile in hl.tile(y.size(0)):
        second[tile, :] = y[tile, :] * 2
    return first


def _two_row_code(
    fn: object, columns: tuple[int, int], static_shapes: bool, blocks: list[int]
) -> str:
    """The code of a kernel of two root loops over rows of ``columns``."""
    x, y = torch.randn(10, columns[0]), torch.randn(64, columns[1])
    kernel = helion.kernel(
        fn, backend="cute", static_shapes=static_shapes, autotune_effort="none"
    )
    args = (x, y, torch.zeros_like(x), torch.zeros_like(y))
    with mock_cuda_unavailable():
        return cpu_bind(kernel, args).to_code(helion.Config(block_sizes=blocks))


@pytest.mark.parametrize(
    ("fn", "columns", "static_shapes", "blocks"),
    [
        # The atomic's row is the narrower one: a thread for each element at
        # the default config, two threads that walk eight lanes with tiles
        # of four rows.
        (_doubled_rows_then_added_rows, (32, 16), True, [1, 1]),
        (_doubled_rows_then_added_rows, (32, 16), False, [1, 1]),
        (_doubled_rows_then_added_rows, (32, 16), True, [4, 4]),
        # The wider one, and the row of the first loop.
        (_doubled_rows_then_added_rows, (16, 32), True, [1, 1]),
        (_added_rows_then_doubled_rows, (32, 16), True, [1, 1]),
    ],
    ids=["narrower", "narrower-symbolic", "narrower-lanes", "wider", "first-loop"],
)
def test_an_atomic_along_a_row_beside_another_loops_row_is_refused(
    fn: object, columns: tuple[int, int], static_shapes: bool, blocks: list[int]
) -> None:
    """Root loops share one launch, and each loop's row is laid out before
    any body.  The row of the other loop sits on the thread axis of the
    atomic's own row with other threads, and the atomic does not index it:
    the axis counted as one that the atomic does not vary along, and its
    leader guard left the atomic to the first thread of the row.  Of the
    64 x 16 elements only one column was added to at the default config
    (960 elements left out), and every second column with tiles of four."""
    with pytest.raises(
        exc.BackendUnsupported, match="only the first thread of that axis"
    ):
        _two_row_code(fn, columns, static_shapes, blocks)


@pytest.mark.parametrize("static_shapes", [True, False])
def test_an_atomic_along_a_row_as_wide_as_the_other_loops_row_compiles(
    static_shapes: bool,
) -> None:
    """Rows of one width run on the same threads of the axis: the atomic
    varies along it, and no thread of the axis is held back."""
    code = _two_row_code(_doubled_rows_then_added_rows, (32, 32), static_shapes, [1, 1])
    assert "block=(32, 1, 1)" in code, code
    (guards,) = _atomic_conditions(code)
    assert "cute.arch.thread_idx()[0] == 0" not in guards, code


@pytest.mark.parametrize("fn", _OFFSET_NUMBERS)
def test_an_atomic_at_a_number_computed_for_the_tile_runs_on_one_thread(
    fn: object,
) -> None:
    """``tile.begin + 3``, a host scalar and a tunable that the loop's body
    declares are one number for every thread of the tile, as ``tile.begin``
    is, and so is a host scalar as the value: the atomic names one element
    and adds one number, and the leader of each thread axis issues it.  Only
    a tile attribute by itself counted as such an index and only a literal
    as such a value, so every thread of an axis issued the atomic: 32
    additions a tile of 4 x 8 for one."""
    with mock_cuda_unavailable():
        code = cpu_bind(_kernel(fn), _offset_args(fn, "cpu")).to_code(
            _offset_configs(fn)[0]
        )
    assert "block=(4, 8, 1)" in code, code
    (guards,) = _atomic_conditions(code)
    assert {
        "cute.arch.thread_idx()[0] == 0",
        "cute.arch.thread_idx()[1] == 0",
    } <= guards, code


@pytest.mark.parametrize("fn", _OFFSET_COLUMNS)
def test_an_atomic_at_a_number_computed_for_the_tile_varies_along_its_value(
    fn: object,
) -> None:
    """A column of the tile as the value keeps a thread for each of its
    elements, and the launch has no thread along the other tile.  Beside a
    ``tile.begin`` by itself (``[tile_r.begin, tile_c.begin + 1]``) the
    column's axis had that attribute's leader guard, and only the column's
    first element was added."""
    with mock_cuda_unavailable():
        code = cpu_bind(_kernel(fn), _offset_args(fn, "cpu")).to_code(
            _offset_configs(fn)[0]
        )
    assert "block=(4, 1, 1)" in code, code
    (guards,) = _atomic_conditions(code)
    assert "cute.arch.thread_idx()[0] == 0" not in guards, code


@pytest.mark.cuda
@skipIfNotCUDA()
@onlyBackends(["cute"])
class TestCuteAtomicLeaderAxes(TestCase):
    def test_an_atomic_at_a_number_computed_for_the_tile_adds_once(self) -> None:
        # Threads along both tiles, and lanes along the first with four
        # threads along the second (the first kernel alone: one more launch).
        cases = [(fn, _offset_configs(fn)[0]) for fn in _OFFSET_NUMBERS]
        cases += [(fn, _offset_configs(fn)[0]) for fn in _OFFSET_COLUMNS]
        cases.append((_OFFSET_NUMBERS[0], _offset_configs(_OFFSET_NUMBERS[0])[1]))
        for fn, config in cases:
            with self.subTest(fn=fn.__name__, config=str(config)):
                args = _offset_args(fn, DEVICE)
                hits = _kernel(fn).bind(args).compile_config(config)(*args)
                expected = _offset_expected(fn, args[1].cpu())
                torch.testing.assert_close(hits.cpu(), expected)

    def test_atomics_beside_a_row_sum_add_once(self) -> None:
        for fn, blocks, rows, sum_rows, _launch in _CASES:
            x = torch.randn(rows, device=DEVICE)
            y = torch.randn(sum_rows, 4096, device=DEVICE)
            out = torch.randn(rows, device=DEVICE)
            expected = out + x
            args = (x, y, out)
            sums = _kernel(fn).bind(args).compile_config(_config(blocks))(*args)
            torch.testing.assert_close(out, expected)
            torch.testing.assert_close(sums, y.sum(-1), rtol=1e-4, atol=1e-3)

    def test_an_atomic_result_ahead_of_a_row_sum(self) -> None:
        x = torch.randn(64, device=DEVICE)
        y = torch.randn(64, 4096, device=DEVICE)
        out = torch.randn(64, device=DEVICE)
        before = out.clone()
        args = (x, y, out)
        compiled = _kernel(_old_values_then_sum).bind(args)
        old, sums = compiled.compile_config(_config([1]))(*args)
        torch.testing.assert_close(old, before)
        torch.testing.assert_close(out, before + x)
        torch.testing.assert_close(sums, y.sum(-1), rtol=1e-4, atol=1e-3)

    def test_an_atomic_ahead_of_an_arange_adds_once(self) -> None:
        cases = [(fn, 64, 128, helion.Config(block_sizes=[1])) for fn in _ARANGE_ADDS]
        # The partial last tile's atomic under its mask and the leader test.
        cases.append((_add_ahead_of_arange, 60, 32, helion.Config(block_sizes=[16])))
        cases += [
            (
                _add_ahead_of_arange,
                64,
                128,
                helion.Config(block_sizes=[64], num_threads=[n]),
            )
            for n in _LANE_TILES
        ]
        for fn, rows, cols, config in cases:
            x, y, out = args = _arange_args(DEVICE, rows, cols)
            expected = out + x
            compiled = _kernel(fn).bind(args)
            doubled = compiled.compile_config(config)(*args)
            torch.testing.assert_close(out, expected)
            torch.testing.assert_close(doubled, y * 2)
