"""A root loop that updates a tensor runs on the threads that it needs, and the others
end (``helion/_compiler/cute/idle_threads.py``).

All root loops share one launch.  Each kernel here has a loop that updates a tensor and
another loop with a thread axis more, so without this several threads would update each
element.
"""

from __future__ import annotations

import ast
import itertools
import re
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.cute.idle_threads import LaterThreadAxes
from helion._compiler.cute.idle_threads import _can_race
from helion._compiler.cute.idle_threads import _follows_its_stores
from helion._compiler.cute.idle_threads import _has_other_accesses
from helion._compiler.cute.idle_threads import _idle_axes
from helion._compiler.cute.idle_threads import _tensors_of_names
from helion._compiler.cute.idle_threads import _waits_for_others
from helion._compiler.cute.idle_threads import later_barriers
from helion._compiler.cute.kernel_generators import CuteRegeneration
from helion._compiler.cute.lane_loops.barriers import LaterBarriersRefused
from helion._compiler.cute.lane_loops.row_copies import ScanViewsUnplaced
from helion._compiler.cute.state import cute_env_state
from helion._compiler.device_function import TensorArg
from helion._compiler.loop_dependency_checker import _storage_id
from helion._testing import DEVICE
from helion._testing import skipIfNotCUDA
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

# (The tests that launch are marked ``cuda`` as well.)
pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]

END = "_cute_end_block()"
BARRIER = "cute.arch.sync_threads()"


def updates_twice(p: torch.Tensor, g: torch.Tensor, x: torch.Tensor) -> None:
    block = hl.register_block_size(p.size(0))
    for i in hl.tile(p.size(0), block_size=block):
        p[i, 0] = p[i, 0] + g[i, 0]
        p[i, 1] = p[i, 0] * 2
    for i, j in hl.tile(x.shape, block_size=[None, block]):
        x[i, j] = x[i, j] + 1


def subtracts_the_sum(p: torch.Tensor, g: torch.Tensor, x: torch.Tensor) -> None:
    block = hl.register_block_size(p.size(0))
    for i in hl.tile(p.size(0), block_size=block):
        p[i, :] = p[i, :] - p[i, :].sum(-1)[:, None]
    for i, j in hl.tile(x.shape, block_size=[None, block]):
        x[i, j] = x[i, j] + 1


def updates_in_a_branch(p: torch.Tensor, g: torch.Tensor, x: torch.Tensor) -> None:
    block = hl.register_block_size(p.size(0))
    for i in hl.tile(p.size(0), block_size=block):
        if g[0, 0] < 100:
            p[i, 0] = p[i, 0] * 2 + 1
    for i, j in hl.tile(x.shape, block_size=[None, block]):
        x[i, j] = x[i, j] + 1


def updates_in_rounds(p: torch.Tensor, g: torch.Tensor, x: torch.Tensor) -> None:
    block = hl.register_block_size(p.size(0))
    for i in hl.tile(p.size(0), block_size=block):
        p[i, 0] = p[i, 0] * 2 + 1
        for _ in hl.grid(3):
            p[i, 0] = p[i, 0] + 1
    for i, j in hl.tile(x.shape, block_size=[None, block]):
        x[i, j] = x[i, j] + 1


def follows_an_element_it_stores(
    p: torch.Tensor, g: torch.Tensor, x: torch.Tensor
) -> None:
    block = hl.register_block_size(p.size(0))
    for i in hl.tile(p.size(0), block_size=block):
        row = p[i, 0] + 3
        p[i, 0] = row
        p[i, 1] = g[row.to(torch.int64), 0]
    for i, j in hl.tile(x.shape, block_size=[None, block]):
        x[i, j] = x[i, j] + 1


def updates_ahead_of_an_arange(
    p: torch.Tensor, g: torch.Tensor, x: torch.Tensor
) -> None:
    for i in hl.tile(p.size(0)):
        p[i, 0] = p[i, 0] + g[i, 0]
        p[i, 1] = p[i, 0] * 2
    for i in hl.tile(x.size(0)):
        columns = hl.arange(32)
        x[i, columns] = x[i, columns] + 1


def updates_ahead_of_an_inner_loop(
    p: torch.Tensor, g: torch.Tensor, x: torch.Tensor
) -> None:
    block = hl.register_block_size(p.size(0))
    for i in hl.tile(p.size(0), block_size=block):
        p[i, 0] = p[i, 0] + g[i, 0]
    for i in hl.tile(x.size(0)):
        for j in hl.tile(x.size(1), block_size=block):
            x[i, j] = x[i, j] + 1


# What each kernel makes of ``p``, on whole tensors.
UPDATES: dict[Callable[..., None], Callable[..., torch.Tensor]] = {
    updates_twice: lambda p, g: torch.stack(
        [p[:, 0] + g[:, 0], (p[:, 0] + g[:, 0]) * 2, *p[:, 2:].unbind(1)], 1
    ),
    subtracts_the_sum: lambda p, g: p - p.sum(-1, keepdim=True),
    updates_in_a_branch: lambda p, g: torch.cat([p[:, :1] * 2 + 1, p[:, 1:]], 1),
    updates_in_rounds: lambda p, g: torch.cat([p[:, :1] * 2 + 4, p[:, 1:]], 1),
    follows_an_element_it_stores: lambda p, g: torch.cat(
        [p[:, :1] + 3, g[(p[:, 0] + 3).long(), :1], p[:, 2:]], 1
    ),
    updates_ahead_of_an_arange: lambda p, g: torch.stack(
        [p[:, 0] + g[:, 0], (p[:, 0] + g[:, 0]) * 2, *p[:, 2:].unbind(1)], 1
    ),
    updates_ahead_of_an_inner_loop: lambda p, g: torch.cat(
        [p[:, :1] + g[:, :1], p[:, 1:]], 1
    ),
}
LOOPS = list(UPDATES)


def _code(
    fn: Callable[..., None],
    static_shapes: bool = True,
    config: helion.Config | None = None,
    args: tuple[torch.Tensor, ...] | None = None,
) -> str:
    kernel = helion.kernel(fn, backend="cute", static_shapes=static_shapes)
    args = args or (torch.empty(4096, 4), torch.empty(4096, 4), torch.empty(30, 4000))
    bound = cpu_bind(kernel, args)
    code = bound.to_code(config or bound.config_spec.default_config())
    lines = (line.split("  # src")[0] for line in code.splitlines())
    return "\n".join(s for s in lines if s.strip() and not s.strip().startswith("#"))


def _first_loop(code: str) -> str:
    """The first of two root loops in the finished kernel."""
    ((body,),) = [re.findall(r"\n    if pid_shared < .*:\n((?:        .*\n)+)", code)]
    return body


def _stores(code: str) -> tuple[int, int]:
    """How many statements store, and how many of them for the first thread alone."""
    first = r"if cute\.arch\.thread_idx\(\)\[\d\] == 0:\n +"
    store = r"\(p\.iterator.*\)\.store\("
    return len(re.findall(store, code)), len(re.findall(first + store, code))


@pytest.mark.parametrize(
    ("fn", "static_shapes"),
    [*((fn, True) for fn in LOOPS), (subtracts_the_sum, False)],
    ids=lambda value: value.__name__ if callable(value) else str(value),
)
def test_a_loop_that_updates_a_tensor_ends_its_idle_threads(
    fn: Callable[..., None], static_shapes: bool
) -> None:
    code = _code(fn, static_shapes)
    # Along the one axis that the loop does not read.
    ahead, axis, behind = re.split(
        r"        if cute\.arch\.thread_idx\(\)\[(\d)\] > 0:\n"
        r"            _cute_end_block\(\)\n",
        _first_loop(code),
    )
    # Up to there only the first thread stores.
    stores, alone = _stores(ahead)
    assert stores == alone
    assert ahead.count(f"thread_idx()[{axis}]") == alone
    assert f"thread_idx()[{axis}]" not in behind
    assert ".store(" in behind
    ((*launch,),) = re.findall(r"block=\((\d+), (\d+), (\d+)\)", code)
    assert int(launch[int(axis)]) > 1


@pytest.mark.parametrize(
    ("fn", "ahead"),
    [
        # Ahead of the last store, with a test on the one before.
        (updates_twice, (1, 1)),
        # Ahead of a loop.  Behind the store in it, a thread may load the element again.
        (updates_in_rounds, (1, 1)),
        # At the start: a thread that runs along could load ``p[i, 0]`` behind the store
        # and ``g`` at a wrong row.
        (follows_an_element_it_stores, (0, 0)),
    ],
    ids=lambda value: value.__name__ if callable(value) else "",
)
def test_where_the_idle_threads_end(
    fn: Callable[..., None], ahead: tuple[int, int]
) -> None:
    body = _first_loop(_code(fn))
    start = body[: body.index(END)]
    assert _stores(start) == ahead
    assert ("(p.iterator" in start) == (ahead != (0, 0))
    assert " for " not in start


def copies(p: torch.Tensor, g: torch.Tensor, x: torch.Tensor) -> None:
    block = hl.register_block_size(p.size(0))
    for i in hl.tile(p.size(0), block_size=block):
        p[i, 0] = g[i, 0] * 2
    for i, j in hl.tile(x.shape, block_size=[None, block]):
        x[i, j] = x[i, j] + 1


def test_a_loop_that_updates_no_tensor_keeps_its_threads() -> None:
    # All of them store the same value.
    assert END not in _code(copies)


def updates_beside_an_arange(p: torch.Tensor, g: torch.Tensor, x: torch.Tensor) -> None:
    for row in hl.tile(x.size(0), block_size=1):
        for i in hl.tile(p.size(1)):
            p[row, i] = p[row, i] + g[row, i]
        columns = hl.arange(32)
        x[row, columns] = x[row, columns] + 1


def test_threads_that_a_loop_needs_wait_for_each_other() -> None:
    # The first loop gives all threads work further down.  Codegen learns of their axis
    # behind the update and generates the kernel again.
    code = _code(updates_beside_an_arange)
    assert END not in code
    load, store = code.index("(p.iterator"), code.index(").store(")
    assert BARRIER in code[load:store], code


def updates_twice_in_a_phase(p: torch.Tensor, g: torch.Tensor, x: torch.Tensor) -> None:
    block = hl.register_block_size(p.size(0))
    for i in hl.tile(p.size(0), block_size=block):
        p[i, 0] = p[i, 0] + g[i, 0]
        p[i, 1] = p[i, 0] * 2
    hl.barrier()
    for i, j in hl.tile(x.shape, block_size=[None, block]):
        x[i, j] = x[i, j] + 1


def subtracts_the_sum_in_a_phase(
    p: torch.Tensor, g: torch.Tensor, x: torch.Tensor
) -> None:
    block = hl.register_block_size(p.size(0))
    for i in hl.tile(p.size(0), block_size=block):
        p[i, :] = p[i, :] - p[i, :].sum(-1)[:, None]
    hl.barrier()
    for i, j in hl.tile(x.shape, block_size=[None, block]):
        x[i, j] = x[i, j] + 1


UPDATES[updates_twice_in_a_phase] = UPDATES[updates_twice]
UPDATES[subtracts_the_sum_in_a_phase] = UPDATES[subtracts_the_sum]


@pytest.mark.parametrize("static_shapes", [True, False])
def test_idle_threads_skip_a_loop_where_a_block_goes_on(static_shapes: bool) -> None:
    # A block of a persistent launch takes its next tile, and all threads wait at the
    # barrier behind the loop.
    code = _code(subtracts_the_sum_in_a_phase, static_shapes)
    assert END not in code
    ((axis, body),) = re.findall(
        r"\n        if virtual_pid >= .*:\n"
        r"            if cute\.arch\.thread_idx\(\)\[(\d)\] == 0:\n"
        r"((?:                .*\n)+)"
        r"        else:\n",
        code,
    )
    assert f"thread_idx()[{axis}]" not in body
    assert ".store(" in body


def _assert_first_threads_store(code: str) -> None:
    loop = code[code.index("pid_shared = ") : code.index("_cute_grid_barrier(")]
    guarded = re.findall(
        r"if cute\.arch\.thread_idx\(\)\[(\d)\] == 0:\n +\(p\..*\.store\(", loop
    )
    assert len(guarded) == loop.count(".store(") > 0, code
    assert loop.count(f"thread_idx()[{guarded[0]}]") == len(guarded)


@pytest.mark.parametrize("static_shapes", [True, False])
def test_idle_threads_store_nothing_in_a_loop_with_a_barrier(
    static_shapes: bool,
) -> None:
    # The barrier between the two stores waits for all threads of the block.
    code = _code(updates_twice_in_a_phase, static_shapes)
    assert END not in code
    assert BARRIER in code
    _assert_first_threads_store(code)


def test_idle_threads_in_the_warp_of_a_first_one_get_barriers() -> None:
    # Two threads of each warp update an element.  With a test on the stores the warp
    # would still make them.
    config = helion.Config.from_dict({"block_sizes": [16, 16], "num_threads": [16, 16]})
    code = _code(updates_twice_in_a_phase, config=config)
    assert "block=(16, 16, 1)" in code
    loop = code[code.index("pid_shared = ") : code.index("_cute_grid_barrier(")]
    assert _stores(loop) == (2, 0)
    load, store = loop.index("(p.iterator"), loop.index(").store(")
    assert BARRIER in loop[load:store], code


def updates_in_a_grid(p: torch.Tensor, g: torch.Tensor, x: torch.Tensor) -> None:
    for i in hl.grid(p.size(0)):
        p[i, 0] = p[i, 0] + g[i, 0]
        p[i, 1] = p[i, 0] * 2
    for i in hl.tile(x.size(0)):
        columns = hl.arange(16)
        x[i, columns] = x[i, columns] + 1


def test_barriers_along_one_idle_axis_order_the_threads_along_all() -> None:
    # Codegen knows the tile's axis at the first loop, which has no use for it.  Its
    # barriers wait for the whole block, so those along the later axis need not end.
    code = _code(updates_in_a_grid)
    assert re.search(r"block=\(\d+, (?!1,)\d+, 1\)", code), code
    assert END not in code
    load, store = code.index("(p.iterator"), code.index(").store(")
    assert BARRIER in code[load:store], code


def stores_a_column_again_in_a_phase(
    p: torch.Tensor, g: torch.Tensor, x: torch.Tensor
) -> None:
    for i in hl.tile(p.size(0)):
        p[i, :] = p[i, :] * 2
        p[i, 0] = g[i, 0]
    hl.barrier()
    for i in hl.tile(x.size(0)):
        columns = hl.arange(32)
        x[i, columns] = x[i, columns] + 1


def test_barriers_for_a_later_axis_only_add_to_the_others() -> None:
    # Two threads share the row and store it ahead of its first column, with a barrier in
    # between.  For the threads along the later axis one more stands ahead of the first
    # store.  It would order both stores behind the load, but the other one keeps its place.
    # It can order what no rule knows of (KNOWN_GAPS.md,
    # cute-static-shapes-leave-overlapping-arguments-unordered).
    kernel = helion.kernel(
        stores_a_column_again_in_a_phase, backend="cute", static_shapes=True
    )
    args = torch.empty(64, 2), torch.empty(64, 2), torch.empty(64, 32)
    bound = cpu_bind(kernel, args)
    config = bound.config_spec.default_config().config | {"num_threads": [2, 4, 0]}
    code = bound.to_code(helion.Config.from_dict(config))
    steps = re.findall(
        r"cute\.arch\.(sync)_threads|\((p|g)\.iterator.*\.(load|store)\(", code
    )
    row, column = [("p", "load"), "sync", ("p", "store")], [("g", "load"), "sync"]
    assert [sync or (name, kind) for sync, name, kind in steps][:6] == [
        *row,
        *column,
        ("p", "store"),
    ], code


def centers_rows_in_a_grid(p: torch.Tensor, g: torch.Tensor, x: torch.Tensor) -> None:
    for i in hl.grid(p.size(0)):
        p[i, :] = p[i, :] - p[i, :].sum(-1)
    for i in hl.tile(x.size(0)):
        columns = hl.arange(16)
        x[i, columns] = x[i, columns] + 1


# Two passes over each row, by two threads with packets of two.
TWO_PASSES = {
    "block_sizes": [2],
    "num_threads": [2, 2],
    "reduction_loops": [8],
    "cute_vector_widths": [2, 2, 2],
}


def test_barriers_order_the_idle_threads_of_a_second_pass() -> None:
    # The barriers know the row's axis, along which two threads share the row.  In the
    # second pass one stands between the load and the store of each packet, and it waits
    # for the threads along the later axis, too.
    kernel = helion.kernel(centers_rows_in_a_grid, backend="cute", static_shapes=True)
    args = torch.empty(4096, 8), torch.empty(4096, 8), torch.empty(30, 16)
    code = cpu_bind(kernel, args).to_code(helion.Config.from_dict(TWO_PASSES))
    second = code[code.index(BARRIER) :]
    load, store = second.index("cute.arch.load(p.iterator"), second.index("_store_u32")
    assert load < store and BARRIER in second[load:store], code
    assert END not in code


def loads_at_a_stored_index_in_a_phase(
    p: torch.Tensor, g: torch.Tensor, x: torch.Tensor
) -> None:
    block = hl.register_block_size(p.size(0))
    for i in hl.tile(p.size(0), block_size=block):
        p[i, 0] = p[i, 0] + 1
        p[i, 1] = g[p[i, 0].to(torch.int64), 0]
    hl.barrier()
    for i, j in hl.tile(x.shape, block_size=[None, block]):
        x[i, j] = x[i, j] + 1


def test_a_loop_that_follows_its_stores_gets_barriers_where_a_block_goes_on() -> None:
    # A thread that stores nothing could load ``g`` at the old ``p[i, 0]``.
    code = _code(loads_at_a_stored_index_in_a_phase)
    loop = code[code.index("pid_shared = ") : code.index("_cute_grid_barrier(")]
    assert "thread_idx()[1] == 0" not in loop
    load, store = loop.index("(p.iterator"), loop.index(").store(")
    assert BARRIER in loop[load:store], code


def follows_a_second_name(
    p: torch.Tensor, q: torch.Tensor, x: torch.Tensor, rows: torch.Tensor
) -> None:
    block = hl.register_block_size(p.size(0))
    for i in hl.tile(p.size(0), block_size=block):
        p[i, 0] = p[i, 0].abs()
        p[i, 1] = rows[q[i, 0].to(torch.int64), 0]
    for i, j in hl.tile(x.shape, block_size=[None, block]):
        x[i, j] = x[i, j] + 1


def follows_a_second_name_in_a_phase(
    p: torch.Tensor, q: torch.Tensor, x: torch.Tensor, rows: torch.Tensor
) -> None:
    block = hl.register_block_size(p.size(0))
    for i in hl.tile(p.size(0), block_size=block):
        p[i, 2] = p[i, 2].abs()
        p[i, 2] = p[i, 2] + 1
        p[i, 0] = rows[i, 1]
        p[i, 1] = rows[q[i, 0].to(torch.int64), 0]
    hl.barrier()
    for i, j in hl.tile(x.shape, block_size=[None, block]):
        x[i, j] = x[i, j] + 1


@pytest.mark.parametrize("one_tensor", [False, True])
def test_a_tensor_that_is_passed_twice_is_one(one_tensor: bool) -> None:
    # A thread that stores nothing could load the old ``p[i, 0]`` through ``q``, and
    # ``rows`` at a row that it does not have.
    p, x, rows = torch.empty(4096, 4), torch.empty(30, 4000), torch.empty(4096, 4)
    args = p, p if one_tensor else torch.empty(4096, 4), x, rows
    body = _first_loop(_code(follows_a_second_name, args=args))
    assert ("(q.iterator" in body[: body.index(END)]) == (not one_tensor)
    code = _code(follows_a_second_name_in_a_phase, args=args)
    loop = code[code.index("pid_shared = ") : code.index("_cute_grid_barrier(")]
    assert BARRIER in loop
    assert ("thread_idx()[1] == 0" in loop) == (not one_tensor)


def fills_a_range_in_a_phase(p: torch.Tensor, g: torch.Tensor, x: torch.Tensor) -> None:
    block = hl.register_block_size(g.size(0))
    for i in hl.tile(g.size(0), block_size=block):
        g[i] = g[i].abs()
        p[hl.arange(i.begin * 2, i.begin * 2 + i.block_size * 2)] = 5.0
        p[i.begin * 2] = 7.0
        g[i] = g[i] + 1
    hl.barrier()
    for i, j in hl.tile(x.shape, block_size=[None, block]):
        x[i, j] = x[i, j] + 1


def moves_a_range_in_a_phase(
    p: torch.Tensor, g: torch.Tensor, x: torch.Tensor, q: torch.Tensor
) -> None:
    block = hl.register_block_size(g.size(0))
    for i in hl.tile(g.size(0), block_size=block):
        both = hl.arange(i.begin * 2, i.begin * 2 + i.block_size * 2)
        g[i] = g[i].abs()
        p[both] = q[both]
        q[both] = 5.0
        g[i] = g[i] + 1
    hl.barrier()
    for i, j in hl.tile(x.shape, block_size=[None, block]):
        x[i, j] = x[i, j] + 1


RANGES = tuple(torch.empty(size) for size in ((8192,), (4096,), (30, 4000), (8192,)))


def test_a_store_in_an_expression_gets_a_test_too() -> None:
    code = _code(fills_a_range_in_a_phase, args=RANGES[:3])
    store = r"p\.__setitem__\(.*\) if mask_0 else None\n"
    assert len(re.findall(store, code)) == 1
    first = r"if cute\.arch\.thread_idx\(\)\[1\] == 0:\n +"
    assert re.search(first + store, code), code


def test_a_loop_with_a_load_by_index_gets_barriers_where_a_block_goes_on() -> None:
    # ``p.__setitem__((n,), q[n]) if mask_0 else None``: this module does not read which
    # elements of ``q`` that loads.
    code = _code(moves_a_range_in_a_phase, args=RANGES)
    loop = code[code.index("pid_shared = ") : code.index("_cute_grid_barrier(")]
    assert "thread_idx()[1] == 0" not in loop
    load, store = loop.index("(q[cutlass"), loop.index("q.__setitem__")
    assert BARRIER in loop[load:store], code


def updates_behind_a_flag_in_a_phase(
    p: torch.Tensor, g: torch.Tensor, x: torch.Tensor
) -> None:
    for i in hl.tile(p.size(0), block_size=32):
        p[i.begin, 1] = g[i.begin, 1]
        if p[i.begin, 1] > 0:
            p[i, 0] = p[i, 0] + g[i, 0]
    hl.barrier()
    for i in hl.tile(x.size(0)):
        columns = hl.arange(32)
        x[i, columns] = x[i, columns] + 1


def columns_minus_their_sum(p: torch.Tensor, g: torch.Tensor, x: torch.Tensor) -> None:
    for i in hl.tile(p.size(1)):
        p[:, i] = p[:, i] - p[:, i].sum(0)
    for i in hl.grid(x.size(0)):
        columns = hl.arange(32)
        x[i, columns] = g[i, columns] + 1


def columns_minus_their_sum_in_a_phase(
    p: torch.Tensor, g: torch.Tensor, x: torch.Tensor
) -> None:
    for i in hl.tile(p.size(1)):
        p[:, i] = p[:, i] - p[:, i].sum(0)
    hl.barrier()
    for i in hl.grid(x.size(0)):
        columns = hl.arange(32)
        x[i, columns] = g[i, columns] + 1


@pytest.mark.parametrize(
    "fn", [columns_minus_their_sum, columns_minus_their_sum_in_a_phase]
)
def test_the_idle_threads_of_a_register_tile_end(fn: Callable[..., None]) -> None:
    # A thread sums four columns in one vector.  Such a tile gets no barriers of its own
    # (``DeviceGridState.wrap_body``), so nothing kept another one from loading ``p``
    # behind the store.
    args = torch.empty(16, 4096), torch.empty(64, 32), torch.empty(64, 32)
    code = _code(fn, args=args)
    assert "_lane_stash = []" in code and BARRIER not in code
    before = code[: code.index("_cute_store_u32_vec(p.iterator")]
    if fn is columns_minus_their_sum:
        assert f"if cute.arch.thread_idx()[1] > 0:\n            {END}" in before, code
    else:
        skip = r"\n +if virtual_pid .*:\n +if cute\.arch\.thread_idx\(\)\[1\] == 0:\n"
        assert re.search(skip, before), code


@pytest.mark.parametrize(
    "fn", [columns_minus_their_sum, columns_minus_their_sum_in_a_phase]
)
@pytest.mark.cuda
@skipIfNotCUDA()
def test_cuda_a_register_tile_updates_each_element_once(
    fn: Callable[..., None],
) -> None:
    p = torch.randint(-3, 4, (8, 1 << 20), device=DEVICE).float()
    expected = p - p.sum(0)
    _run(fn, p, *torch.zeros(2, 64, 32, device=DEVICE))
    torch.testing.assert_close(p, expected, rtol=0, atol=0)


def _updated_behind_a_flag(p: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    result = p.clone()
    result[::32, 1] = g[::32, 1]
    result[:, 0] += g[:, 0] * (g[::32, 1] > 0).repeat_interleave(32)
    return result


UPDATES[updates_behind_a_flag_in_a_phase] = _updated_behind_a_flag


def updates_behind_a_flag_ahead_of_an_arange(
    p: torch.Tensor, g: torch.Tensor, x: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0), block_size=1):
        for i in hl.tile(p.size(1)):
            if g[i.begin, 0] > 0:
                p[row, i] = p[row, i] + g[row, i]
        columns = hl.arange(32)
        x[row, columns] = x[row, columns] + 1


def _code_without_later_barriers(fn: Callable[..., None]) -> str:
    """The code of a kernel that is refused with barriers for a later axis."""
    signals = []
    repair = CuteRegeneration.repair

    def watched(
        self: CuteRegeneration,
        signal: BaseException,
        config: helion.Config,
        *,
        caller_graphs: bool,
    ) -> helion.Config | None:
        signals.append(type(signal))
        return repair(self, signal, config, caller_graphs=caller_graphs)

    with patch.object(CuteRegeneration, "repair", watched):
        code = _code(fn)
    assert signals == [LaterThreadAxes, LaterBarriersRefused]
    return code


def test_idle_threads_store_nothing_in_a_loop_that_is_refused_with_barriers() -> None:
    # Some threads may skip the branch, so no barrier can stand there.  The flag has one
    # between its store and the load for the branch.
    _assert_first_threads_store(
        _code_without_later_barriers(updates_behind_a_flag_in_a_phase)
    )


def updates_beside_a_loop_of_a_loaded_length(
    p: torch.Tensor, g: torch.Tensor, x: torch.Tensor, n: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0), block_size=1):
        for i in hl.tile(p.size(1)):
            p[row, i] = p[row, i] + g[row, i]
        columns = hl.arange(32)
        x[row, columns] = x[row, columns] + 1
    for i in hl.grid(n.size(0)):
        total = n[i, 0]
        for step in hl.grid(n[i, 1].to(torch.int32)):
            total = total + step
        n[i, 1] = total


def updates_and_a_loop_of_a_loaded_length_in_phases(
    p: torch.Tensor, g: torch.Tensor, x: torch.Tensor, n: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0), block_size=1):
        for i in hl.tile(p.size(1)):
            p[row, i] = p[row, i] + g[row, i]
        columns = hl.arange(32)
        x[row, columns] = x[row, columns] + 1
    hl.barrier()
    for i in hl.grid(n.size(0)):
        total = n[i, 0]
        for step in hl.grid(n[i, 1].to(torch.int32)):
            total = total + step
        n[i, 1] = total


def atomics_and_a_loop_of_a_loaded_length_in_phases(
    p: torch.Tensor, g: torch.Tensor, x: torch.Tensor, n: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0), block_size=1):
        for i in hl.tile(p.size(1)):
            hl.atomic_xchg(p, [row, i], g[row, i])
            hl.atomic_add(p, [row, i], g[row, i])
        columns = hl.arange(32)
        x[row, columns] = x[row, columns] + 1
    hl.barrier()
    for i in hl.grid(n.size(0)):
        total = n[i, 0]
        for step in hl.grid(n[i, 1].to(torch.int32)):
            total = total + step
        n[i, 1] = total


@pytest.mark.parametrize(
    ("fn", "pid_type", "waits"),
    [
        (updates_beside_a_loop_of_a_loaded_length, "flat", True),
        (updates_beside_a_loop_of_a_loaded_length, "persistent_blocked", False),
        (updates_and_a_loop_of_a_loaded_length_in_phases, "persistent_blocked", True),
        (atomics_and_a_loop_of_a_loaded_length_in_phases, "persistent_blocked", True),
    ],
)
def test_a_barrier_waits_for_no_loop_that_another_one_can_hang(
    fn: Callable[..., None], pid_type: str, waits: bool
) -> None:
    # Two threads may load different lengths for the second loop.  A block of a persistent
    # launch runs both loops of a phase one after the other (``another_barrier_can_hang``).
    kernel = helion.kernel(fn, backend="cute", static_shapes=True)
    shapes = (512, 256), (512, 256), (512, 32), (64, 2)
    bound = cpu_bind(kernel, tuple(torch.empty(shape) for shape in shapes))
    config = bound.config_spec.default_config().config | {"pid_type": pid_type}
    code = bound.to_code(helion.Config.from_dict(config))
    first = code.index("p.iterator")
    between = code[first : code.index("p.iterator", first + 1)]
    assert (BARRIER in between) is waits, code


def test_a_loop_without_a_place_for_a_barrier_stays_as_it_was() -> None:
    # Here the root loop gives all threads work further down.  The kernel is not refused
    # for the race ahead of that.  (KNOWN_GAPS.md,
    # cute-later-thread-axis-without-a-place-for-a-barrier.)
    code = _code_without_later_barriers(updates_behind_a_flag_ahead_of_an_arange)
    assert not re.search(r"thread_idx\(\)\[\d\] [=>]", code), code


def test_a_refusal_of_later_barriers_keeps_the_others() -> None:
    # ``DeviceGridState.wrap_body`` leaves a register tile without any barrier if they are
    # refused with a ``BackendUnsupported``.  Those that codegen knows how to place would
    # go too.
    def refused() -> None:
        raise helion.exc.BackendUnsupported("cute", "no place")

    with pytest.raises(LaterBarriersRefused) as refusal, later_barriers(3):
        refused()
    assert refusal.value.roots == {3}
    assert not isinstance(refusal.value, helion.exc.BackendUnsupported)
    with pytest.raises(helion.exc.BackendUnsupported), later_barriers(None):
        refused()


def test_a_config_is_not_refused_for_later_barriers() -> None:
    kernel = helion.kernel(updates_twice, backend="cute")
    bound = cpu_bind(kernel, (torch.empty(8, 4),) * 3)
    config = bound.config_spec.default_config()
    policy, refusal = CuteRegeneration(), helion.exc.InvalidConfig("an option")
    with bound.env, policy.scope():
        assert policy.repair(refusal, config, caller_graphs=False) is None
        policy.repair(LaterThreadAxes({1: {2: 4}}), config, caller_graphs=False)
        state = cute_env_state(bound.env)
        assert state.later_thread_axes == {1: {2: 4}}
        assert policy.repair(refusal, config, caller_graphs=False) is config
        assert (state.later_thread_axes, state.later_barriers_refused) == ({}, {1})


def test_a_scan_keeps_its_order_rather_than_later_barriers() -> None:
    # Such a barrier between the loads of a tile and a store ahead of a scan stands in the
    # way of a pass of its own for that store, which a loop has without it.
    kernel = helion.kernel(updates_twice, backend="cute")
    bound = cpu_bind(kernel, (torch.empty(8, 4),) * 3)
    config, policy = bound.config_spec.default_config(), CuteRegeneration()
    with bound.env, policy.scope():
        state = cute_env_state(bound.env)
        policy.repair(LaterThreadAxes({1: {2: 4}}), config, caller_graphs=False)
        signal = ScanViewsUnplaced(7)
        assert policy.repair(signal, config, caller_graphs=False) is config
        assert (state.later_thread_axes, state.later_barriers_refused) == ({}, {1})
        assert not state.unplaced_scan_views
        # Without these barriers the loop gives up the order, as it would have before.
        assert policy.repair(signal, config, caller_graphs=False) is config
        assert state.unplaced_scan_views == {7}


ROUNDED_PRODUCT = (
    "v = _cute_inline_asm_elementwise((cutlass.BFloat16(v), cutlass.BFloat16(w)), "
    "asm='mul.rn.bf16 $0, $1, $2;', constraints='=h,h,h', dtype=cutlass.BFloat16, "
    "is_pure=True)"
)
ROW_SUM = "s = cute.arch.warp_reduction_sum(v, threads_in_group={})"
# (As ``amin`` and ``prod`` are written.)
ROW_MIN = "s = cute.arch.warp_reduction(v, _cute_nan_min, threads_in_group={})"
SHARED_SUM = "s = _cute_grouped_reduce_shared_two_stage(v, 'sum', 0, group_span=64)"


@pytest.mark.parametrize(
    ("statement", "idle"),
    [
        ("v = i * 2", {0, 1, 2}),
        ("v = cute.arch.thread_idx()[0]\nx.store(v)", {1, 2}),
        # An index that nothing reads, and one that only such a variable reads.
        ("v = cute.arch.thread_idx()[0]\nm = v < 4", {0, 1, 2}),
        ("if cute.arch.thread_idx()[1] == 0:\n    f()", set()),
        ("if cute.arch.thread_idx()[1] == 0:\n    v = max(i, 2)", {0, 1, 2}),
        ("v = abs(i)", {0, 1, 2}),
        (BARRIER, {0, 1, 2}),
        ("v = _cute_element_policy_load_if(x, m, cutlass.Int32, 'l2_last')", {0, 1, 2}),
        # Whole groups end, or none: axis 1 comes behind the 8 threads of axis 0, axis 2
        # behind 32.
        (ROW_SUM.format(8), {1, 2}),
        (ROW_SUM.format(16), {2}),
        (ROW_SUM.format(32), {2}),
        (ROW_MIN.format(8), {1, 2}),
        (ROW_MIN.format(16), {2}),
        (SHARED_SUM, set()),
        # A product that is rounded on its own, two values at once, and the test of
        # ``insert_idle_tests``, the same on all threads.
        (ROUNDED_PRODUCT, {0, 1, 2}),
        ("v, w = _cute_tanh_f32x2(v, w)", {0, 1, 2}),
        ("v = cute.arch.mul_packed_f32x2(v, w)", {0, 1, 2}),
        ("k = _cute_argreduce_key_0123456789abcdef(v, i, 4)", {0, 1, 2}),
        ("if not i < 8:\n    _cute_end_block()", {0, 1, 2}),
        # Assembly that can wait for other threads or write memory.
        (ROUNDED_PRODUCT.replace("mul.rn.bf16 $0, $1, $2;", "bar.sync 0;"), set()),
        # Anything else between threads needs all of them, and so may a call that is
        # not known.
        ("s = cute.arch.shuffle_sync(v, 3)", set()),
        ("m = cute.arch.alloc_smem(cutlass.Float32, 8)", set()),
        ("cute.gemm(op, c, a, b, c)", set()),
        ("s = _cute_new_helper(v)", set()),
        ("t = cute.arch.thread_idx()\nx.store(t[0])", set()),
    ],
)
def test_which_threads_can_end(statement: str, idle: set[int]) -> None:
    assert _idle_axes(ast.parse(statement).body, (8, 4, 2)) == idle


@pytest.mark.parametrize(
    ("statement", "row", "waits"),
    [
        ("x.store(v)", 8, False),
        (BARRIER, 32, True),
        (SHARED_SUM, 32, True),
        # ``shuffle_sync`` waits for the whole warp, also in a sum over 8 of its threads.
        # Threads behind a row of 32 are in warps of their own.
        (ROW_SUM.format(8), 8, True),
        (ROW_SUM.format(8), 32, False),
        (ROW_MIN.format(8), 8, True),
        (ROW_MIN.format(8), 32, False),
    ],
)
def test_which_loops_wait_for_other_threads(
    statement: str, row: int, waits: bool
) -> None:
    body = ast.parse(f"if v > 0:\n    {statement}").body
    assert _waits_for_others(body, (row, 4, 1), frozenset({1})) == waits


def _with_arguments(*names: str, apart: bool = True) -> Any:
    """A device function that takes tensors, proven to lie apart or not."""
    return SimpleNamespace(
        arguments=[TensorArg(name, torch.empty(4), name) for name in names],
        proven_disjoint_tensor_pairs=lambda: (
            set(map(frozenset, itertools.combinations(names, 2))) if apart else set()
        ),
    )


LOAD, STORE = "v = (p.iterator + i).load()", "(p.iterator + i).store(w)"
# ``p[0, 0]`` and ``p[0, 1]``
FIRST_COLUMN, SECOND_COLUMN = (
    f"(p.iterator + cutlass.Int32({i}) * cutlass.Int32(p.layout.stride[1]))"
    for i in range(2)
)
FIRST = "if cute.arch.thread_idx()[1] == 0:\n    (p.iterator + i).store(w)"
ADD = "if cute.arch.thread_idx()[1] == 0:\n    cute.arch.atomic_add(p.iterator + i, w)"
RANGE = "p.__setitem__((i,), w) if m else None"


@pytest.mark.parametrize(
    ("statements", "can_race"),
    [
        # A thread loads what another one has stored.
        ([LOAD, STORE], True),
        ([LOAD, BARRIER, STORE], False),
        # Both have stored the same value, unless it is the first of two.
        ([STORE, LOAD], False),
        ([STORE, STORE, LOAD], True),
        ([STORE, BARRIER, STORE, LOAD], False),
        ([STORE, STORE, BARRIER, LOAD], False),
        # Two columns are one if ``p`` is expanded: their stride is 0.
        ([f"v = {FIRST_COLUMN}.load()", f"{SECOND_COLUMN}.store(w)"], True),
        # Only the first thread stores or adds.
        ([FIRST, LOAD], True),
        ([FIRST, BARRIER, LOAD], False),
        ([ADD, LOAD], True),
        ([STORE, ADD], True),
        ([STORE, BARRIER, ADD, BARRIER, LOAD], False),
        # A store of a range, by all threads.
        ([RANGE, LOAD], False),
        ([RANGE, RANGE, LOAD], True),
        ([RANGE, ADD], True),
        ([RANGE, BARRIER, ADD], False),
        # Around a loop, and through an address that names no tensor.
        (["for r in range(4):\n    " + STORE + "\n    " + LOAD], True),
        (["v = p_row.load()", STORE], True),
        (
            [
                f"while c:\n    {LOAD}\n    if v > 0:\n        break\n    {BARRIER}",
                STORE,
            ],
            True,
        ),
        (["if (p.iterator + i).load() > 0:\n    " + STORE], True),
    ],
)
def test_which_threads_that_do_the_same_can_race(
    statements: list[str], can_race: bool
) -> None:
    body = ast.parse("\n".join(statements)).body
    assert _can_race(_with_arguments("p"), body, frozenset({1})) == can_race


@pytest.mark.parametrize("apart", [False, True])
def test_only_a_proof_keeps_two_tensors_apart(apart: bool) -> None:
    body = ast.parse("v = (g.iterator + i).load()\n" + STORE).body
    fn = _with_arguments("p", "g", apart=apart)
    assert _can_race(fn, body, frozenset({1})) == (not apart)


@pytest.mark.parametrize(
    ("statement", "others"),
    [
        (STORE, False),
        (f"p.__setitem__((i,), {LOAD[4:]}) if m else None", False),
        ("row = p.iterator + cutlass.Int32(i)\nv = cute.arch.load(row, t)", False),
        ("cute.arch.atomic_add(p.iterator + i, w * p.layout.stride[0])", False),
        # Any other may load or store, at any time.
        ("v = p[i]", True),
        ("p[i] = v", True),
        ("p.__setitem__((i,), p[i + 1])", True),
        ("old = cute.arch.atomic_add(p.iterator + i, w)", True),
        ("v = helper(p.iterator + i)", True),
        ("row = p.iterator + i\nhelper(row)", True),
        ("v = (q.iterator + p[i]).load()", True),
        ("v = (q.iterator + helper(p.iterator)).load()", True),
        ("helper(p)", True),
    ],
)
def test_which_accesses_are_read(statement: str, others: bool) -> None:
    fn, body = _with_arguments("p", "q"), ast.parse(statement).body
    assert _has_other_accesses(fn, body) == others
    if others:
        assert _can_race(fn, body, frozenset({1}))


def adds_the_sum(p: torch.Tensor, g: torch.Tensor, x: torch.Tensor) -> None:
    for i in hl.tile(p.size(0)):
        p[i, 0] = p[i, 0] + p[i, :].sum(-1)
    for i in hl.tile(x.size(0)):
        columns = hl.arange(32)
        x[i, columns] = x[i, columns] + 1


def adds_the_sum_in_a_phase(p: torch.Tensor, g: torch.Tensor, x: torch.Tensor) -> None:
    for i in hl.tile(p.size(0)):
        p[i, 0] = p[i, 0] + p[i, :].sum(-1)
    hl.barrier()
    for i in hl.tile(x.size(0)):
        columns = hl.arange(32)
        x[i, columns] = x[i, columns] + 1


for _adds in (adds_the_sum, adds_the_sum_in_a_phase):
    UPDATES[_adds] = lambda p, g: torch.cat([p[:, :1] + p.sum(-1, True), p[:, 1:]], 1)


@pytest.mark.parametrize("fn", [adds_the_sum, adds_the_sum_in_a_phase])
def test_barriers_for_other_axes_can_order_the_idle_threads_too(
    fn: Callable[..., None],
) -> None:
    # The threads that share a row need a barrier between its loads and the store.  It
    # waits for the whole block, so those along the later axis load the old row as well.
    code = _code(fn)
    assert re.search(r"block=\(\d+, \d+, (?!1\))\d+\)", code), code
    assert END not in code
    update = code[code.index("(p.iterator") : code.index(").store(")]
    assert BARRIER in update and "thread_idx()[2]" not in update, code


@pytest.mark.parametrize("barrier", [False, True])
def test_a_load_through_an_address_follows_the_store_of_its_tensor(
    barrier: bool,
) -> None:
    # ``cute_vloop_sink`` keeps the address of a row in a variable.
    body = ast.parse(f"""
(n.iterator + i).store(v)
{BARRIER if barrier else "pass"}
_vsink_ptr = n.iterator + i
index = cute.arch.load(_vsink_ptr + 4, cutlass.Int64)
(q.iterator + i).store((p.iterator + index).load())
""").body
    fn = _with_arguments("n", "p", "q")
    assert _tensors_of_names(fn, body)["_vsink_ptr"] == "n"
    n, p, q = (_storage_id(arg.fake_value) for arg in fn.arguments)
    storages = {"read": {p}, "write": {n, q}, "atomic": set()}
    assert _follows_its_stores(fn, body, storages, behind_a_barrier=True)
    assert _follows_its_stores(fn, body, storages, behind_a_barrier=False) == (
        not barrier
    )


def test_all_threads_have_run_what_stands_ahead_of_a_loop() -> None:
    ahead = """
pad = cute.arch.alloc_smem(cutlass.Uint8, 64)
_helion_pdl_spread_keep(pad.toint())
begin = cute.arch.thread_idx()[1]
if n > 4:
    begin = 4
"""
    for loop, idle in {
        "p.store(n)": {0, 1, 2},
        "p.store(begin)": {0, 2},
        "end = begin + n\nif end > 4:\n    p.store(n)": {0, 2},
        "p.store(pad[0])": set(),
    }.items():
        axes = _idle_axes(ast.parse(loop).body, (8, 4, 2), ast.parse(ahead).body)
        assert axes == idle, loop


# All kernels of the tests above.  Each has another reason for the place where its idle
# threads end, skip the loop, store nothing or wait, and a wrong one shows only here.
@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("fn", list(UPDATES), ids=lambda fn: fn.__name__)
def test_cuda_each_element_is_updated_once(fn: Callable[..., None]) -> None:
    p, g = (torch.randint(-3, 4, (1 << 18, 4), device=DEVICE).float() for _ in "pg")
    x = torch.zeros(30, 4000, device=DEVICE)
    expected = UPDATES[fn](p, g)
    kernel = helion.kernel(fn, backend="cute", static_shapes=True)
    run = kernel.bind((p, g, x))
    run.compile_config(run.config_spec.default_config())(p, g, x)
    torch.testing.assert_close(p, expected, rtol=0, atol=0)


def _run(fn: Callable[..., None], *args: torch.Tensor) -> helion.Config:
    """Run ``fn`` with its default config."""
    run = helion.kernel(fn, backend="cute", static_shapes=True).bind(args)
    config = run.config_spec.default_config()
    run.compile_config(config)(*args)
    return config


@pytest.mark.cuda
@skipIfNotCUDA()
def test_cuda_a_range_keeps_what_is_stored_behind_it() -> None:
    p, q = torch.zeros(2, 1 << 18, device=DEVICE)
    g, x = torch.zeros(1 << 17, device=DEVICE), torch.zeros(30, 4000, device=DEVICE)
    config = _run(fills_a_range_in_a_phase, p, g, x)
    expected = torch.full_like(p, 5.0)
    expected[:: 2 * config.block_sizes[0]] = 7.0
    torch.testing.assert_close(p, expected, rtol=0, atol=0)
    q.copy_(torch.arange(1 << 18, device=DEVICE) % 100)
    expected = q.clone()
    _run(moves_a_range_in_a_phase, p, g, x, q)
    torch.testing.assert_close(p, expected, rtol=0, atol=0)
    torch.testing.assert_close(q, torch.full_like(q, 5.0), rtol=0, atol=0)
    torch.testing.assert_close(g, torch.full_like(g, 2.0), rtol=0, atol=0)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_cuda_a_row_that_is_loaded_again_is_updated_once() -> None:
    p = torch.randint(-3, 4, (1 << 15, 32), device=DEVICE).float()
    x = torch.zeros(30, 16, device=DEVICE)
    expected = p - p.sum(-1, keepdim=True)
    kernel = helion.kernel(centers_rows_in_a_grid, backend="cute", static_shapes=True)
    run = kernel.bind((p, p.clone(), x))
    run.compile_config(helion.Config.from_dict(TWO_PASSES))(p, p.clone(), x)
    torch.testing.assert_close(p, expected, rtol=0, atol=0)
