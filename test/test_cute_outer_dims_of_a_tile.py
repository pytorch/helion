"""Barriers in a tile over several dims, where the index of an outer dim tells threads apart.

A loop over ``hl.tile([64, 4])`` is two loops in the code, and the index of the outer dim is
defined ahead of the inner one. The barrier pass gets that definition in a run of its own
(``lane_loops/nest_check.py``), and with it the place where each thread begins a loop such as
``hl.grid(c.index, c.index + 2)``.
"""

from __future__ import annotations

import ast
import re

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_codegen import mock_cuda_unavailable
import helion.language as hl

pytestmark = pytest.mark.cpu_only

_KERNEL = {"backend": "cute", "static_shapes": True, "autotune_effort": "none"}
_BARRIER = "cute.arch.sync_threads()"


def _arguments(device: str = "cpu") -> tuple[torch.Tensor, ...]:
    """``a`` with one place for each of 512 rows, ``ids`` with a one in column 5, and ``x``."""
    ids = torch.zeros(64, dtype=torch.int32, device=device)
    ids[5] = 1
    a = torch.zeros(512, dtype=torch.int32, device=device)
    x = torch.arange(256, dtype=torch.int32, device=device).view(64, 4)
    return a, ids, x, torch.zeros_like(x)


def _code(kernel) -> str:
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, _arguments())
        return bound.to_code(bound.config_spec.default_config())


@helion.kernel(**_KERNEL)
def _on_the_outer_dim(a, ids, x, out):
    # One thread of ``c`` makes the second store, and any other one can make the first
    # store behind it.
    for i in hl.grid(a.size(0)):
        for c, _d in hl.tile([64, 4], block_size=[64, 4]):
            a[i] = 6
            if ids[c] > 0:
                a[i] = 9


@helion.kernel(**_KERNEL)
def _on_the_middle_dim(a, ids, x, out):
    for i in hl.grid(a.size(0)):
        for _d, c, _e in hl.tile([4, 64, 2], block_size=[4, 64, 2]):
            a[i] = 6
            if ids[c] > 0:
                a[i] = 9


@helion.kernel(**_KERNEL)
def _in_a_loop_in_the_tile(a, ids, x, out):
    for i in hl.grid(a.size(0)):
        for c, _d in hl.tile([64, 4], block_size=[64, 4]):
            for _e in hl.tile(2, block_size=2):
                a[i] = 6
                if ids[c] > 0:
                    a[i] = 9


_STORES = [_on_the_outer_dim, _on_the_middle_dim, _in_a_loop_in_the_tile]


@pytest.mark.parametrize("kernel", _STORES)
def test_two_stores_of_one_place_take_a_barrier(kernel) -> None:
    code = _code(kernel)
    first, second = code.index(".store(cutlass.Int32(6))"), code.index("Int32(9))")
    assert _BARRIER in code[first:second], code


@pytest.mark.cuda
@pytest.mark.parametrize("kernel", _STORES)
def test_two_stores_of_one_place_on_a_device(kernel) -> None:
    a, *rest = _arguments(DEVICE)
    for _launch in range(20):
        a.zero_()
        kernel(a, *rest)
        assert (a == 9).all()


@helion.kernel(**_KERNEL)
def _in_a_branch_on_the_inner_dim(a, ids, x, out):
    # A thread may skip the branch, so no barrier can stand in it.
    for i in hl.grid(a.size(0)):
        for c, d in hl.tile([64, 4], block_size=[64, 4]):
            if x[0, d] < 9:
                a[i] = 6
                if ids[c] < 9:
                    a[i] = 9


@helion.kernel(**_KERNEL)
def _beside_a_sum_that_threads_may_skip(a, ids, x, out):
    # One more barrier could hang the kernel (``another_barrier_can_hang``).
    for i in hl.grid(a.size(0)):
        for c, d in hl.tile([8, 4], block_size=[8, 4]):
            a[i] = 6
            if ids[c] < 9:
                a[i] = 9
            if ids[c] > 9:
                out[c, 0] = x[c, d].sum(-1)


@helion.kernel(**_KERNEL)
def _each_thread_its_own_element(a, ids, x, out):
    for _i in hl.grid(2):
        for c, d in hl.tile([64, 4], block_size=[64, 4]):
            out[c, d] = x[c, d] + 1
            if ids[c] > 0:
                out[c, d] = 9


@pytest.mark.parametrize(
    "kernel", [_in_a_branch_on_the_inner_dim, _beside_a_sum_that_threads_may_skip]
)
def test_a_kernel_without_a_place_for_the_barrier_stays_as_it_is(kernel) -> None:
    """All threads make both stores here, which nothing in the code tells
    (KNOWN_GAPS.md, cute-races-on-an-outer-dim-where-no-barrier-can-stand)."""
    code = _code(kernel)
    first, second = code.index(".store(cutlass.Int32(6))"), code.index("Int32(9))")
    assert _BARRIER not in code[first:second], code


def test_threads_with_an_element_each_take_no_barrier_between_their_stores() -> None:
    code = _code(_each_thread_its_own_element)
    first, second = code.index(".store("), code.rindex(".store(")
    assert first < second
    assert _BARRIER not in code[first:second], code


@helion.kernel(**_KERNEL)
def _in_a_tile_that_ends_ahead_of_its_threads(a, ids, x, out):
    # The threads 13 to 15 have no element.  They load a zero, and make the second store.
    for i in hl.grid(a.size(0)):
        for c, _d in hl.tile([13, 4], block_size=[16, 4]):
            a[i] = 6
            if ids[c] < 1:
                a[i] = 9


@helion.kernel(**_KERNEL)
def _beside_another_pair_in_a_tile_that_ends_ahead_of_its_threads(a, ids, x, out):
    # The stores of ``out[i, 0]`` need a barrier, as ``c`` has an element on each of its
    # threads.  It would stand between the two of ``a[i]``, too.
    for i in hl.grid(x.size(0)):
        for c, e, _d in hl.tile([8, 5, 2], block_size=[8, 8, 2]):
            a[i] = 6
            out[i, 0] = 6
            if ids[c] > 0:
                out[i, 0] = 9
            if ids[e] < 1:
                a[i] = 9


@helion.kernel(**_KERNEL)
def _around_another_pair_in_a_tile_that_ends_ahead_of_its_threads(a, ids, x, out):
    # The loop inside has its barriers before the nest gets any.
    for i in hl.grid(x.size(0)):
        for c, e, _d in hl.tile([8, 5, 2], block_size=[8, 8, 2]):
            a[i] = 6
            for _ in hl.grid(2):
                out[i, 0] = 6
                if ids[c] > 0:
                    out[i, 0] = 9
            if ids[e] < 1:
                a[i] = 9


@helion.kernel(**_KERNEL)
def _in_a_loop_in_a_tile_that_ends_ahead_of_its_threads(a, ids, x, out):
    # The next round of ``c`` needs the barrier, too, and for it the loop is one statement
    # with both stores: no element decides on the 6, which has no mask.
    for i in hl.grid(a.size(0)):
        for c, _d in hl.tile([38, 4], block_size=[16, 4]):
            for _ in hl.grid(2):
                a[i] = 6
                if ids[c] < 1:
                    a[i] = 9


@pytest.mark.parametrize(
    "kernel",
    [
        _in_a_tile_that_ends_ahead_of_its_threads,
        _beside_another_pair_in_a_tile_that_ends_ahead_of_its_threads,
        _around_another_pair_in_a_tile_that_ends_ahead_of_its_threads,
        _in_a_loop_in_a_tile_that_ends_ahead_of_its_threads,
    ],
)
def test_a_store_in_a_tile_that_ends_ahead_of_its_threads_takes_a_barrier(
    kernel,
) -> None:
    """And the mask of the tile, or the 9 of such a thread would be the last one."""
    code = _code(kernel)
    first, second = (
        match.start()
        for value in (6, 9)
        for match in re.finditer(rf"\(a\.iterator.*Int32\({value}\)\)", code)
    )
    assert _BARRIER in code[first:second], code
    assert re.search(r"if mask_\d:\n *$", code[first:second]), code


@helion.kernel(**_KERNEL)
def _in_a_kernel_that_is_refused_with_the_masks(a, ids, x, out):
    # No barrier can stand in the loop, which has another length on each thread of ``e``.
    # With its mask in the condition of ``while`` the stores there would need one.
    for i in hl.grid(x.size(0)):
        for c, e in hl.tile([13, 13], block_size=[16, 16]):
            a[i] = 6
            if ids[c] < 1:
                a[i] = 9
            for _ in hl.grid(ids[e]):
                n = ids[3]
                while n < 2:
                    out[i, 1], n = out[i, 0] + 4, n + 1


def test_a_store_that_a_thread_without_an_element_makes_takes_no_barrier() -> None:
    """The barrier would make that store the last one in each launch (KNOWN_GAPS.md,
    cute-races-on-an-outer-dim-where-no-barrier-can-stand)."""
    code = _code(_in_a_kernel_that_is_refused_with_the_masks)
    first, second = code.index(".store(cutlass.Int32(6))"), code.index("Int32(9))")
    assert _BARRIER not in code[first:second], code


@helion.kernel(**_KERNEL)
def _behind_a_barrier_that_a_later_pass_moves(ids: torch.Tensor) -> torch.Tensor:
    # The load of ``ids[i, c]`` has a barrier behind the store of ``ids[i, 0]``, between the
    # two of ``a[i]``.  ``hoist_reload_barriers`` would take it out of the loops.
    a = torch.empty([ids.size(0)], dtype=torch.int32, device=ids.device)
    for i in hl.grid(ids.size(0)):
        ids[i, 0] = 1
        for c, _d in hl.tile([60, 4], block_size=[64, 4]):
            a[i] = 6
            if not ids[i, c]:
                a[i] = 9
    return a


@helion.kernel(**_KERNEL)
def _two_pairs_behind_a_barrier_that_a_later_pass_moves(
    ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Each thread has a ``c``, so the two stores of ``out`` alone would take the barrier.
    a = torch.empty([ids.size(0)], dtype=torch.int32, device=ids.device)
    out = torch.empty([ids.size(0), 8], dtype=torch.int32, device=ids.device)
    for i in hl.grid(ids.size(0)):
        ids[i, 0] = 1
        for c, e, _d in hl.tile([8, 5, 2], block_size=[8, 8, 2]):
            out[i, 0] = 6
            a[i] = 6
            if not ids[i, e]:
                a[i] = 9
            out[i, c] = 7
    return a, out


@pytest.mark.parametrize(
    "kernel",
    [
        _behind_a_barrier_that_a_later_pass_moves,
        _two_pairs_behind_a_barrier_that_a_later_pass_moves,
    ],
)
def test_a_barrier_of_a_load_stays_between_the_two_stores(kernel) -> None:
    """The last round of the barrier pass counts on it, and ``hoist_reload_barriers``
    leaves it where it is.  A thread without an element stores no 9, which has the mask of
    the tile."""
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, (torch.ones(8, 64, dtype=torch.int32),))
        code = bound.to_code(bound.config_spec.default_config())
    first, second = code.index(".store(cutlass.Int32(6))"), code.index("Int32(9))")
    assert code.count(_BARRIER) == 1
    assert _BARRIER in code[first:second], code
    assert re.search(r"elif mask_\d:\n", code[first:second]), code


@helion.kernel(**_KERNEL)
def _scatter_in_each_iteration(a, ids, x, out):
    # The loop over ``c`` is inside the one over the threads' columns.
    for i in hl.grid(16):
        for c, d in hl.tile([64, 60], block_size=[1, 64]):
            hl.store(a, [ids[d] + i * 32], c.begin + 1)


def test_iterations_that_store_where_the_data_says_take_a_barrier() -> None:
    """A slow thread could store what it has from an earlier ``c`` over a later one.  In
    the other order of the loops a barrier has always closed the inner one."""
    with mock_cuda_unavailable():
        bound = cpu_bind(_scatter_in_each_iteration, _arguments())
    config = {**bound.config_spec.default_config().config, "loop_orders": [[1, 0]]}
    code = bound.to_code(bound.config_spec.normalized_config(helion.Config(**config)))
    loops = [node for node in ast.walk(ast.parse(code)) if isinstance(node, ast.For)]
    assert ast.unparse(loops[-1].iter) == "range(cutlass.Int32(0), cutlass.Int32(64))"
    assert ast.unparse(loops[-1].body[-1]) == _BARRIER, code


@helion.kernel(**_KERNEL)
def _beside_a_sum(a, ids, x, out):
    # The threads of the sum run the tile, too, and each store there gets a test for the
    # one thread that makes it (``_guard_loop_stores``).
    for r in hl.tile(64):
        out[0, 0] = ids[r].sum(-1)
        for c, _d in hl.tile([8, 2]):
            a[0] = 6
            a[c] = 9


@pytest.mark.parametrize(
    "config",
    [
        {"block_sizes": [16, 8, 2], "num_threads": [16, 8, 2]},
        # Here each thread has two rows, and the tile stands behind their loop.
        {"block_sizes": [64, 8, 2], "num_threads": [32, 8, 2]},
    ],
)
def test_two_stores_beside_a_sum_take_a_barrier(config) -> None:
    with mock_cuda_unavailable(), cpu_target():
        bound = cpu_bind(_beside_a_sum, _arguments())
        code = bound.to_code(
            bound.config_spec.normalized_config(helion.Config(**config))
        )
    first, second = code.index(".store(cutlass.Int32(6))"), code.index("Int32(9))")
    assert _BARRIER in code[first:second], code


def _rows_of_32(device: str = "cpu") -> tuple[torch.Tensor, ...]:
    """``a`` of 64 places a row, a flag for each row, ``x`` of 32 columns, and its sums."""
    a = torch.zeros(4, 64, dtype=torch.int32, device=device)
    flags = torch.tensor([1, 0, 1, 1], dtype=torch.int32, device=device)
    x = torch.arange(128, dtype=torch.int32, device=device).view(4, 32)
    return a, flags, x, torch.zeros(4, 2, dtype=torch.int32, device=device)


@helion.kernel(**_KERNEL)
def _in_a_branch_with_a_sum(a, flags, x, out):
    # The lanes of the sum go around the branch, which has to leave their loop with the
    # barrier in it (``_lift_lane_invariant_if``).
    for i in hl.grid(4):
        if flags[i] > 0:
            out[i, 0] = x[i, :].sum(-1)
            for c, _d in hl.tile([64, 4], block_size=[64, 4]):
                a[i, 0] = 6
                a[i, c] = 7


@helion.kernel(**_KERNEL)
def _in_a_branch_with_a_sum_in_a_loop(a, flags, x, out):
    # The lanes change places with the loop over ``n``.  The barrier behind it accesses
    # none of the tensors there (``_unclassified_accesses``).
    for i in hl.grid(4):
        if flags[i] > 0:
            for n in hl.grid(2):
                out[i, n] = x[i, :].sum(-1)
            for c, _d in hl.tile([64, 4], block_size=[64, 4]):
                a[i, 0] = 6
                a[i, c] = 7


_SUMS_IN_A_BRANCH = [_in_a_branch_with_a_sum, _in_a_branch_with_a_sum_in_a_loop]


@pytest.mark.parametrize("kernel", _SUMS_IN_A_BRANCH)
def test_a_sum_in_the_branch_is_not_refused_for_the_barrier(kernel) -> None:
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, _rows_of_32())
        code = bound.to_code(bound.config_spec.default_config())
    first = code.index(".store(cutlass.Int32(6))")
    assert _BARRIER in code[first : code.index("Int32(7))")], code


@pytest.mark.cuda
@pytest.mark.parametrize("kernel", _SUMS_IN_A_BRANCH)
def test_a_sum_in_the_branch_on_a_device(kernel) -> None:
    a, flags, x, out = _rows_of_32(DEVICE)
    sums = (x.sum(-1, dtype=torch.int32) * flags)[:, None]
    columns = 1 if kernel is _in_a_branch_with_a_sum else 2
    for _launch in range(20):
        a.zero_()
        out.zero_()
        kernel(a, flags, x, out)
        assert (a == 7 * flags[:, None]).all()
        assert (out[:, :columns] == sums).all()


@helion.kernel(**_KERNEL)
def _ahead_of_a_sum_in_a_branch(a, flags, x, out):
    # One thread sums the row in packets.  Their loop goes around the tile, too, and the
    # branch has to leave it, past the barrier (``_lift_lane_invariant_if``).
    for i in hl.grid(4):
        for c, _d in hl.tile([64, 4], block_size=[64, 4]):
            a[i, 0] = 6
            if x[0, c.index // 2] > 20:
                a[i, 0] = 9
        if flags[i] > 0:
            out[i, 0] = x[i, :].sum(-1)


@helion.kernel(**_KERNEL)
def _ahead_of_a_sum_in_a_branch_on_a_tensor_that_is_written(a, flags, x, out):
    for i in hl.grid(4):
        for c, _d in hl.tile([64, 4], block_size=[64, 4]):
            a[i, 0] = 6
            if x[0, c.index // 2] > 20:
                a[i, 0] = 9
        if flags[i] > 0:
            out[i, 0] = x[i, :].sum(-1)
    for i in hl.grid(4):
        flags[i + 4] = 1


@pytest.mark.parametrize(
    "kernel",
    [
        _ahead_of_a_sum_in_a_branch,
        _ahead_of_a_sum_in_a_branch_on_a_tensor_that_is_written,
    ],
)
def test_a_sum_in_a_branch_behind_the_tile_is_not_refused_for_the_barrier(
    kernel,
) -> None:
    a, _flags, x, out = _rows_of_32()
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, (a, torch.ones(8, dtype=torch.int32), x, out))
        config = {**bound.config_spec.default_config().config, "num_threads": [1]}
        code = bound.to_code(
            bound.config_spec.normalized_config(helion.Config(**config))
        )
    # (The branch on ``flags[i]`` has the tile in both of its arms.)
    pairs = code.split(".store(cutlass.Int32(6))")[1:]
    assert len(pairs) == 2
    assert all(_BARRIER in pair[: pair.index("Int32(9))")] for pair in pairs), code


@helion.kernel(**_KERNEL)
def _ahead_of_a_scan_of_another_view(x, dst, u, first):
    # ``x`` may be another view of what ``dst`` stores.  So that store gets a pass of its
    # own ahead of the scan (``separate_scan_stores``).  The barrier of the last round,
    # between the packet of ``u`` and its store, stands ahead of it.
    for c in hl.tile(8):
        for k in hl.grid(first[c.index], first[c.index] + 2):
            for m in hl.tile(64):
                dst[c, m] = 1.0
                scan = hl.cumsum(x[c, m], dim=1, reverse=True)
                hl.store(u, [c.index + k, m], scan.squeeze(0) + u[c.index + k, m])


def test_a_store_still_gets_its_pass_ahead_of_a_scan() -> None:
    base = torch.zeros(8, 65)
    first = torch.arange(8, dtype=torch.int32) % 3
    args = base[:, :64], base[:, 1:], torch.zeros(24, 64), first
    with mock_cuda_unavailable():
        bound = cpu_bind(_ahead_of_a_scan_of_another_view, args)
        default = bound.config_spec.default_config().config
        config = helion.Config(
            **{
                **default,
                "num_threads": [8, 1],
                "cute_vector_widths": [4] * len(default["cute_vector_widths"]),
            }
        )
        code = bound.to_code(bound.config_spec.normalized_config(config))
    store = next(
        line for line in code.splitlines() if "(dst.iterator" in line and "1.0" in line
    )
    between = code[code.index(store) : code.index("scan_acc = ")]
    assert "(x.iterator" not in code[: code.index(store)], code
    assert "for lane_" in between, code
    assert _BARRIER in between, code
    # The last round's own barrier is there, too.
    load, *_, last = (
        match.start() for match in re.finditer(r"\(u\.iterator|load\(u\.", code)
    )
    assert ".store(" in code[last:].splitlines()[0], code
    assert _BARRIER in code[load:last], code


@helion.kernel(**_KERNEL)
def _beside_a_row_that_stays_in_registers(a, b, y, out):
    # 192 elements on 32 threads, two packets of four each.
    for i in hl.grid(y.size(0)):
        for c, _d in hl.tile([16, 8], block_size=[16, 8]):
            a[i, 0] = 6
            a[i, c] = b[c] + 9
        out[i, 0] = y[i, :].sum(-1)


@pytest.mark.cuda
def test_two_stores_beside_a_row_that_stays_in_registers_on_a_device() -> None:
    a = torch.zeros(64, 16, dtype=torch.int32, device=DEVICE)
    b = torch.arange(16, dtype=torch.int32, device=DEVICE)
    y = torch.arange(64 * 192, dtype=torch.int32, device=DEVICE).view(64, 192) % 7
    out = torch.zeros(64, 1, dtype=torch.int32, device=DEVICE)
    bound = _beside_a_row_that_stays_in_registers.bind((a, b, y, out))
    config = bound.config_spec.normalized_config(
        helion.Config(
            num_threads=[32], cute_vector_widths=[4, 1, 1, 4], reduction_loops=[None]
        )
    )
    code = bound.to_code(config)
    first = code.index(".store(cutlass.Int32(6))")
    assert _BARRIER in code[first : code.index(".store(", first + 1)], code
    assert "cutlass.range_constexpr(8)" in code, code
    run = bound.compile_config(config)
    for _launch in range(20):
        a.zero_()
        out.zero_()
        run(a, b, y, out)
        assert (a == b + 9).all()
        assert torch.equal(out[:, 0], y.sum(-1, dtype=torch.int32))


@helion.kernel(**_KERNEL)
def _in_a_loop_from_the_element_on(a, ids, x, out):
    # In its first round the thread of ``c`` has ``k`` at ``c``.
    for i in hl.grid(a.size(0)):
        for c in hl.tile(8, block_size=8):
            for k in hl.grid(c.index, c.index + 2):
                a[i] = 6
                if ids[k] > 0:
                    a[i] = 9


@helion.kernel(**_KERNEL)
def _in_a_loop_from_a_loaded_place_on(a, ids, x, out):
    for i in hl.grid(a.size(0)):
        for c in hl.tile(8, block_size=8):
            begin = x[c, 0]
            for k in hl.grid(begin, begin + 2):
                a[i] = 6
                if ids[k] > 0:
                    a[i] = 9


@helion.kernel(**_KERNEL)
def _in_two_loops_from_the_element_on(a, ids, x, out):
    for i in hl.grid(a.size(0)):
        for c in hl.tile(8, block_size=8):
            for k in hl.grid(c.index, c.index + 2):
                for m in hl.grid(k, k + 2):
                    a[i] = 6
                    if ids[m] > 0:
                        a[i] = 9


@helion.kernel(**_KERNEL)
def _at_a_place_that_two_loops_from_the_element_on_give(a, ids, x, out):
    # With ``k = c + p`` and ``m = 2 * k + q`` the place is ``4 * i + 2 * p + q``, the same
    # for every ``c``.
    for i in hl.grid(a.size(0) // 4):
        for c in hl.tile(8, block_size=8):
            for k in hl.grid(c.index, c.index + 2):
                for m in hl.grid(k * 2, k * 2 + 2):
                    a[i * 4 + m - c.index * 2] = 6
                    if ids[c] > 0:
                        a[i * 4 + m - c.index * 2] = 9


@helion.kernel(**_KERNEL)
def _in_a_loop_over_every_other_place(a, ids, x, out):
    # With a step the loop has a mask.  It has no threads, so none of them lacks an element.
    for i in hl.grid(a.size(0)):
        for c in hl.tile(8, block_size=8):
            for k in hl.grid(c.index, c.index + 4, 2):
                a[i] = 6
                if ids[k] > 0:
                    a[i] = 9


_LOOPS = [
    _in_a_loop_from_the_element_on,
    _in_a_loop_from_a_loaded_place_on,
    _in_two_loops_from_the_element_on,
    _at_a_place_that_two_loops_from_the_element_on_give,
    _in_a_loop_over_every_other_place,
]


@pytest.mark.parametrize("kernel", _LOOPS)
def test_two_stores_in_a_loop_that_begins_elsewhere_take_a_barrier(kernel) -> None:
    code = _code(kernel)
    first, second = code.index(".store(cutlass.Int32(6))"), code.index("Int32(9))")
    assert _BARRIER in code[first:second], code


@pytest.mark.cuda
@pytest.mark.parametrize("kernel", _LOOPS)
def test_two_stores_in_a_loop_that_begins_elsewhere_on_a_device(kernel) -> None:
    a, ids, x, out = _arguments(DEVICE)
    # In each round some threads have a one, others none.
    ids[[2, 7]] = 1
    x[:, 0] = torch.arange(64, dtype=torch.int32, device=DEVICE) % 8
    for _launch in range(20):
        a.zero_()
        kernel(a, ids, x, out)
        assert (a == 9).all()


@helion.kernel(**_KERNEL)
def _in_a_loop_from_one_place_on(a, ids, x, out):
    for i in hl.grid(4):
        for c in hl.tile(8, block_size=8):
            for k in hl.grid(i, i + 2):
                out[c, i] = 6
                if ids[k] > 0:
                    out[c, i] = 9


@helion.kernel(**_KERNEL)
def _in_a_loop_over_two_places_for_each_thread(a, ids, x, out):
    for i in hl.grid(4):
        for c in hl.tile(8, block_size=8):
            for k in hl.grid(c.index * 2, c.index * 2 + 2):
                out[k, i] = 6
                if ids[k] > 0:
                    out[k, i] = 9


@pytest.mark.parametrize(
    "kernel", [_in_a_loop_from_one_place_on, _in_a_loop_over_two_places_for_each_thread]
)
def test_threads_with_places_of_their_own_take_no_barrier_in_a_loop(kernel) -> None:
    code = _code(kernel)
    first, second = code.index(".store(cutlass.Int32(6))"), code.index("Int32(9))")
    assert _BARRIER not in code[first:second], code
