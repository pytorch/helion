"""Kernels that store into a row between its load and a gather from it
(``order_gathers.py``)."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import skipIfNotCUDA
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_thread_model import execute_thread_program
import helion.language as hl

pytestmark = pytest.mark.cpu_only

untuned = helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")


@untuned
def _gather_after_write(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for m, n in hl.tile(x.shape):
        saved = x[m, n]
        x[m, n] = saved - 1
        out[m, n] = torch.gather(saved, 0, x[m, n])
    return out


@untuned
def _gather_with_atomic_indices(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for rows in hl.tile(x.size(0)):
        saved = x[rows, :]
        before = hl.atomic_add(x, [rows, slice(None)], 1)
        out[rows, :] = torch.gather(saved, 1, before)
    return out


@untuned
def _gather_with_new_indices(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for m, n in hl.tile(x.shape):
        saved = x[m, n]
        x[m, n] = index[m, n]
        out[m, n] = torch.gather(saved, 1, x[m, n])
    return out


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _gather_saved_full_row(
    x: torch.Tensor, y: torch.Tensor, index: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for row in hl.tile(x.size(0)):
        saved = x[row, :]
        y[row, :] = index[row, :]
        out[row, :] = torch.gather(saved, 1, y[row, :])
    return out


@untuned
def _reverse_a_saved_row(x: torch.Tensor, y: torch.Tensor, index: torch.Tensor) -> None:
    for tile_r in hl.tile(x.size(0)):
        saved = x[tile_r, :]
        x[tile_r, :] = y[tile_r, :]
        y[tile_r, :] = torch.gather(saved, 1, index[tile_r, :])


@untuned
def _gather_at_a_picked_index(
    x: torch.Tensor, y: torch.Tensor, index: torch.Tensor
) -> None:
    for tile_r in hl.tile(x.size(0), block_size=1):
        saved = x[tile_r, :]
        if tile_r.begin % 2 == 0:
            picked = index[tile_r, :]
        else:
            picked = index[tile_r, :] * 0
        x[tile_r, :] = y[tile_r, :]
        y[tile_r, :] = torch.gather(saved, 1, picked)


@untuned
def _gather_from_half_of_a_tensor(x: torch.Tensor, y: torch.Tensor) -> None:
    for tile_r in hl.tile(y.size(0)):
        saved = x[0, tile_r, :]
        x[1, tile_r, :] = y[tile_r, :]
        y[tile_r, :] = torch.gather(saved, 1, x[1, tile_r, :])


@untuned
def _gather_at_a_counter(x: torch.Tensor, y: torch.Tensor, count: torch.Tensor) -> None:
    for tile_r in hl.tile(y.size(0)):
        saved = x[0, tile_r, :]
        x[1, tile_r, :] = y[tile_r, :]
        before = hl.atomic_add(count, [tile_r], 1)
        y[tile_r, :] = torch.gather(saved, 1, (y[tile_r, :] + before[:, None]) % 16)


@untuned
def _clear_count_and_gather(
    x: torch.Tensor, y: torch.Tensor, count: torch.Tensor, index: torch.Tensor
) -> None:
    for tile_r in hl.tile(x.size(0)):
        saved = x[tile_r, :]
        x[tile_r, :] = 0.0
        hl.atomic_add(count, [tile_r], 1)
        y[tile_r, :] = torch.gather(saved, 1, index[tile_r, :])


@untuned
def _double_and_gather(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, index: torch.Tensor
) -> None:
    for tile_r in hl.tile(x.size(0)):
        saved = x[tile_r, :]
        y[tile_r, :] = saved * 2
        z[tile_r, :] = torch.gather(saved, 1, index[tile_r, :])


@untuned
def _double_clear_and_gather(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, index: torch.Tensor
) -> None:
    for tile_r in hl.tile(x.size(0)):
        saved = x[tile_r, :]
        y[tile_r, :] = saved * 2
        x[tile_r, :] = 0.0
        z[tile_r, :] = torch.gather(saved, 1, index[tile_r, :])


@untuned
def _gather_in_a_loop(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, index: torch.Tensor
) -> None:
    for tile_r in hl.tile(x.size(0)):
        saved = x[tile_r, :]
        for tile_c in hl.tile(x.size(1)):
            y[tile_r, tile_c] = 0.0
            z[tile_r, tile_c] = torch.gather(saved, 1, index[tile_r, tile_c])


@untuned
def _gather_behind_an_assembly(
    x: torch.Tensor, y: torch.Tensor, index: torch.Tensor, address: torch.Tensor
) -> None:
    for tile_r in hl.tile(x.size(0)):
        saved = x[tile_r, :]
        x[tile_r, :] = saved.abs()
        # (a lane outside the output has loaded address zero)
        hl.inline_asm_elementwise(
            "{ .reg .pred p; setp.ne.s64 p, $1, 0; @p st.global.s64 [$1], 1; "
            "mov.s64 $0, 1; }",
            "=l,l",
            [address[tile_r, :]],
            dtype=torch.int64,
            is_pure=False,
            pack=1,
        )
        y[tile_r, :] = torch.gather(saved, 1, index[tile_r, :])


def _rows(device: torch.device | str) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(16)
    x, y = torch.randint(-9, 10, (2, 5, 16), generator=generator).to(device).float()
    return x, y


def _run(kernel: helion.Kernel, *args: torch.Tensor) -> None:
    """``kernel`` with a thread for each element of a row."""
    with gb300_target():
        bound = cpu_bind(kernel, args)
        config = dict(bound.config_spec.default_config().config)
        axes = len(bound.config_spec.num_threads)
        config["num_threads"] = [0] * (axes - 1) + [16]
        code = bound.to_code(helion.Config.from_dict(config))
    execute_thread_program(code, args)


def test_gather_reads_the_saved_scalar_at_the_new_index() -> None:
    x = torch.ones((1, 1), dtype=torch.int64)
    code = cpu_bind(_gather_after_write, (x,)).to_code(
        helion.Config(block_sizes=[1, 1])
    )
    run = execute_thread_program(code, (x,))
    assert torch.equal(x, torch.zeros_like(x))
    assert torch.equal(run.result, torch.ones_like(x))
    assert "gather_row" not in code


def _permutation(width: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = torch.arange(3 * (width + 3)).reshape(3, width + 3)
    index = torch.cat((torch.arange(width).flip(0), torch.arange(3).flip(0)))
    expected = torch.cat((x[:, :width].flip(1), x[:, width:].flip(1)), dim=1)
    return x, index.expand_as(x).contiguous(), expected


@pytest.mark.parametrize(("width", "threads"), [(8, 8), (32, 4), (64, 64)])
def test_gather_saves_the_row_across_lanes_and_warps(width: int, threads: int) -> None:
    x, index, expected = _permutation(width)
    config = helion.Config(block_sizes=[2, width], num_threads=[2, threads])
    code = cpu_bind(_gather_with_new_indices, (x, index)).to_code(config)
    assert "gather_row" in code
    for reverse in (False, True):
        values = x.clone()
        run = execute_thread_program(code, (values, index), reverse_threads=reverse)
        assert torch.equal(values, index)
        assert torch.equal(run.result, expected)


def test_gather_through_an_alias_keeps_the_original_full_row() -> None:
    x = torch.arange(4 * 13).view(4, 13)
    index = torch.arange(13).flip(0).expand_as(x).contiguous()
    expected = x.flip(1)
    config = helion.Config(block_sizes=[1], num_threads=[1, 16])
    disjoint = cpu_bind(_gather_saved_full_row, (x, x.clone(), index))
    assert "gather_row" not in disjoint.to_code(config)
    args = (x, x.view_as(x), index)
    code = cpu_bind(_gather_saved_full_row, args).to_code(config)
    for reverse in (False, True):
        values = x.clone()
        result = execute_thread_program(
            code, (values, values.view_as(values), index), reverse_threads=reverse
        )
        assert torch.equal(values, index)
        assert torch.equal(result.result, expected)


def test_gather_uses_the_old_row_and_the_result_of_an_atomic() -> None:
    x = torch.arange(16).flip(0).expand(4, 16).contiguous()
    config = helion.Config(block_sizes=[1], num_threads=[1, 16])
    code = cpu_bind(_gather_with_atomic_indices, (x,)).to_code(config)
    expected = torch.gather(x, 1, x)
    updated = x + 1
    run = execute_thread_program(code, (x,))
    assert torch.equal(run.result, expected)
    assert torch.equal(x, updated)


def test_a_gather_from_a_disjoint_plane_needs_no_copy() -> None:
    x = torch.arange(2 * 5 * 16).reshape(2, 5, 16)
    index = torch.zeros(5, 16, dtype=torch.int64)
    bound = cpu_bind(_gather_from_half_of_a_tensor, (x, index))
    assert "gather_row" not in bound.to_code(bound.config_spec.default_config())


@pytest.mark.parametrize("threads", [1, 4, 16])
def test_saved_gather_rows_can_overlap_at_a_dynamic_stride(threads: int) -> None:
    @helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
    def gather_rows(x):
        out = torch.empty_like(x[0])
        for tile in hl.tile(x.size(1)):
            saved = x[0, tile]
            x[1, tile] = 8
            out[tile] = torch.gather(saved, 0, x[1, tile])
        return out

    x = torch.arange(1, 25).unfold(0, 16, 8)
    code = cpu_bind(gather_rows, (x,)).to_code(
        helion.Config(block_sizes=[16], num_threads=[threads])
    )
    for reverse in (False, True):
        values = torch.arange(1, 25).unfold(0, 16, 8)
        run = execute_thread_program(code, (values,), reverse_threads=reverse)
        assert torch.equal(run.result, torch.full((16,), 9))
        assert torch.equal(values[1], torch.full((16,), 8))


def test_moving_a_gather_keeps_load_policy_slots() -> None:
    @untuned
    def gather(x, y, index):
        out = torch.empty_like(x)
        for row in hl.tile(x.size(0)):
            saved = x[row, :]
            x[row, :] = 0.0
            value = y[row, :]
            out[row, :] = value + torch.gather(saved, 1, index[row, :])
        return out

    x = torch.zeros(2, 16)
    bound = cpu_bind(gather, (x, x.clone(), x.long()))
    config = helion.Config(
        block_sizes=[1],
        num_threads=[1, 16],
        load_eviction_policies=["", "streaming", ""],
    )
    with bound.env:
        facts = bound.host_function.device_ir.config_memory_op_facts(config)
    assert [
        (op.tensor_name, op.eviction_index) for op in facts if op.kind == "load"
    ] == [("x", 0), ("y", 1), ("index", 2)]
    code = bound.to_code(config)
    assert "gather_row" not in code
    assert "_cute_scalar_policy_load(y.iterator" in code
    assert "_cute_scalar_policy_load(index.iterator" not in code


def test_moving_a_gather_keeps_the_first_element_hint_of_a_tensor() -> None:
    @untuned
    def gather(x, index):
        out = torch.empty_like(x)
        for row in hl.tile(x.size(0)):
            saved = x[row, :]
            x[row, :] = 0
            value = index[0, row, :]
            out[row, :] = value + torch.gather(saved, 1, index[1, row, :])
        return out

    x = torch.zeros(2, 16, dtype=torch.int64)
    bound = cpu_bind(gather, (x, torch.stack((x, x))))
    code = bound.to_code(
        helion.Config(
            block_sizes=[1],
            num_threads=[1, 16],
            cute_scalar_load_hints=True,
            load_eviction_policies=["", "l2_last", "l1_l2_first"],
        )
    )
    assert "gather_row" not in code
    assert code.count("cutlass.Int64, 'l2_last')") == 2
    assert "'l1_l2_first'" not in code


def test_moving_a_gather_across_a_folded_branch_counts_only_live_slots() -> None:
    @untuned
    def gather(x, y, index, bias):
        out = torch.empty_like(x)
        for row in hl.tile(x.size(0)):
            saved = x[row, :]
            x[row, :] = 0.0
            if row.block_size > 1:
                value = bias[row, :] + y[row, :]
            else:
                value = y[row, :] + hl.load(
                    bias, [row, slice(None)], eviction_policy="evict_last"
                )
            out[row, :] = value + torch.gather(saved, 1, index[row, :])
        return out

    x = torch.zeros(2, 16)
    bound = cpu_bind(gather, (x, x.clone(), x.long(), x.clone()))
    config = helion.Config(
        block_sizes=[1],
        num_threads=[1, 16],
        load_eviction_policies=["", "", "streaming", "", ""],
    )
    with bound.env:
        facts = bound.host_function.device_ir.config_memory_op_facts(config)
    assert [
        (op.tensor_name, op.eviction_index) for op in facts if op.kind == "load"
    ] == [("x", 0), ("y", 1), ("bias", None), ("index", 2)]
    code = bound.to_code(config)
    assert "gather_row" not in code
    assert "_cute_scalar_policy_load(index.iterator" in code
    assert "_cute_scalar_policy_load(y.iterator" not in code


@pytest.mark.parametrize("threads", [1, 4, 16])
@pytest.mark.parametrize("rows", [1, 2])
def test_standalone_gather_loads_aliased_indices_after_the_store(
    threads: int, rows: int
) -> None:
    x = torch.arange(16).flip(0).repeat(rows, 1)
    if rows > 1:
        # Distinguish the two snapshots even when all the indices are zero.
        x[1] = x[1].roll(-1)
    y = torch.zeros_like(x)
    config = helion.Config(block_sizes=[rows], num_threads=[1, threads])
    bound = cpu_bind(_reverse_a_saved_row, (x, y, x.clone()))
    checked = bound.to_code(config)
    assert ("gather_row" in checked) == (threads < 16)
    original = x.clone()
    output = y.clone()
    execute_thread_program(checked, (original, output, x))
    assert torch.equal(original, y)
    assert torch.equal(output, torch.gather(x, 1, x))
    with bound.env.without_storage_facts():
        code = bound.to_code(config)
    # A shift can put the index in the next column or even the next
    # row of this tile. Indices outside the tile are already zero.
    assert "gather_row_lanes" not in code
    for shift in (0, 1) if rows == 1 else (0, 1, 16):
        for reverse in (False, True):
            storage = torch.cat((x.flatten(), torch.zeros(shift, dtype=x.dtype)))
            values = storage[: x.numel()].view_as(x)
            index = storage[shift:].view_as(x)
            dest = y.clone()
            execute_thread_program(code, (values, dest, index), reverse_threads=reverse)
            assert torch.equal(values, y)
            assert torch.equal(dest, x[:, :1].expand_as(x))
    assert bound.to_code(config) == checked


@pytest.mark.parametrize("threads,width", [(4, 2), (16, 1)])
def test_gather_index_in_another_row_of_a_partial_tile(
    threads: int, width: int
) -> None:
    x = torch.arange(16).flip(0).repeat(3, 1)
    y = torch.zeros_like(x)
    config = helion.Config(
        block_sizes=[4],
        num_threads=[2, threads],
        cute_vector_widths=[1, width],
    )
    # Here the shifted view is visible at bind time too.
    backing = torch.cat((x, y[:1]))
    bound = cpu_bind(_reverse_a_saved_row, (backing[:-1], y, backing[1:]))
    code = bound.to_code(config)
    for reverse in (False, True):
        storage = backing.clone()
        dest = y.clone()
        execute_thread_program(
            code, (storage[:-1], dest, storage[1:]), reverse_threads=reverse
        )
        assert torch.equal(storage[:-1], y)
        assert torch.equal(dest, torch.full_like(x, 15))


def test_index_from_the_next_row_in_a_device_loop() -> None:
    @untuned
    def gather(x, y, index):
        for _ in hl.grid(1):
            for row in hl.tile(x.size(0)):
                saved = x[row, :]
                x[row, :] = 0
                y[row, :] = torch.gather(saved, 1, index[row, :])

    x = torch.arange(16).flip(0).repeat(2, 1)
    y = torch.zeros_like(x)
    bound = cpu_bind(gather, (x, y, x.clone()))
    with bound.env.without_storage_facts():
        code = bound.to_code(helion.Config(block_sizes=[2], num_threads=[1, 16]))
    storage = torch.cat((x, y[:1]))
    execute_thread_program(code, (storage[:-1], y, storage[1:]))
    assert torch.equal(y, torch.full_like(x, 15))


def test_index_from_the_next_row_of_each_column_tile() -> None:
    @untuned
    def gather(x, y, index):
        for row in hl.tile(x.size(0)):
            for col in hl.tile(x.size(1)):
                saved = x[row, col]
                x[row, col] = 0
                y[row, col] = torch.gather(saved, 1, index[row, col])

    x = torch.arange(16).flip(0).repeat(2, 2)
    y = torch.zeros_like(x)
    bound = cpu_bind(gather, (x, y, x.clone()))
    with bound.env.without_storage_facts():
        code = bound.to_code(helion.Config(block_sizes=[2, 16], num_threads=[1, 16]))
    storage = torch.cat((x, y[:1]))
    execute_thread_program(code, (storage[:-1], y, storage[1:]))
    assert torch.equal(y, torch.full_like(x, 15))


def test_index_from_the_next_row_in_a_uniform_branch() -> None:
    @untuned
    def gather(x, y, index):
        for row in hl.tile(x.size(0)):
            if row.begin % 4 == 0:
                saved = x[row, :]
                x[row, :] = 0
                y[row, :] = torch.gather(saved, 1, index[row, :])

    x = torch.arange(16).flip(0).repeat(4, 1)
    x[2:] = 0
    y = torch.full_like(x, -1)
    bound = cpu_bind(gather, (x, y, x.clone()))
    with bound.env.without_storage_facts():
        code = bound.to_code(helion.Config(block_sizes=[2], num_threads=[1, 16]))
    storage = torch.cat((x, x[-1:]))
    execute_thread_program(code, (storage[:-1], y, storage[1:]))
    assert torch.equal(y[:2], torch.full_like(y[:2], 15))
    assert torch.equal(y[2:], torch.full_like(y[2:], -1))


def _shifted_rows() -> torch.Tensor:
    # Different leading elements catch a copy overwritten by a later lane.
    x = torch.arange(16).flip(0).repeat(2, 1)
    x[1] = x[1].roll(-1)
    return x


def test_index_from_the_next_row_returned_by_a_folded_branch() -> None:
    @untuned
    def gather(x, y, index):
        for row in hl.tile(x.size(0)):
            saved = x[row, :]
            x[row, :] = 0
            if row.block_size > 1:
                picked = index[row, :]
            else:
                picked = saved * 0
            y[row, :] = torch.gather(saved, 1, picked)

    x = _shifted_rows()
    config = helion.Config(block_sizes=[2], num_threads=[1, 16])
    bound = cpu_bind(gather, (x, x.clone(), x.clone()))
    checked = bound.to_code(config)
    with bound.env.without_storage_facts():
        code = bound.to_code(config)
    assert "gather_row = cute.make_rmem_tensor(2 * 16, cutlass.Int64)" in code
    assert "2 * 16, cutlass.Int64" not in checked
    for reverse in (False, True):
        storage = torch.cat((x, torch.zeros_like(x[:1])))
        y = torch.full_like(x, -1)
        execute_thread_program(
            code, (storage[:-1], y, storage[1:]), reverse_threads=reverse
        )
        assert torch.equal(y, x[:, :1].expand_as(x))


def test_a_folded_branch_load_used_only_by_another_result_needs_no_sweep() -> None:
    @untuned
    def gather(x, y, index):
        for row in hl.tile(x.size(0)):
            saved = x[row, :]
            x[row, :] = 0
            if row.block_size > 1:
                bias = index[row, :]
                picked = saved * 0
            else:
                bias = saved
                picked = index[row, :]
            y[row, :] = torch.gather(saved, 1, picked) + bias

    x = _shifted_rows()
    y = torch.zeros_like(x)
    args = (x.clone(), y, x)
    bound = cpu_bind(gather, args)
    with bound.env.without_storage_facts():
        code = bound.to_code(helion.Config(block_sizes=[2], num_threads=[1, 16]))
    assert "gather_row = cute.make_rmem_tensor(16, cutlass.Int64)" in code
    execute_thread_program(code, args)
    assert torch.equal(y, x[:, :1] + x)


def test_index_from_the_next_row_captured_by_a_nested_folded_branch() -> None:
    @untuned
    def gather(x, y, index):
        for row in hl.tile(x.size(0)):
            saved = x[row, :]
            x[row, :] = 0
            if row.block_size == 1:
                picked = saved * 0
            else:
                base = index[row, :]
                if row.block_size == 2:
                    picked = (base + 1) % 16
                else:
                    picked = base
            y[row, :] = torch.gather(saved, 1, picked)

    x = _shifted_rows()
    storage = torch.cat((x, torch.zeros_like(x[:1])))
    y = torch.full_like(x, -1)
    args = (storage[:-1], y, storage[1:])
    code = cpu_bind(gather, args).to_code(
        helion.Config(block_sizes=[2], num_threads=[1, 16])
    )
    execute_thread_program(code, args)
    assert torch.equal(y, x[:, 1:2].expand_as(x))


def test_index_condition_can_alias_a_write_in_an_unchecked_launch() -> None:
    @untuned
    def gather(x, out, z, flag, index):
        for t in hl.tile(x.size(0)):
            z[t] = 0
            active = flag[0] > 0
            saved = x[t]
            x[t] = 0
            if active:
                picked = index[t]
            else:
                picked = saved * 0
            out[t] = torch.gather(saved, 0, picked)

    x = torch.arange(1, 65, dtype=torch.int64)
    out = torch.empty_like(x)
    z = torch.ones_like(x)
    index = torch.zeros_like(x)
    bound = cpu_bind(gather, (x, out, z, z[:1].clone(), index))
    with bound.env.without_storage_facts():
        code = bound.to_code(helion.Config(block_sizes=[64], num_threads=[64]))
    # Threads can take different arms when flag aliases z. Both
    # choices give zero, but only one arm would reach an index wait.
    execute_thread_program(code, (x, out, z, z[:1], index), reverse_threads=True)
    assert torch.equal(out, torch.ones_like(out))


@pytest.mark.parametrize("loop", [False, True])
def test_an_unchecked_index_wait_under_a_loaded_condition(loop: bool) -> None:
    @untuned
    def gather(z, flag, index, out, repeat: hl.constexpr):
        # A fresh source isolates the wait between the store and the index
        # load. No copy or barrier is needed to preserve the source.
        x = torch.ones_like(index)
        for t in hl.tile(z.size(0)):
            z[t] = 0
            if repeat:
                for _ in hl.grid(flag[0]):
                    saved = x[t]
                    z[t] = 0
                    out[t] = torch.gather(saved, 0, index[t])
            elif flag[0] > 0:
                # Even a uniform inner branch can be skipped by some
                # threads when the outer flag aliases z.
                if t.begin == 0:
                    saved = x[t]
                    z[t] = 0
                    out[t] = torch.gather(saved, 0, index[t])

    z = torch.ones(64, dtype=torch.int64)
    index = torch.zeros_like(z)
    out = torch.zeros_like(z)
    args = (z, z[:1].clone(), index, out, loop)
    bound = cpu_bind(gather, args)
    with bound.env.without_storage_facts():
        code = bound.to_code(helion.Config(block_sizes=[64], num_threads=[64]))
    execute_thread_program(code, args)
    assert torch.equal(out, torch.ones_like(out))
    # With overlapping arguments the flag load is unordered. The model
    # checks that every thread reaches the same waits even if the flag differs.
    z.fill_(1)
    out.zero_()
    execute_thread_program(code, (z, z[:1], index, out, loop), reverse_threads=True)
    assert torch.equal(z, torch.zeros_like(z))


@pytest.mark.parametrize("pid_type", ["flat", "persistent_blocked"])
def test_a_fence_outside_the_gather_branch_needs_no_flag_guard(pid_type: str) -> None:
    @untuned
    def gather(z, flag, x, index, out, counter):
        for t in hl.tile(z.size(0)):
            hl.atomic_add(counter, [t], 1, sem="release")
            z[t] = 0
            if flag[0] > 0:
                saved = x[t, :]
                x[t, :] = 0
                out[t, :] = torch.gather(saved, 1, index[t, :])

    # One thread owns each row. Only the unconditional release waits.
    z = torch.ones(64, dtype=torch.int32)
    x = torch.arange(1, 17).repeat(64, 1)
    index = torch.arange(16).flip(0).repeat(64, 1)
    out = torch.zeros_like(x)
    counter = torch.zeros_like(z)
    args = (z, z[:1].clone(), x.clone(), index, out, counter)
    bound = cpu_bind(gather, args)
    with bound.env.without_storage_facts():
        code = bound.to_code(
            helion.Config(block_sizes=[64], num_threads=[64, 1], pid_type=pid_type)
        )
    assert "gather_row" in code
    assert "cute.arch.sync_threads()" in code
    assert "_cute_reread_input" not in code
    execute_thread_program(code, args)
    assert torch.equal(out, x.flip(1))
    assert torch.equal(counter, torch.ones_like(counter))
    z.fill_(1)
    counter.zero_()
    execute_thread_program(
        code, (z, z[:1], x, index, out, counter), reverse_threads=True
    )
    assert torch.equal(counter, torch.ones_like(counter))
    assert torch.equal(z, torch.zeros_like(z))


def test_a_loop_fence_around_a_guarded_gather_checks_only_the_bound() -> None:
    @untuned
    def gather(z, count, flag, x, index, out, counter):
        for row in hl.tile(z.size(0)):
            z[row] = 0
            for _ in hl.grid(count[0]):
                hl.atomic_add(counter, [row], 1, sem="release")
                for col in hl.tile(x.size(1)):
                    if flag[0] > 0:
                        saved = x[row, col]
                        x[row, col] = 0
                        out[row, col] = torch.gather(saved, 1, index[row, col])

    z = torch.ones(16, dtype=torch.int32)
    count = z[:1].clone()
    flag = count.clone()
    x = torch.arange(1, 9).repeat(16, 1)
    index = torch.arange(8).flip(0).repeat(16, 1)
    out = torch.zeros_like(x)
    counter = torch.zeros_like(z)
    args = (z, count, flag, x.clone(), index, out, counter)
    bound = cpu_bind(gather, args)
    with bound.env.without_storage_facts():
        code = bound.to_code(helion.Config(block_sizes=[16, 8], num_threads=[16, 1]))
    assert "gather_row" in code
    execute_thread_program(code, args)
    assert torch.equal(out, x.flip(1))
    assert torch.equal(counter, torch.ones_like(z))
    # The release runs once per iteration even if some threads skip the copy.
    z.fill_(1)
    counter.zero_()
    execute_thread_program(
        code, (z, count, z[:1], x, index, out, counter), reverse_threads=True
    )
    assert torch.equal(counter, torch.ones_like(z))
    z.fill_(1)
    with pytest.raises(ValueError, match="aliasing"):
        execute_thread_program(code, (z, z[:1], flag, x, index, out, counter))
    assert torch.equal(z, torch.ones_like(z))


@untuned
def _conditionally_save_a_row(z, flag, x, scratch, index, out, repeat: hl.constexpr):
    for t in hl.tile(z.size(0)):
        z[t] = 0
        if repeat:
            for _ in hl.grid(flag[0]):
                saved = x[t]
                scratch[t] = 0
                out[t] = torch.gather(saved, 0, index[t])
        elif flag[0] > 0:
            saved = x[t]
            scratch[t] = 0
            out[t] = torch.gather(saved, 0, index[t])


@pytest.mark.parametrize("loop", [False, True])
@pytest.mark.parametrize("pid_type", ["flat", "persistent_blocked"])
def test_a_standalone_saved_row_wait_checks_its_enclosing_condition(
    loop: bool, pid_type: str
) -> None:
    z = torch.ones(64, dtype=torch.int32)
    flag = z[:1].clone()
    x = torch.arange(1, 65)
    index = torch.arange(64).flip(0)
    out = torch.empty_like(x)
    args = (z, flag, x, x.clone(), index, out, loop)
    bound = cpu_bind(_conditionally_save_a_row, args)
    with bound.env.without_storage_facts():
        code = bound.to_code(
            helion.Config(block_sizes=[64], num_threads=[64], pid_type=pid_type)
        )
    # The row copy needs all threads to wait before writing scratch.
    # It still works when scratch overwrites the row at launch.
    execute_thread_program(code, args)
    assert torch.equal(out, x.flip(0))
    source = x.clone()
    out.zero_()
    execute_thread_program(code, (z, flag, source, source, index, out, loop))
    assert torch.equal(out, x.flip(0))
    assert torch.equal(source, torch.zeros_like(source))
    z.fill_(1)
    with pytest.raises(ValueError, match="aliasing"):
        execute_thread_program(code, (z, z[:1], *args[2:]), reverse_threads=True)
    assert torch.equal(z, torch.ones_like(z))


@pytest.mark.parametrize("release", [False, True])
def test_only_a_wait_inside_a_split_gather_branch_needs_a_flag_check(
    release: bool,
) -> None:
    @untuned
    def gather(z, flag, x, index, out, counter, count: hl.constexpr):
        for t in hl.tile(z.size(0)):
            z[t] = 0
            if flag[0] > 0:
                saved = x[t]
                x[t] = 0
                if count:
                    hl.atomic_add(counter, [t], 1, sem="release")
                out[t] = torch.gather(saved, 0, index[t])

    # Two elements per thread. The copy leaves the lane loop. All threads
    # wait between the two guards, but only the second guards the release.
    z = torch.ones(64, dtype=torch.int32)
    x = torch.arange(1, 65)
    index = torch.arange(64).flip(0)
    out = torch.zeros_like(x)
    counter = torch.zeros_like(z)
    args = (z, z[:1].clone(), x.clone(), index, out, counter, release)
    bound = cpu_bind(gather, args)
    with bound.env.without_storage_facts():
        code = bound.to_code(
            helion.Config(
                block_sizes=[64], num_threads=[32], pid_type="persistent_blocked"
            )
        )
    assert "gather_row" in code
    assert "cute.arch.sync_threads()" in code
    assert ("_cute_reread_input" in code) == release
    execute_thread_program(code, args)
    assert torch.equal(out, x.flip(0))
    assert torch.equal(counter, torch.full_like(z, int(release)))
    z.fill_(1)
    overlapping = (z, z[:1], x, index, out, counter, release)
    if release:
        with pytest.raises(ValueError, match="aliasing"):
            execute_thread_program(code, overlapping, reverse_threads=True)
        assert torch.equal(z, torch.ones_like(z))
    else:
        execute_thread_program(code, overlapping, reverse_threads=True)
        assert torch.equal(z, torch.zeros_like(z))


@pytest.mark.parametrize(("loop", "threads"), [(False, 64), (True, 64), (True, 1)])
def test_disjoint_standalone_gather_without_a_place_for_the_copy(
    loop: bool, threads: int
) -> None:
    # A flag already aliased at binding cannot support a wait. Even with
    # a disjoint flag, a loop run per lane would repeat the whole copy.
    z = torch.ones(64, dtype=torch.int32)
    flag = z[:1] if threads > 1 else z[:1].clone()
    x = torch.arange(1, 65)
    index = torch.arange(64).flip(0)
    out = torch.zeros_like(x)
    bound = cpu_bind(
        _conditionally_save_a_row, (z, flag, x, x.clone(), index, out, loop)
    )
    with bound.env.without_storage_facts():
        code = bound.to_code(helion.Config(block_sizes=[64], num_threads=[threads]))
    assert "gather_row" not in code
    execute_thread_program(code, (z, flag.clone(), x, x.clone(), index, out, loop))
    assert torch.equal(out, x.flip(0))
    if threads > 1:
        z.fill_(1)
        out.zero_()
        execute_thread_program(
            code, (z, flag, x, x.clone(), index, out, loop), reverse_threads=True
        )
        assert torch.equal(z, torch.zeros_like(z))
    with pytest.raises(ValueError, match="aliasing"):
        execute_thread_program(code, (z, torch.ones_like(flag), x, x, index, out, loop))


@pytest.mark.parametrize("first", [0, 2])
def test_index_from_the_next_row_returned_by_a_uniform_branch(first: int) -> None:
    @untuned
    def gather(x, y, index, start: hl.constexpr):
        for row in hl.tile(x.size(0)):
            saved = x[row, :]
            x[row, :] = 0
            if row.begin == start:
                picked = index[row, :]
            else:
                picked = (index[row, :] + 1) % 16
            y[row, :] = torch.gather(saved, 1, picked)

    x = _shifted_rows()
    bound = cpu_bind(gather, (x, x.clone(), x.clone(), first))
    with bound.env.without_storage_facts():
        code = bound.to_code(
            helion.Config(
                block_sizes=[2], num_threads=[1, 4], cute_vector_widths=[1, 2]
            )
        )
    for reverse in (False, True):
        storage = torch.cat((x, torch.zeros_like(x[:1])))
        y = torch.full_like(x, -1)
        execute_thread_program(
            code, (storage[:-1], y, storage[1:], first), reverse_threads=reverse
        )
        assert torch.equal(y, x[:, 0 if first == 0 else 1, None].expand_as(x))


@pytest.mark.parametrize("threads,width", [(16, 1), (4, 2)])
def test_index_from_the_next_row_in_a_uniform_branch_with_a_tail(
    threads: int, width: int
) -> None:
    @untuned
    def gather(x, y, index, z):
        for row in hl.tile(x.size(0)):
            if row.begin % 4 == 0:
                saved = x[row, :]
                x[row, :] = 0
                y[row, :] = torch.gather(saved, 1, index[row, :])
            z[row, :] = z[row, :] + 1

    x = _shifted_rows().repeat(2, 1)
    x[2] = 0
    bound = cpu_bind(gather, (x, x.clone(), x.clone(), x.clone()))
    config = helion.Config(
        block_sizes=[2], num_threads=[1, threads], cute_vector_widths=[1, width]
    )
    checked = bound.to_code(config)
    with bound.env.without_storage_facts():
        code = bound.to_code(config)
    assert "2 * 16, cutlass.Int64" not in checked
    # One unconditional tail. The index load and store sweeps keep the guard.
    assert code.count("(z.iterator +") == 2
    for source in (checked, code):
        y = torch.full_like(x, -1)
        z = x.clone()
        execute_thread_program(source, (x.clone(), y, x, z))
        assert torch.equal(y[:2], torch.gather(x[:2], 1, x[:2]))
        assert torch.equal(y[2:], torch.full_like(y[2:], -1))
        assert torch.equal(z, x + 1)
    for reverse in (False, True):
        storage = torch.cat((x, x[-1:]))
        y = torch.full_like(x, -1)
        z = x.clone()
        execute_thread_program(
            code, (storage[:-1], y, storage[1:], z), reverse_threads=reverse
        )
        assert torch.equal(y[:2], x[:2, :1].expand_as(y[:2]))
        assert torch.equal(y[2:], torch.full_like(y[2:], -1))
        assert torch.equal(z, x + 1)


def test_index_from_the_next_row_in_nested_branches_feeding_the_tail() -> None:
    @untuned
    def gather(x, y, index):
        for row in hl.tile(x.size(0)):
            if row.begin % 4 == 0:
                if row.begin == 0:
                    saved = x[row, :]
                    x[row, :] = 0
                    result = torch.gather(saved, 1, index[row, :])
                else:
                    result = x[row, :] + 6
            else:
                result = x[row, :] + 5
            y[row, :] = result + 1

    x = _shifted_rows().repeat(3, 1)
    x[2] = 0
    bound = cpu_bind(gather, (x, x.clone(), x.clone()))
    with bound.env.without_storage_facts():
        code = bound.to_code(
            helion.Config(
                block_sizes=[2], num_threads=[1, 4], cute_vector_widths=[1, 2]
            )
        )
    storage = torch.cat((x, x[-1:]))
    y = torch.full_like(x, -1)
    execute_thread_program(code, (storage[:-1], y, storage[1:]))
    assert torch.equal(y[:2], x[:2, :1].expand_as(y[:2]) + 1)
    assert torch.equal(y[2:4], x[2:4] + 6)
    assert torch.equal(y[4:], x[4:] + 7)


def test_index_from_the_next_row_inside_column_tiles_with_a_tail() -> None:
    @untuned
    def gather(x, y, index, z):
        for row in hl.tile(x.size(0)):
            for col in hl.tile(x.size(1)):
                saved = x[row, col]
                x[row, col] = 0
                y[row, col] = torch.gather(saved, 1, index[row, col])
            z[row] = z[row] + 1

    x = _shifted_rows().repeat(1, 2)
    y = torch.zeros_like(x)
    z = torch.zeros(2, dtype=x.dtype)
    bound = cpu_bind(gather, (x, y, x.clone(), z))
    with bound.env.without_storage_facts():
        code = bound.to_code(helion.Config(block_sizes=[2, 16], num_threads=[1, 1]))
    storage = torch.cat((x, y[:1]))
    execute_thread_program(code, (storage[:-1], y, storage[1:], z))
    assert torch.equal(y, x[:, :1].expand_as(x))
    assert torch.equal(z, torch.ones_like(z))


@pytest.mark.cuda
@skipIfNotCUDA()
def test_a_gather_reads_the_previous_values_from_other_warps() -> None:
    x, index, expected = _permutation(64)
    args = (x.to(DEVICE), index.to(DEVICE))
    config = helion.Config(block_sizes=[2, 64], num_threads=[2, 64])
    out = _gather_with_new_indices.bind(args).compile_config(config)(*args)
    assert torch.equal(args[0].cpu(), index)
    assert torch.equal(out.cpu(), expected)


def test_a_gather_reads_the_row_as_it_was_loaded() -> None:
    x, y = _rows("cpu")
    index = torch.arange(15, -1, -1).expand(5, 16).contiguous()
    expected = y.clone(), x.flip(-1)
    _run(_reverse_a_saved_row, x, y, index)
    assert torch.equal(x, expected[0])
    assert torch.equal(y, expected[1])


def test_a_value_picked_by_a_branch_is_no_store() -> None:
    x, y = _rows("cpu")
    index = torch.arange(15, -1, -1).expand(5, 16).contiguous()
    even = (torch.arange(5) % 2 == 0)[:, None]
    expected = y.clone(), torch.where(even, x.flip(-1), x[:, :1])
    _run(_gather_at_a_picked_index, x, y, index)
    assert torch.equal(x, expected[0])
    assert torch.equal(y, expected[1])


def test_a_gather_stays_behind_the_store_that_gives_its_index() -> None:
    x = torch.randint(-9, 10, (2, 5, 16))
    y = torch.randint(0, 16, (5, 16))
    expected = torch.stack((x[0], y)), x[0].gather(1, y)
    _run(_gather_from_half_of_a_tensor, x, y)
    assert torch.equal(x, expected[0])
    assert torch.equal(y, expected[1])


def _order(kernel: helion.Kernel, *args: torch.Tensor) -> list[str]:
    """The loads, the stores and the operations between them."""
    with gb300_target():
        bound = cpu_bind(kernel, args)
        # Motion depends on the dispatch checks. Observe the actual
        # per-config graph passed to the interpreter after that decision.
        backend = bound.env.backend
        with patch.object(
            backend, "prepare_graph_codegen", wraps=backend.prepare_graph_codegen
        ) as prepare:
            bound.to_code(bound.config_spec.default_config())
        (call,) = prepare.call_args_list
    return _operations(call.args[1])


def _operations(graph: torch.fx.Graph) -> list[str]:
    names = {
        hl.load: "load",
        hl.store: "store",
        hl.atomic_add: "atomic",
        hl.inline_asm_elementwise: "assembly",
        torch.ops.aten.gather.default: "gather",
    }
    return [names[node.target] for node in graph.nodes if node.target in names]


def test_a_gather_stays_behind_the_atomic_that_gives_its_index() -> None:
    x = torch.zeros(2, 5, 16, dtype=torch.int64)
    order = _order(_gather_at_a_counter, x, x[0].clone(), x[0, :, 0].clone())
    assert order.index("atomic") < order.index("gather")


def test_the_load_of_an_index_passes_an_atomic_on_another_tensor() -> None:
    x = torch.empty(2, 16)
    index = torch.empty(2, 16, dtype=torch.int64)
    order = _order(_clear_count_and_gather, x, x.clone(), index[:, 0].clone(), index)
    assert order == ["load", "load", "gather", "store", "atomic", "store"]


def test_an_operand_of_another_graph() -> None:
    # In the loop, the saved row is an input of the graph, which nothing can write.
    x, y, z = torch.zeros(3, 5, 16).unbind()
    index = torch.zeros(5, 16, dtype=torch.int64)
    with gb300_target():
        bound = cpu_bind(_gather_in_a_loop, (x.clone(), y.clone(), z.clone(), index))
    loop, root = bound.host_function.device_ir.graphs
    assert _operations(loop.graph) == ["store", "load", "gather", "store"]
    assert _operations(root.graph) == ["load"]


def test_no_load_passes_an_assembly() -> None:
    x = torch.empty(2, 16)
    index = torch.empty(2, 16, dtype=torch.int64)
    assert _order(_gather_behind_an_assembly, x, x.clone(), index, index.clone()) == [
        *("load", "store", "load", "assembly", "load", "gather", "store")
    ]


def test_a_gather_moves_only_ahead_of_a_store_into_its_row() -> None:
    x, y, z = torch.zeros(3, 5, 16).unbind()
    index = torch.zeros(5, 16, dtype=torch.int64)
    apart = _order(_double_and_gather, x.clone(), y.clone(), z.clone(), index)
    assert apart == ["load", "store", "load", "gather", "store"]
    # The arguments share memory.
    shared = _order(_double_and_gather, x, y, z, index)
    assert shared == ["load", "load", "gather", "store", "store"]
    # Of two stores it passes only the one into its row.
    apart = _order(_double_clear_and_gather, x.clone(), y.clone(), z.clone(), index)
    assert apart == ["load", "store", "load", "gather", "store", "store"]


@pytest.mark.cuda
@skipIfNotCUDA()
def test_a_gather_behind_a_store_matches_torch() -> None:
    x, y = _rows(DEVICE)
    index = torch.arange(15, -1, -1, device=DEVICE).expand(5, 16).contiguous()
    expected = y.clone(), x.flip(-1)
    _reverse_a_saved_row(x, y, index)
    assert torch.equal(x, expected[0])
    assert torch.equal(y, expected[1])


@pytest.mark.cuda
@skipIfNotCUDA()
def test_an_index_that_an_assembly_writes() -> None:
    x = -torch.arange(1.0, 17.0, device=DEVICE).expand(6, 16).contiguous()
    y = torch.zeros_like(x)
    index = torch.zeros(6, 16, dtype=torch.int64, device=DEVICE)
    lanes = torch.arange(6 * 16, device=DEVICE).view(6, 16)
    _gather_behind_an_assembly(x, y, index, index.data_ptr() + 8 * lanes)
    assert torch.equal(index, torch.ones_like(index))
    assert torch.equal(y, torch.full_like(y, -2.0))
