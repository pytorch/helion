"""Kernels that store into a row between its load and a gather from it
(``order_gathers.py``)."""

from __future__ import annotations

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
        (info,) = cpu_bind(kernel, args).host_function.device_ir.graphs
    return _operations(info.graph)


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
    x = torch.arange(1.0, 17.0, device=DEVICE).expand(6, 16).contiguous()
    y = torch.zeros_like(x)
    index = torch.zeros(6, 16, dtype=torch.int64, device=DEVICE)
    lanes = torch.arange(6 * 16, device=DEVICE).view(6, 16)
    _gather_behind_an_assembly(x, y, index, index.data_ptr() + 8 * lanes)
    assert torch.equal(index, torch.ones_like(index))
    assert torch.equal(y, torch.full_like(y, 2.0))
