from __future__ import annotations

import functools
import re
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import cast
from unittest.mock import patch

import pytest
import torch

import helion
from helion import Config
from helion._compiler.device_function import DeviceFunction
from helion._compiler.pallas.codegen import _loop_offset_alignment
from helion._compiler.pallas.memory_access import MemoryAccessKind
from helion._compiler.pallas.memory_access import build_memory_access
from helion._compiler.pallas.plan_tiling import ArbitrarySlicePattern
from helion._compiler.pallas.plan_tiling import IndexingPattern
from helion._compiler.pallas.plan_tiling import TensorIndexPattern
from helion._compiler.pallas.plan_tiling import TilePattern
from helion._compiler.pallas.tensorcore_plan import OneHotGatherPlan
from helion._compiler.pallas.tensorcore_plan import OneHotScatterPlan
from helion._compiler.pallas.tensorcore_plan import select_tensorcore_plan
from helion._compiler.pallas.tracing_ops import _annotate_provable_sublane_alignment
from helion._compiler.tile_strategy import LoopDimInfo
from helion._testing import DEVICE
from helion._testing import onlyBackends
import helion.language as hl
from helion.language import memory_ops
from helion.language.atomic_ops import atomic_add

pytestmark = pytest.mark.cpu_only

if TYPE_CHECKING:
    from helion._compiler.inductor_lowering import CodegenState


@onlyBackends(["pallas"])
def test_new_axis_does_not_shift_tile_alignment() -> None:
    @helion.kernel(backend="pallas", static_shapes=True)
    def copy(x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        for m, n in hl.tile(x.shape):
            out[m, n] = x[torch.newaxis, m, n].squeeze(0)
        return out

    spec = copy.bind((torch.empty(512, 512),)).config_spec
    assert [block.min_size for block in spec.block_sizes] == [8, 128]

    @helion.kernel(backend="pallas", static_shapes=True)
    def add_bias(x, epilogue):
        out = torch.empty_like(x)
        for t in hl.tile(x.size(0)):
            out[t, :] = x[t, :] + epilogue(t)
        return out

    # Only the helper's load indexes the minor dim with t.
    bias = torch.empty(256)
    bound = add_bias.bind((torch.empty(256, 128), lambda t: bias[None, t].T))
    assert bound.config_spec.block_sizes[0].min_size == 128
    assert bound.config_spec.default_config().block_sizes == [128]


@onlyBackends(["pallas"])
@pytest.mark.parametrize("dtype", [torch.int8, torch.uint8, torch.int16])
def test_narrow_index_widens_before_scalar_extraction(dtype: torch.dtype) -> None:
    @helion.kernel(backend="pallas", static_shapes=True)
    def column(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.size(0), dtype=x.dtype, device=x.device)
        for t in hl.tile(x.size(0)):
            out[t] = x[t, index]
        return out

    code = column.bind((torch.empty(32, 256), torch.tensor(1, dtype=dtype))).to_code(
        Config(block_sizes=[32])
    )
    assert "lax.convert_element_type(index[...], jnp.int32)[0]" in code
    assert "index[0]" not in code


@onlyBackends(["pallas"])
def test_masked_scalar_panel_in_raw_hbm_window() -> None:
    @helion.kernel(backend="pallas", static_shapes=True)
    def window(
        table: torch.Tensor,
        ids: torch.Tensor,
        starts: torch.Tensor,
        keep: torch.Tensor,
    ) -> torch.Tensor:
        out = torch.empty((2, 8, 128), dtype=table.dtype, device=table.device)
        for g in hl.grid(2):
            begin = starts[g] * 8
            out[g, :, :] = hl.load(
                table,
                [ids[g], begin + hl.arange(8), slice(None)],
                extra_mask=keep[g],
            )
        return out

    # The interpreter does not implement dynamic HBM transfers. Check
    # both the safe source address and the bounds check on the result.
    code = window.bind(
        (
            torch.empty(2, 32, 128),
            torch.tensor([-1, 1], dtype=torch.int32),
            torch.tensor([0, 1], dtype=torch.int32),
            torch.ones(2, dtype=torch.bool),
        )
    ).to_code(helion.Config(block_sizes=[], pallas_loop_type="unroll"))
    assert "table.at[lax.convert_element_type(jnp.where(" in code
    assert re.search(r"jnp.where\(.*< jnp.int32\(2\).*table_load\[\.\.\.\]", code)


@onlyBackends(["pallas"])
def test_pipeline_scalar_panel_uses_body_index() -> None:
    @helion.kernel(backend="pallas", static_shapes=True)
    def panels(
        table: torch.Tensor, ids: torch.Tensor, keep: torch.Tensor
    ) -> torch.Tensor:
        out = torch.empty((32, 128), dtype=table.dtype, device=table.device)
        for _g in hl.grid(1):
            for t in hl.tile(32):
                out[t, :] = hl.load(
                    table, [ids[t.begin], t, slice(None)], extra_mask=keep[t.begin]
                )
        return out

    code = panels.bind(
        (
            torch.empty(2, 32, 128),
            torch.ones(32, dtype=torch.int32),
            torch.ones(32, dtype=torch.bool),
        )
    ).to_code(Config(block_sizes=[16], pallas_loop_type="emit_pipeline"))
    assert "pltpu.emit_pipeline" in code
    assert "table[lax.convert_element_type(jnp.where(" in code


@helion.kernel(static_shapes=False, autotune_effort="none")
def _store_broadcast_tail(out, values, kind: hl.constexpr):
    axis = 1 if kind == "indexed" else 0
    for tile in hl.tile(out.size(axis)):
        if kind == "indexed":
            out[0, tile] = 3.0
        elif kind == "scalar":
            out[tile, :] = 3.0
        else:
            out[tile, :] = values[None, :]
    return out


@onlyBackends(["pallas"])
@pytest.mark.parametrize("kind", ["scalar", "vector", "indexed"])
def test_stores_broadcast_to_runtime_clamped_refs(kind):
    values = torch.arange(8, dtype=torch.float32, device=DEVICE)
    initial_shape = (1, 4) if kind == "indexed" else (4, 8)
    initial = torch.empty(initial_shape, device=DEVICE)
    bound = _store_broadcast_tail.bind((initial, values, kind))
    compiled = bound.compile_config(Config(block_sizes=[128]))
    # Reuse the same generated program across short refs, a singleton, and a
    # full tile. The full tile also respects Mosaic's memory tiling.
    for size in (4, 1, 128, 4):
        shape = (1, size) if kind == "indexed" else (size, 8)
        out = torch.full(shape, float("nan"), device=DEVICE)
        actual = compiled(out, values, kind)
        expected = (
            values.expand_as(out) if kind == "vector" else torch.full_like(out, 3.0)
        )
        assert actual is out
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@helion.kernel(static_shapes=False, autotune_effort="none")
def _dynamic_clamped_memory(x, out, operation: hl.constexpr):
    for tile in hl.tile(x.size(0)):
        value = hl.full([tile], 1.0, dtype=torch.float32)
        if operation == "load":
            out[tile] = x[tile] + value
        elif operation == "add":
            previous = hl.atomic_add(out, [tile], value)
            x[tile] = previous + value
        elif operation == "add_scalar":
            previous = hl.atomic_add(out, [tile], 1.0)
            x[tile] = previous + value
        elif operation == "cas_scalar":
            previous = hl.atomic_cas(out, [tile], 0.0, 1.0)
            x[tile] = previous + value
        else:
            expected = hl.full([tile], 0.0, dtype=torch.float32)
            previous = hl.atomic_cas(out, [tile], expected, value)
            x[tile] = previous + value
    return out


@onlyBackends(["pallas"])
@pytest.mark.parametrize(
    "operation", ["load", "add", "cas", "add_scalar", "cas_scalar"]
)
def test_dynamic_clamped_loads_and_atomics(operation):
    x = torch.arange(128, dtype=torch.float32, device=DEVICE)
    out = torch.zeros_like(x)
    compiled = _dynamic_clamped_memory.bind((x, out, operation)).compile_config(
        Config(block_sizes=[128])
    )
    # One generated program must handle full, partial, and singleton refs,
    # including a return to the partial shape after changing the launcher key.
    for size in (128, 65, 1, 65):
        x = torch.arange(size, dtype=torch.float32, device=DEVICE)
        out = x.clone()
        # Materialize an independent oracle before the output is donated.
        # A lazy TPU clone can still refer to the donated device buffer.
        before = out.cpu().clone()
        actual = compiled(x, out, operation)
        expected = (
            torch.where(before == 0, 1.0, before)
            if operation in ("cas", "cas_scalar")
            else before + 1
        )
        assert actual is out
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
        if operation != "load":
            torch.testing.assert_close(x.cpu(), before + 1, rtol=0, atol=0)


def _placeholder(
    graph: torch.fx.Graph, name: str, value: torch.Tensor
) -> torch.fx.Node:
    node = graph.placeholder(name)
    node.meta["val"] = value
    return node


def test_memory_access_snapshots_semantic_patterns() -> None:
    graph = torch.fx.Graph()
    table = torch.empty(128, 32)
    index = torch.empty(16, dtype=torch.int32)
    table_node = _placeholder(graph, "table", table)
    index_node = _placeholder(graph, "index", index)
    fx_subscript = (index_node, slice(None))
    subscript: list[object] = list(fx_subscript)
    load = graph.call_function(memory_ops.load, (table_node, fx_subscript))
    load.meta["val"] = torch.empty(16, 32)
    patterns: list[IndexingPattern] = [
        TensorIndexPattern(),
        ArbitrarySlicePattern(slice(None)),
    ]

    access = build_memory_access(load, table, subscript, patterns)
    # Later tiling changes must not alter recorded memory semantics.
    patterns[0] = TilePattern(0)

    assert access.kind is MemoryAccessKind.LOAD
    assert access.tensor is table
    assert access.value_node is None
    assert isinstance(access.patterns[0], TensorIndexPattern)


def test_store_and_atomic_memory_accesses_record_values() -> None:
    graph = torch.fx.Graph()
    output = torch.empty(64, 32)
    value = torch.empty(16, 32)
    output_node = _placeholder(graph, "output", output)
    value_node = _placeholder(graph, "value", value)
    fx_subscript = (slice(None), slice(None))
    subscript: list[object] = list(fx_subscript)
    patterns: list[IndexingPattern] = [
        TilePattern(0),
        ArbitrarySlicePattern(slice(None)),
    ]

    store = graph.call_function(
        memory_ops.store, (output_node, fx_subscript, value_node)
    )
    atomic = graph.call_function(atomic_add, (output_node, fx_subscript, value_node))

    store_access = build_memory_access(store, output, subscript, patterns)
    atomic_access = build_memory_access(atomic, output, subscript, patterns)

    assert store_access.kind is MemoryAccessKind.STORE
    assert atomic_access.kind is MemoryAccessKind.ATOMIC
    assert store_access.value_node is value_node
    assert atomic_access.value_node is value_node


# We normally avoid testing compiler internals. However, here we make an
# exception because lying to Mosaic about alignment can lead to UB.
def test_loop_offset_uses_only_proven_window_alignment() -> None:
    block_id = 3
    # The loop start has no known alignment unless an aligned window is recorded.
    loop = SimpleNamespace(
        block_id_to_info={
            block_id: LoopDimInfo(begin_var_name="runtime_begin", begin_expr=None)
        }
    )

    def make_state(aligned_tiles: dict[int, int], block_size: int) -> CodegenState:
        # A fake device function, so the real predicate has to be bound onto it
        # below rather than inherited.
        device_function = SimpleNamespace(
            aligned_tiles=aligned_tiles,
            resolved_block_size=lambda _block_id: block_size,
        )
        device_function.proven_sublane_alignment = functools.partial(
            DeviceFunction.proven_sublane_alignment, device_function
        )
        return cast(
            "CodegenState",
            SimpleNamespace(
                device_function=device_function,
                codegen=SimpleNamespace(active_device_loops={block_id: [loop]}),
            ),
        )

    aligned_state = make_state({block_id: 16}, block_size=32)
    assert _loop_offset_alignment(block_id, aligned_state) == 16
    assert (
        _annotate_provable_sublane_alignment(aligned_state, block_id, "offset")
        == "pl.multiple_of(offset, 16)"
    )

    # A block size that is not a multiple of the window alignment proves
    # nothing: offsets 16, 40, 64, ... are not all multiples of 16.
    unstepped_state = make_state({block_id: 16}, block_size=24)
    assert _loop_offset_alignment(block_id, unstepped_state) is None
    assert (
        _annotate_provable_sublane_alignment(unstepped_state, block_id, "offset")
        == "offset"
    )

    # Without an aligned window, leave the offset unannotated.
    unaligned_state = make_state({}, block_size=32)
    assert _loop_offset_alignment(block_id, unaligned_state) is None
    assert (
        _annotate_provable_sublane_alignment(unaligned_state, block_id, "offset")
        == "offset"
    )


def test_tensorcore_plan_owns_indirect_fallbacks() -> None:
    graph = torch.fx.Graph()
    table = torch.empty(128, 32)
    index = torch.empty(16, dtype=torch.int32)
    value = torch.empty(16, 32)
    table_node = _placeholder(graph, "table", table)
    index_node = _placeholder(graph, "index", index)
    value_node = _placeholder(graph, "value", value)
    fx_subscript = (index_node, slice(None))
    subscript: list[object] = list(fx_subscript)
    patterns: list[IndexingPattern] = [
        TensorIndexPattern(),
        ArbitrarySlicePattern(slice(None)),
    ]
    load = graph.call_function(memory_ops.load, (table_node, fx_subscript))
    load.meta["val"] = value
    store = graph.call_function(
        memory_ops.store, (table_node, fx_subscript, value_node)
    )
    load_access = build_memory_access(load, table, subscript, patterns)
    store_access = build_memory_access(store, table, subscript, patterns)

    gather_fallback = object()
    scatter_fallback = object()
    with (
        patch(
            "helion._compiler.pallas.gather.build_gather_plan",
            return_value=gather_fallback,
        ),
        patch(
            "helion._compiler.pallas.gather.build_scatter_plan",
            return_value=scatter_fallback,
        ),
    ):
        gather = select_tensorcore_plan(load_access, Config())
        scatter = select_tensorcore_plan(store_access, Config())

    assert isinstance(gather, OneHotGatherPlan)
    assert isinstance(scatter, OneHotScatterPlan)
    assert gather.plan is gather_fallback
    assert scatter.plan is scatter_fallback


@onlyBackends(["pallas"])
def test_panel_staging_across_sibling_loops() -> None:
    @helion.kernel(backend="pallas", static_shapes=True)
    def panels(
        table: torch.Tensor, ids: torch.Tensor, flag: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out = torch.empty((2, 32, 128), device=table.device, dtype=table.dtype)
        for _g in hl.grid(1):
            for t in hl.tile(32, block_size=16):
                out[0, t, :] = table[0, t, :]
            for t in hl.tile(32, block_size=16):
                if flag[0] > 0:
                    ids[t.begin] = 1
                out[1, t, :] = table[ids[t.begin], t, :]
        return out, ids

    code = panels.bind(
        (
            torch.empty(2, 32, 128),
            torch.zeros(32, dtype=torch.int32),
            torch.ones(1, dtype=torch.int32),
        )
    ).to_code(Config(block_sizes=[], pallas_loop_type="fori_loop"))
    # The second loop needs the original reference. The first loop
    # must not turn the same table into an HBM argument.
    assert "table.at[pl.ds(" not in code
    assert "table[0, pl.ds(" in code


@onlyBackends(["pallas"])
def test_panel_staging_after_initialization() -> None:
    @helion.kernel(backend="pallas", static_shapes=True)
    def panels(
        table: torch.Tensor, ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out = torch.empty((32, 128), device=table.device, dtype=table.dtype)
        for _g in hl.grid(1):
            ids[0] = 1
            for t in hl.tile(32, block_size=16):
                out[t, :] = table[ids[t.begin], t, :]
        return out, ids

    code = panels.bind(
        (
            torch.empty(2, 32, 128),
            torch.zeros(32, dtype=torch.int32),
        )
    ).to_code(Config(block_sizes=[], pallas_loop_type="fori_loop"))
    assert "table.at[pl.ds(" in code


@onlyBackends(["pallas"])
def test_dynamic_window_reads_updated_start() -> None:
    @helion.kernel(backend="pallas", static_shapes=True)
    def windows(
        table: torch.Tensor, starts: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out = torch.empty((2, 8, 128), dtype=table.dtype, device=table.device)
        for _g in hl.grid(1):
            for t in hl.tile(2, block_size=1):
                starts[t.begin] = 1
                begin = starts[t.begin] * 128
                out[t, :, :] = table[:, begin + hl.arange(128)][None, :, :]
        return out, starts

    code = windows.bind(
        (torch.empty(8, 256), torch.zeros(2, dtype=torch.int32))
    ).to_code(
        Config(
            block_sizes=[],
            pallas_loop_type="fori_loop",
            pallas_load_buffer_count=[2, 1],
        )
    )
    assert code.count("make_async_copy(table.at[") == 1
    prefix, _, _ = code.partition("make_async_copy(table.at[")
    assert re.search(r"^ +starts\[\w+\] = 1$", prefix, re.MULTILINE)


@onlyBackends(["pallas"])
def test_computed_dma_index_masks_address_and_result() -> None:
    # Interpret mode has no grouped DMA. Generate the TPU source on the CPU.
    @helion.kernel(backend="pallas", static_shapes=True, pallas_interpret=False)
    def gather(table: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        out = torch.zeros((8, 128), dtype=table.dtype, device=table.device)
        for _g in hl.grid(1):
            for tile in hl.tile(idx.size(0)):
                rows = idx[tile] + 1
                out[:, :] = out[:, :] + table[rows, :, :].sum(0)
        return out

    config = Config(
        pallas_indirect_access_mode="dma",
        pallas_loop_type="fori_loop",
        block_sizes=[128],
    )
    table = torch.empty(256, 8, 128)
    for rows in (100, 128):
        code = gather.bind((table, torch.ones(rows, dtype=torch.int32))).to_code(config)
        assert "_gather_copy" in code
        if rows == 100:
            assert "safe_index" in code
            assert re.search(r"table\.at\[safe_index\w*\[_dma_member", code)
            assert re.search(r"jnp.where\(.*mask.*table_gather_buf\[", code)
        else:
            assert "safe_index" not in code


@onlyBackends(["pallas"])
def test_computed_dma_mask_precedes_resident_view() -> None:
    @helion.kernel(backend="pallas", static_shapes=True, pallas_interpret=False)
    def view(table: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        out = torch.zeros((8, 128), dtype=table.dtype, device=table.device)
        for _g in hl.grid(1):
            for t in hl.tile(idx.size(0)):
                rows = 256 - idx[t]
                selected = table[rows, :, :, :]
                out[:, :] = out[:, :] + selected[:, 0, :, :].sum(0)
        return out

    code = view.bind(
        (torch.empty(256, 2, 8, 128), torch.ones(100, dtype=torch.int32))
    ).to_code(
        Config(
            pallas_indirect_access_mode="dma",
            pallas_loop_type="fori_loop",
            block_sizes=[128],
        )
    )
    assert "table.at[safe_index" in code
    assert code.index("table_gather_buf[...] = jnp.where(") < code.index(
        "table_gather_buf[:, pl.ds("
    )


@onlyBackends(["pallas"])
def test_branch_only_window_in_a_sibling_loop() -> None:
    @helion.kernel(backend="pallas", static_shapes=True)
    def store(out: torch.Tensor, x: torch.Tensor, flag: int) -> torch.Tensor:
        for i in hl.tile(x.size(0)):
            for j in hl.tile(x.size(1)):
                out[i, j] = x[i, j]
            for k in hl.tile(x.size(1)):
                if flag > 0:
                    out[i, k, None] = x[i, k, None] * 2
        return out

    code = store.bind((torch.empty(128, 256), torch.ones(128, 256), 1)).to_code(
        Config(block_sizes=[128, 128, 128], pallas_loop_type="fori_loop")
    )
    assert "_hbm_arg_indices" not in code


@onlyBackends(["pallas"])
def test_branch_reuses_a_read_modify_write_window() -> None:
    @helion.kernel(backend="pallas", static_shapes=True)
    def update(x: torch.Tensor, flag: int) -> torch.Tensor:
        for i in hl.tile(x.size(0)):
            for j in hl.tile(x.size(1)):
                x[i, j] = x[i, j] + 1
                if flag > 0:
                    if flag < 10:
                        x[i, j] = x[i, j] * 2
        return x

    code = update.bind((torch.empty(128, 256), 1)).to_code(
        Config(block_sizes=[128, 128], pallas_loop_type="fori_loop")
    )
    assert "make_async_copy(x.at[" in code
    assert "make_async_copy(x_buf, x.at[" in code


@onlyBackends(["pallas"])
@pytest.mark.parametrize("static", [False, True])
def test_explicit_full_slice_stays_staged(static: bool) -> None:
    @helion.kernel(backend="pallas", static_shapes=static)
    def copy(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        for _g in hl.grid(1):
            for t in hl.tile(x.size(0)):
                out[t, 0:] = x[t, 0:]
        return out

    code = copy.bind((torch.empty(256, 128), torch.empty(256, 128))).to_code(
        Config(block_sizes=[128], pallas_loop_type="fori_loop")
    )
    assert "make_async_copy(x.at[" in code
    assert "make_async_copy(out_buf, out.at[" in code


@onlyBackends(["pallas"])
@pytest.mark.parametrize("explicit", [True, False])
def test_full_slice_uses_its_logical_extent_beside_padded_loop(explicit: bool) -> None:
    @helion.kernel(backend="pallas", static_shapes=True)
    def copy(
        x: torch.Tensor, bounded: hl.constexpr
    ) -> tuple[torch.Tensor, torch.Tensor]:
        a, b = torch.empty_like(x), torch.empty_like(x)
        for _g in hl.grid(1):
            for t in hl.tile(128):
                if bounded:
                    a[:, t] = x[0:384, t]
                else:
                    a[:, t] = x[:, t]
            for r in hl.tile(384):
                b[r, :] = x[r, :]
        return a, b

    code = copy.bind((torch.empty(384, 128), explicit)).to_code(
        Config(block_sizes=[128, 256], pallas_loop_type="fori_loop")
    )
    assert "_ds_pad_dims=" in code
    assert "make_async_copy(x.at[pl.ds(0, 384)," in code
