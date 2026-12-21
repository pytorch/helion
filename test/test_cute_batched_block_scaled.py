from __future__ import annotations

import ast
from functools import cache
import inspect
from types import FunctionType
from types import ModuleType
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion import Config
from helion import exc
from helion._compat import supports_torch_compile_template_lowering
from helion._compiler.ast_extension import unparse
from helion._compiler.cute import block_scaled_config
from helion._compiler.cute import block_scaled_gated_columns
from helion._compiler.cute import block_scaled_row_placement
from helion._compiler.cute import block_scaled_row_prefix
from helion._compiler.cute import block_scaled_runtime
from helion._compiler.cute.autotune.heuristics.cute_block_scaled import (
    CuteBlockScaledMmaHeuristic,
)
from helion._compiler.cute.block_scaled_config import RHS_STREAM
from helion._compiler.cute.block_scaled_config import batched_block_scaled_grid
from helion._compiler.cute.block_scaled_config import normalize_block_scaled_config
from helion._compiler.cute.block_scaled_config import nvfp4_stage_bytes
from helion._compiler.cute.block_scaled_config import pooled_batches_fit
from helion._compiler.cute.block_scaled_config import shared_batch_workers
from helion._compiler.cute.block_scaled_config import tile_walk_fits
from helion._compiler.cute.block_scaled_prepare import make_block_scaled_entry
from helion._testing import cute_batched_block_scaled
from helion._testing import import_path
from helion._testing.cute_batched_block_scaled import _offset
from helion._testing.cute_batched_block_scaled import batched_config
from helion._testing.cute_batched_block_scaled import batched_contraction
from helion._testing.cute_batched_block_scaled import batched_operands
from helion._testing.cute_batched_block_scaled import earlier_starts
from helion._testing.cute_batched_block_scaled import gated_batched_contraction
from helion._testing.cute_batched_block_scaled import placed_operands
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_bind_in_outer_trace
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_codegen import whole_refusal
from helion._testing.cute_dense_tcgen05 import wrapper_plans
from helion._testing.cute_nvfp4 import bind_native
import helion.language as hl
from helion.runtime.cute.host_wrappers.block_scaled import emit_block_scaled
from helion.runtime.cute.host_wrappers.context import HostWrapperContext
from helion.runtime.cute.host_wrappers.mma_dag import mma_dag_alias_guard
from helion.runtime.cute.launcher import _cute_stage_under_aligned_operands

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.cpu_only

_DYNAMIC_BATCH = helion.kernel(
    batched_contraction.fn,
    backend="cute",
    static_shapes=False,
    autotune_effort="none",
)

# The reference program and its gated settings with the type of their row
# indices named, the 32-bit control and the 64-bit one: a kernel that does
# not name it takes HELION_INDEX_DTYPE.
_NARROW_BATCH = helion.kernel(
    batched_contraction.fn,
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    index_dtype=torch.int32,
)
_NARROW_GATE = helion.kernel(
    batched_contraction.fn,
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    fast_math=False,
    cute_exact_division=True,
    index_dtype=torch.int32,
)
_WIDE_BATCH = helion.kernel(
    batched_contraction.fn,
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    index_dtype=torch.int64,
)
_WIDE_GATE = helion.kernel(
    batched_contraction.fn,
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    fast_math=False,
    cute_exact_division=True,
    index_dtype=torch.int64,
)


_ROLES = (
    "lhs",
    "rhs",
    "lhs_scale",
    "rhs_scale",
    "out",
    "row_multiplier",
    "post_multiplier",
    "row_prefix",
)


def test_capability_markers_keep_their_module_name_and_value() -> None:
    """Kernels outside the repository probe each marker by module and name
    and use the batched lowering only where it reads 1."""
    markers = (
        (block_scaled_row_prefix, "BLOCK_SCALED_ROW_PREFIX_ABI"),
        (block_scaled_row_prefix, "BLOCK_SCALED_LIVE_OUTPUT_SCALES_ABI"),
        (block_scaled_row_prefix, "BLOCK_SCALED_BATCHED_ROW_PREFIX_ABI"),
        (block_scaled_gated_columns, "BLOCK_SCALED_PAIRED_COLUMNS_ABI"),
        (block_scaled_gated_columns, "BLOCK_SCALED_CLAMPED_PAIRED_COLUMNS_ABI"),
        (block_scaled_gated_columns, "BLOCK_SCALED_DENSE_BF16_LOOKUP_ABI"),
        (block_scaled_row_placement, "BLOCK_SCALED_OWNED_ROW_PLACEMENT_ABI"),
        (block_scaled_config, "BLOCK_SCALED_NVFP4_ACCUMULATOR_OVERLAP_ABI"),
        (block_scaled_config, "BLOCK_SCALED_RHS_STREAM_ABI"),
        (block_scaled_config, "BLOCK_SCALED_MIXED_ROWS_ABI"),
    )
    assert [vars(module)[name] for module, name in markers] == [1] * len(markers)


@cache
def _batch_plan():
    args = batched_operands("cpu")
    with cpu_target():
        bound = cpu_bind(batched_contraction, (*args, "plain"))
        (plan,) = wrapper_plans(bound.to_code(batched_config()))
    return plan


@pytest.mark.parametrize(
    "form",
    [
        "plain",
        "other_weight",
        "end_weight",
        "tile_id_rhs",
        "other_scale",
        "other_post",
        "other_edge",
        "alias",
    ],
)
def test_real_batch_axis_or_decline(form: str) -> None:
    if form == "plain":
        plan = _batch_plan()
        assert (
            plan["kind"] == "block_scaled_mma" and plan["block_scaled_batch_size"] == 3
        )
        assert plan["row_prefix_indices"] == (1, 0) and plan["fused"] == {
            "lhs": ("direct", 64),
            "rhs": ("direct", 64),
        }
        return
    args = list(batched_operands("cpu"))
    if form == "tile_id_rhs":
        b = args[1]
        args[1] = (
            b.permute(0, 3, 1, 2).unsqueeze(-1).expand(-1, -1, -1, -1, args[4].size(-1))
        )
    if form == "alias":
        args[7] = args[4].view(torch.int64).flatten()[:4]
    with cpu_target():
        bound = cpu_bind(batched_contraction, (*args, form))
        failure = (
            exc.InvalidConfig
            if form in ("tile_id_rhs", "end_weight")
            else exc.BackendUnsupported
        )
        reason = (
            "proved packed contraction"
            if failure is exc.InvalidConfig
            else "block-scaled contraction proof declined"
        )
        with pytest.raises(failure, match=reason):
            bound.to_code(batched_config())


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _partial_batched_contraction(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    out: torch.Tensor,
    row: torch.Tensor,
    post: torch.Tensor,
    edges: torch.Tensor,
    form: hl.constexpr,
) -> torch.Tensor:
    """``batched_contraction`` without its two multipliers or its row bound."""
    groups = a.size(2)
    for batch, m, n in hl.tile(
        (a.size(0), a.size(1), b.size(3)), block_size=(1, None, None)
    ):
        e = batch.begin
        acc = hl.zeros((m, n), dtype=torch.float32)
        for g in hl.tile(groups):
            lhs = sa[e, _offset(m.index[:, None], g.index[None, :], groups)].to(
                torch.float32
            )
            rhs = sb[e, _offset(n.index[None, :], g.index[:, None], groups)].to(
                torch.float32
            )
            for byte in hl.static_range(8):
                a0, a1 = hl.float4_e2m1fn_x2_to_float32(a[e, m, g, byte])
                b0, b1 = hl.float4_e2m1fn_x2_to_float32(b[e, g, byte, n])
                acc = acc + (
                    (
                        a0.unsqueeze(2) * b0.unsqueeze(0)
                        + a1.unsqueeze(2) * b1.unsqueeze(0)
                    )
                    * lhs.unsqueeze(2)
                    * rhs.unsqueeze(0)
                ).sum(1)
        if form == "unscaled":
            result = acc.to(torch.bfloat16)
        else:
            result = ((acc * row[e, m].unsqueeze(1)) * post[e]).to(torch.bfloat16)
        if form == "unbounded":
            hl.store(out, [e, m, n], result)
        else:
            live = m.index < edges[e + 1] - edges[e]
            hl.store(out, [e, m, n], result, extra_mask=live[:, None])
    return out


def test_batched_consumer_names_the_operands_it_needs() -> None:
    """The batched consumer is one device form: a batch without the two
    multipliers or without the row bound is declined, and the error says so.
    Such a kernel has one store and no statement beside it, so it is offered
    a batch all the same: an offer says what stands beside the product, not
    that the consumer takes the product. It has the three batched starts,
    and its default is the generic contraction."""
    with cpu_target():
        args = batched_operands("cpu")
        complete = cpu_bind(_partial_batched_contraction, (*args, "complete"))
        (plan,) = wrapper_plans(complete.to_code(batched_config()))
        assert plan["kind"] == "block_scaled_mma"
        assert plan["block_scaled_batch_size"] == 3
        for form in ("unscaled", "unbounded"):
            bound = cpu_bind(_partial_batched_contraction, (*args, form))
            spec = bound.config_spec
            assert spec.tcgen05.batched_scaled_offered
            assert len(_block_scaled_starts(bound)) == 3
            default = spec.default_config()
            assert default.config.get("cute_scaled_mma", False) is False
            with pytest.raises(
                exc.BackendUnsupported,
                match="proof declined: a batched contraction needs a row prefix",
            ):
                bound.to_code(batched_config())


def _batched_schema(plan, args, *, gate_table=None):
    roles = dict(zip(_ROLES, args, strict=True))
    if gate_table is not None:
        roles["gate_table"] = gate_table
    schema = [()] * (len(roles) + 1)
    for role, tensor in roles.items():
        schema[plan[role + "_idx"]] = (
            "tensor",
            str(tensor.dtype),
            tensor.ndim,
            tuple(tensor.shape),
            tensor.stride(),
            16,
        )

    return schema


def test_scalar_store_does_not_offer_gated_lane_pairs() -> None:
    with cpu_target():
        bound = cpu_bind(
            batched_contraction, (*batched_operands("cpu"), "scalar_store")
        )
    assert not bound.config_spec.tcgen05.gated_lane_pairs_available


def test_dense_gate_requires_a_complete_bf16_table() -> None:
    args = list(batched_operands("cpu"))
    args[4] = args[4][:, :, :64].contiguous()
    table = torch.empty(65536)
    # The indexed product has no floating division.
    kernel = helion.kernel(
        batched_contraction.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        fast_math=False,
        cute_exact_division=False,
    )
    with cpu_target():
        values = kernel.normalize_args(*args, "clamped_glu", gate_table=table)
        bound = cpu_bind(kernel, values)
        assert bound.config_spec.tcgen05.gated_lane_pairs_available
        (plan,) = wrapper_plans(bound.to_code(batched_config()))
        assert plan["gated_columns"] == 8 and plan["gated_clamp"] == (1.0, 4.75)
        assert "gated_clamp_propagates_nan" not in plan
        schema = _batched_schema(plan, args, gate_table=table)
        emit_block_scaled(
            HostWrapperContext([], [], plan, None, schema, None, None), plan
        )
        for index in (-1, len(schema), plan["out_idx"]):
            wrong = plan | {"gate_table_idx": index}
            with pytest.raises(exc.BackendUnsupported, match="table layout"):
                emit_block_scaled(
                    HostWrapperContext([], [], wrong, None, schema, None, None), wrong
                )
        short = kernel.normalize_args(*args, "clamped_glu", gate_table=table[:-1])
        with pytest.raises(exc.BackendUnsupported):
            cpu_bind(kernel, short).to_code(batched_config())
        values = kernel.normalize_args(*args, "clamp_up", gate_table=table)
        (plan,) = wrapper_plans(cpu_bind(kernel, values).to_code(batched_config()))
        assert plan["gated_clamp"] == (1.0, 4.75)
        assert plan["gated_clamp_propagates_nan"] is True


def test_host_rejects_unowned_batch_geometry() -> None:
    plan = _batch_plan()
    schema = _batched_schema(plan, batched_operands("cpu"))

    def validate(p, schema=schema):
        emit_block_scaled(HostWrapperContext([], [], p, None, schema, None, None), p)

    validate(plan)
    validate(plan | {"pdl": True})
    with pytest.raises(
        exc.BackendUnsupported, match="invalid batched block-scaled wrapper geometry"
    ):
        validate({**plan, "m": 1})
    for changes in (
        {"m": 136},
        {"n": 256},
        {"k": 256, "fused": {"lhs": ("direct", 128), "rhs": ("direct", 128)}},
        {"block_scaled_batch_size": 1},
        {"block_scaled_batch_size": True},
        {"block_scaled_batch_size": 65536},
        {"pdl": 1},
        {"pdl": True, "companion": {}},
        {"fused": {"lhs": ("direct", 32), "rhs": ("direct", 64)}},
        {"cluster_m": 2},
        {"post_multiplier_idx": None},
        {"row_prefix_indices": (0, None)},
    ):
        with pytest.raises(exc.BackendUnsupported, match="batched"):
            validate({**plan, **changes})

    with pytest.raises(exc.BackendUnsupported, match="batched"):
        validate({**plan, "block_scaled_batch_size": 4})
    for role in _ROLES:
        altered = list(schema)
        k = plan[role + "_idx"]
        entry = altered[k]
        altered[k] = (*entry[:3], (entry[3][0] - 1, *entry[3][1:]), *entry[4:])
        with pytest.raises(exc.BackendUnsupported, match="bound layout"):
            validate(plan, altered)


def test_shared_budget_changes_only_the_batched_worker_count() -> None:
    with cpu_target():
        bound = cpu_bind(batched_contraction, (*batched_operands("cpu"), "plain"))
        bound.config_spec.num_sm = 5
        base = batched_config().config | {"cute_scaled_tile_n": 64}
        plans = []
        for policy in (True, "shared"):
            config = helion.Config.from_dict(base | {"cute_scaled_persistent": policy})
            (plan,) = wrapper_plans(bound.to_code(config))
            plans.append(plan)
        control, shared = plans
        assert shared == control | {"num_sm": 1}
        assert control["num_sm"] == 5
    # Whole clusters of one wave for each batch, or nothing to divide.
    assert shared_batch_workers(152, 4, 1024, reserved=0, cluster=2) == 38
    assert shared_batch_workers(151, 4, 1024, reserved=0, cluster=2) == 36
    assert shared_batch_workers(6, 4, 1024, reserved=2, cluster=2) is None


def test_a_pool_counts_the_tiles_of_all_its_products_in_32_bits() -> None:
    """A pool numbers its tiles across the products in 32 bits, so the
    products together stay under 2**31 tiles, as one product alone does.
    Sixteen products of 2**27 tiles (2**20 rows and columns on 64-column
    tiles, which a row placement can reach) would wrap the pool's end, and
    every worker would skip its loop.  A worker's walk adds its stride to
    the last tile it takes, so the pool's tiles and its workers together
    stay within 2**31: a pool that ends closer to it would wrap the walk's
    counter behind its last tile."""
    assert pooled_batches_fit(16, 2**27 - 10, 1, 148)
    assert not pooled_batches_fit(16, 2**27 - 9, 1, 148)
    assert not pooled_batches_fit(16, 2**27, 1, 148)
    assert pooled_batches_fit(8, 2**27 - 10, 2, 148)
    assert not pooled_batches_fit(8, 2**27 - 9, 2, 148)
    assert not pooled_batches_fit(8, 2**27, 2, 148)
    assert pooled_batches_fit(1, 2**31 - 148, 1, 148)
    assert not pooled_batches_fit(1, 2**31 - 147, 1, 148)
    # The walk of one product's tiles has the same last step: 2**31 - 2
    # tiles (a placement of 128 * (2**15 - 1) rows and 128 * (2**16 + 2)
    # columns on 128-column tiles) with 148 workers would wrap it.
    # A launch of one cluster per tile strides by its tiles.
    assert tile_walk_fits(2**30, 1, 2**30)
    assert not tile_walk_fits(2**30 + 1, 1, 2**30 + 1)
    assert tile_walk_fits(2**31 - 148, 1, 148)
    assert not tile_walk_fits(2**31 - 2, 1, 148)
    assert tile_walk_fits(2**30 - 74, 2, 148)
    assert not tile_walk_fits(2**30 - 73, 2, 148)
    # The two other conditions: products to scan, a whole cluster of workers.
    assert not pooled_batches_fit(17, 4, 1, 148)
    assert not pooled_batches_fit(3, 4, 2, 1)
    with cpu_target():
        args = (*batched_operands("cpu", e=17), "plain")
        bound = cpu_bind(batched_contraction, args)
        pooled = batched_config().config | {"cute_scaled_persistent": "pooled"}
        with pytest.raises(
            exc.BackendUnsupported,
            match=r"at most 16 batches .* CTAs and workers together stay within 2\*\*31",
        ):
            bound.to_code(Config.from_dict(pooled))


def test_one_pool_of_workers_serves_the_whole_batch() -> None:
    """``cute_scaled_persistent="pooled"`` keeps the SM budget whole: one grid
    row of workers walks the live tiles of every product, where the shared
    schedules give each product a fixed part of the budget."""
    key = "cute_scaled_persistent"
    with cpu_target():
        args = (*batched_operands("cpu"), "plain")
        bound = cpu_bind(batched_contraction, args)
        bound.config_spec.num_sm = 5
        generation = bound.config_spec.create_config_generation()
        (index,) = generation._key_to_flat_indices[key][0]
        assert generation.flat_spec[index].choices == (
            True,
            False,
            "shared",
            "pooled",
        )
        # Two row tiles of two 64-column tiles for each of three products.
        base = batched_config().config | {"cute_scaled_tile_n": 64}
        (control,) = wrapper_plans(bound.to_code(Config.from_dict(base)))
        (pooled,) = wrapper_plans(
            bound.to_code(Config.from_dict(base | {key: "pooled"}))
        )
        assert "pooled" not in control and pooled == control | {"pooled": True}
        grids = []
        for plan in (control, pooled):
            consumer = inspect.unwrap(make_block_scaled_entry(plan)).__globals__[
                "_consumer"
            ]
            assert consumer.tile_count == 4
            grids.append((consumer.clusters, consumer.grid_batches))
        assert grids == [(4, 3), (5, 1)]
        # With more workers than tiles every tile has its own.
        bound.config_spec.num_sm = 152
        (wide,) = wrapper_plans(bound.to_code(Config.from_dict(base | {key: "pooled"})))
        consumer = inspect.unwrap(make_block_scaled_entry(wide)).__globals__[
            "_consumer"
        ]
        assert (consumer.clusters, consumer.grid_batches) == (12, 1)
        schema = _batched_schema(pooled, args[:-1])
        emit_block_scaled(
            HostWrapperContext([], [], pooled, None, schema, None, None), pooled
        )
        unbatched = {
            name: value
            for name, value in pooled.items()
            if name != "block_scaled_batch_size"
        }
        with pytest.raises(exc.BackendUnsupported, match="one pool of workers"):
            emit_block_scaled(
                HostWrapperContext([], [], unbatched, None, schema, None, None),
                unbatched,
            )
        # A worker scans the products for each tile: a bounded number.
        many = cpu_bind(batched_contraction, (*batched_operands("cpu", e=17), "plain"))
        with pytest.raises(
            exc.BackendUnsupported,
            match="proof declined: cute_scaled_persistent 'pooled' walks the live "
            "tiles of at most 16 batches",
        ):
            many.to_code(Config.from_dict(base | {key: "pooled"}))
    with pytest.raises(exc.InvalidConfig, match=key):
        normalize_block_scaled_config(
            {key: "pooled"}, available=True, capability=(10, 3), fix_invalid=False
        )
    # A thread reads the row counts once: the pool's end stops its tile
    # loop, and each warp finds a tile's product, its tile and its live rows
    # in registers.
    phase = inspect.getsource(block_scaled_runtime.Sm100BlockScaledGemm._tile_loop)
    assert phase.count("self._pooled_spans(bounds)") == 1
    assert "tile_stop = pool[0][self.block_scaled_batch_size]" in phase
    assert phase.count("self._pooled_tile(pool, ") == 4


def _pool_order(
    mixed: bool, n_tiles: int, row_tiles: tuple[int, ...]
) -> list[tuple[int, int]]:
    """(product, tile of the product) of every pool tile in pool order, from
    the template's own walk run over host integers. ``row_tiles`` are the
    products' live row tiles."""
    scalar = SimpleNamespace(
        Int32=int, const_expr=lambda value: value, range_constexpr=range
    )

    def host(method):
        # The first compile of the template in a process replaces the
        # method's code with the DSL's preprocessed form: run it as written.
        body = inspect.unwrap(method)
        code = getattr(body, "_original_code", body.__code__)
        return FunctionType(code, {**body.__globals__, "cutlass": scalar})

    template = block_scaled_runtime.Sm100BlockScaledGemm
    mix = host(template._mixed_row_tile)
    context = SimpleNamespace(mixed_rows=mixed, n_tiles=n_tiles)
    context._mixed_row_tile = lambda tile, tiles: mix(context, tile, tiles)
    begins = [0]
    for count in row_tiles:
        begins.append(begins[-1] + count * n_tiles)
    pool = (tuple(begins), tuple(256 * count for count in row_tiles))
    tile_of = host(template._pooled_tile)
    order = []
    for tile in range(begins[-1]):
        product, local, live = tile_of(context, pool, tile)
        assert live == pool[1][product]
        order.append((product, local))
    return order


def test_the_pool_mixes_the_row_tiles_of_each_product() -> None:
    """``cute_scaled_mixed_rows`` is one plan flag of a pooled walk. The pool
    then takes a product's row tiles alternately from the first and the
    second half of its live rows: every tile once, and any two neighbouring
    row tiles of the walk come from different halves."""
    key = "cute_scaled_mixed_rows"
    with cpu_target():
        args = (*batched_operands("cpu"), "plain")
        bound = cpu_bind(batched_contraction, args)
        base = batched_config().config | {"cute_scaled_persistent": "pooled"}
        (plain,) = wrapper_plans(bound.to_code(Config.from_dict(base)))
        off = dict(base | {key: False})
        bound.config_spec.normalize(off)
        assert key not in off
        (plan,) = wrapper_plans(bound.to_code(Config.from_dict(base | {key: True})))
        assert "mixed_rows" not in plain and plan == plain | {"mixed_rows": True}
        consumer = inspect.unwrap(make_block_scaled_entry(plan)).__globals__[
            "_consumer"
        ]
        assert consumer.pooled and consumer.mixed_rows
        # An order of the pool: no other schedule has it.
        for policy in (True, "shared"):
            other = base | {"cute_scaled_persistent": policy, key: True}
            with pytest.raises(exc.InvalidConfig, match="mixed row order"):
                bound.config_spec.normalize(dict(other))
            bound.config_spec.normalize(other, _fix_invalid=True)
            assert key not in other
        schema = _batched_schema(plan, args[:-1])
        emit_block_scaled(
            HostWrapperContext([], [], plan, None, schema, None, None), plan
        )
        for bad in (
            {name: value for name, value in plan.items() if name != "pooled"},
            plan | {"mixed_rows": 1},
        ):
            with pytest.raises(exc.BackendUnsupported, match="mixed row order"):
                emit_block_scaled(
                    HostWrapperContext([], [], bad, None, schema, None, None), bad
                )
        # The search proposes it where rows are placed by a route: rows that
        # stay on this device and rows that leave it are the unequal runs.
        placed = cpu_bind(batched_contraction, placed_operands("cpu"))
        generation = placed.config_spec.create_config_generation()
        (index,) = generation._key_to_flat_indices[key][0]
        assert generation.flat_spec[index].choices == (False, True)
        dense = bound.config_spec.create_config_generation()
        assert key not in dense._key_to_flat_indices
        (routed,) = wrapper_plans(placed.to_code(Config.from_dict(base | {key: True})))
        assert "row_placement_slots" in routed and routed["mixed_rows"] is True
    # The walk itself, with and without the knob, over products of zero to
    # 24 live row tiles (odd counts and a product without rows among them).
    for n_tiles in (1, 3, 12):
        for row_tiles in ((24, 0, 5, 1), (2, 3), (7,), (0, 0, 4)):
            plain_order = _pool_order(False, n_tiles, row_tiles)
            expected = [
                (product, tile)
                for product, count in enumerate(row_tiles)
                for tile in range(count * n_tiles)
            ]
            assert plain_order == expected
            mixed_order = _pool_order(True, n_tiles, row_tiles)
            # Every tile of every product once, a product's tiles together.
            assert sorted(mixed_order) == expected
            assert [product for product, _ in mixed_order] == [
                product for product, _ in expected
            ]
            position = 0
            for count in row_tiles:
                half = (count + 1) // 2
                rows = [
                    mixed_order[position + step * n_tiles][1] // n_tiles
                    for step in range(count)
                ]
                # Written independently of the template's formula: deal the
                # two halves of the row tiles alternately.
                dealt = [None] * count
                dealt[0::2] = range(half)
                dealt[1::2] = range(half, count)
                assert rows == dealt
                for step in range(count):
                    # A row tile runs its column tiles in their order.
                    assert [
                        mixed_order[position + step * n_tiles + column][1]
                        for column in range(n_tiles)
                    ] == [rows[step] * n_tiles + column for column in range(n_tiles)]
                position += count * n_tiles


def test_batch_worker_budgets_and_search() -> None:
    with cpu_target():
        bound = cpu_bind(batched_contraction, (*batched_operands("cpu"), "plain"))
        base = batched_config().config
        for sms, budget in ((11, 11), (2, 1)):
            bound.config_spec.num_sm = sms
            per_expert_code = bound.to_code(batched_config())
            (per_expert,) = wrapper_plans(per_expert_code)
            shared = helion.Config.from_dict(
                base | {"cute_scaled_persistent": "shared"}
            )
            shared_code = bound.to_code(shared)
            (per_batch,) = wrapper_plans(shared_code)
            # With only two tiles, both configurations emit identical source
            # when even the smaller worker budget covers the full product.
            assert (shared_code == per_expert_code) is (sms == 11)
            assert per_expert["block_scaled_batch_size"] == 3
            assert per_expert["num_sm"] == sms
            assert per_batch == per_expert | {"num_sm": budget}
        # Four BN64 tiles per expert: the quotient of the eleven-worker
        # budget is three, rather than the one-CTA floor or all four tiles.
        bound.config_spec.num_sm = 11
        (narrow,) = wrapper_plans(
            bound.to_code(
                helion.Config.from_dict(
                    base
                    | {"cute_scaled_tile_n": 64, "cute_scaled_persistent": "shared"}
                )
            )
        )
        assert narrow["num_sm"] == 3
        bound.config_spec.num_sm = 2
        seeds = earlier_starts(
            CuteBlockScaledMmaHeuristic.get_seed_configs(
                bound.env, bound.host_function.device_ir
            )
        )
        # Both schedules should reach the actual lowering, even when there
        # are more products than SMs and each needs at least one worker.
        expected_modes = [
            (True, "fused"),
            ("shared", "fused"),
            (True, "fused_active"),
            ("shared", "fused_active"),
        ]
        assert len(seeds) == 5
        assert seeds[-1].config == seeds[-2].config | {
            "cute_scaled_accumulator_stages": 2
        }
        for (policy, prepare), seed in zip(expected_modes, seeds[:-1], strict=True):
            assert seed.config["cute_scaled_persistent"] == policy
            assert seed.config["cute_scaled_prepare"] == prepare
            (plan,) = wrapper_plans(bound.to_code(seed))
            assert plan["num_sm"] == (2 if policy is True else 1)
            assert plan.get("scale_fold_threads", 256) == (
                seed.config["cute_scaled_tile_k"] if prepare == "fused_active" else 256
            )
    with pytest.raises(exc.InvalidConfig, match="cute_scaled_persistent"):
        normalize_block_scaled_config(
            {"cute_scaled_persistent": "shared"},
            available=True,
            capability=(10, 3),
            fix_invalid=False,
        )


def test_every_entry_passes_the_launch_what_it_takes() -> None:
    """Each entry hands its operands to ``_launch`` by position and by name,
    and nothing on CPU runs an entry: a parameter that leaves the launch
    while one call keeps its positional slot shifts every argument behind
    it, and only a device launch shows it. Bind the arguments of every call
    to the launch's parameters as Python would."""
    tree = ast.parse(inspect.getsource(block_scaled_runtime))
    (consumer,) = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "Sm100BlockScaledGemm"
    ]
    methods = {
        node.name: node for node in consumer.body if isinstance(node, ast.FunctionDef)
    }
    launch = methods["_launch"].args
    assert not launch.posonlyargs and not launch.kwonlyargs
    assert launch.vararg is None and launch.kwarg is None
    names = [parameter.arg for parameter in launch.args][1:]
    required = set(names[: len(names) - len(launch.defaults)])
    calls = [
        (name, node)
        for name, method in methods.items()
        for node in ast.walk(method)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "_launch"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "self"
    ]
    assert "fused_entry" in {name for name, _ in calls} and len(calls) >= 4
    for name, call in calls:
        assert not any(isinstance(value, ast.Starred) for value in call.args), name
        keywords = {keyword.arg for keyword in call.keywords}
        assert None not in keywords and len(keywords) == len(call.keywords), name
        assert len(call.args) <= len(names), name
        positional = set(names[: len(call.args)])
        assert not positional & keywords, (name, sorted(positional & keywords))
        assert keywords <= set(names), (name, sorted(keywords - set(names)))
        assert required <= positional | keywords, name


@pytest.mark.parametrize(
    ("groups", "columns", "expected"),
    [
        (12, 128, 64),
        (8, 128, 128),
        (8, 192, None),
        (6, 128, None),
        (16, 128, 128),
        (80, 128, 128),
    ],
)
def test_batched_dynamic_seeds_require_complete_tiles(
    groups: int, columns: int, expected: int | None
) -> None:
    with cpu_target():
        bound = cpu_bind(
            _DYNAMIC_BATCH,
            (*batched_operands("cpu", groups=groups, columns=columns), "plain"),
        )
        assert bound.config_spec.matmul_facts[0].static_k is None
        seeds = CuteBlockScaledMmaHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
        if expected is None:
            assert seeds == []
            return
        seeds = earlier_starts(seeds)
        # At this small extent both worker budgets issue exactly two blocks per
        # product. Check the whole menu from configs, not by compiling every seed.
        seen = {
            (
                s.config["cute_scaled_tile_n"],
                s.config["cute_scaled_tile_k"],
                s.config["cute_scaled_persistent"],
                s.config.get("cute_scaled_epilogue_n", 64),
                s.config["cute_scaled_prepare"],
                s.config["cute_scaled_stages"],
            )
            for s in seeds
        }
        if groups == 12:
            (plan,) = wrapper_plans(bound.to_code(seeds[0]))
            assert (plan["block_scaled_batch_size"], plan["n"], plan["k"]) == (
                3,
                columns,
                16 * groups,
            )
        wanted = {
            (128, expected, policy, 64, prepare, 2)
            for policy in (True,)
            for prepare in ("fused", "fused_active")
        }
        if groups % 16 == 0:
            wanted.update((64, 256, True, ep, "fused", 5) for ep in (64, 32))
        if groups == 80:
            wanted.update((128, 128, True, ep, "fused_active", 5) for ep in (64, 32))
            wanted.add((128, 256, True, 64, "fused", 5))
        assert seen == wanted and len(seeds) == len(wanted)


def test_batched_native_seeds_decline_an_outer_trace_binding() -> None:
    args = (*batched_operands("cpu"), "plain")
    bound = cpu_bind_in_outer_trace(_DYNAMIC_BATCH, args)
    with cpu_target(), bound.env:
        assert not bound.env.exact_input_metadata_holds()
        assert not CuteBlockScaledMmaHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )


@pytest.mark.skipif(
    not supports_torch_compile_template_lowering(),
    reason="this PyTorch build lacks Helion's Inductor template lowering",
)
def test_dynamic_inductor_render_of_a_batch_runs_the_generic_contraction() -> None:
    """Inductor's render of a dynamic graph skips the binding's dispatch
    guards, so nothing proves a batch's exact sizes there: the generic
    contraction runs, as without ``cute_scaled_mma``, whichever batched key
    the config holds (two accumulator stages like any other)."""
    from helion._compiler._inductor.template_buffer import render_inductor_ast

    with cpu_target():
        bound = cpu_bind(_DYNAMIC_BATCH, (*batched_operands("cpu"), "plain"))

        def render(**changes: object) -> str:
            config = helion.Config.from_dict(batched_config().config | changes)
            return unparse(
                render_inductor_ast(bound, config, symbolic_input_layouts=True)
            )

        generic = render(cute_scaled_mma=False)
        assert "block_scaled_mma" not in generic
        for changes in (
            {},
            {"cute_scaled_accumulator_stages": 2},
            {"cute_scaled_persistent": "shared"},
            {"cute_scaled_persistent": "pooled"},
        ):
            assert render(**changes) == generic, changes


def _block_scaled_starts(bound: object) -> list[tuple[object, ...]]:
    """The block-scaled starts the heuristic gives a binding, by the keys an
    unbatched start names. The binding registers the same starts, whole and
    in their order, among its compiler seeds."""
    keys = (
        "cute_scaled_cluster_m",
        "cute_scaled_tile_n",
        "cute_scaled_tile_k",
        "cute_scaled_stages",
        "cute_scaled_persistent",
        "cute_scaled_prepare",
        "cute_scaled_prepare_rows",
        "cute_scaled_epilogue_n",
    )
    seeds = CuteBlockScaledMmaHeuristic.get_seed_configs(
        bound.env,  # type: ignore[attr-defined]
        bound.host_function.device_ir,  # type: ignore[attr-defined]
    )
    assert all(seed.config["cute_scaled_mma"] is True for seed in seeds)
    registered = [
        seed
        for seed in bound.config_spec.compiler_seed_configs  # type: ignore[attr-defined]
        if seed.config.get("cute_scaled_mma") is True
    ]
    # Whole configs: two starts may differ in a batched key alone (a gated
    # pair in its epilogue teams, a placement pair in what it asks L2 to
    # keep), and a swap inside such a pair is a change of the seed order.
    assert registered == seeds
    return [tuple(seed.config.get(key) for key in keys) for seed in seeds]


@pytest.mark.parametrize(
    "form", ["beside_store", "beside_atomic", "beside_nested", "beside_print"]
)
def test_a_batch_is_offered_only_where_nothing_else_has_an_effect(form: str) -> None:
    """A batch is offered to a kernel that holds no statement with an effect
    beside the product. With a store, an atomic, a conditional store or a
    device print of the kernel's own beside it, the binding is that of a
    kernel without a batch: the generic default, the starts of the unbatched
    contraction in their order (the list the kernel had before the batched
    forms; its consumer runs none of them), no batched search choice, and a
    config that names the native contraction declined. The generic lowering
    compiles the kernel as it did, and its print shows the element it
    loads."""
    operands = batched_operands("cpu")
    marks = torch.empty(operands[4].size(2), dtype=torch.int32)
    unbatched, _ = bind_native()
    with cpu_target():
        offered = cpu_bind(batched_contraction, (*operands, "plain"))
        assert offered.config_spec.tcgen05.batched_scaled_offered
        assert batched_block_scaled_grid(offered.config_spec) == 128
        with unbatched.env:
            expected = _block_scaled_starts(unbatched)
        assert len(expected) == 18 and _block_scaled_starts(offered) != expected
        bound = cpu_bind(batched_contraction, (*operands, form, None, None, marks))
        spec = bound.config_spec
        assert spec.cute_scaled_mma_available
        assert not spec.tcgen05.batched_scaled_offered
        assert batched_block_scaled_grid(spec) == 0
        assert _block_scaled_starts(bound) == expected
        default = spec.default_config()
        assert default.config.get("cute_scaled_mma", False) is False
        code = bound.to_code(default)
        assert "block_scaled_mma" not in code
        if form == "beside_print":
            # The generic kernel prints the element it loads from ``other``.
            printed = code.split("cute.printf('column {}', ", 1)[1].split(")", 1)[0]
            (loaded,) = [
                line
                for line in code.splitlines()
                if line.strip().startswith(f"{printed} = ")
            ]
            assert "other.iterator" in loaded and loaded.endswith(".load()")
        keys = {key for key, _, _ in spec.flat_key_layout()}
        assert "cute_scaled_accumulator_stages" not in keys
        with pytest.raises(exc.InvalidConfig):
            spec.normalize(
                batched_config().config | {"cute_scaled_persistent": "shared"}
            )
        named = (
            "block-scaled contraction proof declined"
            if form == "beside_store"
            else "no statement with an effect beside the contraction's result"
        )
        with pytest.raises(exc.BackendUnsupported, match=named):
            bound.to_code(batched_config())


@pytest.mark.parametrize(
    "matcher", ["row_placement", "gated_columns", "lhs_operand", "rhs_operand"]
)
def test_a_row_named_by_its_index_binds_as_the_tile(matcher: str) -> None:
    """A load or a store may name a tile's rows, K groups or columns by the
    tile or by the tile's ``.index``. Lowering reads both as the tile, and
    so does what runs before it. The matchers
    (``block_scaled_provenance.subscript_tile``): the route load and the two
    stores of a row placement, which decide whether a batch is offered, and
    the store of a gated product, which opens the search of its lanes. And
    the seal that carries the proof of the packed operands to the plan
    (``operand_fingerprint``): the rows and the K groups of the left
    operand's load, the K groups and the columns of the weights'. Every
    spelling binds alike: the same candidate status, offer, default and
    starts, and the same generated code, for the tests' config and for the
    first of the starts."""
    with cpu_target():
        if matcher == "row_placement":
            kernel = batched_contraction
            calls = [
                placed_operands("cpu"),
                placed_operands("cpu", "indexed_route"),
                placed_operands("cpu", "indexed_column"),
            ]
        elif matcher == "gated_columns":
            kernel = gated_batched_contraction
            args = list(batched_operands("cpu"))
            args[4] = torch.empty((3, 137, 64), dtype=torch.bfloat16)
            calls = [(*args, "glu8"), (*args, "indexed_glu")]
        else:
            kernel = batched_contraction
            side = matcher.removesuffix("_operand")
            dims = ("row", "group") if side == "lhs" else ("group", "column")
            calls = [
                (*batched_operands("cpu"), form)
                for form in ("plain", *(f"indexed_{side}_{dim}" for dim in dims))
            ]
        facts = []
        for call in calls:
            bound = cpu_bind(kernel, call)
            spec = bound.config_spec
            facts.append(
                (
                    spec.cute_scaled_mma_available,
                    spec.tcgen05.batched_scaled_offered,
                    spec.tcgen05.gated_lane_pairs_available,
                    spec.cute_scaled_owned_rows,
                    spec.default_config(),
                    _block_scaled_starts(bound),
                    bound.to_code(batched_config()),
                    bound.to_code(
                        next(
                            seed
                            for seed in spec.compiler_seed_configs
                            if seed.config.get("cute_scaled_mma") is True
                        )
                    ),
                )
            )
        assert all(fact == facts[0] for fact in facts[1:])
        available, offered, lanes, owned, _, starts, code, start_code = facts[0]
        assert available and offered and starts
        assert (lanes, owned) == (
            matcher == "gated_columns",
            matcher == "row_placement",
        )
        for generated in (code, start_code):
            (plan,) = wrapper_plans(generated)
            assert plan["kind"] == "block_scaled_mma"
            assert ("row_placement_slots" in plan) == (matcher == "row_placement")


@pytest.mark.parametrize("padded", [4, 11, 9, 10])
def test_a_placement_into_padded_storage_is_not_offered(padded: int) -> None:
    """The offer reads no operand's storage, and of the result's only what
    the proof of a row placement reads: its two destinations and its two
    tables have to be contiguous (``match_row_placement``). A placement into
    a view of a padded buffer (arguments 4 and 11), or through a table that
    is one (arguments 9 and 10), is therefore not offered a batch: it is
    bound as before the batched forms, with the 18 unbatched starts and the
    generic default, and a config that names the native contraction is
    declined."""
    args = list(placed_operands("cpu"))
    tensor = args[padded]
    wide = torch.empty(tensor.size(0), tensor.size(1) + 8, dtype=tensor.dtype)
    args[padded] = wide[:, : tensor.size(1)]
    with cpu_target():
        bound = cpu_bind(batched_contraction, tuple(args))
        spec = bound.config_spec
        assert spec.cute_scaled_mma_available
        assert not spec.tcgen05.batched_scaled_offered
        assert len(_block_scaled_starts(bound)) == 18
        default = spec.default_config()
        assert default.config.get("cute_scaled_mma", False) is False
        assert "block_scaled_mma" not in bound.to_code(default)
        with pytest.raises(exc.BackendUnsupported, match="proof declined"):
            bound.to_code(batched_config())


@pytest.mark.parametrize("form", ["plain", "placed", "glu8"])
def test_row_indices_of_64_bits_keep_the_batch_and_decline_a_gate(form: str) -> None:
    """Under 64-bit row indices (``index_dtype=torch.int64``, which Helion
    also picks for an input of more than 2**31 - 1 elements) the batch and
    the row placement keep the compiler seeds they have under 32-bit ones,
    their batched starts among them, and the tests' config renders their
    plan. A gate does not: its columns are matched as the 32-bit
    ``hl.arange`` that the kernel writes under 32-bit indices, and the
    64-bit one is another statement. The gated kernel is then one whose
    store the consumer cannot take: offered a batch, with the three starts
    of a batch and no lane pairs, and the plan declines each of them and
    the tests' config; its default is the generic config, as before the
    batched forms. Both binds name their index type, so the comparison is
    the same under HELION_INDEX_DTYPE."""
    gated = form == "glu8"
    if gated:
        args = list(batched_operands("cpu"))
        args[4] = torch.empty((3, 137, 64), dtype=torch.bfloat16)
        call = (*args, "glu8")
    elif form == "placed":
        call = placed_operands("cpu")
    else:
        call = (*batched_operands("cpu"), "plain")
    with cpu_target():
        narrow = cpu_bind(_NARROW_GATE if gated else _NARROW_BATCH, call)
        bound = cpu_bind(_WIDE_GATE if gated else _WIDE_BATCH, call)
        assert bound.env.index_dtype == torch.int64
        assert narrow.env.index_dtype == torch.int32
        spec = bound.config_spec
        assert spec.cute_scaled_mma_available
        assert spec.tcgen05.batched_scaled_offered
        assert spec.default_config().config.get("cute_scaled_mma", False) is False
        starts = _block_scaled_starts(bound)
        seeds = list(spec.compiler_seed_configs)
        if gated:
            assert narrow.config_spec.tcgen05.gated_lane_pairs_available
            assert not spec.tcgen05.gated_lane_pairs_available
            assert len(_block_scaled_starts(narrow)) == 4 and len(starts) == 3
            declined = [
                seed for seed in seeds if seed.config.get("cute_scaled_mma") is True
            ]
            assert len(declined) == 3
            for config in (batched_config(), *declined):
                with pytest.raises(exc.BackendUnsupported, match="proof declined"):
                    bound.to_code(config)
        else:
            assert seeds == list(narrow.config_spec.compiler_seed_configs)
            assert len(starts) == (5 if form == "placed" else 3)
            (plan,) = wrapper_plans(bound.to_code(batched_config()))
            assert plan["kind"] == "block_scaled_mma"
            assert ("row_placement_slots" in plan) == (form == "placed")


# The columns of test_what_is_admitted_against_what_disqualifies_it. A fact is
# the shared kernel with statements of its source replaced, each as (old
# text, new text, occurrences). Beside it: whether a form that meets the fact
# is still offered a batch, and the limit that the plan names when it
# refuses the tests' config and every start: the limit's whole text, as the
# refusal's one reason.
_FIRST_STATEMENT = "    groups = a.size(2)\n"
_LAST_STATEMENT = '                    hl.device_print("column ", other[n])\n'
_STORES = (
    "hl.store(out, [e, m, n], result,",
    '[e, m.index if form == "indexed_glu" else m, col],',
)
_ROUNDED = "* post[post_e]).to(torch.bfloat16)"


_NO_OFFER = whole_refusal(
    "a contraction under a leading batch index runs on the consumer only "
    "where the kernel has one root grid and no statement with an effect "
    "beside the contraction's result (one store, or the two stores of a row "
    "placement; no other store, atomic, prefetch, print, assertion or impure "
    "inline assembly, in a nested block either)"
)
_OTHER_STORES = whole_refusal(
    "the stores of the kernel's root are not the contraction's result alone: "
    "one store, or the two stores of a proved row placement"
)
_BATCH_INDEX = whole_refusal(
    "the batch index of the store is not the begin of the batch tile: the "
    "consumer stores the product of a batch at that batch"
)
_EPILOGUE = whole_refusal(
    "the stored value (under a gate the plan matched, the value that gate "
    "reads) is not the contraction's result under an epilogue the consumer "
    "runs: (r * row[e, m].unsqueeze(1)) * scalar[e] as written for the result "
    "r, FP32 tensors row and scalar and the product's batch index e and row "
    "index m; then any conversions to FP16, BF16 or FP32, and in front of a "
    "gate exactly one, to BF16"
)
_GATE_ROUNDING = whole_refusal(
    "a gate reads the contraction's result under its epilogue rounded exactly "
    "once, to BF16: no second conversion in front of the gate"
)
_KERNEL_TENSORS = whole_refusal(
    "a tensor the plan reads or writes could not be traced to an argument of "
    "the kernel (the tensor passed in, not a view the kernel takes of it), or "
    "proved to be fresh storage from a factory the kernel calls (torch.empty, "
    "zeros, ones or full, their _like forms, torch.empty_strided, "
    "torch.constant_pad_nd, or Tensor.new_empty, new_zeros, new_ones or "
    "new_full; a host statement, call or write that is not known to leave "
    "tensor storage alone voids that proof for every tensor)"
)
_ROW_BOUND = whole_refusal(
    "the store mask is not a row bound the consumer reads (tile rows below an "
    "int32 or int64 limit, or below the difference of two, loaded from a "
    "one-dimensional tensor)"
)
_LAYOUT = whole_refusal(
    "a batched contraction needs contiguous storage per batch: operand planes "
    "of rows by K/2 packed bytes, block-scale planes in the 128-row swizzle "
    "(padded to whole 128-row by 64-element atoms), a (batches, M) row "
    "multiplier, a (batches,) batch multiplier and a dense output"
)
_GATE_ARITHMETIC = whole_refusal(
    "a gated epilogue requires fast_math=False and a BF16 output. "
    "A computed sigmoid gate also requires cute_exact_division=True"
)


def _beside(statement: str) -> list[tuple[str, str, int]]:
    """``statement`` as the last one of the grid's body, behind every form's
    stores."""
    return [(_LAST_STATEMENT, f"{_LAST_STATEMENT}        {statement}\n", 1)]


def _stored_at(batch: str) -> list[tuple[str, str, int]]:
    """The product's store, plain and gated, at ``batch``."""
    return [(store, store.replace("[e,", f"[{batch},"), 1) for store in _STORES]


def _changed_kernels(path: Path, changes: list[tuple[str, str, int]]) -> ModuleType:
    """The shared kernels with statements of their source replaced, each as
    (old text, new text, occurrences), imported from ``path``."""
    source = inspect.getsource(cute_batched_block_scaled)
    for old, new, occurrences in changes:
        assert source.count(old) == occurrences, old
        source = source.replace(old, new)
    path.write_text(source)
    return import_path(path)


_FACTS: dict[str, tuple[list[tuple[str, str, int]], bool, str]] = {
    # A statement of the kernel's own behind the product's stores.
    "print_beside": (_beside('hl.device_print("batch ", post[e])'), False, _NO_OFFER),
    "atomic_beside": (_beside("hl.atomic_add(post, [e], 1.0)"), False, _NO_OFFER),
    "store_beside": (_beside("post[e] = 1.0"), False, _OTHER_STORES),
    # The product stored at another batch than its operands'; at the batch
    # tile's id and at its end less one, which the proof does not take for
    # the tile's begin.
    "store_reversed": (_stored_at("a.size(0) - 1 - e"), True, _BATCH_INDEX),
    "store_id": (_stored_at("expert.id"), True, _BATCH_INDEX),
    "store_end": (_stored_at("expert.end - 1"), True, _BATCH_INDEX),
    # One row more than the row bound.
    "bound_inclusive": (
        [("(m.index < span)[:, None]", "(m.index <= span)[:, None]", 3)],
        True,
        _ROW_BOUND,
    ),
    # The row multiplier, and a placement's route, of the next batch.
    "other_row": ([("row[e, m]", "row[(e + 1) % a.size(0), m]", 1)], True, _EPILOGUE),
    "other_route": (
        [("else routes[e, m]\n", "else routes[(e + 1) % a.size(0), m]\n", 1)],
        False,
        _OTHER_STORES,
    ),
    # The destination as a view that the kernel makes.
    "view": (
        [(_FIRST_STATEMENT, f"{_FIRST_STATEMENT}    out = out[:]\n", 1)],
        True,
        _KERNEL_TENSORS,
    ),
    # The product rounded to FP16 and then to BF16. A batch and a placement
    # store that; a gate reads its panels rounded once.
    "rounded_twice": (
        [(_ROUNDED, "* post[post_e]).to(torch.float16).to(torch.bfloat16)", 1)],
        True,
        _GATE_ROUNDING,
    ),
}
_STORED_AT = ("store_reversed", "store_id", "store_end")
# A placement's stores name slots through its route, not a batch; only a gate
# counts the roundings in front of it.
_MEETS = {
    "batch": [fact for fact in _FACTS if fact not in ("other_route", "rounded_twice")],
    "placement": [
        fact for fact in _FACTS if fact not in (*_STORED_AT, "rounded_twice")
    ],
    "gate": [fact for fact in _FACTS if fact != "other_route"],
}
# The other columns: an argument of the shared kernel in other storage
# (``_in_other_storage``), with words of the limit the plan names. The offer
# reads no operand's storage, so each of these is offered; of a placement's
# destination it reads what test_a_placement_into_padded_storage_is_not_offered
# holds.
_STORAGE = {
    **{("wider", index): _LAYOUT for index in range(7)},
    ("wider", 7): _ROW_BOUND,
    ("natural", 1): _LAYOUT,
}


def _in_other_storage(args: list[object], how: str, index: int) -> None:
    """Argument ``index`` of the shared kernel in storage the consumer does
    not read. "wider": a view of a wider buffer in the orientation the
    argument has, a tensor of two or more dimensions with eight more
    elements behind the innermost dimension of its storage, a
    one-dimensional one as every second element. "natural": contiguous in
    the order of its dimensions, which for the right operand is another
    orientation."""
    tensor = args[index]
    assert isinstance(tensor, torch.Tensor)
    if how == "natural":
        assert not tensor.is_contiguous()
        args[index] = torch.empty(tensor.shape, dtype=tensor.dtype)
    elif tensor.ndim == 1:
        args[index] = torch.empty(2 * tensor.size(0), dtype=tensor.dtype)[::2]
    else:
        # The right operand is stored (batch, column, K group, byte) and
        # read (batch, K group, byte, column).
        weights = index == 1
        stored = tensor.permute(0, 3, 1, 2) if weights else tensor
        assert stored.is_contiguous()
        wide = torch.empty(*stored.shape[:-1], stored.size(-1) + 8, dtype=stored.dtype)
        view = wide[..., : stored.size(-1)]
        args[index] = view.permute(0, 2, 3, 1) if weights else view


# Slow: 52 binds of the reference program, one a cell.
@pytest.mark.slow
@pytest.mark.parametrize("row", ["batch", "placement", "gate"])
def test_what_is_admitted_against_what_disqualifies_it(
    row: str, tmp_path: Path
) -> None:
    """The table of what this lowering admits against what disqualifies it.
    The rows are its three forms: a batch, a row placement, a gate. The
    columns are facts that the batched consumer does not reproduce: one
    changed statement of the shared kernel (``_FACTS``) or one argument in
    other storage (``_STORAGE``). A cell has one of two answers, and in both
    the plan declines every block-scaled start of the binding and the tests'
    config, which names the native contraction, with the limit it names:
    the text beside the fact, whole and as the refusal's one reason. What
    is admitted has tests of its own, named below.

    Not offered: a statement of the kernel's own behind the product's stores
    (a print, an atomic, a store), and a placement by the route of another
    batch. The binding is the one before the batched forms: the generic
    default, the 18 starts of the unbatched contraction (the consumer runs
    none of them) and no batched grid. The refusal names the rule of the
    offer for a print and an atomic; a second store and another batch's
    route stop the plan before that rule, at its count of the kernel's
    stores.

    Offered by the exposure and declined by the plan: the product stored at
    another batch, at the batch tile's id or at its end less one; a row
    bound that keeps one row more; the row multiplier of another batch; a
    destination that is a view the kernel makes; a gate over the product
    rounded twice; and each argument in
    storage that is not the contiguous planes the consumer reads (a packed
    operand, its scales, the destination, the row multiplier and the batch
    multiplier by the layout's name, the row bound by its own), the right
    operand in another orientation among them. The offer reads the kernel
    for an effect beside the product and, of a placement, its result; it
    reads no operand's storage and not what a store or a mask computes.
    Those are judged by the plan's proof, which names what it lacks. Such a
    binding keeps the generic default. The form's starts are among its
    seeds (three of a batch, five of a placement, four of a gate, and three
    of a gate whose destination is not dense, where its lane pairs are not
    offered), and a search finds each of them refused at ``to_code``.

    Other tests hold the other columns:
    - a statement beside the product in the kernel's own forms, one under a
      condition among them, and the generic code of such a kernel:
      test_a_batch_is_offered_only_where_nothing_else_has_an_effect;
    - the operands of another batch, of a tile's end or id:
      test_real_batch_axis_or_decline;
    - the gate's arithmetic and constants: test_gated_column_proof,
      test_batched_paired_clamp,
      test_a_clamp_limit_is_taken_in_fp32_or_declined;
    - a placement's tables, tags and storage:
      test_cute_block_scaled_row_placement.py,
      test_a_placement_into_padded_storage_is_not_offered;
    - batches that are not adjacent planes, a narrower row bound:
      test_batched_decline_names_what_the_plan_lacks;
    - operands that alias the destination or are under-aligned at a launch:
      test_matching_launch_guard_rejects_changed_storage,
      test_cute_block_scaled_direct_layout.py;
    - a destination the kernel makes otherwise (a factory's storage, a copy,
      a factory beside a host call the proof does not know):
      test_a_destination_the_kernel_makes_is_proved_fresh_or_declined;
    - a tile named by its ``.index``:
      test_a_row_named_by_its_index_binds_as_the_tile;
    - 64-bit row indices:
      test_row_indices_of_64_bits_keep_the_batch_and_decline_a_gate;
    - Inductor's render of a graph:
      test_dynamic_inductor_render_of_a_batch_runs_the_generic_contraction,
      test_batched_native_seeds_decline_an_outer_trace_binding."""
    cells: list[tuple[str | tuple[str, int], bool, str]] = [
        (fact, *_FACTS[fact][1:]) for fact in _MEETS[row]
    ]
    cells += [
        (storage, True, refusal)
        for storage, refusal in _STORAGE.items()
        if (row, storage) != ("placement", ("wider", 4))
    ]
    with cpu_target():
        for fact, offered, refusal in cells:
            if row == "placement":
                args = list(placed_operands("cpu"))
            else:
                args = [*batched_operands("cpu"), "glu8" if row == "gate" else "plain"]
            if row == "gate":
                args[4] = torch.empty((3, 137, 64), dtype=torch.bfloat16)
            kernels = cute_batched_block_scaled
            if isinstance(fact, tuple):
                _in_other_storage(args, *fact)
            else:
                kernels = _changed_kernels(
                    tmp_path / f"batched_contraction_{row}_{fact}.py", _FACTS[fact][0]
                )
            bound = cpu_bind(
                kernels.gated_batched_contraction
                if row == "gate"
                else kernels.batched_contraction,
                tuple(args),
            )
            spec = bound.config_spec
            assert spec.cute_scaled_mma_available, fact
            default = spec.default_config()
            assert default.config.get("cute_scaled_mma", False) is False, fact
            assert spec.tcgen05.batched_scaled_offered is offered, fact
            starts = [
                seed
                for seed in spec.compiler_seed_configs
                if seed.config.get("cute_scaled_mma") is True
            ]
            if offered:
                own = {"batch": 3, "placement": 5, "gate": 4}[row]
                dense = (row, fact) != ("gate", ("wider", 4))
                assert len(starts) == (own if dense else 3), fact
            else:
                assert len(starts) == 18, fact
                assert batched_block_scaled_grid(spec) == 0, fact
            # A changed statement is declined before the plan reads a tile or
            # a schedule (the offer's rule, or a limit of the proof), and so
            # is an argument in other storage at the plan's layout and
            # row-bound checks: one start stands for the others. Only the
            # packed weights (``b``) in their natural dimension order pass
            # those checks and are judged with the tile of each start.
            rendered = starts if fact == ("natural", 1) else starts[:1]
            for config in (batched_config(), *rendered):
                with pytest.raises(exc.BackendUnsupported, match=refusal):
                    bound.to_code(config)


# A destination the kernel makes: the statement in front of the grid, and
# whether the plan takes its storage.
_MADE = {
    # Storage of a factory, in a host body the proof reads whole.
    "factory": ("out = torch.empty_like(out)", True),
    # A copy is storage of the kernel's own too, of no factory.
    "copy": ("out = out.clone()", False),
    # The factory's storage beside a host call the proof does not know.
    "factory_beside_a_call": (
        "spare = post.clone()\n    out = torch.empty_like(out)",
        False,
    ),
}


@pytest.mark.parametrize("case", list(_MADE))
def test_a_destination_the_kernel_makes_is_proved_fresh_or_declined(
    case: str, tmp_path: Path
) -> None:
    """The plan reads a tensor that it traces to an argument of the kernel,
    or whose storage it proves fresh: a factory's, in a host body where
    every other statement is known to leave tensor storage alone. The limit
    it names otherwise says that, and not what the kernel does: a copy the
    kernel allocates is declined like a view of an argument, and so is a
    factory's storage once one host call is unknown, which voids the proof
    for every tensor of the kernel."""
    made, planned = _MADE[case]
    # One module name a case: ``import_path`` keeps a module by its file name.
    kernels = _changed_kernels(
        tmp_path / f"batched_contraction_{case}.py",
        [(_FIRST_STATEMENT, f"{_FIRST_STATEMENT}    {made}\n", 1)],
    )
    with cpu_target():
        bound = cpu_bind(
            kernels.batched_contraction, (*batched_operands("cpu"), "plain")
        )
        assert bound.config_spec.tcgen05.batched_scaled_offered
        if planned:
            (plan,) = wrapper_plans(bound.to_code(batched_config()))
            assert plan["kind"] == "block_scaled_mma"
        else:
            with pytest.raises(exc.BackendUnsupported, match=_KERNEL_TENSORS):
                bound.to_code(batched_config())


def test_a_random_value_in_the_product_is_no_statement_beside_it() -> None:
    """The random ops are Philox arithmetic by the time a batch is offered:
    a random value added to the stored product is part of that store's
    value, not a statement with an effect beside it, and the kernel is
    offered a batch like the plain one, with its three batched starts (an
    unbatched kernel has 18). The plan then declines the sum, as it declines
    any epilogue it does not own: the starts do not compile, and the default
    is the generic kernel."""
    with cpu_target():
        noisy = cpu_bind(batched_contraction, (*batched_operands("cpu"), "noisy"))
        spec = noisy.config_spec
        assert spec.tcgen05.batched_scaled_offered
        assert batched_block_scaled_grid(spec) == 128
        assert len(_block_scaled_starts(noisy)) == 3
        default = spec.default_config()
        assert default.config.get("cute_scaled_mma", False) is False
        assert "block_scaled_mma" not in noisy.to_code(default)
        with pytest.raises(exc.BackendUnsupported, match="proof declined"):
            noisy.to_code(batched_config())


def test_active_scale_team_follows_the_actual_direct_tiles() -> None:
    base = batched_config().config
    with cpu_target():
        args = batched_operands("cpu")
        bound = cpu_bind(batched_contraction, (*args, "plain"))
        for bk, threads in ((64, 64), (128, 128)):
            full = base | {"cute_scaled_tile_k": bk}
            (control,) = wrapper_plans(bound.to_code(helion.Config.from_dict(full)))
            (active,) = wrapper_plans(
                bound.to_code(
                    helion.Config.from_dict(
                        full | {"cute_scaled_prepare": "fused_active"}
                    )
                )
            )
            assert active == control | {"scale_fold_threads": threads}
            # Construct the actual normal entry used by the launcher: checking
            # only the plan would miss dropping this argument at the boundary.
            for plan, expected in ((control, 448), (active, 192 + threads)):
                entry = inspect.unwrap(make_block_scaled_entry(plan))
                consumer = entry.__globals__["_consumer"]
                assert consumer.threads == expected
            schema = _batched_schema(control, args)
            for p in (control, active):
                emit_block_scaled(
                    HostWrapperContext([], [], p, None, schema, None, None), p
                )
            for changes in (
                {"scale_fold_threads": threads // 2},
                {"prepare": "tiled"},
                {"format": "mxfp8"},
            ):
                p = active | changes
                with pytest.raises(exc.BackendUnsupported, match="scale team"):
                    emit_block_scaled(
                        HostWrapperContext([], [], p, None, schema, None, None), p
                    )


def test_matching_launch_guard_rejects_changed_storage() -> None:
    args = batched_operands("cpu")
    # Use the actual rendered plan and argument ordinals, including args
    # which lower out of source order. Block-scaled plans use normal marshalling.
    plan = _batch_plan()
    launch = [None] * (max(plan[k + "_idx"] for k in _ROLES) + 1)
    for role, tensor in zip(_ROLES, args, strict=True):
        launch[plan[role + "_idx"]] = tensor
    guard = mma_dag_alias_guard(
        SimpleNamespace(_helion_cute_wrapper_plans=[plan]), tuple(launch)
    )
    assert guard is not None
    guard.check(tuple(launch))
    for role in ("row_multiplier", "post_multiplier", "row_prefix"):
        idx = plan[role + "_idx"]
        right = launch[idx]
        alias = args[4].flatten().view(right.dtype)[: right.numel()].view_as(right)
        changed = list(launch)
        changed[idx] = alias
        with pytest.raises(exc.BackendUnsupported, match="overlap|alias"):
            guard.check(tuple(changed))
    guard.check(tuple(launch))

    # A read overlapping the caller's output must still be refused even if
    # that read would be replaced by an aligned staging allocation.
    kernel = SimpleNamespace(_helion_cute_wrapper_plans=[plan])
    shifted = (
        args[4]
        .flatten()
        .view(torch.uint8)[1 : 1 + args[0].numel()]
        .view_as(args[0].view(torch.uint8))
        .view(args[0].dtype)
    )
    changed = list(launch)
    changed[plan["lhs_idx"]] = shifted
    assert shifted.data_ptr() % 16 == 1
    with pytest.raises(exc.BackendUnsupported, match="overlap|alias"):
        _cute_stage_under_aligned_operands(kernel, tuple(changed))
    # A single-member program also specializes to disjoint row/post/bounds;
    # the same staging boundary must protect its original allocation.
    single = dict(plan)
    single.pop("block_scaled_batch_size")
    single_kernel = SimpleNamespace(_helion_cute_wrapper_plans=[single])
    with pytest.raises(exc.BackendUnsupported, match="overlap|alias"):
        _cute_stage_under_aligned_operands(single_kernel, tuple(changed))


@pytest.mark.parametrize(
    ("opts", "limit"),
    [
        ({"cute_pdl": True, "cute_scaled_cluster_m": 2}, "one CTA per tile"),
        # 137 rows are not complete 256-row pairs.
        ({"cute_scaled_cluster_m": 2}, "two CTAs per tile"),
    ],
)
def test_batched_schedule_requires_its_admitted_geometry(opts, limit: str) -> None:
    with cpu_target():
        bound = cpu_bind(batched_contraction, (*batched_operands("cpu"), "plain"))
        config = Config.from_dict({**batched_config(), **opts})
        with pytest.raises(
            exc.BackendUnsupported,
            match=f"block-scaled contraction proof declined: .*{limit}",
        ):
            bound.to_code(config)


def _decline(bound, changes: dict[str, object]) -> str:
    """The error of a native request the planner declines."""
    with pytest.raises(exc.BackendUnsupported) as failure:
        bound.to_code(Config.from_dict(batched_config().config | changes))
    message = str(failure.value)
    assert "native block-scaled contraction proof declined: " in message
    return message


@pytest.mark.parametrize("placed", [False, True])
def test_batched_pdl_survives_search_and_respects_an_opt_out(placed: bool) -> None:
    """Dense and placed NVFP4 schedules have separate search repairs."""
    args = placed_operands("cpu") if placed else (*batched_operands("cpu"), "plain")
    requested = Config.from_dict(
        batched_config().config
        | {"cute_pdl": True, "cute_scaled_accumulator_stages": 2}
    )
    with cpu_target():
        bound = cpu_bind(batched_contraction, args)
        spec = bound.config_spec
        active = spec.create_config_generation().transfer_seed(requested)
        disabled = spec.create_config_generation(
            overrides={"cute_pdl": False}
        ).transfer_seed(requested)
        assert active is not None and disabled is not None
        source = bound.to_code(active[1])
        (plan,) = wrapper_plans(source)
        (plain,) = wrapper_plans(bound.to_code(disabled[1]))
    assert plan["pdl"] is True and plan["accumulator_stages"] == 2
    assert plain == plan | {"pdl": False}
    assert "griddepcontrol" not in source and "_helion_cute_use_pdl" not in source


def test_batched_decline_names_what_the_plan_lacks() -> None:
    """A batched plan that declines on a limit of the lowering says which:
    all the config and the extents lack of the batched consumer's own
    conditions, or else the one limit of the pair, the depth or the layout."""
    preparation = "cute_scaled_prepare must be 'fused' or 'fused_active'"
    persistent = "needs a persistent schedule"
    pdl = "one CTA per tile to launch under cute_pdl"
    tiles = "needs complete tiles"
    with cpu_target():
        args = batched_operands("cpu")
        ragged = cpu_bind(batched_contraction, (*args, "plain"))
        assert preparation in _decline(ragged, {"cute_scaled_prepare": "tiled"})
        assert persistent in _decline(ragged, {"cute_scaled_persistent": False})
        every = _decline(
            ragged,
            {
                "cute_scaled_prepare": "linear",
                "cute_scaled_persistent": False,
                "cute_pdl": True,
                "cute_scaled_cluster_m": 2,
            },
        )
        assert preparation in every and persistent in every and pdl in every
        assert tiles not in every and "two CTAs" not in every
        # Three limits, joined by a separator that no limit contains.
        assert every.splitlines()[0].count("; ") == 2
        # The rejection of the config states its whole rule too: a config
        # that has the persistent direct product is told about PDL.
        with pytest.raises(
            exc.InvalidConfig,
            match="two accumulator stages require .* cute_pdl only on one CTA",
        ):
            ragged.to_code(
                Config.from_dict(
                    batched_config().config
                    | {
                        "cute_scaled_accumulator_stages": 2,
                        "cute_scaled_cluster_m": 2,
                        "cute_pdl": True,
                    }
                )
            )
        # Complete pairs lack nothing but what the config changes.
        whole = cpu_bind(
            batched_contraction,
            (*batched_operands("cpu", m=512, columns=256, groups=32), "plain"),
        )
        pair = {"cute_scaled_cluster_m": 2, "cute_scaled_tile_k": 256}
        (plan,) = wrapper_plans(
            whole.to_code(Config.from_dict(batched_config().config | pair))
        )
        assert (plan["cluster_m"], plan["bk"]) == (2, 256)
        for changes in (
            {"cute_scaled_tile_k": 64},
            {"cute_scaled_prepare": "fused_active"},
        ):
            assert "two CTAs per tile" in _decline(whole, pair | changes)
        # With six stages too, the error names what is lacking and not the
        # tile the config already has.
        for changes, limit in (
            ({"cute_pdl": True}, pdl),
            ({"cute_scaled_persistent": False}, persistent),
        ):
            message = _decline(whole, pair | {"cute_scaled_stages": 6} | changes)
            assert limit in message and "six stages" not in message
        assert "exceed shared memory" in _decline(
            whole,
            {
                "cute_scaled_tile_n": 256,
                "cute_scaled_tile_k": 256,
                "cute_scaled_stages": 5,
            },
        )
        # N = 192 is whole 64-column tiles, but not whole 128-column atoms.
        tail = cpu_bind(
            batched_contraction, (*batched_operands("cpu", columns=192), "plain")
        )
        assert tiles in _decline(tail, {"cute_scaled_tile_n": 64})
        # The bound is read as int32 or int64.
        narrow = list(args)
        narrow[7] = torch.empty(4, dtype=torch.int16)
        assert "the store mask is not a row bound" in _decline(
            cpu_bind(batched_contraction, (*narrow, "plain")), {}
        )
        # A packed operand whose batches are not adjacent planes. The offer
        # does not read the binding's storage: the kernel is offered a batch
        # with its three starts, and the plan declines by the layout's name.
        gapped = list(args)
        gapped[0] = torch.empty(3, 138, 8, 8, dtype=torch.uint8).view(
            torch.float4_e2m1fn_x2
        )[:, :137]
        padded = cpu_bind(batched_contraction, (*gapped, "plain"))
        assert padded.config_spec.tcgen05.batched_scaled_offered
        assert len(_block_scaled_starts(padded)) == 3
        layout = _decline(padded, {})
        assert "needs contiguous storage per batch" in layout
        assert "; " not in layout.splitlines()[0]


def test_generic_batch_ignores_the_native_ring_depth() -> None:
    # An older saved config can carry a nine-stage ring. The generic path
    # allocates no native shared storage, even when those stages would overflow.
    config = batched_config().config | {
        "cute_scaled_mma": False,
        "cute_scaled_cluster_m": 2,
        "cute_scaled_tile_n": 64,
        "cute_scaled_tile_k": 256,
        "cute_scaled_stages": 9,
        "cute_scaled_epilogue_n": 32,
    }
    with cpu_target():
        args = batched_operands("cpu", m=256, columns=256, groups=16)
        bound = cpu_bind(batched_contraction, (*args, "plain"))
        source = bound.to_code(Config.from_dict(config))
        repaired = dict(config)
        bound.config_spec.normalize(repaired, _fix_invalid=True)
        assert repaired["cute_scaled_stages"] == 9
        assert source == bound.to_code(
            Config.from_dict(config | {"cute_scaled_stages": 4})
        )


def test_search_repairs_a_dense_batch_to_what_its_plan_needs() -> None:
    """A search proposal for a dense batch is rewritten to the conditions no
    batched plan does without, and keeps the rest of what it proposed.
    Explicit requests, generic candidates and working configs stay as they are."""
    base = batched_config().config
    with cpu_target():
        bound = cpu_bind(
            batched_contraction,
            (*batched_operands("cpu", m=512, columns=256, groups=32), "plain"),
        )
        spec = bound.config_spec
        assert not spec.cute_scaled_owned_rows

        def repaired(changes: dict[str, object]) -> dict[str, object]:
            config = base | changes
            spec.normalize(config, _fix_invalid=True)
            return config

        broken = {
            "cute_scaled_prepare": "linear",
            "cute_scaled_persistent": False,
            "cute_pdl": True,
            "cute_scaled_cluster_m": 2,
            "cute_scaled_tile_k": 256,
            "cute_scaled_accumulator_stages": 2,
        }
        with pytest.raises(exc.InvalidConfig, match="accumulator"):
            bound.to_code(Config.from_dict(base | broken))
        fixed = repaired(broken)
        assert {key: fixed[key] for key in broken} == broken | {
            "cute_scaled_prepare": "fused",
            "cute_scaled_persistent": True,
            "cute_pdl": False,
        }
        (plan,) = wrapper_plans(bound.to_code(Config.from_dict(fixed)))
        assert (plan["cluster_m"], plan["bk"], plan["accumulator_stages"]) == (
            2,
            256,
            2,
        )
        # Two CTAs need tiles of 128 or 256 columns and K elements and the
        # full scale team: elsewhere the proposal keeps its tile and its team.
        for changes in (
            {"cute_scaled_tile_k": 64},
            {"cute_scaled_tile_n": 64},
            {"cute_scaled_prepare": "fused_active"},
        ):
            fixed = repaired({"cute_scaled_cluster_m": 2, "cute_pdl": True} | changes)
            assert fixed["cute_scaled_cluster_m"] == 1
            assert fixed["cute_pdl"] is True
            assert all(fixed[key] == value for key, value in changes.items())
        # A ring shared memory cannot hold loses depth, on the proposed tile.
        deep = {
            "cute_scaled_tile_n": 256,
            "cute_scaled_tile_k": 256,
            "cute_scaled_stages": 5,
        }
        fixed = repaired(deep)
        assert {key: fixed[key] for key in deep} == deep | {"cute_scaled_stages": 3}
        (plan,) = wrapper_plans(bound.to_code(Config.from_dict(fixed)))
        assert (plan["bn"], plan["bk"], plan["stages"]) == (256, 256, 3)
        # Explicit requests and generic candidates are never rewritten.
        unfit = {
            "cute_scaled_prepare": "linear",
            "cute_scaled_persistent": False,
            "cute_scaled_cluster_m": 2,
            "cute_scaled_tile_k": 64,
            "cute_pdl": True,
        }
        explicit = base | unfit
        spec.normalize(explicit)
        generic = repaired(unfit | {"cute_scaled_mma": False})
        assert all(explicit[key] == generic[key] == unfit[key] for key in unfit)
        # A seed that asks for the native plan gets it: none is rewritten.
        native = [
            seed
            for seed in spec.compiler_seed_configs
            if seed.config.get("cute_scaled_mma") is True
        ]
        assert native
        for seed in native:
            strict, search = dict(seed.config), dict(seed.config)
            spec.normalize(strict)
            spec.normalize(search, _fix_invalid=True)
            assert search == strict


@pytest.mark.parametrize(("e", "m"), [(1, 137), (3, 1)])
def test_batched_declines_rank_collapsing_singletons(e: int, m: int) -> None:
    args = batched_operands("cpu", e=e, m=m)
    with cpu_target():
        bound = cpu_bind(batched_contraction, (*args, "plain"))
        with pytest.raises(
            exc.BackendUnsupported,
            match="proof declined: a batched contraction needs 2 to 65535 batches",
        ):
            bound.to_code(
                Config.from_dict({**batched_config(), "num_threads": [1, 32, 1]})
            )


@pytest.mark.parametrize(("batches", "rows"), [(1, 137), (3, 1)])
def test_singleton_batch_has_no_native_seeds(batches: int, rows: int) -> None:
    bound = cpu_bind(
        _DYNAMIC_BATCH, (*batched_operands("cpu", e=batches, m=rows), "plain")
    )
    with cpu_target(), bound.env:
        assert not CuteBlockScaledMmaHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )


def test_a_batch_launches_inside_an_sm_reservation() -> None:
    """``persistent_reserved_sms`` leaves the whole launch of a batch a
    budget: a wave per product divides it as "shared" does, a budget without
    a worker for every product is pooled or declined, and every start is a
    launch inside it."""
    kernel = helion.kernel(
        batched_contraction.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        persistent_reserved_sms=146,
    )
    key = "cute_scaled_persistent"
    base = batched_config().config

    def grid(bound, config: Config) -> tuple[int, int]:
        (plan,) = wrapper_plans(bound.to_code(config))
        consumer = inspect.unwrap(make_block_scaled_entry(plan)).__globals__[
            "_consumer"
        ]
        return consumer.clusters * consumer.cluster_m, consumer.grid_batches

    def starts(bound) -> list[Config]:
        return CuteBlockScaledMmaHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )

    with cpu_target():
        # Three products of two tiles each.
        bound = cpu_bind(kernel, (*batched_operands("cpu"), "plain"))
        # cpu_target models get_num_sm. This is the already-adjusted budget:
        # two SMs have no worker for every product, so only a pool fits.
        bound.config_spec.num_sm = 2
        menu = starts(bound)
        assert menu and all(c.config[key] == "pooled" for c in menu)
        for seed in menu:
            workers, rows = grid(bound, seed)
            assert workers * rows <= 2
        for schedule in (True, "shared"):
            with pytest.raises(
                exc.BackendUnsupported,
                match="proof declined: cute_scaled_persistent 'shared' splits "
                "the SM budget between the batches, and so does True",
            ):
                bound.to_code(Config.from_dict(base | {key: schedule}))
        # Four SMs give every product one worker. A wave per product is then
        # the shared launch of three CTAs, not two for each product.
        bound.config_spec.num_sm = 4
        assert grid(bound, Config.from_dict(base | {key: True})) == (1, 3)
        assert grid(bound, Config.from_dict(base | {key: "shared"})) == (1, 3)
        assert grid(bound, Config.from_dict(base | {key: "pooled"})) == (4, 1)
        menu = starts(bound)
        assert {c.config[key] for c in menu} >= {True, "shared", "pooled"}
        for seed in menu:
            workers, rows = grid(bound, seed)
            assert workers * rows <= 4
        # Without a reservation a wave per product keeps the whole budget.
        free = cpu_bind(batched_contraction, (*batched_operands("cpu"), "plain"))
        free.config_spec.num_sm = 4
        assert grid(free, Config.from_dict(base | {key: True})) == (2, 3)


def test_wide_scale_reuse_seed_requires_complete_panels_and_workers() -> None:
    def starts(m: int, grain: int, workers: int):
        args = list(batched_operands("cpu", m=m, columns=512, groups=96))
        args[4] = torch.empty((3, m, 256), dtype=torch.bfloat16)
        bound = cpu_bind(gated_batched_contraction, (*args, f"glu{grain}"))
        bound.config_spec.num_sm = workers
        menu = earlier_starts(
            CuteBlockScaledMmaHeuristic.get_seed_configs(
                bound.env, bound.host_function.device_ir
            )
        )
        return bound, [s for s in menu if s.config.get("cute_scaled_reuse_row_scale")]

    with cpu_target():
        # Every gate group pairs lanes: the seed does not depend on it.
        for grain in (8, 4):
            bound, (seed,) = starts(512, grain, 16)
            generation = bound.config_spec.create_config_generation()
            (plan,) = wrapper_plans(
                bound.to_code(generation.unflatten(generation.flatten(seed)))
            )
            assert plan["cluster_m"] == 2 and plan["bn"] == plan["bk"] == 256
            assert plan["gated_columns"] == grain
            assert plan["gated_lane_pairs"] and plan["reuse_row_scale"]
        assert not starts(384, 8, 16)[1]
        assert not starts(512, 8, 4)[1]


def test_gated_accumulator_start_follows_all_legacy_compiler_seeds() -> None:
    # A small population ends inside the old collective starts. Larger
    # populations can reach the new carrier after that entire prefix.
    with cpu_target():
        args = list(batched_operands("cpu", m=2048, columns=1024, groups=96))
        args[4] = torch.empty((3, 2048, 512), dtype=torch.bfloat16)
        bound = cpu_bind(gated_batched_contraction, (*args, "glu8"))
        spec = bound.config_spec
        generation = spec.create_config_generation()
        # cpu_bind uses _bind_isolated. Build the entire previous list
        # independently so losing any old seed (not just reordering it) fails.
        with patch.object(
            CuteBlockScaledMmaHeuristic, "gated_accumulator_seed", return_value=None
        ):
            previous = cpu_bind(gated_batched_contraction, (*args, "glu8"))
        assert previous is not bound
        old = previous.config_spec.compiler_seed_configs
        candidate = spec.compiler_seed_configs[-1]
        assert spec.compiler_seed_configs == [*old, candidate]
        base = candidate.config.copy()
        assert base.pop("cute_scaled_gated_lane_pairs") is True
        assert base.pop("cute_scaled_reuse_row_scale") is True
        assert Config.from_dict(base) in old
        assert candidate.config["cute_scaled_accumulator_stages"] == 2
        assert any(seed.config.get("cute_collective_static_layouts") for seed in old)

        legacy = previous.config_spec.create_config_generation()
        old_seed_prefix = [legacy.default_flat()]
        old_seed_prefix.extend(
            flat
            for flat, _ in legacy.seed_flat_config_pairs()
            if flat != old_seed_prefix[0]
        )
        for budget in (34, 80, 100):
            population = generation.random_population_flat(budget)
            n = min(budget, len(old_seed_prefix))
            assert population[:n] == old_seed_prefix[:n]
            if budget > n:
                assert population[n] == generation.flatten(candidate)
        (plan,) = wrapper_plans(bound.to_code(candidate))
        (original,) = wrapper_plans(bound.to_code(Config.from_dict(base)))
        assert plan == original | {"gated_lane_pairs": True, "reuse_row_scale": True}
        assert (original["bn"], original["bk"], original["cluster_m"]) == (128, 256, 2)
        assert original["accumulator_stages"] == 2

        # The presence of a two-CTA carrier alone is insufficient.
        plain = cpu_bind(
            batched_contraction,
            (*batched_operands("cpu", m=2048, columns=1024, groups=96), "plain"),
        )
        assert any(
            s.config.get("cute_scaled_accumulator_stages") == 2
            for s in plain.config_spec.compiler_seed_configs
        )
        assert (
            CuteBlockScaledMmaHeuristic.gated_accumulator_seed(
                plain.env,
                plain.host_function.device_ir,
                plain.config_spec.compiler_seed_configs,
            )
            is None
        )


def test_gated_accumulator_seed_requires_dense_bound_destination() -> None:
    with cpu_target():
        args = list(batched_operands("cpu", m=2048, columns=1024, groups=96))
        args[4] = torch.empty((3, 2048, 1024), dtype=torch.bfloat16)[..., ::2]
        bound = cpu_bind(gated_batched_contraction, (*args, "glu8"))
        assert bound.config_spec.tcgen05.gated_lane_pairs_available
        with patch.object(
            CuteBlockScaledMmaHeuristic, "gated_accumulator_seed", return_value=None
        ):
            previous = cpu_bind(gated_batched_contraction, (*args, "glu8"))
        assert previous is not bound
        starts = bound.config_spec.compiler_seed_configs
        assert starts == previous.config_spec.compiler_seed_configs
        # The old two-slot seed is retained, but forcing its paired variant
        # would be rejected by the real codegen path for this strided view.
        carrier = next(
            s for s in starts if s.config.get("cute_scaled_accumulator_stages") == 2
        )
        paired = Config.from_dict(
            carrier.config
            | {
                "cute_scaled_gated_lane_pairs": True,
                "cute_scaled_reuse_row_scale": True,
            }
        )
        assert paired not in starts
        with pytest.raises(
            exc.BackendUnsupported,
            match="proof declined: a batched contraction needs contiguous storage",
        ):
            bound.to_code(paired)


def test_two_cta_direct_plan_requires_complete_physical_tiles() -> None:
    cfg = Config.from_dict(
        {
            **batched_config().config,
            "cute_scaled_cluster_m": 2,
            "cute_scaled_tile_k": 256,
            "cute_scaled_stages": 6,
        }
    )
    with cpu_target():
        args = (*batched_operands("cpu", m=512, columns=256, groups=32), "plain")
        (plan,) = wrapper_plans(cpu_bind(batched_contraction, args).to_code(cfg))
        assert plan["fused"] == {"lhs": ("direct", 256), "rhs": ("direct", 256)}
        assert (plan["cluster_m"], plan["bk"], plan["stages"]) == (2, 256, 6)
        for m, n, g, limit in (
            (511, 256, 32, "two CTAs per tile"),
            (512, 192, 32, "a batched contraction needs complete tiles"),
            (512, 256, 24, "a batched contraction needs complete tiles"),
        ):
            bad = (*batched_operands("cpu", m=m, columns=n, groups=g), "plain")
            with pytest.raises(
                exc.BackendUnsupported, match=f"proof declined: {limit}"
            ):
                cpu_bind(batched_contraction, bad).to_code(cfg)
        # One CTA loads the whole tile of B: its shared memory holds five
        # 256-deep stages where the pair holds seven.
        with pytest.raises(exc.InvalidConfig, match="deeper than five stages"):
            cpu_bind(batched_contraction, args).to_code(
                Config.from_dict(cfg.config | {"cute_scaled_cluster_m": 1})
            )


def test_wide_paired_direct_seed_requires_a_complete_panel() -> None:
    with cpu_target():
        args = (*batched_operands("cpu", m=512, columns=512, groups=96), "plain")
        bound = cpu_bind(batched_contraction, args)
        bound.config_spec.num_sm = 16
        seeds = CuteBlockScaledMmaHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
        (wide,) = [
            s
            for s in seeds
            if s.config["cute_scaled_cluster_m"] == 2
            and s.config["cute_scaled_tile_n"] == 256
        ]
        (plan,) = wrapper_plans(bound.to_code(wide))
        assert (plan["bn"], plan["bk"], plan["stages"], plan["cluster_m"]) == (
            256,
            256,
            5,
            2,
        )
        assert plan["prepare"] == "fused" and plan.get("accumulator_stages", 1) == 1
        assert seeds[0].config["cute_scaled_cluster_m"] == 1
        deep, twice = {"cute_scaled_stages": 6}, {"cute_scaled_accumulator_stages": 2}
        with pytest.raises(
            (exc.InvalidConfig, exc.BackendUnsupported),
            match="deeper than five stages .* whose stages fit shared memory",
        ):
            bound.to_code(Config.from_dict(wide.config | deep))
        # Two accumulators of 256 columns share the columns the scales take.
        (shared,) = wrapper_plans(bound.to_code(Config.from_dict(wide.config | twice)))
        assert shared == plan | {"accumulator_stages": 2}
        partial = (*batched_operands("cpu", m=512, columns=384, groups=96), "plain")
        with pytest.raises(exc.BackendUnsupported, match="proof declined"):
            cpu_bind(batched_contraction, partial).to_code(wide)


def test_paired_seeds_require_dense_output_and_complete_worker_groups() -> None:
    with cpu_target():
        dense = cpu_bind(
            batched_contraction,
            (*batched_operands("cpu", m=512, columns=256, groups=96), "plain"),
        )
        placed = cpu_bind(batched_contraction, placed_operands("cpu", m=512, groups=96))

        def pairs(bound, workers):
            bound.config_spec.num_sm = workers
            return [
                s
                for s in CuteBlockScaledMmaHeuristic.get_seed_configs(
                    bound.env, bound.host_function.device_ir
                )
                if s.config["cute_scaled_cluster_m"] == 2
            ]

        # Three independent products with four cluster tiles each. Twenty-four
        # SMs cover every tile in either schedule; a budget of twelve does not.
        assert len(pairs(dense, 24)) == 1
        per_product, shared, double = pairs(dense, 12)
        assert double.config == shared.config | {"cute_scaled_accumulator_stages": 2}
        assert shared.config == per_product.config | {
            "cute_scaled_persistent": "shared"
        }
        (plan,) = wrapper_plans(dense.to_code(shared))
        assert (plan["num_sm"], plan["cluster_m"], plan["stages"]) == (4, 2, 6)
        single, double = pairs(dense, 5)
        assert double.config == single.config | {"cute_scaled_accumulator_stages": 2}
        assert not pairs(dense, 1)
        # No pair is seeded for the two routed destinations here, but the
        # same pair of CTAs places its rows when a config asks for it.
        assert not pairs(placed, 12)
        (plan,) = wrapper_plans(placed.to_code(per_product))
        assert plan["cluster_m"] == 2 and plan["row_placement_slots"] > 0
        assert (plan["bn"], plan["bk"], plan["stages"]) == (128, 256, 6)


@pytest.mark.parametrize(
    "form",
    # The last is the gate's unrounded FP32 product, which only the whole-K
    # MXFP8 form stores (test_cute_batched_mxfp8).
    [
        "glu4",
        "glu8",
        "glu16",
        "swapped_glu",
        "shifted_glu",
        "other_half",
        "product_glu",
    ],
)
def test_gated_column_proof(form: str) -> None:
    args = list(batched_operands("cpu", m=137, columns=256))
    stored = torch.float32 if form == "product_glu" else torch.bfloat16
    args[4] = torch.empty((3, 137, 128), dtype=stored)
    with cpu_target():
        bound = cpu_bind(gated_batched_contraction, (*args, form))
        if form in ("glu4", "glu8", "glu16"):
            (plan,) = wrapper_plans(bound.to_code(batched_config()))
            assert plan["gated_columns"] == int(form.removeprefix("glu"))
            assert plan["batch_operand_layouts"]["out"][1] == (3, 137, 128)
            assert plan["n"] == 256 and plan["round_dtypes"] == ("torch.bfloat16",)
            if form == "glu8":
                schema = _batched_schema(plan, args)

                def validate(candidate):
                    emit_block_scaled(
                        HostWrapperContext([], [], candidate, None, schema, None, None),
                        candidate,
                    )

                validate(plan)
                for removed in ("gated_columns", "block_scaled_batch_size"):
                    with pytest.raises(exc.BackendUnsupported):
                        validate({k: v for k, v in plan.items() if k != removed})
                with pytest.raises(exc.BackendUnsupported, match="paired column"):
                    validate(plan | {"gated_columns": 3})
                # 136 columns end in half a panel of eight gates and eight values.
                ragged = list(batched_operands("cpu", m=137, columns=136))
                ragged[4] = torch.empty((3, 137, 68), dtype=torch.bfloat16)
                assert "whole gate and value panels" in _decline(
                    cpu_bind(gated_batched_contraction, (*ragged, form)), {}
                )
                # The same store without the settings its rounding relies on.
                inexact = cpu_bind(batched_contraction, (*args, form))
                with pytest.raises(exc.BackendUnsupported, match=_GATE_ARITHMETIC):
                    inexact.to_code(batched_config())
        elif form == "product_glu":
            # A gate this plan matches, stored as its FP32 product: the
            # limit of what a gated epilogue is stored into, whole. (The
            # 32-bit row indices a gate keeps its form under, by name.)
            narrow = cpu_bind(_NARROW_GATE, (*args, form))
            with pytest.raises(exc.BackendUnsupported, match=_GATE_ARITHMETIC):
                narrow.to_code(batched_config())
        else:
            with pytest.raises(
                exc.BackendUnsupported, match="contraction proof declined"
            ):
                bound.to_code(batched_config())


def test_rhs_retention_uses_the_product_and_total_prefix_spans() -> None:
    retain = block_scaled_runtime._retain_batch_weights
    # Offset 37, total 300. The second product straddles a quarter.
    assert not retain(37, 337, 100, 174, 4)
    assert retain(37, 337, 100, 175, 4)
    assert retain(37, 337, 100, 176, 4)
    assert not retain(37, 338, 100, 175, 4)
    assert not retain(37, 37, 37, 37, 2)
    assert retain(0, 300, 0, 200, 2)


def test_rhs_cache_hint_changes_only_the_native_batched_weight_load_plan() -> None:
    """Each config sets one hint for native batched weight loads, never both."""
    key = "cute_scaled_retain_rhs"
    with cpu_target():
        bound = cpu_bind(batched_contraction, (*batched_operands("cpu"), "plain"))
        base = batched_config()
        spec = bound.config_spec
        spec.normalize(base)
        assert key not in base
        base_plan = _batch_plan()
        schema = _batched_schema(base_plan, batched_operands("cpu"))
        for value, flag, reason in (
            (True, "retain_rhs", "RHS TMA retention"),
            (2, "retain_rhs", "RHS TMA retention"),
            (RHS_STREAM, "stream_rhs", "RHS TMA streaming"),
        ):
            choice = Config.from_dict(base.config | {key: value})
            spec.normalize(choice)
            assert choice.config == base.config | {key: value}
            generation = spec.create_config_generation()
            restored = generation.unflatten(generation.flatten(choice))[key]
            assert type(restored) is type(value) and restored == value
            (plan,) = wrapper_plans(bound.to_code(choice))
            assert plan == base_plan | {flag: True if value == RHS_STREAM else value}
            invalid_shares = []
            if type(value) is int:
                invalid_shares = [
                    (plan | {"pooled": True}, reason),
                    (plan | {"retain_rhs": 3}, reason),
                    ({k: v for k, v in plan.items() if k != "row_prefix_idx"}, reason),
                ]
            # These policies are batched MXFP8 choices too. Relabelling these
            # NVFP4 operands fails that format's layout proof instead.
            for altered, error in (
                *invalid_shares,
                (plan | {flag: 1}, reason),
                (plan | {"fused": None}, reason),
                (plan | {"format": "mxfp8"}, "wrapper geometry"),
                (
                    {k: v for k, v in plan.items() if k != "block_scaled_batch_size"},
                    reason,
                ),
                (
                    plan | {"retain_rhs": True, "stream_rhs": True},
                    "RHS TMA streaming",
                ),
            ):
                with pytest.raises(exc.BackendUnsupported, match=error):
                    emit_block_scaled(
                        HostWrapperContext([], [], altered, None, schema, None, None),
                        altered,
                    )
    for batched, mxfp8, mma, prepare, cc in (
        (False, False, True, "fused", (10, 3)),
        (True, True, True, "fused", (10, 3)),
        (True, False, False, "fused", (10, 3)),
        (True, False, True, "tiled", (10, 3)),
        (True, False, True, "fused", (9, 0)),
    ):
        for value in (True, RHS_STREAM):
            with pytest.raises(exc.InvalidConfig, match="RHS TMA retention"):
                normalize_block_scaled_config(
                    {
                        "cute_scaled_mma": mma,
                        "cute_scaled_prepare": prepare,
                        key: value,
                    },
                    available=True,
                    capability=cc,
                    batched=batched,
                    mxfp8=mxfp8,
                    fix_invalid=False,
                )


def test_rhs_cache_policy_reaches_only_the_rhs_payload(monkeypatch) -> None:
    """Trace the real four operand copies with distinct TMA atoms and stage indices."""
    issues = []
    cache_policy, barrier = object(), object()

    def for_copy(atom, src, dst, **kw):
        issues.append((atom, src, dst, kw))

    monkeypatch.setattr(block_scaled_runtime.cute, "copy", for_copy)
    monkeypatch.setattr(block_scaled_runtime.cutlass, "const_expr", bool)
    method = inspect.unwrap(
        block_scaled_runtime.Sm100BlockScaledGemm._issue_operand_stage
    )
    # The first compile of the template in a process replaces the method's
    # code with the DSL's preprocessed form, which checks its control flow
    # against the DSL's own names: run the code as it is written.
    issue = FunctionType(
        getattr(method, "_original_code", method.__code__), method.__globals__
    )
    names = ("a", "b", "sfa", "sfb")
    operands = [(n, {(None, 3): n + "_g"}, {(None, 2): n + "_s"}) for n in names]
    # Neither policy, the one that keeps the payload, the one that streams it.
    for retain, stream in ((False, False), (True, False), (False, True)):
        context = SimpleNamespace(
            retain_rhs=retain, stream_rhs=stream, fused_scales=False
        )
        issues.clear()
        issue(context, 3, 2, barrier, *operands, rhs_cache_policy=cache_policy)
        hinted = retain or stream
        assert issues == [
            (
                n,
                n + "_g",
                n + "_s",
                {"tma_bar_ptr": barrier}
                | ({"cache_policy": cache_policy} if hinted and n == "b" else {}),
            )
            for n in names
        ]


def test_row_scale_reuse_roundtrips_only_on_batched_scaled_mma() -> None:
    key = "cute_scaled_reuse_row_scale"
    with cpu_target():
        bound = cpu_bind(batched_contraction, (*batched_operands("cpu"), "plain"))
        spec = bound.config_spec
        generation = spec.create_config_generation()
        incumbent = batched_config()
        selected = Config.from_dict(incumbent.config | {key: True})
        spec.normalize(incumbent)
        spec.normalize(selected)
        assert key not in incumbent.config
        assert selected.config == incumbent.config | {key: True}
        for cfg in (incumbent, selected):
            restored = generation.unflatten(generation.flatten(cfg))
            assert restored.get(key, False) is cfg.get(key, False)
        assert wrapper_plans(bound.to_code(selected)) == [
            _batch_plan() | {"reuse_row_scale": True}
        ]
        # The same leading grid is not proof that the scalar belongs to this batch.
        other = cpu_bind(batched_contraction, (*batched_operands("cpu"), "other_post"))
        with pytest.raises(exc.BackendUnsupported, match="contraction proof declined"):
            other.to_code(selected)

    for batched, mxfp8, mma, value in (
        (False, False, True, True),
        (True, True, True, True),
        (True, False, False, True),
        (True, False, True, 1),
    ):
        with pytest.raises(exc.InvalidConfig, match="row-scale reuse|reuse_row_scale"):
            normalize_block_scaled_config(
                {"cute_scaled_mma": mma, key: value},
                available=True,
                capability=(10, 3),
                batched=batched,
                mxfp8=mxfp8,
                fix_invalid=False,
            )


@pytest.mark.parametrize("grain", [4, 8, 16])
def test_gated_store_has_lane_pair_search_coordinate(grain: int) -> None:
    """Every proved gate group offers the lane-pair store: a lane that owns
    a row of a chunk holds whole gate/up pairs of it."""
    key = "cute_scaled_gated_lane_pairs"
    args = list(batched_operands("cpu", m=137, columns=256))
    args[4] = torch.empty((3, 137, 128), dtype=torch.bfloat16)
    with cpu_target():
        bound = cpu_bind(gated_batched_contraction, (*args, f"glu{grain}"))
        spec = bound.config_spec
        assert spec.tcgen05.gated_lane_pairs_available
        incumbent = batched_config()
        selected = Config.from_dict(incumbent.config | {key: True})
        (base,) = wrapper_plans(bound.to_code(incumbent))
        assert base["gated_columns"] == grain and "gated_lane_pairs" not in base
        generation = spec.create_config_generation()
        explicit_off = Config.from_dict(incumbent.config | {key: False})
        spec.normalize(explicit_off)
        spec.normalize(incumbent)
        assert explicit_off.config == incumbent.config and key not in incumbent.config
        selected.config["cute_scaled_reuse_row_scale"] = True
        spec.normalize(selected)
        restored = generation.unflatten(generation.flatten(selected))
        assert restored[key] and restored["cute_scaled_reuse_row_scale"]
        (plan,) = wrapper_plans(bound.to_code(restored))
        assert plan == base | {"gated_lane_pairs": True, "reuse_row_scale": True}
        for change in (
            {"gated_columns": 3},
            {"epilogue_n": 16},
            {"gated_lane_pairs": 1},
        ):
            altered = plan | change
            with pytest.raises(exc.BackendUnsupported, match="lane-pair"):
                emit_block_scaled(
                    HostWrapperContext(
                        [], [], altered, None, _batched_schema(plan, args), None, None
                    ),
                    altered,
                )


@pytest.mark.parametrize("form", ["clamped_glu", "unequal_clamp", "clamp_up"])
def test_batched_paired_clamp(form: str) -> None:
    args = list(batched_operands("cpu", m=137, columns=256))
    args[4] = torch.empty((3, 137, 128), dtype=torch.bfloat16)
    with cpu_target():
        bound = cpu_bind(gated_batched_contraction, (*args, form))
        if form != "clamped_glu":
            with pytest.raises(exc.BackendUnsupported, match="proof declined"):
                bound.to_code(batched_config())
            return
        (plan,) = wrapper_plans(bound.to_code(batched_config()))
        assert (plan["gated_columns"], plan["gated_clamp"]) == (8, (1.625, 4.75))
        assert "gated_clamp_propagates_nan" not in plan
        schema = _batched_schema(plan, args)
        for change in (
            {"gated_clamp": None},
            {"gated_clamp": (1.625, -4.75)},
            {"gated_clamp": (float("inf"), 4.75)},
            {"gated_clamp_propagates_nan": 1},
        ):
            altered = plan | change
            with pytest.raises(exc.BackendUnsupported, match="gate clamp"):
                emit_block_scaled(
                    HostWrapperContext([], [], altered, None, schema, None, None),
                    altered,
                )


@pytest.mark.parametrize("limit", ["0.7", "1e39"])
def test_a_clamp_limit_is_taken_in_fp32_or_declined(limit: str, tmp_path: Path) -> None:
    """The gate's arithmetic is FP32, and a clamp limit is a Python float.
    One that FP32 does not hold exactly (0.7) is admitted: the kernel
    compares and selects with the limit rounded to FP32 (PyTorch computes
    ``x < 0.7`` on an FP32 tensor in FP32), and the consumer takes the plan's
    limit as ``cutlass.Float32``, the same rounding. One outside FP32's
    range (1e39) is no clamp the consumer takes: the kernel is then a gate
    whose store the plan declines for every start and the tests' config,
    offered the three starts of a batch and no lane pairs."""
    rounded = torch.tensor([0.7], dtype=torch.float32)
    assert not bool(rounded < 0.7) and float(rounded) < 0.7
    assert torch.where(rounded < 0.7, rounded, 0.7).item() == rounded.item()
    # The consumer's gate, wherever the class keeps it.
    consumer = inspect.getsource(block_scaled_runtime.Sm100BlockScaledGemm)
    assert consumer.count("alpha, limit = self.gated_clamp") == 1
    assert consumer.count("hi = cutlass.Float32(limit)") == 1
    assert consumer.count("lo = cutlass.Float32(-limit)") == 1
    assert consumer.count("arg = cutlass.Float32(alpha) * x") == 1
    source = inspect.getsource(cute_batched_block_scaled)
    assert source.count("4.75") == 8
    path = tmp_path / f"batched_contraction_clamp_{limit.replace('.', '_')}.py"
    path.write_text(source.replace("4.75", limit))
    args = list(batched_operands("cpu"))
    args[4] = torch.empty((3, 137, 64), dtype=torch.bfloat16)
    with cpu_target():
        bound = cpu_bind(
            import_path(path).gated_batched_contraction, (*args, "clamped_glu")
        )
        spec = bound.config_spec
        assert spec.tcgen05.batched_scaled_offered
        starts = [
            seed
            for seed in spec.compiler_seed_configs
            if seed.config.get("cute_scaled_mma") is True
        ]
        if limit == "0.7":
            assert spec.tcgen05.gated_lane_pairs_available and len(starts) == 4
            (plan,) = wrapper_plans(bound.to_code(batched_config()))
            assert (plan["gated_columns"], plan["gated_clamp"]) == (8, (1.625, 0.7))
            return
        assert not spec.tcgen05.gated_lane_pairs_available and len(starts) == 3
        for config in (batched_config(), *starts):
            with pytest.raises(exc.BackendUnsupported, match="proof declined"):
                bound.to_code(config)


def test_two_accumulator_schedule_requires_a_direct_persistent_product() -> None:
    cfg = batched_config().config | {"cute_scaled_accumulator_stages": 2}
    with cpu_target():
        args = (*batched_operands("cpu", m=512, columns=256, groups=32), "plain")
        dense = cpu_bind(batched_contraction, args)
        for group in (1, 2):
            selected = Config.from_dict(cfg | {"cute_scaled_cluster_m": group})
            (plan,) = wrapper_plans(dense.to_code(selected))
            assert (plan["accumulator_stages"], plan["cluster_m"]) == (2, group)
            assert plan["row_prefix_indices"] == (1, 0)
        (default,) = wrapper_plans(dense.to_code(batched_config()))
        assert "accumulator_stages" not in default
        for change in (
            {"cute_scaled_accumulator_stages": True},
            {"cute_scaled_persistent": False},
            {"cute_scaled_prepare": "tiled"},
        ):
            with pytest.raises(exc.InvalidConfig, match="accumulator"):
                dense.to_code(Config.from_dict(cfg | change))
        # Two accumulators of 256 columns share the columns the scales take.
        for group in (1, 2):
            wide = cfg | {"cute_scaled_tile_n": 256, "cute_scaled_cluster_m": group}
            (plan,) = wrapper_plans(dense.to_code(Config.from_dict(wide)))
            assert (plan["accumulator_stages"], plan["bn"]) == (2, 256)
            assert plan["cluster_m"] == group
        # A row placement drains the same accumulator ring, one CTA a tile
        # or two.
        placed = cpu_bind(batched_contraction, placed_operands("cpu", m=512, groups=32))
        (single,) = wrapper_plans(placed.to_code(batched_config()))
        (double,) = wrapper_plans(placed.to_code(Config.from_dict(cfg)))
        assert "row_placement_slots" in single and "accumulator_stages" not in single
        assert double == single | {"accumulator_stages": 2}
        pair = cfg | {"cute_scaled_cluster_m": 2}
        (paired,) = wrapper_plans(placed.to_code(Config.from_dict(pair)))
        assert paired == double | {"cluster_m": 2}
        schema = _batched_schema(default, args[:-1])
        emit_block_scaled(
            HostWrapperContext(
                [], [], default | {"accumulator_stages": 2}, None, schema, None, None
            ),
            default | {"accumulator_stages": 2},
        )
        for changed in (
            {"accumulator_stages": 3},
            {"accumulator_stages": True},
            {"accumulator_stages": 2, "persistent": False},
            {"accumulator_stages": 2, "prepare": "tiled"},
        ):
            malformed = default | changed
            with pytest.raises(exc.BackendUnsupported, match="accumulator stages"):
                emit_block_scaled(
                    HostWrapperContext([], [], malformed, None, schema, None, None),
                    malformed,
                )


def test_one_seed_starts_from_the_second_accumulator() -> None:
    with cpu_target():
        bound = cpu_bind(
            batched_contraction,
            (*batched_operands("cpu", m=512, columns=512, groups=64), "plain"),
        )
        bound.config_spec.num_sm = 16
        seeds = CuteBlockScaledMmaHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
        (accumulator,) = [
            seed
            for seed in seeds
            if seed.config.get("cute_scaled_accumulator_stages") == 2
        ]
        (plan,) = wrapper_plans(bound.to_code(accumulator))
        assert plan["accumulator_stages"] == 2


def test_batched_g8_accumulator_preserves_paired_epilogue() -> None:
    with cpu_target():
        args = list(batched_operands("cpu", m=512, columns=256, groups=32))
        args[4] = torch.empty((3, 512, 128), dtype=torch.bfloat16)
        bound = cpu_bind(gated_batched_contraction, (*args, "clamped_glu"))
        cfg = batched_config().config | {
            "cute_scaled_cluster_m": 2,
            "cute_scaled_persistent": "shared",
            "cute_scaled_tile_k": 256,
            "cute_scaled_gated_lane_pairs": True,
            "cute_scaled_epilogue_n": 32,
        }
        bound.config_spec.num_sm = 6
        (before,) = wrapper_plans(bound.to_code(Config.from_dict(cfg)))
        (after,) = wrapper_plans(
            bound.to_code(Config.from_dict(cfg | {"cute_scaled_accumulator_stages": 2}))
        )
        assert after == before | {"accumulator_stages": 2}
        assert (
            after["epilogue_n"],
            after["gated_columns"],
            after["gated_lane_pairs"],
            after["gated_clamp"],
        ) == (32, 8, True, (1.625, 4.75))
        seeds = CuteBlockScaledMmaHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
        # Among the earlier starts; the pair of the single-wave starts
        # carries two accumulators of its own.
        candidates = [
            s.config
            for s in earlier_starts(seeds)
            if s.config.get("cute_scaled_accumulator_stages") == 2
        ]
        assert len(candidates) == 1
        assert any(
            candidates[0] == s.config | {"cute_scaled_accumulator_stages": 2}
            for s in seeds
            if s.config.get("cute_scaled_accumulator_stages", 1) == 1
        )


def test_direct_ring_depth_follows_shared_memory() -> None:
    """A batched direct ring takes every depth its stages fit, and no more."""
    with cpu_target():
        args = (*batched_operands("cpu", m=512, columns=256, groups=96), "plain")
        bound = cpu_bind(batched_contraction, args)
        bound.config_spec.num_sm = 16
        base = batched_config().config

        def tile(cluster: int, bn: int, bk: int, stages: int) -> Config:
            return Config.from_dict(
                base
                | {
                    "cute_scaled_cluster_m": cluster,
                    "cute_scaled_tile_n": bn,
                    "cute_scaled_tile_k": bk,
                    "cute_scaled_stages": stages,
                }
            )

        # (cluster, bn, bk, deepest): 207872 bytes of stages beside a
        # two-byte 64-column epilogue chunk, at most twelve stages.
        for cluster, bn, bk, deepest in (
            (1, 128, 128, 11),
            (1, 256, 128, 7),
            (1, 128, 256, 5),
            (2, 128, 128, 12),
            (2, 128, 256, 7),
            (2, 256, 128, 10),
            (2, 256, 256, 5),
        ):
            (plan,) = wrapper_plans(bound.to_code(tile(cluster, bn, bk, deepest)))
            assert (plan["cluster_m"], plan["bn"], plan["bk"], plan["stages"]) == (
                cluster,
                bn,
                bk,
                deepest,
            )
            if deepest < 12:
                with pytest.raises(
                    (exc.InvalidConfig, exc.BackendUnsupported),
                    match="whose stages fit shared memory",
                ):
                    bound.to_code(tile(cluster, bn, bk, deepest + 1))
                if deepest >= 5:
                    repaired = dict(tile(cluster, bn, bk, 12).config)
                    bound.config_spec.normalize(repaired, _fix_invalid=True)
                    assert repaired["cute_scaled_stages"] == deepest
        # A pair's depth follows the epilogue chunk the config selects, as
        # one CTA's does: 32 columns leave a 256 by 128 pair an eleventh
        # stage, and a search proposal repaired to that depth compiles.
        narrow = dict(tile(2, 256, 128, 11).config) | {"cute_scaled_epilogue_n": 32}
        (plan,) = wrapper_plans(bound.to_code(Config.from_dict(narrow)))
        assert (plan["cluster_m"], plan["stages"], plan["epilogue_n"]) == (2, 11, 32)
        with pytest.raises(exc.InvalidConfig, match="fit shared memory"):
            bound.to_code(Config.from_dict(narrow | {"cute_scaled_stages": 12}))
        repaired = narrow | {"cute_scaled_stages": 12}
        bound.config_spec.normalize(repaired, _fix_invalid=True)
        assert repaired["cute_scaled_cluster_m"] == 2
        assert repaired["cute_scaled_stages"] == 11
        (plan,) = wrapper_plans(bound.to_code(Config.from_dict(repaired)))
        assert (plan["cluster_m"], plan["stages"], plan["epilogue_n"]) == (2, 11, 32)
        # One CTA holds three 256-deep stages of a 256-column tile: a pinned
        # fourth is declined by name, a search samples the third instead.
        with pytest.raises(
            exc.BackendUnsupported,
            match=r"its epilogue tile exceed shared memory \(at most 3 fit\)",
        ):
            bound.to_code(tile(1, 256, 256, 4))
        sampled = dict(tile(1, 256, 256, 4).config)
        bound.config_spec.normalize(sampled, _fix_invalid=True)
        assert sampled["cute_scaled_stages"] == 3
        pinned = dict(tile(1, 256, 256, 4).config)
        bound.config_spec.normalize(pinned)
        assert pinned["cute_scaled_stages"] == 4
        # The workspace forms keep their five stages: a pinned deeper ring is
        # refused, and a search proposal of this batch is first brought to
        # the in-place preparation, which holds the depth.
        for prepare in ("tiled", "linear"):
            deep = tile(1, 128, 128, 8).config | {"cute_scaled_prepare": prepare}
            with pytest.raises(exc.InvalidConfig, match="deeper than five stages"):
                bound.config_spec.normalize(dict(deep))
            bound.config_spec.normalize(deep, _fix_invalid=True)
            assert (deep["cute_scaled_prepare"], deep["cute_scaled_stages"]) == (
                "fused",
                8,
            )
        # The emitter proves the same bound again.
        (plan,) = wrapper_plans(bound.to_code(tile(1, 128, 128, 11)))
        schema = _batched_schema(plan, args[:-1])
        emit_block_scaled(
            HostWrapperContext([], [], plan, None, schema, None, None), plan
        )
        for stages in (12, 13):
            deeper = {**plan, "stages": stages}
            with pytest.raises(exc.BackendUnsupported, match="wrapper geometry"):
                emit_block_scaled(
                    HostWrapperContext([], [], deeper, None, schema, None, None),
                    deeper,
                )


def test_idle_workers_exit_is_a_batched_direct_choice() -> None:
    """The knob adds one plan flag; without it the plan and its code are unchanged."""
    with cpu_target():
        args = (*batched_operands("cpu"), "plain")
        bound = cpu_bind(batched_contraction, args)
        base = batched_config().config
        (plain,) = wrapper_plans(bound.to_code(Config.from_dict(base)))
        off = dict(base | {"cute_scaled_idle_exit": False})
        bound.config_spec.normalize(off)
        assert "cute_scaled_idle_exit" not in off
        (plan,) = wrapper_plans(
            bound.to_code(Config.from_dict(base | {"cute_scaled_idle_exit": True}))
        )
        assert "idle_exit" not in plain and plan == plain | {"idle_exit": True}
        # The workspace forms launch one tile per CTA: nothing to skip.
        tiled = base | {"cute_scaled_prepare": "tiled", "cute_scaled_idle_exit": True}
        with pytest.raises(exc.InvalidConfig, match="idle workers exit early"):
            bound.config_spec.normalize(dict(tiled))
        # A search proposal of the batch is brought to the in-place
        # preparation first, where the knob holds.
        bound.config_spec.normalize(tiled, _fix_invalid=True)
        assert tiled["cute_scaled_prepare"] == "fused"
        assert tiled["cute_scaled_idle_exit"] is True
        schema = _batched_schema(plan, args[:-1])
        emit_block_scaled(
            HostWrapperContext([], [], plan, None, schema, None, None), plan
        )
        unbatched = {
            key: value
            for key, value in plan.items()
            if key != "block_scaled_batch_size"
        }
        with pytest.raises(exc.BackendUnsupported, match="idle workers exit early"):
            emit_block_scaled(
                HostWrapperContext([], [], unbatched, None, schema, None, None),
                unbatched,
            )
    # The early return guards the whole device phase with the worker's first
    # tile against the same stop the phase's tile loops use.
    kernel = inspect.getsource(block_scaled_runtime.Sm100BlockScaledGemm.kernel)
    phase = inspect.getsource(block_scaled_runtime.Sm100BlockScaledGemm._tile_loop)
    stop = "cutlass.Int32((cutlass.Int64({}) + rows - 1) // rows)"
    assert stop.format("live") in kernel and stop.format("live_m") in phase
    assert "if enabled and has_tile:\n            self._tile_loop(" in kernel


def test_epilogue_teams_drain_the_chunks_of_a_tile() -> None:
    """Teams past the first add four warps each, a staged chunk each and a
    register cap that has to hold a chunk's accumulator load; one team is
    the plan and the code of before."""
    key = "cute_scaled_epilogue_teams"
    with cpu_target():
        args = (*batched_operands("cpu", m=256, columns=384, groups=32), "plain")
        bound = cpu_bind(batched_contraction, args)
        base = batched_config().config | {"cute_scaled_stages": 4}
        (plain,) = wrapper_plans(bound.to_code(Config.from_dict(base)))
        one = dict(base | {key: 1})
        bound.config_spec.normalize(one)
        assert key not in one and "epilogue_teams" not in plain
        generation = bound.config_spec.create_config_generation()
        (index,) = generation._key_to_flat_indices[key][0]
        assert generation.flat_spec[index].choices == (1, 2, 3, 4)
        # (tile, chunk width, teams): no more teams than column chunks.
        for bn, epilogue, teams, threads, cap in (
            (128, 64, 2, 576, 96),
            (128, 32, 4, 832, 72),
            (192, 32, 3, 704, 80),
        ):
            tile = base | {
                "cute_scaled_tile_n": bn,
                "cute_scaled_epilogue_n": epilogue,
                "cute_scaled_stages": 3,
            }
            code = bound.to_code(Config.from_dict(tile | {key: teams}))
            (plan,) = wrapper_plans(code)
            (single,) = wrapper_plans(bound.to_code(Config.from_dict(tile)))
            assert plan == single | {"epilogue_teams": teams}
            entry = inspect.unwrap(make_block_scaled_entry(plan))
            consumer = entry.__globals__["_consumer"]
            assert consumer.threads == threads and consumer.epilogue_teams == teams
            # Registers times the threads of whole four-warp groups stay
            # inside an SM's register file, eight registers a thread at a time.
            held = -(-threads // 128) * 128
            assert f"--maxrregcount={cap}'" in code and cap * held <= 65536
            assert cap % 8 == 0 and (cap + 8) * held > 65536
            assert "maxrregcount" not in bound.to_code(Config.from_dict(tile))
            schema = _batched_schema(plan, args[:-1])
            emit_block_scaled(
                HostWrapperContext([], [], plan, None, schema, None, None), plan
            )
            for changes in (
                {"epilogue_teams": bn // epilogue + 1},
                {"epilogue_teams": 1},
            ):
                changed = plan | changes
                with pytest.raises(
                    exc.BackendUnsupported, match="epilogue teams drain a batched"
                ):
                    emit_block_scaled(
                        HostWrapperContext([], [], changed, None, schema, None, None),
                        changed,
                    )
            # A team more than the tile has chunks: refused when pinned,
            # brought back to the chunk count in a search.
            if bn // epilogue < 4:
                over = dict(tile | {key: bn // epilogue + 1})
                with pytest.raises(exc.InvalidConfig, match="epilogue teams drain"):
                    bound.config_spec.normalize(dict(over))
                bound.config_spec.normalize(over, _fix_invalid=True)
                assert over[key] == bn // epilogue
        # A chunk's accumulator load takes a register per column and 18 more
        # in every thread: 64 columns fit the 96 registers that two teams
        # leave beside the full scale team, not the 80 of three. Pinned, the
        # third team is refused; a search keeps two.
        chunks = base | {
            "cute_scaled_tile_n": 192,
            "cute_scaled_tile_k": 64,
            "cute_scaled_stages": 3,
        }
        with pytest.raises(exc.InvalidConfig, match="registers that load a chunk"):
            bound.config_spec.normalize(dict(chunks | {key: 3}))
        sampled = dict(chunks | {key: 3})
        bound.config_spec.normalize(sampled, _fix_invalid=True)
        assert sampled[key] == 2
        # The plan proves it for itself, and names it.
        with (
            patch.object(block_scaled_config, "epilogue_teams_fit", return_value=True),
            pytest.raises(
                exc.BackendUnsupported,
                match=r"to load a chunk of cute_scaled_epilogue_n columns "
                r"\(80 of the 82 it takes\)",
            ),
        ):
            bound.to_code(Config.from_dict(chunks | {key: 3}))
        # The reduced scale team of a 64-deep tile leaves three teams 96.
        code = bound.to_code(
            Config.from_dict(chunks | {"cute_scaled_prepare": "fused_active", key: 3})
        )
        (plan,) = wrapper_plans(code)
        assert (plan["scale_fold_threads"], plan["epilogue_teams"]) == (128, 3)
        assert "--maxrregcount=96'" in code
        # The launcher's wrapper checks the same teams against the scale
        # team its plan records: the full one where the plan names none.
        schema = _batched_schema(plan, args[:-1])
        emit_block_scaled(
            HostWrapperContext([], [], plan, None, schema, None, None), plan
        )
        full = {k: v for k, v in plan.items() if k != "scale_fold_threads"}
        with pytest.raises(exc.BackendUnsupported, match="registers that load"):
            emit_block_scaled(
                HostWrapperContext([], [], full, None, schema, None, None), full
            )
        # Every team stages its own chunk: three teams leave a 192-column,
        # 128-deep tile eight stages where one team has nine.
        wide = base | {
            "cute_scaled_tile_n": 192,
            "cute_scaled_epilogue_n": 32,
            "cute_scaled_stages": 9,
        }
        (plan,) = wrapper_plans(bound.to_code(Config.from_dict(wide)))
        assert plan["stages"] == 9
        with pytest.raises(exc.InvalidConfig, match="stages fit shared memory"):
            bound.to_code(Config.from_dict(wide | {key: 3}))
        sampled = dict(wide | {key: 3, "cute_scaled_stages": 10})
        bound.config_spec.normalize(sampled, _fix_invalid=True)
        assert (sampled[key], sampled["cute_scaled_stages"]) == (3, 8)
        # Each CTA of a pair drains its own 128 rows with its own teams.
        paired = base | {
            "cute_scaled_cluster_m": 2,
            "cute_scaled_epilogue_n": 32,
            key: 4,
        }
        (plan,) = wrapper_plans(bound.to_code(Config.from_dict(paired)))
        assert (plan["cluster_m"], plan["bn"], plan["epilogue_teams"]) == (2, 128, 4)
        entry = inspect.unwrap(make_block_scaled_entry(plan))
        assert entry.__globals__["_consumer"].threads == 832
    # A team is four warps behind the fold team, on its own chunks, staging
    # tile and barrier.
    phase = inspect.getsource(block_scaled_runtime.Sm100BlockScaledGemm._tile_loop)
    assert "pipeline.NamedBarrier(barrier_id=2 + team, num_threads=128)" in phase
    assert "128 * self.epi_n * self.epilogue_teams" in phase
    assert "128 * self.cluster_m * self.epilogue_teams" in phase


def test_wide_tile_is_offered_where_it_divides_a_dense_product() -> None:
    """192 columns: one and a half scale chunks, on the one-CTA direct consumer."""
    base = batched_config().config
    with cpu_target():
        for columns, placed, offered in (
            (384, False, True),
            (256, False, False),
            (384, True, False),
        ):
            args = (
                placed_operands("cpu", columns=columns, groups=16)
                if placed
                else (*batched_operands("cpu", columns=columns, groups=16), "plain")
            )
            bound = cpu_bind(batched_contraction, args)
            generation = bound.config_spec.create_config_generation()
            (index,) = generation._key_to_flat_indices["cute_scaled_tile_n"][0]
            widths = generation.flat_spec[index].choices
            assert (192 in widths) is offered and widths[:3] == (128, 256, 64)
            wide = Config.from_dict(base | {"cute_scaled_tile_n": 192})
            if not offered:
                with pytest.raises(exc.InvalidConfig, match="cute_scaled_tile_n"):
                    bound.to_code(wide)
                continue
            (plan,) = wrapper_plans(bound.to_code(wide))
            assert (plan["bn"], plan["cluster_m"], plan["n"]) == (192, 1, 384)
            entry = inspect.unwrap(make_block_scaled_entry(plan))
            consumer = entry.__globals__["_consumer"]
            assert (consumer.n_tiles, consumer.sf_n_chunks) == (2, 2)
            # Both scale chunks are staged: 512 bytes more than 320 rows.
            assert nvfp4_stage_bytes(192, 128, 1) == (128 + 192) * 64 + (128 + 256) * 8
            schema = _batched_schema(plan, args[:-1])
            emit_block_scaled(
                HostWrapperContext([], [], plan, None, schema, None, None), plan
            )
            for changes in ({"cluster_m": 2}, {"accumulator_stages": 2}):
                changed = plan | changes
                with pytest.raises(exc.BackendUnsupported, match="wrapper geometry"):
                    emit_block_scaled(
                        HostWrapperContext([], [], changed, None, schema, None, None),
                        changed,
                    )
            for wrong in (
                {"cute_scaled_cluster_m": 2},
                {"cute_scaled_prepare": "tiled"},
            ):
                config = dict(wide.config | wrong)
                with pytest.raises(exc.InvalidConfig, match="192-column tiles"):
                    bound.config_spec.normalize(dict(config))
                # A search proposal of the batch is repaired to one CTA and
                # the in-place preparation first, where the tile holds.
                bound.config_spec.normalize(config, _fix_invalid=True)
                assert (
                    config["cute_scaled_tile_n"],
                    config["cute_scaled_cluster_m"],
                    config["cute_scaled_prepare"],
                ) == (192, 1, "fused")
    # The producer, the transform and the MMA agree on a mid-chunk start.
    phase = inspect.getsource(block_scaled_runtime.Sm100BlockScaledGemm._tile_loop)
    assert "cute.domain_offset((0, 0, ni * 3 // 2), tile_sb)" in phase
    assert phase.count("if cutlass.const_expr(self.bn % 128 == 64):") == 2


def test_single_wave_seeds_follow_the_earlier_starts() -> None:
    """One worker per column tile of a product's first row tile: the narrowest
    complete width that fits the SMs, the deepest K tile on at most five
    stages, idle workers exit; a gate drains on three teams with lane pairs
    and a placement shares one checked route per row and retains its weights,
    either with its row's multiplier loaded once per tile; then one team (a
    placement: no retained weights), a wave per product where the pool of
    workers differs from it, and paired CTAs on complete 256-column panels
    (a tall gate's also behind the sign classification)."""
    with cpu_target():
        args = (*batched_operands("cpu", m=256, columns=768, groups=32), "plain")
        bound = cpu_bind(batched_contraction, args)

        def menu(bound, workers: int) -> list[Config]:
            bound.config_spec.num_sm = workers
            seeds = CuteBlockScaledMmaHeuristic.get_seed_configs(
                bound.env, bound.host_function.device_ir
            )
            old = earlier_starts(seeds)
            assert seeds[: len(old)] == old
            return seeds[len(old) :]

        # Three products of 768 columns: 36, 18, 12 or 9 tiles.
        for workers, width in ((36, 64), (20, 128), (12, 192), (9, 256), (4, 256)):
            full, *per_product = menu(bound, workers)
            # The pool is seeded where a share of the workers would differ
            # from a wave per product (twelve default tiles per product:
            # every one has a worker at 36).
            policy = "pooled" if workers < 36 else True
            assert [s.config for s in per_product] == (
                [full.config | {"cute_scaled_persistent": True}] if workers < 36 else []
            )
            config = full.config
            assert (
                config["cute_scaled_tile_n"],
                config["cute_scaled_tile_k"],
                config["cute_scaled_persistent"],
                config["cute_scaled_prepare"],
                config["cute_scaled_cluster_m"],
                config["cute_scaled_epilogue_n"],
            ) == (width, 256, policy, "fused", 1, 32)
            assert "cute_scaled_epilogue_teams" not in config
            (plan,) = wrapper_plans(bound.to_code(full))
            assert plan["idle_exit"]
            # At most five stages, fewer where the tile holds fewer.
            assert plan["stages"] == {64: 5, 128: 5, 192: 4, 256: 3}[plan["bn"]]
        # A gate drains its 32-column chunks on three teams with lane pairs
        # (two where a tile has two chunks); the ring gives up a stage to
        # the teams' staged chunks where it must. The pair of complete
        # 256-column panels drains each CTA's rows with four teams.
        gate_args = list(batched_operands("cpu", m=256, columns=768, groups=32))
        gate_args[4] = torch.empty((3, 256, 384), dtype=torch.bfloat16)
        gate = cpu_bind(gated_batched_contraction, (*gate_args, "glu8"))
        for workers, width, teams in ((36, 64, 2), (12, 192, 3), (9, 256, 3)):
            full, plain, *rest = menu(gate, workers)
            assert full.config == plain.config | {"cute_scaled_epilogue_teams": teams}
            (plan,) = wrapper_plans(gate.to_code(full))
            assert (plan["bn"], plan["epilogue_teams"]) == (width, teams)
            assert plan["gated_lane_pairs"] and plan["reuse_row_scale"]
            assert plan["row_scale_per_tile"]
            assert plan["stages"] == {64: 5, 192: 4, 256: 3}[width]
            (pair,) = wrapper_plans(gate.to_code(rest[-1]))
            assert (pair["cluster_m"], pair["bn"], pair["bk"]) == (2, 256, 256)
            assert pair["epilogue_teams"] == 4 and pair["gated_lane_pairs"]
            assert pair["epilogue_n"] == 32 and pair["idle_exit"]
            # Two accumulators that share the scales' columns: the next
            # tile's products run under a drain.
            assert pair["accumulator_stages"] == 2
        # A placement shares one checked route per row in chunks of 64
        # columns and keeps its weights in the L2; the second start does not
        # retain them. Three products of 128 columns, two 64-column tiles
        # each: no 256-column panel to pair.
        placed = cpu_bind(batched_contraction, placed_operands("cpu", groups=32))
        for workers, width in ((16, 64), (4, 128)):
            full, plain, *rest = menu(placed, workers)
            assert full.config == plain.config | {"cute_scaled_retain_rhs": True}
            assert plain.config["cute_scaled_warp_route"] is True
            assert all(s.config["cute_scaled_cluster_m"] == 1 for s in rest)
            (plan,) = wrapper_plans(placed.to_code(full))
            assert plan["warp_route"] and plan["retain_rhs"]
            assert plan["reuse_row_scale"] and plan["idle_exit"]
            assert plan["row_scale_per_tile"]
            assert (plan["bn"], plan["bk"], plan["epilogue_n"]) == (width, 256, 64)
            assert "epilogue_teams" not in plan


def test_accumulators_of_256_columns_share_the_scales_columns() -> None:
    """Two slots of 256 columns and the scales exceed the 512 columns of
    tensor memory by the scales' own: the slots share that many. A drain
    reads the shared chunks first and gives the stage back behind them."""
    overlap = block_scaled_config.nvfp4_accumulator_overlap
    assert [overlap(256, bk) for bk in (64, 128, 256)] == [12, 24, 48]
    assert overlap(128, 256) == overlap(64, 256) == 0
    fits = block_scaled_config.nvfp4_second_accumulator_fits
    assert all(fits(bn, bk) for bn in (64, 128, 256) for bk in (64, 128, 256))
    assert not fits(192, 256) and not fits(256, 512)
    # Every team's release step against the definition: its last step among
    # the shared ones, or its first step when it has none of them.
    step = block_scaled_runtime._shared_release_step
    for teams in (1, 2, 3, 4):
        for shared in range(8):
            for team in range(teams):
                mine = range(team, 8, teams)
                read = [chunk for chunk in mine if chunk < shared]
                assert step(team, teams, shared) == (read[-1] if read else mine[0])


@pytest.mark.parametrize(
    ("bk", "chunk", "teams", "overlap", "shared"),
    [(256, 32, 4, 48, 2), (256, 64, 2, 48, 1), (128, 32, 1, 24, 1)],
    ids=str,
)
def test_template_lays_out_the_shared_accumulators(
    bk: int, chunk: int, teams: int, overlap: int, shared: int
) -> None:
    cutlass = pytest.importorskip("cutlass")

    def consumer(bn: int, cluster: int) -> block_scaled_runtime.Sm100BlockScaledGemm:
        return block_scaled_runtime.Sm100BlockScaledGemm(
            512,
            512,
            1024,
            bn,
            bk,
            3,
            cluster,
            True,
            148,
            (cutlass.BFloat16,),
            accumulator_stages=2,
            block_scaled_batch_size=3,
            row_prefix_indices=(1, 0),
            fused=dict.fromkeys(("lhs", "rhs"), ("direct", 512)),
            epilogue_n=chunk,
            epilogue_teams=teams if bn == 256 else 1,
        )

    for cluster in (1, 2):
        wide = consumer(256, cluster)
        # One pipeline stage serves both slots; the second starts where the
        # first's shared columns do, and the scales follow it.
        assert (wide.accumulator_overlap, wide.shared_chunks) == (overlap, shared)
        assert (wide.accumulator_pitch, wide.accumulator_ring) == (256 - overlap, 1)
        narrow = consumer(128, cluster)
        assert (narrow.accumulator_overlap, narrow.shared_chunks) == (0, 0)
        assert (narrow.accumulator_pitch, narrow.accumulator_ring) == (128, 2)


# (form, config): the gate's pair on four teams of 32 columns, the
# placement's on two of 64 (also with the pool's mixed row order), a
# placement with PDL on one CTA, and one team reading both chunks of 32.
_SHARED_ACCUMULATORS = {
    "gate-pair": (
        "glu8",
        {
            "cute_scaled_cluster_m": 2,
            "cute_scaled_stages": 4,
            "cute_scaled_epilogue_n": 32,
            "cute_scaled_epilogue_teams": 4,
            "cute_scaled_persistent": "pooled",
            "cute_scaled_gated_lane_pairs": True,
            "cute_scaled_reuse_row_scale": "tile",
        },
    ),
    "placed-pair": (
        "placed",
        {
            "cute_scaled_cluster_m": 2,
            "cute_scaled_stages": 4,
            "cute_scaled_epilogue_n": 64,
            "cute_scaled_epilogue_teams": 2,
            "cute_scaled_persistent": "pooled",
            "cute_scaled_warp_route": True,
        },
    ),
    "placed-pair-mixed-rows": (
        "placed",
        {
            "cute_scaled_cluster_m": 2,
            "cute_scaled_stages": 4,
            "cute_scaled_epilogue_n": 64,
            "cute_scaled_epilogue_teams": 2,
            "cute_scaled_persistent": "pooled",
            "cute_scaled_warp_route": True,
            "cute_scaled_mixed_rows": True,
        },
    ),
    "one-team": ("plain", {"cute_scaled_stages": 3, "cute_scaled_epilogue_n": 32}),
    "placed-dependent": (
        "placed",
        {
            "cute_scaled_stages": 3,
            "cute_scaled_warp_route": True,
            "cute_scaled_reuse_row_scale": "tile",
            "cute_scaled_idle_exit": True,
            "cute_pdl": True,
        },
    ),
}


@pytest.mark.slow
@pytest.mark.parametrize("case", list(_SHARED_ACCUMULATORS))
def test_shared_accumulators_trace_for_the_device(case: str, tmp_path: Path) -> None:
    """Trace the batched consumer with two accumulators of 256 columns for
    SM103 without a device: the dense gate and the row placement on two
    CTAs a tile, a dependent placement on one CTA, and one team that
    drains two shared chunks before it gives the stage back."""
    cutlass = pytest.importorskip("cutlass")
    cute = pytest.importorskip("cutlass.cute")
    driver = pytest.importorskip("cuda.bindings.driver")
    form, overrides = _SHARED_ACCUMULATORS[case]
    kernel = batched_contraction
    if form == "placed":
        call = placed_operands("cpu", m=256, groups=32, columns=512, slots=1024)
    else:
        args = list(batched_operands("cpu", m=256, groups=32, columns=512))
        if form == "glu8":
            kernel = gated_batched_contraction
            args[4] = torch.empty((3, 256, 256), dtype=torch.bfloat16)
        call = (*args, form)
    config = batched_config().config | {
        "cute_scaled_tile_n": 256,
        "cute_scaled_tile_k": 256,
        "cute_scaled_accumulator_stages": 2,
        **overrides,
    }
    with cpu_target():
        bound = cpu_bind(kernel, call)
        (plan,) = wrapper_plans(bound.to_code(Config.from_dict(config)))
    assert (plan["bn"], plan["accumulator_stages"]) == (256, 2)
    assert plan["cluster_m"] == overrides.get("cute_scaled_cluster_m", 1)
    assert plan.get("mixed_rows", False) is overrides.get(
        "cute_scaled_mixed_rows", False
    )
    dtypes = {
        torch.bfloat16: cutlass.BFloat16,
        torch.float32: cutlass.Float32,
        torch.int32: cutlass.Int32,
        torch.int64: cutlass.Int64,
        torch.float8_e4m3fn: cutlass.Float8E4M3FN,
        torch.float4_e2m1fn_x2: cutlass.Uint8,
    }

    def fake(tensor: torch.Tensor) -> object:
        return cute.runtime.make_fake_tensor(
            dtypes[tensor.dtype],
            tuple(tensor.shape),
            tuple(tensor.stride()),
            assumed_align=16,
        )

    a, b, sa, sb, out, row, post, edges = call[:8]
    workspace = cute.runtime.make_fake_tensor(
        cutlass.Uint8, (1,), (1,), assumed_align=16
    )
    operands = [fake(a), fake(b), fake(sa), fake(sb), workspace, fake(out)]
    operands += [cutlass.Float32(1.0), driver.CUstream(0)]
    operands += [fake(edges), fake(row), fake(post)]
    if form == "placed":
        operands += [fake(tensor) for tensor in call[9:12]]
    from cutlass.cutlass_dsl import CuTeDSL

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("CUTE_DSL_ARCH", "sm_103a")
        # The DSL read CUTE_DSL_ARCH when it was imported: set afterwards, the
        # variable leaves the architecture to a getter that asks the CUDA
        # driver, which takes over a minute without a device on a busy
        # machine. Set the getter's backing field as well.
        patch.setattr(CuTeDSL._get_dsl().envar, "_arch", "sm_103a")
        compiled = cute.compile(
            make_block_scaled_entry(plan),
            *operands,
            options=f"--keep-ptx --dump-dir={tmp_path}",
            no_jit_engine=True,
            no_cache=True,
        )
    assert "tcgen05" in str(compiled.ir_module)
    (ptx_path,) = tmp_path.glob("*.ptx")
    ptx = ptx_path.read_text()
    if overrides.get("cute_pdl"):
        # The transform and TMA warps share the entry wait. A successor
        # must not take TMEM columns this CTA still needs to allocate.
        wait = "griddepcontrol.wait"
        release = "griddepcontrol.launch_dependents"
        assert ptx.count(wait) == ptx.count(release) == 1
        assert (
            ptx.index(wait)
            < ptx.index("ld.global")
            < ptx.index("tcgen05.alloc")
            < ptx.index(release)
            < ptx.index("cp.async.bulk.tensor")
        )
    else:
        assert "griddepcontrol" not in ptx
    if plan["cluster_m"] == 2:
        assert (
            "fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster;"
            in ptx
        )
        assert "mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [ra]," in ptx
        assert (
            "mbarrier.try_wait.parity.relaxed.cluster.shared::cta.b64" in ptx
            and "fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster;"
            in ptx
        )
        assert "fence.proxy.async.shared::cta;" not in ptx
    else:
        assert "mbarrier.arrive.relaxed.cluster" not in ptx
        assert "fence.proxy.async::generic.release.sync_restrict" not in ptx
        assert "fence.proxy.async.shared::cta;" in ptx
