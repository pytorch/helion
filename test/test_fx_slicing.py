"""Unit tests for generic FX axis-slicing, and slot-pinning primitives."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING
from typing import Literal
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.device_ir import codegen_memory_op_fact_pairs
from helion._compiler.device_ir import snapshot_memory_op_slots
from helion._compiler.triton._fx_slicing import allocate_private_subtile_rdim
from helion._compiler.triton._fx_slicing import attach_untouched_memory_op_slots
from helion._compiler.triton._fx_slicing import can_slice_elementwise_step
from helion._compiler.triton._fx_slicing import can_slice_node
from helion._compiler.triton._fx_slicing import can_slice_store
from helion._compiler.triton._fx_slicing import clone_sliced_node
from helion._compiler.triton._fx_slicing import collect_cloned_loads
from helion._compiler.triton._fx_slicing import compute_inactive_reduction_block_ids
from helion._compiler.triton._fx_slicing import emit_subtiled_consumer_dot
from helion._compiler.triton._fx_slicing import finalize_rewritten_graphs
from helion._compiler.triton._fx_slicing import has_intervening_impure_ops
from helion._compiler.triton._fx_slicing import is_fresh_non_aliasing_host_tensor
from helion._compiler.triton._fx_slicing import loads_safe_to_relocate_to
from helion._compiler.triton._fx_slicing import store_operands_dominate
from helion._testing import cpu_render_target
from helion._testing import skipIfRefEager
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl
from helion.language import matmul_ops
from helion.language import memory_ops

if TYPE_CHECKING:
    from helion.runtime.config import IndexingLiteral
    from helion.runtime.config import LoadCacheModifierLiteral
    from helion.runtime.config import StoreCacheModifierLiteral

pytestmark = pytest.mark.cpu_only


# ---------------------------------------------------------------------------
# Module-level kernels for Helion source inspection
# ---------------------------------------------------------------------------


def _slice_chain_with_rolled_red(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    scale: torch.Tensor,
    z: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.shape
    _, d = w1.shape
    n, _ = w2.shape
    k = hl.specialize(k)
    d = hl.specialize(d)
    out = torch.empty([m, n], dtype=x.dtype)
    z_sum = torch.empty([m], dtype=torch.float32)
    for tile_m, tile_n in hl.tile([m, n]):
        z_sum[tile_m] = z[tile_m, :].sum(dim=-1)
        s = hl.dot(x[tile_m, :], w1[:, :], out_dtype=torch.float32)
        lhs = ((s + scale[tile_m][:, None]) * 0.5).to(x.dtype)
        rhs = w2[tile_n, :].T
        out[tile_m, tile_n] = hl.dot(lhs, rhs, out_dtype=x.dtype)
    return out, z_sum


def _stack_and_while_slots(
    x: torch.Tensor,
    limits: torch.Tensor,
    template: torch.Tensor,
    dev_ptrs: torch.Tensor,
) -> torch.Tensor:
    out = torch.empty_like(x)
    for row in hl.grid(x.size(0)):
        stack = hl.stacktensor_like(template, dev_ptrs[0])
        stack[row, :] = 0.0  # pyrefly: ignore [unsupported-operation]
        acc = x[row, :]
        it = hl.full([], 0, dtype=torch.int32)
        while it < limits[row]:
            acc = acc * 2.0
            it = it + 1
        out[row, :] = acc
    return out


def _fresh_tensor_kernel(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, d = x.shape
    d = hl.specialize(d)
    fresh = x.new_empty([m, d])
    out = torch.empty([m, d], dtype=x.dtype)
    for tile_m in hl.tile(m):
        val = x[tile_m, :] * 2.0
        fresh[tile_m, :] = val
        out[tile_m, :] = val + 1.0
    return fresh, out


def _noop_alias_kernel(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, d = x.shape
    d = hl.specialize(d)
    base = torch.empty([m, d], dtype=x.dtype)
    fresh = base.to(x.dtype)
    for tile_m in hl.tile(m):
        fresh[tile_m, :] = x[tile_m, :]
    return fresh, base


def _caller_arg_tensor_kernel(x: torch.Tensor, buf: torch.Tensor) -> torch.Tensor:
    m, d = x.shape
    d = hl.specialize(d)
    for tile_m in hl.tile(m):
        buf[tile_m, :] = x[tile_m, :]
    return buf


def _host_loop_alias_kernel(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, d = x.shape
    d = hl.specialize(d)
    fresh = torch.empty([m, d], dtype=x.dtype)
    for _ in range(1):
        alias = fresh.view(m, d)
    for tile_m in hl.tile(m):
        fresh[tile_m, :] = x[tile_m, :]
    return fresh, alias


def _kwargs_out_alias_kernel(x: torch.Tensor, buf: torch.Tensor) -> torch.Tensor:
    m, d = x.shape
    d = hl.specialize(d)
    kw = {"out": buf}
    fresh = torch.empty(m, d, dtype=x.dtype, **kw)
    for tile_m in hl.tile(m):
        fresh[tile_m, :] = x[tile_m, :]
    return fresh


def _second_device_read_kernel(x: torch.Tensor) -> torch.Tensor:
    m, d = x.shape
    d = hl.specialize(d)
    fresh = torch.empty([m, d], dtype=x.dtype)
    out = torch.empty([m, d], dtype=x.dtype)
    for tile_m in hl.tile(m):
        fresh[tile_m, :] = x[tile_m, :]
        out[tile_m, :] = fresh[tile_m, :]
    return out


# ---------------------------------------------------------------------------
# Unit Tests
# ---------------------------------------------------------------------------


@skipUnlessBackends(["triton"])
@skipIfRefEager("tests compiler FX slicing and codegen hooks")
def test_per_config_rewrite_rdim_isolation_and_subtiled_dot() -> None:
    """Verify rewrite_codegen_graphs, private slice rdim isolation against a
    matching-width rollable reduction, and fp32 subtiled dot accumulation."""
    with cpu_render_target():
        bound = cpu_bind(
            helion.kernel(_slice_chain_with_rolled_red, static_shapes=True),
            (
                torch.empty(64, 32, dtype=torch.bfloat16),
                torch.empty(32, 128, dtype=torch.bfloat16),
                torch.empty(64, 128, dtype=torch.bfloat16),
                torch.empty(64, dtype=torch.float32),
                torch.empty(64, 64, dtype=torch.float32),
            ),
        )
        assert bound.host_function is not None
        orig_ir = bound.host_function.device_ir
        orig_dot_count = sum(
            1
            for g in orig_ir.graphs
            for n in g.graph.nodes
            if n.op == "call_function" and n.target is matmul_ops.dot
        )
        assert orig_dot_count == 2

        with bound.env, bound.host_function:
            rdim_64 = allocate_private_subtile_rdim(bound.env, 64)
            rdim_32_unused = allocate_private_subtile_rdim(bound.env, 32)
        private_ids = {rdim_64.block_id, rdim_32_unused.block_id}

        def _rewrite(device_ir: object, config: helion.Config) -> None:
            from helion._compiler.device_ir import DeviceIR

            assert isinstance(device_ir, DeviceIR)
            if config.num_stages == 1:
                return
            slots = snapshot_memory_op_slots(device_ir)
            ginfo = device_ir.graphs[device_ir.root_ids[0]]
            graph = ginfo.graph
            dots = [
                n
                for n in graph.nodes
                if n.op == "call_function" and n.target is matmul_ops.dot
            ]
            prod_dot, dot_node = dots[0], dots[1]
            lhs_node, rhs_node = dot_node.args[0], dot_node.args[1]
            w1_node = prod_dot.args[1]
            assert isinstance(lhs_node, torch.fx.Node)
            assert isinstance(rhs_node, torch.fx.Node)
            assert isinstance(w1_node, torch.fx.Node)
            assert can_slice_node(bound.env, w1_node, 1, 128, set())
            assert can_slice_node(bound.env, lhs_node, 1, 128, {prod_dot})
            assert can_slice_node(bound.env, rhs_node, 0, 128, set())

            from helion._compiler.triton._fx_slicing import emit_dot
            from helion._compiler.triton._fx_slicing import node_tensor_val
            from helion._compiler.triton._fx_slicing import replace_shape_dim

            prod_val = node_tensor_val(prod_dot)
            assert prod_val is not None
            sub_prod_val = replace_shape_dim(bound.env, prod_val, 1, rdim_64.var)

            with graph.inserting_before(dot_node):
                pairs: list[tuple[torch.fx.Node, torch.fx.Node]] = []
                for start in (0, 64):
                    cache: dict[tuple[torch.fx.Node, int], torch.fx.Node] = {}
                    w1_j = clone_sliced_node(
                        bound.env,
                        graph,
                        w1_node,
                        1,
                        128,
                        start,
                        start + 64,
                        rdim_64,
                        {},
                        cache,
                        slots,
                    )
                    s_j = emit_dot(
                        graph,
                        prod_dot,
                        prod_dot.args[0],
                        w1_j,
                        None,
                        torch.float32,
                        sub_prod_val,
                    )
                    lhs_j = clone_sliced_node(
                        bound.env,
                        graph,
                        lhs_node,
                        1,
                        128,
                        start,
                        start + 64,
                        rdim_64,
                        {prod_dot: s_j},
                        cache,
                        slots,
                    )
                    rhs_j = clone_sliced_node(
                        bound.env,
                        graph,
                        rhs_node,
                        0,
                        128,
                        start,
                        start + 64,
                        rdim_64,
                        {},
                        cache,
                        slots,
                    )
                    pairs.append((rhs_j, lhs_j))
                acc = emit_subtiled_consumer_dot(bound.env, graph, dot_node, 1, pairs)
            dot_node.replace_all_uses_with(acc)
            graph.erase_node(dot_node)
            from helion._compiler.fx_side_effects import is_impure_node

            graph.eliminate_dead_code(is_impure_node=is_impure_node)
            attach_untouched_memory_op_slots(device_ir, slots)
            finalize_rewritten_graphs(device_ir, [ginfo])

        def _inactive(fn: object) -> frozenset[int]:
            from helion._compiler.device_function import DeviceFunction

            assert isinstance(fn, DeviceFunction)
            return compute_inactive_reduction_block_ids(fn, private_ids, private_ids)

        backend = bound.env.backend
        n_idx = bound.config_spec.indexing.length
        idx_list: list[IndexingLiteral] = [
            "tensor_descriptor" if i % 2 == 0 else "pointer" for i in range(n_idx)
        ]
        with (
            patch.object(backend, "rewrite_codegen_graphs", side_effect=_rewrite),
            patch.object(
                backend, "inactive_reduction_block_ids", side_effect=_inactive
            ),
        ):
            code_split = bound.to_code(
                helion.Config(
                    block_sizes=[32, 32],
                    reduction_loops=[16],
                    num_stages=2,
                    indexing=idx_list,
                )
            )
            code_unsplit = bound.to_code(
                helion.Config(
                    block_sizes=[32, 32],
                    reduction_loops=[16],
                    num_stages=1,
                    indexing=idx_list,
                )
            )

        assert code_split.count("tl.dot(") == 4
        assert code_unsplit.count("tl.dot(") == 2
        # Unused private _RDIM_SIZE_32 must not leak into either signature.
        for code in (code_split, code_unsplit):
            sig_match = re.search(r"def _helion_\w+\(([^)]+)\):", code)
            assert sig_match is not None
            sig = sig_match.group(1)
            body = code[sig_match.end() :]
            for rdim_name in re.findall(r"_RDIM_SIZE_\d+", sig):
                assert rdim_name in body

        # Bind-time DeviceIR remains completely untouched.
        after_dot_count = sum(
            1
            for g in orig_ir.graphs
            for n in g.graph.nodes
            if n.op == "call_function" and n.target is matmul_ops.dot
        )
        assert after_dot_count == 2


@skipUnlessBackends(["triton"])
@skipIfRefEager("tests memory-op slot overrides across StackTensor and while loops")
def test_memory_op_slot_pinning_stack_and_while_visits() -> None:
    """Verify snapshot_memory_op_slots preserves StackTensor store slots and
    per-visit while-condition load slots across codegen."""
    with cpu_render_target():
        bound = cpu_bind(
            helion.kernel(_stack_and_while_slots, static_shapes=True),
            (
                torch.empty(8, 64, dtype=torch.float32),
                torch.empty(8, dtype=torch.int32),
                torch.empty(8, 64, dtype=torch.float32),
                torch.empty(1, dtype=torch.uint64),
            ),
        )
        assert bound.host_function is not None
        spec = bound.config_spec
        n_idx = spec.indexing.length
        n_evict = spec.load_eviction_policies.length

        idx_list: list[IndexingLiteral] = ["pointer"] * (n_idx - 1)
        idx_list.append("block_ptr")
        evict_list: list[Literal["", "first", "last"]] = [""] * (n_evict - 1)
        evict_list.append("first")
        load_cm: list[LoadCacheModifierLiteral] = [
            ".cg" for _ in range(spec.load_cache_modifiers.length)
        ]
        store_cm: list[StoreCacheModifierLiteral] = [
            ".wt" for _ in range(spec.store_cache_modifiers.length)
        ]
        cfg = helion.Config(
            indexing=idx_list,
            load_eviction_policies=evict_list,
            load_cache_modifiers=load_cm,
            store_cache_modifiers=store_cm,
        )

        code_baseline = bound.to_code(cfg)

        def _pin_slots(device_ir: object, _config: helion.Config) -> None:
            from helion._compiler.device_ir import DeviceIR

            assert isinstance(device_ir, DeviceIR)
            slots = snapshot_memory_op_slots(device_ir)
            # While condition load of `limits` is visited twice during codegen.
            multi_visit = [ovs for ovs in slots.values() if len(ovs) > 1]
            assert len(multi_visit) == 1
            assert len(multi_visit[0]) == 2
            expected = codegen_memory_op_fact_pairs(
                device_ir.graphs, device_ir.root_ids
            )
            attach_untouched_memory_op_slots(device_ir, slots)
            assert (
                codegen_memory_op_fact_pairs(device_ir.graphs, device_ir.root_ids)
                == expected
            )

        with patch.object(
            bound.env.backend, "rewrite_codegen_graphs", side_effect=_pin_slots
        ):
            code_pinned = bound.to_code(cfg)

        assert code_pinned == code_baseline


@skipUnlessBackends(["triton"])
@skipIfRefEager("tests host freshness and dominance")
def test_safety_freshness_and_dominance() -> None:
    with cpu_render_target():
        x = torch.empty(32, 64, dtype=torch.bfloat16)
        buf = torch.empty(32, 64, dtype=torch.bfloat16)

        # 1. Positive fresh host tensor + dominance / relocation checks.
        b_ok = cpu_bind(helion.kernel(_fresh_tensor_kernel, static_shapes=True), (x,))
        assert b_ok.host_function is not None
        ir_ok = b_ok.host_function.device_ir
        g_ok = ir_ok.graphs[ir_ok.root_ids[0]].graph
        stores_ok = [
            n
            for n in g_ok.nodes
            if n.op == "call_function" and n.target is memory_ops.store
        ]
        assert len(stores_ok) == 2
        fresh_store, out_store = stores_ok[0], stores_ok[1]
        assert is_fresh_non_aliasing_host_tensor(
            b_ok.env, b_ok.host_function, ir_ok, "fresh", fresh_store
        )
        with b_ok.env, b_ok.host_function:
            assert can_slice_store(b_ok.env, fresh_store, 1, 64) == (1, 0)
            cone_loads = collect_cloned_loads(b_ok.env, fresh_store.args[2], 1, set())
        assert has_intervening_impure_ops(g_ok, fresh_store, out_store, set()) is False
        assert (
            has_intervening_impure_ops(g_ok, out_store, fresh_store, set()) is True
        )  # wrong order
        assert len(cone_loads) == 1
        assert loads_safe_to_relocate_to(g_ok, cone_loads, out_store, {fresh_store})
        assert not loads_safe_to_relocate_to(g_ok, cone_loads, out_store, set())
        node_pos = {n: i for i, n in enumerate(g_ok.nodes)}
        assert store_operands_dominate(node_pos, fresh_store, out_store, set())
        assert not store_operands_dominate(node_pos, out_store, fresh_store, set())

        # 2. Negative freshness cases.
        for kern, args, tname in (
            (_caller_arg_tensor_kernel, (x, buf), "buf"),
            (_noop_alias_kernel, (x,), "fresh"),
            (_host_loop_alias_kernel, (x,), "fresh"),
            (_kwargs_out_alias_kernel, (x, buf), "fresh"),
            (_second_device_read_kernel, (x,), "fresh"),
        ):
            bk = cpu_bind(helion.kernel(kern, static_shapes=True), args)
            assert bk.host_function is not None
            ir = bk.host_function.device_ir
            first_store = next(
                n
                for g in ir.graphs
                for n in g.graph.nodes
                if n.op == "call_function" and n.target is memory_ops.store
            )
            assert not is_fresh_non_aliasing_host_tensor(
                bk.env, bk.host_function, ir, tname, first_store
            )

        with b_ok.env:
            g = torch.fx.Graph()
            # Square            # 4. Square [D, D] pre-sliced node: s + s.T flips axis and must be rejected,
            #    while double transpose s + (s.T).T preserves sliced_axis and succeeds.
            with b_ok.env.fake_mode:
                sq_val = torch.empty(64, 64, dtype=torch.float32)
            sq = g.placeholder("sq")
            sq.meta["val"] = sq_val
            sq_t = g.call_function(torch.ops.aten.permute.default, (sq, [1, 0]))
            sq_t.meta["val"] = sq_val
            sq_tt = g.call_function(torch.ops.aten.permute.default, (sq_t, [1, 0]))
            sq_tt.meta["val"] = sq_val
            bad_sym = g.call_function(torch.ops.aten.add.Tensor, (sq, sq_t))
            bad_sym.meta["val"] = sq_val
            good_sym = g.call_function(torch.ops.aten.add.Tensor, (sq, sq_tt))
            good_sym.meta["val"] = sq_val
            with b_ok.host_function:
                sine = g.call_function(torch.ops.aten.sin.default, (sq,))
                sine.meta["val"] = sq_val
                assert can_slice_elementwise_step(b_ok.env, sine, 1, 64, {sq})
                for unsafe in (
                    g.call_function(torch.ops.aten.sin_.default, (sq,)),
                    g.call_function(torch.ops.aten.sin.out, (sq,), {"out": sq}),
                    g.call_function(torch.ops.aten.positive.default, (sq,)),
                ):
                    unsafe.meta["val"] = sq_val
                    assert not can_slice_elementwise_step(b_ok.env, unsafe, 1, 64, {sq})
                frexp = g.call_function(torch.ops.aten.frexp.Tensor, (sq,))
                frexp.meta["val"] = torch.frexp(sq_val)
                assert not can_slice_elementwise_step(b_ok.env, frexp, 1, 64, {sq})
                assert not can_slice_elementwise_step(b_ok.env, bad_sym, 1, 64, {sq})
                assert can_slice_elementwise_step(b_ok.env, good_sym, 1, 64, {sq})
                # Pre-sliced along axis 0 (`sliced_axis=0`): `sq.T` is sliceable
                # along axis 1, whereas `sq + sq.T` is not.
                assert can_slice_node(b_ok.env, sq_t, 1, 64, {sq}, sliced_axis=0)
                assert not can_slice_elementwise_step(
                    b_ok.env, bad_sym, 1, 64, {sq}, sliced_axis=0
                )
                assert (
                    collect_cloned_loads(b_ok.env, sq_t, 1, {sq}, sliced_axis=0) == []
                )
                rdim_32 = allocate_private_subtile_rdim(b_ok.env, 32)
                with b_ok.env.fake_mode:
                    sq_sub = g.placeholder("sq_sub")
                    sq_sub.meta["val"] = torch.empty(
                        rdim_32.var, 64, dtype=torch.float32
                    )
                cloned_sq_t = clone_sliced_node(
                    b_ok.env,
                    g,
                    sq_t,
                    1,
                    64,
                    0,
                    32,
                    rdim_32,
                    {sq: sq_sub},
                    {},
                    sliced_axis=0,
                )
                assert tuple(cloned_sq_t.meta["val"].shape) == (64, rdim_32.var)
                with b_ok.env.fake_mode:
                    col_val = torch.empty(64, 1, dtype=torch.float32)
                col = g.placeholder("col")
                col.meta["val"] = col_val
                bad_bcast = g.call_function(torch.ops.aten.add.Tensor, (sq, col))
                bad_bcast.meta["val"] = sq_val
                assert not can_slice_node(
                    b_ok.env, bad_bcast, 1, 64, {col}, sliced_axis=0
                )
