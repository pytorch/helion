"""Unit tests for generic FX axis-slicing, carry-slot splitting, and slot annotations."""

from __future__ import annotations

import operator
import re
from typing import TYPE_CHECKING
from typing import Literal
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.device_function import MEMORY_OP_SLOT_OVERRIDE_META
from helion._compiler.device_ir import ForLoopGraphInfo
from helion._compiler.device_ir import annotate_memory_op_slots
from helion._compiler.device_ir import codegen_memory_op_fact_pairs
from helion._compiler.indexing_strategy import SLICE_RDIM_BLOCK_IDS_META
from helion._compiler.triton._fx_slicing import allocate_private_subtile_rdim
from helion._compiler.triton._fx_slicing import analyze_slice
from helion._compiler.triton._fx_slicing import analyze_store
from helion._compiler.triton._fx_slicing import can_slice_elementwise_step
from helion._compiler.triton._fx_slicing import compute_inactive_reduction_block_ids
from helion._compiler.triton._fx_slicing import emit_subtiled_consumer_dot
from helion._compiler.triton._fx_slicing import finalize_rewritten_graphs
from helion._compiler.triton._fx_slicing import has_intervening_impure_ops
from helion._compiler.triton._fx_slicing import is_fresh_non_aliasing_host_tensor
from helion._compiler.triton._fx_slicing import loads_safe_to_relocate_to
from helion._compiler.triton._fx_slicing import store_operands_dominate
from helion._compiler.triton._loop_partition import analyze_for_loop_carry_slot
from helion._compiler.triton._loop_partition import iter_for_loop_carries
from helion._compiler.triton._loop_partition import split_for_loop_carry_slot
from helion._testing import cpu_render_target
from helion._testing import skipIfRefEager
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl
from helion.language import _tracing_ops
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


def _multi_carry_for_loop(
    x: torch.Tensor, bias: torch.Tensor, seqlen: int
) -> tuple[torch.Tensor, torch.Tensor]:
    b, d, n = x.shape
    d = hl.specialize(d)
    final_s = torch.empty([b, d, n], dtype=torch.bfloat16)
    scalar_out = torch.empty([b, n], dtype=torch.float32)
    for tile_b, tile_n in hl.tile([b, n], block_size=[1, None]):
        ib = tile_b.id
        bv = bias[tile_n].to(torch.float32)
        s = hl.zeros([d, tile_n], dtype=torch.float32)
        c2 = hl.zeros([tile_n], dtype=torch.float32)
        for t_i in hl.tile(seqlen, block_size=16):
            s = (
                bv[None, :] * 0.1
                + s * 0.5
                + x[ib, :, tile_n].to(torch.float32)
                + (t_i.id * 0.0)
            )
            c2 = c2 + 1.0
        final_s[ib, :, tile_n] = s.to(torch.bfloat16)
        scalar_out[ib, tile_n] = c2
    return final_s, scalar_out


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
            annotate_memory_op_slots(device_ir)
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
            w1 = analyze_slice(bound.env, w1_node, 1, 128)
            lhs = analyze_slice(bound.env, lhs_node, 1, 128, {prod_dot})
            rhs = analyze_slice(bound.env, rhs_node, 0, 128)
            assert w1 is not None and lhs is not None and rhs is not None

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
                    w1_j = w1.emit(bound.env, start, start + 64, rdim_64, {}, cache)
                    s_j = emit_dot(
                        graph,
                        prod_dot,
                        prod_dot.args[0],
                        w1_j,
                        None,
                        torch.float32,
                        sub_prod_val,
                    )
                    lhs_j = lhs.emit(
                        bound.env, start, start + 64, rdim_64, {prod_dot: s_j}, cache
                    )
                    rhs_j = rhs.emit(bound.env, start, start + 64, rdim_64, {}, cache)
                    pairs.append((rhs_j, lhs_j))
                acc = emit_subtiled_consumer_dot(bound.env, graph, dot_node, 1, pairs)
            dot_node.replace_all_uses_with(acc)
            graph.erase_node(dot_node)
            from helion._compiler.fx_side_effects import is_impure_node

            graph.eliminate_dead_code(is_impure_node=is_impure_node)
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
def test_memory_op_slot_annotations_stack_and_while_visits() -> None:
    """Verify annotation preserves StackTensor store slots and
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

        def _annotate_slots(device_ir: object, _config: helion.Config) -> None:
            from helion._compiler.device_ir import DeviceIR

            assert isinstance(device_ir, DeviceIR)
            expected = codegen_memory_op_fact_pairs(
                device_ir.graphs, device_ir.root_ids
            )
            nodes = annotate_memory_op_slots(device_ir)
            assert not annotate_memory_op_slots(device_ir)
            # While condition load of `limits` is visited twice during codegen.
            visits = [node.meta[MEMORY_OP_SLOT_OVERRIDE_META] for node in nodes]
            assert [len(v) for v in visits if len(v) > 1] == [2]
            assert (
                codegen_memory_op_fact_pairs(device_ir.graphs, device_ir.root_ids)
                == expected
            )

        with patch.object(
            bound.env.backend, "rewrite_codegen_graphs", side_effect=_annotate_slots
        ):
            code_annotated = bound.to_code(cfg)

        assert code_annotated == code_baseline


@skipUnlessBackends(["triton"])
@skipIfRefEager("tests ForLoopGraphInfo carry-slot splitting")
def test_split_for_loop_carry_slot() -> None:
    """Splitting a carry shifts trailing getitems and preserves store slots."""
    with cpu_render_target():
        bound = cpu_bind(
            helion.kernel(_multi_carry_for_loop, static_shapes=True),
            (
                torch.empty(2, 128, 64, dtype=torch.bfloat16),
                torch.empty(64, dtype=torch.bfloat16),
                32,
            ),
        )
        assert bound.host_function is not None
        with bound.env, bound.host_function:
            rdim_64 = allocate_private_subtile_rdim(bound.env, 64)

        def _split_carry(device_ir: object, _config: helion.Config) -> None:
            from helion._compiler.device_ir import DeviceIR

            assert isinstance(device_ir, DeviceIR)
            annotate_memory_op_slots(device_ir)
            root_info = device_ir.graphs[device_ir.root_ids[0]]
            parent_graph = root_info.graph
            loop_node = next(
                n
                for n in parent_graph.nodes
                if n.op == "call_function" and n.target is _tracing_ops._for_loop
            )
            body_info = device_ir.graphs[loop_node.args[0]]
            assert isinstance(body_info, ForLoopGraphInfo)
            body_graph = body_info.graph
            carry, trailing = iter_for_loop_carries(loop_node, body_info)
            # The read-only capture `bv` precedes `s` in the input list only.
            assert (carry.arg_idx, carry.slot_idx) == (1, 0)
            (gi_node,) = carry.getitems
            with parent_graph.inserting_after(gi_node):
                bogus_phi = parent_graph.call_function(
                    _tracing_ops._phi, (trailing.initial, gi_node)
                )
            assert iter_for_loop_carries(loop_node, body_info) == [trailing]
            parent_graph.erase_node(bogus_phi)

            iface = analyze_for_loop_carry_slot(bound.env, carry, 0, 128)
            assert iface is not None
            assert len(iface.post_loop_stores) == 1
            update = analyze_slice(bound.env, carry.update, 0, 128, iface.s_roots)
            assert update is not None

            def _body_rewriter(
                sliced_phs: list[torch.fx.Node], sliced_svars: list[torch.fx.Node]
            ) -> list[torch.fx.Node]:
                out_rets: list[torch.fx.Node] = []
                with body_graph.inserting_before(carry.update):
                    for idx, start in enumerate((0, 64)):
                        s_map = {
                            iface.s_var: sliced_svars[idx],
                            carry.placeholder: sliced_phs[idx],
                        }
                        out_rets.append(
                            update.emit(
                                bound.env, start, start + 64, rdim_64, s_map, {}
                            )
                        )
                return out_rets

            split_for_loop_carry_slot(
                bound.env,
                device_ir,
                iface,
                64,
                rdim_64,
                _body_rewriter,
            )
            # Second carry's getitem index must have shifted from 1 -> 2.
            getitem_indices = sorted(
                u.args[1]
                for u in loop_node.users
                if u.op == "call_function" and u.target is operator.getitem
            )
            assert getitem_indices == [0, 1, 2]
            first, second, shifted = iter_for_loop_carries(loop_node, body_info)
            assert (first.arg_idx, second.arg_idx) == (1, 2)
            assert shifted.arg_idx == trailing.arg_idx + 1
            assert shifted.slot_idx == trailing.slot_idx + 1
            assert shifted.placeholder is trailing.placeholder
            assert shifted.update is trailing.update
            for current in (first, second, shifted):
                assert (
                    body_info.placeholder_to_outer_arg(current.placeholder)
                    is current.initial
                )

            sliced_stores = [
                n
                for n in parent_graph.nodes
                if n.op == "call_function"
                and n.target is memory_ops.store
                and SLICE_RDIM_BLOCK_IDS_META in n.meta
            ]
            assert len(sliced_stores) == 2
            orig_pstore = iface.post_loop_stores[0].store
            for store in sliced_stores:
                assert store.meta[SLICE_RDIM_BLOCK_IDS_META] == {
                    orig_pstore.slice_pos: rdim_64.block_id
                }
                assert (
                    store.meta[MEMORY_OP_SLOT_OVERRIDE_META]
                    == orig_pstore.node.meta[MEMORY_OP_SLOT_OVERRIDE_META]
                )

            finalize_rewritten_graphs(device_ir, [root_info, body_info])

        with (
            patch.object(
                bound.env.backend, "rewrite_codegen_graphs", side_effect=_split_carry
            ),
            patch.object(
                bound.env.backend,
                "inactive_reduction_block_ids",
                side_effect=lambda fn: compute_inactive_reduction_block_ids(
                    fn, {rdim_64.block_id}, {rdim_64.block_id}
                ),
            ),
        ):
            code = bound.to_code(helion.Config(block_sizes=[32]))

        assert "tl.store" in code
        assert "bias" in code


@skipUnlessBackends(["triton"])
@skipIfRefEager("tests FX slicing plans")
def test_deep_pointwise_slice_plan() -> None:
    with cpu_render_target():
        bound = cpu_bind(
            helion.kernel(_fresh_tensor_kernel, static_shapes=True),
            (torch.empty(32, 64),),
        )
        with bound.env:
            graph = torch.fx.Graph()
            root = graph.placeholder("root")
            value = root
            val = torch.empty(32, 64)
            root.meta["val"] = val
            for _ in range(1200):
                value = graph.call_function(torch.ops.aten.neg.default, (value,))
                value.meta["val"] = val
            plan = analyze_slice(bound.env, value, 1, 64, {root})
            assert plan is not None and len(plan.steps) == 1201


@skipUnlessBackends(["triton"])
@skipIfRefEager("tests FX slicing plans")
def test_broadcast_store_slice_axis() -> None:
    with cpu_render_target():
        bound = cpu_bind(
            helion.kernel(_fresh_tensor_kernel, static_shapes=True),
            (torch.empty(32, 64),),
        )
        with bound.env:
            graph = torch.fx.Graph()
            dst = graph.placeholder("dst")
            dst.meta["val"] = torch.empty(2, 64, 64)
            src = graph.placeholder("src")
            src.meta["val"] = torch.empty(64, 64)
            store = graph.call_function(
                memory_ops.store, (dst, [slice(None)] * 3, src, None)
            )
            for axis in (0, 1):
                plan = analyze_store(bound.env, store, axis, 64, {src})
                assert plan is not None and plan.slice_pos == axis + 1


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
            store = analyze_store(b_ok.env, fresh_store, 1, 64)
            assert store is not None
            assert (store.slice_pos, store.start_base) == (1, 0)
            cone_loads = store.value.loads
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
            # For square inputs the shape alone cannot distinguish the slicing axes.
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
                transpose = analyze_slice(b_ok.env, sq_t, 1, 64, {sq}, sliced_axis=0)
                assert transpose is not None
                assert not can_slice_elementwise_step(
                    b_ok.env, bad_sym, 1, 64, {sq}, sliced_axis=0
                )
                assert not transpose.loads
                rdim_32 = allocate_private_subtile_rdim(b_ok.env, 32)
                with b_ok.env.fake_mode:
                    sq_sub = g.placeholder("sq_sub")
                    sq_sub.meta["val"] = torch.empty(
                        rdim_32.var, 64, dtype=torch.float32
                    )
                cloned_sq_t = transpose.emit(b_ok.env, 0, 32, rdim_32, {sq: sq_sub}, {})
                assert tuple(cloned_sq_t.meta["val"].shape) == (64, rdim_32.var)
                with b_ok.env.fake_mode:
                    col_val = torch.empty(64, 1, dtype=torch.float32)
                col = g.placeholder("col")
                col.meta["val"] = col_val
                x = g.call_function(memory_ops.load, (sq, [slice(None), slice(None)]))
                x.meta["val"] = sq_val
                bad_bcast = g.call_function(torch.ops.aten.add.Tensor, (x, col))
                bad_bcast.meta["val"] = sq_val
                assert (
                    analyze_slice(b_ok.env, bad_bcast, 1, 64, {col}, sliced_axis=0)
                    is None
                )

                # Both uses of x share one slice, but x.T needs a second axis.
                # The broadcast load stays in place and must not be checked as moved.
                bias = g.call_function(
                    memory_ops.load, (col, [slice(None), slice(None)])
                )
                bias.meta["val"] = col_val
                xt = g.call_function(torch.ops.aten.permute.default, (x, [1, 0]))
                xt.meta["val"] = sq_val
                pair = g.call_function(torch.ops.aten.add.Tensor, (x, xt))
                pair.meta["val"] = sq_val
                reused = g.call_function(torch.ops.aten.add.Tensor, (pair, x))
                reused.meta["val"] = sq_val
                result = g.call_function(torch.ops.aten.add.Tensor, (reused, bias))
                result.meta["val"] = sq_val
                plan = analyze_slice(b_ok.env, result, 1, 64)
                assert plan is not None and plan.loads == (x, x)
                assert plan.elementwise_region == {result, reused, pair, x, xt}
                transposed = analyze_slice(b_ok.env, xt, 1, 64)
                assert transposed is not None
                assert transposed.elementwise_region == {xt}
                assert transposed.loads == (x,)
                piece = plan.emit(b_ok.env, 32, 64, rdim_32, {}, {})
                assert piece.args[1] is bias
                added, x_piece = piece.args[0].args
                assert added.args[0] is x_piece
                assert x_piece.args[1] == [slice(None), slice(32, 64)]
                assert added.args[1].args[0].args[1] == [slice(32, 64), slice(None)]
