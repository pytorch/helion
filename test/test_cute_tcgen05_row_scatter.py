"""CPU codegen and planning tests for tcgen05 row-scatter sinks
(``tcgen05.row_scatter``).

Covers relaxed ``hl.atomic_add(out, [idx[tile_m], tile_n], chain(acc))`` and
indirect row stores ``cache[pos[tile_m], tile_n] = chain(acc)`` without a GPU.
"""

from __future__ import annotations

import re

import pytest
import torch

import helion
from helion import exc
from helion._compiler.cute.pipeline_smem import pipeline_smem_bytes
from helion._compiler.cute.tcgen05.row_scatter import tcgen05_row_scatter_sinks
from helion._compiler.cute.tcgen05_config import surface as tcgen05_surface
from helion._testing import patch_target_facts
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_codegen import with_index_type
from helion._testing.cute_dense_tcgen05 import gb300_target
import helion.language as hl

pytestmark = [
    skipUnlessBackends(["cute"]),
    pytest.mark.cpu_only,
]


@helion.kernel(backend="cute", static_shapes=True)
def _mm_index_add(
    x: torch.Tensor, w: torch.Tensor, idx: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    n = w.size(0)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_n, tile_k].T)
        hl.atomic_add(out, [idx[tile_m], tile_n], acc.to(x.dtype).to(torch.float32))
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _mm_index_add_bf16_root_cast(
    x: torch.Tensor, w: torch.Tensor, idx: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    n = w.size(0)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_n, tile_k].T)
        hl.atomic_add(out, [idx[tile_m], tile_n], acc.to(torch.bfloat16))
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _mm_index_add_int_root_cast(
    x: torch.Tensor, w: torch.Tensor, idx: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    n = w.size(0)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_n, tile_k].T)
        hl.atomic_add(out, [idx[tile_m], tile_n], acc.to(torch.int32))
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _mm_index_add_relu(
    x: torch.Tensor, w: torch.Tensor, idx: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    n = w.size(0)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_n, tile_k].T)
        hl.atomic_add(out, [idx[tile_m], tile_n], torch.relu(acc))
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _mm_kv_append(
    x: torch.Tensor, w: torch.Tensor, pos: torch.Tensor, cache: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    n = w.size(0)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_n, tile_k].T)
        cache[pos[tile_m], tile_n] = acc.to(cache.dtype)
    return cache


@helion.kernel(backend="cute", static_shapes=True)
def _mm_index_add_acq_rel(
    x: torch.Tensor, w: torch.Tensor, idx: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    n = w.size(0)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_n, tile_k].T)
        hl.atomic_add(out, [idx[tile_m], tile_n], acc, sem="acq_rel")
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _mm_index_add_used_return(
    x: torch.Tensor,
    w: torch.Tensor,
    idx: torch.Tensor,
    out: torch.Tensor,
    old_out: torch.Tensor,
) -> torch.Tensor:
    m, k = x.size()
    n = w.size(0)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_n, tile_k].T)
        old_out[tile_m, tile_n] = hl.atomic_add(out, [idx[tile_m], tile_n], acc)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _mm_index_add_with_tile_store(
    x: torch.Tensor,
    w: torch.Tensor,
    idx: torch.Tensor,
    out: torch.Tensor,
    dense_out: torch.Tensor,
) -> torch.Tensor:
    m, k = x.size()
    n = w.size(0)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_n, tile_k].T)
        dense_out[tile_m, tile_n] = acc.to(x.dtype)
        hl.atomic_add(out, [idx[tile_m], tile_n], acc)
    return out


def test_row_scatter_planning_and_codegen_vectorized_and_scalar() -> None:
    """Row-scatter sinks clear ``kernel_has_atomics``, drop C-ring SMEM,
    exclude M-paired ``bm=512`` and split-K seeds, preserve explicit atomic
    root casts and destination-row bounds checks, and emit vectorized or scalar
    scatter writes across fp32 and bf16."""
    with forbid_cuda_work(), gb300_target(), patch_target_facts(num_sm=152):
        # 1. index_add N=64: vectorized red.global.add.v4.f32, D-less SMEM,
        #    int32 & int64 idx, destination-row bounds check.
        for idx_dtype in (torch.int64, torch.int32):
            x = torch.empty((1024, 256), dtype=torch.bfloat16)
            w = torch.empty((64, 256), dtype=torch.bfloat16)
            idx = torch.empty((1024,), dtype=idx_dtype)
            out = torch.empty((512, 64), dtype=torch.float32)
            bound = _mm_index_add._bind_isolated((x, w, idx, out))
            st = bound.config_spec._cute_tcgen05_config
            assert not st.kernel_has_atomics
            facts = st.pipeline_smem_facts
            assert facts is not None and facts.no_output_ring
            with_c = facts._replace(no_output_ring=False)
            assert pipeline_smem_bytes(
                facts, bm=128, bn=64, bk=64, ab_stages=4, c_stages=2, acc_stages=2
            ) < pipeline_smem_bytes(
                with_c, bm=128, bn=64, bk=64, ab_stages=4, c_stages=2, acc_stages=2
            )
            seeds = bound.config_spec.autotune_seed_configs()
            assert seeds
            src = bound.to_code(seeds[0])
            assert "_cute_red_add_f32_vec(" in src
            assert "tcgen05_scat_roff" in src
            assert "tcgen05_scat_row_ok" in src
            assert "out.shape[0]" in src
            assert "with cute.arch.elect_one():" in src

        # 2. Explicit root cast ``acc.to(bf16)`` into fp32 ``out`` is preserved
        #    (not silently dropped by chain root-cast stripping).
        b_rc = _mm_index_add_bf16_root_cast._bind_isolated((x, w, idx, out))
        src_rc = b_rc.to_code(b_rc.config_spec.autotune_seed_configs()[0])
        assert ".to(cutlass.BFloat16).to(cutlass.Float32)" in src_rc

        # 3. bf16 destination atomic_add: vectorized ``_cute_red_add_bf16_vec``
        #    at N=64 and scalar fallback at odd N=49.
        out_bf16 = torch.empty((512, 64), dtype=torch.bfloat16)
        b_bf16 = _mm_index_add_bf16_root_cast._bind_isolated((x, w, idx, out_bf16))
        src_bf16 = b_bf16.to_code(b_bf16.config_spec.autotune_seed_configs()[0])
        assert "_cute_red_add_bf16_vec(" in src_bf16

        # 4. Large shape (8192x1024x1024): M-paired bm=512 is NOT seeded.
        x_big = torch.empty((8192, 1024), dtype=torch.bfloat16)
        w_big = torch.empty((1024, 1024), dtype=torch.bfloat16)
        idx_big = torch.empty((8192,), dtype=torch.int64)
        out_big = torch.empty((8192, 1024), dtype=torch.float32)
        bound_big = _mm_index_add_relu._bind_isolated((x_big, w_big, idx_big, out_big))
        big_seeds = bound_big.config_spec.autotune_seed_configs()
        assert big_seeds
        assert all(s.config["block_sizes"][0] != 512 for s in big_seeds)
        src_relu = bound_big.to_code(big_seeds[0])
        assert "_cute_red_add_f32_vec(" in src_relu
        assert "cute.where(" in src_relu

        # 5. kv_append N=64: vectorized 16-byte global stores + bounds check.
        cache = torch.empty((2048, 64), dtype=torch.bfloat16)
        bound_kv = _mm_kv_append._bind_isolated((x, w, idx, cache))
        kv_seeds = bound_kv.config_spec.autotune_seed_configs()
        assert kv_seeds
        src_kv = bound_kv.to_code(kv_seeds[0])
        assert "AddressSpace.gmem, assumed_align=16" in src_kv
        assert "cache.shape[0]" in src_kv

        # 6. Small-grid long-K kv_append stays off tcgen05_split_k (default and
        #    all seeds compile cleanly without hitting split-K refusal).
        x_sk = torch.empty((256, 16384), dtype=torch.bfloat16)
        w_sk = torch.empty((1024, 16384), dtype=torch.bfloat16)
        pos_sk = torch.empty((256,), dtype=torch.int64)
        cache_sk = torch.empty((4096, 1024), dtype=torch.bfloat16)
        b_sk = _mm_kv_append._bind_isolated((x_sk, w_sk, pos_sk, cache_sk))
        assert (
            tcgen05_surface.split_k_search_choices(
                b_sk.config_spec._cute_tcgen05_config
            )
            == ()
        )
        b_sk.to_code(b_sk.config_spec.default_config())
        for seed in b_sk.config_spec.autotune_seed_configs()[:4]:
            assert seed.config.get("tcgen05_split_k", 1) == 1
            b_sk.to_code(seed)

        # 7. Width-2 fp32 N=50 (v2 red.global.add) & odd N=49 scalar fallbacks.
        cfg_1cta = helion.Config(
            block_sizes=[128, 64, 64],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=1,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=2,
            tcgen05_acc_stages=2,
            tcgen05_c_stages=2,
            tcgen05_num_epi_warps=4,
        )
        x50 = torch.empty((256, 128), dtype=torch.bfloat16)
        w50 = torch.empty((50, 128), dtype=torch.bfloat16)
        idx50 = torch.empty((256,), dtype=torch.int64)
        out50 = torch.empty((128, 50), dtype=torch.float32)
        src_add50 = _mm_index_add._bind_isolated((x50, w50, idx50, out50)).to_code(
            cfg_1cta
        )
        assert "_cute_red_add_f32_vec(" in src_add50
        assert "2 * _g + 1" in src_add50

        w49 = torch.empty((49, 128), dtype=torch.bfloat16)
        out49 = torch.empty((128, 49), dtype=torch.float32)
        out49_bf16 = torch.empty((128, 49), dtype=torch.bfloat16)
        cache49 = torch.empty((512, 49), dtype=torch.bfloat16)
        src_add49 = _mm_index_add._bind_isolated((x50, w49, idx50, out49)).to_code(
            cfg_1cta
        )
        assert "_cute_red_add_f32_vec(" not in src_add49
        assert "cute.arch.atomic_add(" in src_add49
        src_add49_bf16 = _mm_index_add_bf16_root_cast._bind_isolated(
            (x50, w49, idx50, out49_bf16)
        ).to_code(cfg_1cta)
        assert "_cute_red_add_bf16_vec(" not in src_add49_bf16
        assert "_cute_atomic_add_bf16(" in src_add49_bf16
        src_kv49 = _mm_kv_append._bind_isolated((x50, w49, idx50, cache49)).to_code(
            cfg_1cta
        )
        assert "AddressSpace.gmem, assumed_align=16" not in src_kv49
        assert (
            "(cache.iterator + (tcgen05_scat_roff + cutlass.Int64(_col))).store("
            in src_kv49
        )


def test_row_scatter_negative_guards() -> None:
    """Non-relaxed atomics, integer-cast addends, used atomic return values,
    sibling tile stores, non-unit destination stride, and aliased destination
    storage are not adopted."""
    with forbid_cuda_work(), gb300_target(), patch_target_facts(num_sm=152):
        x = torch.empty((256, 128), dtype=torch.bfloat16)
        w = torch.empty((64, 128), dtype=torch.bfloat16)
        idx = torch.empty((256,), dtype=torch.int64)
        out = torch.empty((128, 64), dtype=torch.float32)

        # 1. Non-relaxed atomic_add keeps kernel_has_atomics=True and is refused.
        b_acq = _mm_index_add_acq_rel._bind_isolated((x, w, idx, out))
        assert b_acq.config_spec._cute_tcgen05_config.kernel_has_atomics
        cfg_2cta = helion.Config(
            block_sizes=[128, 64, 64],
            pid_type="persistent_blocked",
            tcgen05_cta_group="two",
            tcgen05_cluster_m=2,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=2,
            tcgen05_acc_stages=2,
            tcgen05_c_stages=2,
            tcgen05_num_epi_warps=4,
        )
        with pytest.raises(exc.InvalidConfig):
            b_acq.to_code(cfg_2cta)
        cfg_1cta_pers = helion.Config(
            block_sizes=[128, 64, 64],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=1,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=2,
            tcgen05_acc_stages=2,
            tcgen05_c_stages=2,
            tcgen05_num_epi_warps=4,
        )
        assert not b_acq.config_spec.tcgen05.search_enabled
        # Force tcgen05 past search to test the ordering diagnostic.
        b_acq.config_spec.tcgen05.search_enabled = True
        with pytest.raises(exc.BackendUnsupported, match="acq_rel"):
            b_acq.to_code(cfg_1cta_pers)

        # 2. Integer-cast addend (``acc.to(torch.int32)``) is not adopted.
        b_int = _mm_index_add_int_root_cast._bind_isolated((x, w, idx, out))
        assert b_int.config_spec._cute_tcgen05_config.kernel_has_atomics

        # 3. Used return value of atomic_add is not adopted.
        old_out = torch.empty((256, 64), dtype=torch.float32)
        b_used = _mm_index_add_used_return._bind_isolated((x, w, idx, out, old_out))
        assert b_used.config_spec._cute_tcgen05_config.kernel_has_atomics

        # 4. Sibling dense tile store disables D-less row-scatter adoption.
        dense_out = torch.empty((256, 64), dtype=torch.bfloat16)
        b_sib = _mm_index_add_with_tile_store._bind_isolated(
            (x, w, idx, out, dense_out)
        )
        assert b_sib.config_spec._cute_tcgen05_config.kernel_has_atomics

        # 5. Non-unit inner stride on destination (transposed) is not adopted.
        out_col = torch.empty((64, 128), dtype=torch.float32).t()
        b_col = _mm_index_add._bind_isolated((x, w, idx, out_col))
        assert b_col.config_spec._cute_tcgen05_config.kernel_has_atomics
        mma_nodes = [
            n
            for gi in b_col.host_function.device_ir.graphs
            for n in gi.graph.nodes
            if n.op == "call_function" and n.target is torch.ops.aten.addmm.default
        ]
        assert mma_nodes
        assert (
            tcgen05_row_scatter_sinks(
                b_col.host_function.device_ir.graphs, mma_nodes[0]
            )
            == ()
        )

        # 6. Destination sharing storage with an operand (alias) is rejected by
        #    ``_reorderable`` at codegen time (inside ``HostFunction``) and
        #    refused beside warp roles instead of scattering over aliased memory.
        x_alias_buf = torch.empty((256, 128), dtype=torch.bfloat16)
        out_alias = x_alias_buf.view(torch.float32)  # shape (256, 64), aliases x
        b_alias = _mm_index_add._bind_isolated((x_alias_buf, w, idx, out_alias))
        alias_mmas = [
            n
            for gi in b_alias.host_function.device_ir.graphs
            for n in gi.graph.nodes
            if n.op == "call_function" and n.target is torch.ops.aten.addmm.default
        ]
        assert alias_mmas
        with b_alias.env, b_alias.host_function:
            assert (
                tcgen05_row_scatter_sinks(
                    b_alias.host_function.device_ir.graphs, alias_mmas[0]
                )
                == ()
            )
        assert not b_alias.config_spec.tcgen05.search_enabled
        b_alias.config_spec.tcgen05.search_enabled = True
        with pytest.raises(exc.BackendUnsupported):
            b_alias.to_code(cfg_1cta_pers)


def test_lanes_hold_their_other_row_in_the_type_of_the_indices() -> None:
    # A thread has elements of two rows in a tile of 64 rows on one CTA:
    #     scat_row1 = cutlass.Int32(-1)
    #     if c0[i][0] != row:
    #         scat_row1 = c0[i][0]
    # The DSL refuses that where a row is an Int64.
    x = torch.empty((100, 256), dtype=torch.bfloat16)
    w = torch.empty((1000, 256), dtype=x.dtype)
    args = x, w, torch.empty(100, dtype=torch.int64), torch.empty(300, 1000)
    for dtype, name in ((torch.int32, "Int32"), (torch.int64, "Int64")):
        with gb300_target(), forbid_cuda_work():
            bound = with_index_type(_mm_index_add, dtype)._bind_isolated(args)
            values = {
                **bound.config_spec.default_config().config,
                "block_sizes": [64, 128, 64],
                "pid_type": "flat",
                "tcgen05_cluster_m": 1,
            }
            bound.config_spec.normalize(values, _fix_invalid=True)
            assert values["block_sizes"] == [64, 128, 64]
            code = bound.to_code(helion.Config(**values))
        assert re.findall(r"scat_row1 = cutlass\.(\w+)\(", code) == [name, name]
