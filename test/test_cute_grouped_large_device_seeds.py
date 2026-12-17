from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
import inspect
from itertools import pairwise
import re
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch
from torch._inductor.codecache import PyCodeCache

from test._cute_grouped_gemm_split_sizes import _device_split_sizes_kernel
from test.cute_population_contracts import _target

import helion
from helion import exc
from helion._compiler.cute.autotune.heuristics import cute as heuristics
from helion._compiler.cute.cute_mma import analyze_tcgen05_grouped_worklist
from helion._compiler.cute.host_values import validate_static_worklist_call
from helion._compiler.cute.tcgen05_config import smem
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_GROUPED_WORKLIST_MAX_AB_STAGES,
)
from helion._compiler.cute.tcgen05_constants import tcgen05_grouped_worklist_smem_bytes
from helion._testing import DEVICE
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.cute_codegen import with_index_type
from helion._testing.cute_d_shift_gate import d_shift_proposals
from helion._testing.cute_dense_tcgen05 import wrapper_plans
from helion._testing.cute_grouped_gemm import _grouped_offsets_k64
from helion._testing.cute_launcher import MARSHALLED_STEPS
from helion._testing.cute_launcher import marshalled_launch
from helion.autotuner.aot_cache import AOTAutotuneCache
from helion.autotuner.aot_compile import _standalone_call_key
from helion.autotuner.aot_compile import generate_standalone_file
import helion.language as hl

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.cpu_only

SOURCE = "tcgen05_grouped_worklist_source_m_tile"
IMMUTABLE = "tcgen05_grouped_full_allocation_a"
PHYSICAL_K = "tcgen05_grouped_ab_tile_k"
SHIFTED = "tcgen05_grouped_d_shift"
ORIENTATION = "tcgen05_grouped_worklist_orientation"
HEIGHT = "tcgen05_grouped_worklist_mma_m"
ROUNDS = "tcgen05_epi_round_subtiles"
REGISTERS = "tcgen05_consumer_regs"
REALLOCATION = "tcgen05_warp_register_reallocation"


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _grouped_offsets_m128(
    a: torch.Tensor, weights: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    rows, reduction = a.shape
    groups, columns, _ = weights.shape
    # The kernel's author caps the row tile at 128 rows.
    block_m = hl.register_block_size(128)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    out = torch.empty((rows, columns), device=a.device, dtype=a.dtype)
    for group_tile, row_tile, column_tile in hl.tile(
        [groups, rows, columns], block_size=[1, block_m, block_n]
    ):
        group = group_tile.index.sum()
        start = offsets[group]
        extent = offsets[group + 1] - offsets[group]
        row_indices = start + row_tile.index
        valid = row_tile.index < extent
        acc = hl.zeros([row_tile, column_tile], dtype=torch.float32)
        for inner in hl.tile(reduction, block_size=block_k):
            left = hl.load(a, [row_indices, inner], extra_mask=valid[:, None])
            acc = torch.addmm(acc, left, weights[group, column_tile, inner].T)
        hl.store(out, [row_indices, column_tile], acc, extra_mask=valid[:, None])
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _grouped_offsets_into(
    a: torch.Tensor,
    weights: torch.Tensor,
    offsets: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    rows, reduction = a.shape
    groups, columns, _ = weights.shape
    block_m = hl.register_block_size(256)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    for group_tile, row_tile, column_tile in hl.tile(
        [groups, rows, columns], block_size=[1, block_m, block_n]
    ):
        group = group_tile.index.sum()
        start = offsets[group]
        extent = offsets[group + 1] - offsets[group]
        row_indices = start + row_tile.index
        valid = row_tile.index < extent
        acc = hl.zeros([row_tile, column_tile], dtype=torch.float32)
        for inner in hl.tile(reduction, block_size=block_k):
            left = hl.load(a, [row_indices, inner], extra_mask=valid[:, None])
            acc = torch.addmm(acc, left, weights[group, column_tile, inner].T)
        hl.store(
            out,
            [row_indices, column_tile],
            acc.to(out.dtype),
            extra_mask=valid[:, None],
        )
    return out


def _kernel(borrowed: bool = False):
    # A fresh bind is needed when comparing seed-generation policies.
    return helion.kernel(
        (_grouped_offsets_into if borrowed else _grouped_offsets_k64).fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
    )


def test_small_grouped_warp_seeds_survive_the_native_search_surface() -> None:
    args = (
        torch.empty((128, 256), dtype=torch.bfloat16),
        torch.empty((4, 256, 256), dtype=torch.bfloat16),
        torch.tensor([0, 8, 16, 24, 32], dtype=torch.int64),
    )
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(with_index_type(_kernel()), args)
        gen = bound.config_spec.create_config_generation().initial_population_view()
        choices = [
            seed
            for _, seed in gen.seed_flat_config_pairs()
            if seed.get("cute_collective_mma")
            and not seed.get("cute_collective_static_layouts")
        ]
        assert [c["num_threads"] for c in choices] == [[4, 32, 1], [2, 64, 1]]
        assert all(c.get("pid_type") == "flat" for c in choices)
        native = bound.config_spec.compiler_seed_configs[0]
        assert not native.get("cute_collective_mma")
        warp = choices[0]
        _, rebuilt = gen.strict_config_pair(warp)
        assert bound.to_code(warp) == bound.to_code(rebuilt)
        assert "MmaF16BF16Op(" in bound.to_code(rebuilt)


def test_user_warp_seed_survives_disabled_grouped_worklist_heuristics() -> None:
    requested = helion.Config(
        block_sizes=[64, 32, 32],
        num_threads=[4, 32, 1],
        loop_orders=[[0, 1, 2]],
        pid_type="flat",
        cute_collective_mma=True,
    )
    args = (
        torch.empty((128, 256), dtype=torch.bfloat16),
        torch.empty((4, 256, 256), dtype=torch.bfloat16),
        torch.arange(5, dtype=torch.int64) * 32,
    )
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        kernel = helion.kernel(
            _grouped_offsets_k64.fn,
            backend="cute",
            static_shapes=True,
            disable_autotuner_heuristics=True,
            autotune_seed_configs=[requested],
        )
        bound = cpu_bind(with_index_type(kernel), args)
        spec = bound.config_spec
        assert (
            spec.tcgen05.search_enabled
            and spec.tcgen05.grouped_warp_mma_search_supported
        )
        assert not spec.compiler_seed_configs
        gen = spec.create_config_generation().initial_population_view()
        ((flat, configured),) = gen.user_seed_flat_config_pairs(
            bound.settings.autotune_seed_configs
        )
        assert gen.unflatten(flat) == configured
        assert (
            configured["num_threads"] == [4, 32, 1]
            and configured["cute_collective_mma"]
        )
        assert bound.to_code(requested) == bound.to_code(configured)
        assert "nvgpu.warp.MmaF16BF16Op(" in bound.to_code(configured)


@helion.kernel(backend="cute", static_shapes=False)
def _offsets_with_known_rows(
    a: torch.Tensor, weights: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    m, k = a.shape
    m = hl.specialize(m)
    groups, n, k2 = weights.shape
    assert k == k2
    assert groups == 8
    assert offsets.size(0) == 9
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    for group_tile, tm, tn in hl.tile([groups, m, n], block_size=[1, bm, bn]):
        group = group_tile.index.sum()
        start = offsets[group]
        rows = offsets[group + 1] - offsets[group]
        index = start + tm.index
        live = tm.index < rows
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k, block_size=bk):
            lhs = hl.load(a, [index, tk], extra_mask=live[:, None])
            acc = torch.addmm(acc, lhs, weights[group, tn, tk].T)
        hl.store(out, [index, tn], acc.to(out.dtype), extra_mask=live[:, None])
    return out


def test_kernel_without_static_shapes_gets_no_flat_warp_field() -> None:
    """The flat warp fields and seeds are offered to a kernel with static
    shapes, as every worklist this heuristic adds is: the Inductor lowering
    may render a kernel without them for a graph that keeps a stride
    symbolic. The contraction of which only the packed rows are known binds
    without the fields and without a collective seed, and the heuristic does
    not ask the collective site about it."""
    args = (
        torch.empty((128, 256), dtype=torch.bfloat16),
        torch.empty((8, 256, 256), dtype=torch.bfloat16),
        torch.arange(9, dtype=torch.int64) * 16,
    )
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        with patch.object(heuristics, "_grouped_warp_mma_search_supported") as eligible:
            bound = cpu_bind(_offsets_with_known_rows, args)
        eligible.assert_not_called()
        spec = bound.config_spec
        assert not spec.tcgen05.grouped_worklist_traced_strides_hold
        assert not spec.tcgen05.grouped_warp_mma_search_supported
        gen = spec.create_config_generation()
        assert not any(
            config.get("cute_collective_mma")
            for _, config in gen.seed_flat_config_pairs()
        )


def test_packed_row_seed_cutoff_does_not_depend_on_reachable_m_tiles() -> None:
    args = (
        torch.empty((128, 256), dtype=torch.bfloat16),
        torch.empty((4, 256, 256), dtype=torch.bfloat16),
        torch.arange(5, dtype=torch.int64) * 32,
    )
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(with_index_type(_kernel()), args)
        spec = bound.config_spec
        assert bound.host_function is not None
        with bound.env:
            fact = heuristics._tcgen05_grouped_worklist_structural_fact(bound.env)
            assert fact is not None
            analysis = analyze_tcgen05_grouped_worklist(
                bound.env, bound.host_function.device_ir, fact
            )
            assert analysis is not None

            def threads(m: int) -> list[list[int]]:
                hints = analysis.seed_facts._replace(packed_m_hint=m)
                return [
                    c["num_threads"]
                    for c in heuristics._small_grouped_warp_seeds(
                        spec, replace(analysis, seed_facts=hints)
                    )
                ]

            assert threads(256) == [[4, 32, 1], [2, 64, 1]]
            assert threads(257) == []


def test_split_sizes_native_worklist_does_not_admit_the_offsets_warp_family() -> None:
    args = (
        torch.empty((128, 256), dtype=torch.bfloat16),
        torch.empty((8, 256, 256), dtype=torch.bfloat16),
        torch.full((8,), 16, dtype=torch.int32),
    )
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(_device_split_sizes_kernel, args)
        spec = bound.config_spec
        assert (
            spec.tcgen05.search_enabled
            and not spec.tcgen05.grouped_warp_mma_search_supported
        )
        fields = spec.create_config_generation()._flat_fields()
        assert "cute_collective_mma" not in fields
        assert "cute_collective_static_layouts" not in fields
        assert not any(c.get("cute_collective_mma") for c in spec.compiler_seed_configs)


def _matching(seeds, source=256):
    return [
        seed
        for seed in seeds
        if seed.get(SOURCE) == source
        and seed.block_sizes == [256, 128, 64]
        and seed.get(PHYSICAL_K) is None
        and seed.get("tcgen05_cluster_m") == 2
        and seed.get("tcgen05_c_stages") == 2
        and seed.get("tcgen05_consumer_regs") == 256
        and seed.get(IMMUTABLE) is True
        and seed.get(SHIFTED) is not True
        and seed.get(ORIENTATION, "nm") == "nm"
    ]


@pytest.mark.parametrize("rows", [128, 256])
def test_sparse_user_seed_keeps_its_grouped_worklist_pipeline(rows):
    args = (
        torch.empty((rows, 512), dtype=torch.bfloat16),
        torch.empty((8, 1024, 512), dtype=torch.bfloat16),
        torch.arange(9, dtype=torch.int64) * (rows // 8),
    )
    seed = helion.Config(
        block_sizes=[256, 128, 64],
        pid_type="persistent_interleaved",
        tcgen05_grouped_mode="worklist_nm",
        tcgen05_cluster_m=2,
        tcgen05_ab_stages=7,
        tcgen05_acc_stages=2,
        tcgen05_c_stages=2,
        tcgen05_num_epi_warps=4,
    )
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(with_index_type(_kernel()), args)
        gen = bound.config_spec.create_config_generation()
        [(flat, transferred)] = gen.user_seed_flat_config_pairs([seed])
        gen.encode_config(flat)
        assert gen.unflatten(flat) == transferred
        assert transferred.block_sizes == seed.block_sizes
        assert transferred["tcgen05_ab_stages"] == seed["tcgen05_ab_stages"]
        code = bound.to_code(transferred)
        assert code == bound.to_code(seed)
        assert "'device_layout_kind': 'offsets'" in code
        assert "CtaGroup.TWO, (256, 224)" in code and "'ab_stage_count': 7" in code


def _ragged_groups(columns: int = 256, reduction: int = 256, transposed: bool = False):
    """A 256-row buffer of four ragged groups, one of them empty, with weights
    as stored or as the transposed view of ``[groups, reduction, columns]``."""
    weights = torch.empty((4, columns, reduction), dtype=torch.bfloat16)
    if transposed:
        weights = torch.empty((4, reduction, columns), dtype=torch.bfloat16)
        weights = weights.transpose(1, 2)
    return (
        torch.empty((256, reduction), dtype=torch.bfloat16),
        weights,
        torch.tensor([0, 0, 1, 77, 193]),
    )


def _nm_worklist(cluster: int) -> helion.Config:
    return helion.Config(
        block_sizes=[256, 128, 64],
        pid_type="persistent_interleaved",
        tcgen05_grouped_mode="worklist_nm",
        tcgen05_cluster_m=cluster,
        tcgen05_cluster_n=1,
        tcgen05_grouped_worklist_source_m_tile=32 if cluster == 1 else 128,
        tcgen05_ab_stages=5,
        tcgen05_acc_stages=2,
        tcgen05_c_stages=2,
        tcgen05_num_epi_warps=4,
    )


def test_one_cta_worklist_without_reallocation_survives_the_strict_decode() -> None:
    """A full config materializes the grouped consumer-register default (240,
    where a dense kernel's is 256). Without the ``setmaxnreg`` pair either
    default is inert: the compiler's one-CTA seeds (reallocation off, no
    register key) pass the strict decode that compiler refinement, cached
    coverage configs and the coverage transfer run, and a sparse user seed
    survives an override that pins the policy. Any other budget still asks
    for a reallocation that is not emitted."""
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(_kernel(), _ragged_groups())
        spec = bound.config_spec
        generation = spec.create_config_generation()
        seeds = [
            seed
            for seed in spec.compiler_seed_configs
            if seed.get("tcgen05_cluster_m") == 1
            and seed.get(REALLOCATION) is False
            and REGISTERS not in seed.config
        ]
        assert seeds
        for seed in seeds:
            flat = generation.flatten(seed)
            strict = generation.strict_unflatten(flat)
            assert strict[REALLOCATION] is False and REGISTERS not in strict.config
            assert strict == generation.unflatten(flat)
            _flat, transferred = generation.strict_config_pair(strict)
            assert transferred == strict
        seed = seeds[0]
        assert bound.to_code(
            generation.strict_unflatten(generation.flatten(seed))
        ) == bound.to_code(seed)
        pinned = spec.create_config_generation(overrides={REALLOCATION: False})
        [(_flat, kept)] = pinned.user_seed_flat_config_pairs([_nm_worklist(1)])
        assert kept["tcgen05_cluster_m"] == 1 and kept[REALLOCATION] is False
        explicit = dict(_nm_worklist(1).config) | {REALLOCATION: False}
        for inert in (240, 256):
            normalized = spec.normalized_config(
                helion.Config.from_dict(explicit | {REGISTERS: inert})
            )
            assert REGISTERS not in normalized.config
        with pytest.raises(exc.InvalidConfig, match="requires warp register"):
            spec.normalized_config(helion.Config.from_dict(explicit | {REGISTERS: 232}))


def test_search_repairs_a_flat_grid_of_a_device_worklist() -> None:
    """A device worklist's tiles are issued by a persistent worker. The search
    takes a sampled flat grid to that worker and keeps the worklist and its
    MMA choices; the explicit config keeps its refusal."""
    candidate = helion.Config(
        block_sizes=[256, 128, 64],
        pid_type="flat",
        tcgen05_persistence_model="non_persistent",
        tcgen05_grouped_mode="worklist_nm",
        tcgen05_grouped_worklist_source_m_tile=128,
        tcgen05_cluster_m=1,
        tcgen05_cluster_n=1,
        tcgen05_ab_stages=5,
        tcgen05_acc_stages=2,
        tcgen05_c_stages=2,
        tcgen05_num_epi_warps=4,
    )
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(_kernel(), _ragged_groups())
        with pytest.raises(exc.BackendUnsupported, match="persistent_pid"):
            bound.to_code(candidate)
        repaired = dict(candidate.config)
        with bound.env:
            bound.config_spec.normalize(repaired, _fix_invalid=True)
        assert repaired["pid_type"] == "persistent_interleaved"
        assert repaired["tcgen05_persistence_model"] == "static_persistent"
        (worklist,) = (
            plan
            for plan in wrapper_plans(bound.to_code(helion.Config.from_dict(repaired)))
            if plan["kind"] == "tcgen05_grouped_static_persistent"
        )
        assert worklist["source_m_tile"] == 128 and worklist["device_split_sizes"]


def test_search_keeps_an_nm_worklist_on_one_n_peer() -> None:
    """Only an M,N worklist multicasts across N. A sampled second N peer of an
    N,M worklist is dropped before the dense cluster projection reads it, which
    would widen the worklist's logical 128-column tile to 256."""
    config = _nm_worklist(2)
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(_kernel(), _ragged_groups(columns=512, reduction=512))
        candidate = dict(config.config) | {"tcgen05_cluster_n": 2}
        expected = dict(config.config)
        with bound.env:
            bound.config_spec.normalize(candidate, _fix_invalid=True)
            bound.config_spec.normalize(expected, _fix_invalid=True)
        assert candidate == expected
        assert candidate["block_sizes"] == [256, 128, 64]
        assert (candidate["tcgen05_cluster_m"], candidate["tcgen05_cluster_n"]) == (
            2,
            1,
        )
        plans = wrapper_plans(bound.to_code(helion.Config.from_dict(candidate)))
        assert any(plan.get("worklist_metadata") for plan in plans)


@pytest.mark.parametrize(
    "columns,transposed,cluster,immutable",
    [
        (256, False, 2, True),
        # a transposed view has no compact [group * N, K] rows
        (256, True, 2, False),
        # 384 output features are whole 128-row tiles of one CTA, but not
        # whole 256-row tiles of a pair
        (384, False, 2, False),
        (384, False, 1, True),
    ],
)
def test_sampled_immutable_descriptor_follows_the_weight_layout(
    columns: int, transposed: bool, cluster: int, immutable: bool
) -> None:
    """In N,M orientation the grouped weight is the physical A, and its
    immutable descriptor needs compact ``[group * N, K]`` rows over whole
    physical M tiles. Weights that are a transposed view have no such rows,
    and an N that the physical tile does not divide has a partial one: a
    sample keeps its schedule on the mutable descriptor, and the explicit
    config keeps the codegen refusal."""
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(
            _kernel(), _ragged_groups(columns=columns, transposed=transposed)
        )
        spec = bound.config_spec
        generation = spec.create_config_generation()
        requested = spec.normalized_config(
            helion.Config.from_dict(
                dict(_nm_worklist(cluster).config) | {IMMUTABLE: True}
            )
        )
        assert requested[IMMUTABLE] is True
        # the flat decode of a sampled candidate
        recovered = generation.unflatten(generation.flatten(requested))
        assert recovered.get(IMMUTABLE, False) is immutable
        assert generation.unflatten(generation.flatten(recovered)) == recovered
        options = dict(requested.config)
        if not immutable:
            with pytest.raises(exc.BackendUnsupported, match="physical A requires"):
                bound.to_code(requested)
            options.pop(IMMUTABLE)
        # the search may fill other defaults in: compare with the one-key control
        control = generation.unflatten(
            generation.flatten(helion.Config.from_dict(options))
        )
        assert recovered == control
        (group,) = (
            plan
            for plan in wrapper_plans(bound.to_code(recovered))
            if plan["kind"] == "tcgen05_grouped_static_persistent"
        )
        assert group["orientation"] == "nm" and group["cluster_m"] == cluster


def _searched(columns: int, *, shift_proposed: bool):
    """The ragged kernel as a search binds it. The output shift is one of the
    search's coordinates only where the search proposes it
    (``d_shift_proposals``); otherwise a sample is transferred without it."""
    with d_shift_proposals() if shift_proposed else nullcontext():
        return cpu_bind(_kernel(), _ragged_groups(columns=columns))


def test_grouped_offset_pair_respects_an_authored_m128_ceiling():
    args = (
        torch.empty((128, 512), dtype=torch.bfloat16),
        torch.empty((8, 1024, 512), dtype=torch.bfloat16),
        torch.arange(9, dtype=torch.int64) * 16,
    )
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(_grouped_offsets_m128, args)
        spec = bound.config_spec
        axis = spec.block_sizes[0]
        # The kernel's authored 128-row ceiling is never reopened to 256;
        # narrow-carrier worklist seeds keep block_sizes[0] == 128 consistently
        # across all row counts (including size_hint == 128).
        assert axis.max_size == axis.declared_max_size == 128
        assert spec.tcgen05.grouped_carrier_bm == 128
        seeds = heuristics.CuteTcgen05GroupedWorklistHeuristic._seed_configs(
            bound.env, bound.host_function.device_ir
        )
        assert seeds
        worklist_seeds = [
            s for s in seeds if s.get("tcgen05_grouped_mode") == "worklist_nm"
        ]
        assert worklist_seeds
        assert all(s["block_sizes"][0] == 128 for s in worklist_seeds)
        assert all(s["block_sizes"][0] <= 128 for s in seeds)
        assert "'device_layout_dtype': 'torch.int64'" in bound.to_code(
            worklist_seeds[0]
        )

    # A bind with a side store (``owns_every_write=False``) receives no
    # narrow-carrier worklist: branches are judged at 256x128 and
    # ``_eligible_inputs`` rejects narrow carriers, so the bind keeps its
    # scalar default rather than promoting an uncompilable bm=128 seed.
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def _grouped_offsets_m128_branch_side_store(
        a: torch.Tensor,
        weights: torch.Tensor,
        offsets: torch.Tensor,
        seen: torch.Tensor,
        bias: torch.Tensor,
    ) -> torch.Tensor:
        rows, reduction = a.shape
        groups, columns, _ = weights.shape
        block_m = hl.register_block_size(128)
        block_n = hl.register_block_size(128)
        block_k = hl.register_block_size(64)
        out = torch.empty((rows, columns), device=a.device, dtype=a.dtype)
        for group_tile, row_tile, column_tile in hl.tile(
            [groups, rows, columns], block_size=[1, block_m, block_n]
        ):
            group = group_tile.index.sum()
            start = offsets[group]
            extent = offsets[group + 1] - offsets[group]
            row_index = start + row_tile.index
            valid = row_tile.index < extent
            if block_m == 128:
                seen[row_tile] = bias[row_tile]
            acc = hl.zeros([row_tile, column_tile], dtype=torch.float32)
            for inner in hl.tile(reduction, block_size=block_k):
                left = hl.load(a, [row_index, inner], extra_mask=valid[:, None])
                acc = torch.addmm(acc, left, weights[group, column_tile, inner].T)
            hl.store(
                out,
                [row_index, column_tile],
                acc.to(out.dtype),
                extra_mask=valid[:, None],
            )
        return out

    side_args = (
        *args,
        torch.empty((128,), dtype=torch.float32),
        torch.empty((128,), dtype=torch.float32),
    )
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        side_bound = cpu_bind(_grouped_offsets_m128_branch_side_store, side_args)
        assert (
            heuristics.CuteTcgen05GroupedWorklistHeuristic._eligible_inputs(
                side_bound.env, side_bound.host_function.device_ir
            )
            is None
        )
        assert side_bound.config_spec.compiler_default_config is None
        side_bound.to_code(side_bound.config_spec.default_config())


@pytest.mark.parametrize("borrowed", [False, True])
def test_small_masked_row_buffer_keeps_its_tile_and_is_seeded_the_pair(
    borrowed: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A masked device-offset buffer of 128 rows: its row tile is reopened to
    the CTA pair of the N,M worklist, which leads its seeds, and its default
    stays the scalar tile that it has without them. A call without
    autotuning runs the tile it ran, and a search reaches the pair through
    its seeds.

    The pair's plan names the type of the bind's layout, and its launch on
    a layout of another type is refused by name, into a caller's output as
    into the kernel's own: the pair runs on its mutable descriptors there
    too, behind no guard of the launch. The default has no worklist plan:
    its launch on a wider layout is taken, as it was."""

    def operands(rows: int, layout: torch.dtype) -> tuple[torch.Tensor, ...]:
        a = torch.empty((rows, 512), dtype=torch.bfloat16)
        args = [
            a,
            torch.empty((8, 1024, 512), dtype=a.dtype),
            torch.arange(9, dtype=layout) * (rows // 8),
        ]
        if borrowed:
            args.append(torch.empty((rows, 1024), dtype=a.dtype))
        return tuple(args)

    def bind(rows: int, layout: torch.dtype = torch.int64):
        return cpu_bind(with_index_type(_kernel(borrowed)), operands(rows, layout))

    launch = marshalled_launch(monkeypatch)
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = bind(128)
        spec = bound.config_spec
        assert spec.tcgen05.grouped_offset_m_pair_reopened
        # The default is the scalar tile, which the flat search starts from
        # as well: no seed is promoted for the reopened tile ...
        default = spec.default_config()
        assert default.block_sizes == [64, 16, 16]
        assert default.get("tcgen05_grouped_mode") is None
        assert spec.compiler_default_config is None
        assert spec.autotune_reference_config().block_sizes == [64, 16, 16]
        # ... and the pair leads the seeds: the config that a 256-row
        # buffer runs without autotuning.
        pair = spec.compiler_seed_configs[0]
        assert pair.block_sizes == [256, 128, 64]
        assert pair["tcgen05_grouped_mode"] == "worklist_nm"
        assert pair["tcgen05_cluster_m"] == 2 and pair[SOURCE] == 224
        wide = bind(256).config_spec
        assert wide.compiler_default_config == wide.compiler_seed_configs[0] == pair
        code = bound.to_code(pair)
        plans = wrapper_plans(code)
        (group,) = (
            plan
            for plan in plans
            if plan["kind"] == "tcgen05_grouped_static_persistent"
        )
        assert group["device_layout_kind"] == "offsets" and group["m_size"] == 128
        assert (group["orientation"], group["cluster_m"]) == ("nm", 2)
        assert "CtaGroup.TWO, (256, 224)" in code
        position = group["layout_idx"]
        of = {
            dtype: (*(None,) * position, torch.arange(9, dtype=dtype) * 16)
            for dtype in (torch.int32, torch.int64)
        }
        assert group.get("device_layout_dtype") == "torch.int64"
        assert "borrowed_read_layouts" not in group
        assert launch(plans, of[torch.int64]) == MARSHALLED_STEPS
        with pytest.raises(
            exc.BackendUnsupported,
            match="has the element type torch.int32, and its kernel was compiled "
            "for torch.int64",
        ):
            launch(plans, of[torch.int32])
        tile = bound.to_code(default)
        assert "tcgen05_grouped_static_persistent" not in tile
        plans = wrapper_plans(tile) if "_helion_cute_wrapper_plans" in tile else []
        assert launch(plans, of[torch.int32]) == MARSHALLED_STEPS
        # Bound over 32-bit offsets, the default is launched on 64-bit
        # ones whose entries 32 bits hold.
        over32 = bind(128, torch.int32)
        assert over32.config_spec.default_config() == default
        tile = over32.to_code(default)
        plans = wrapper_plans(tile) if "_helion_cute_wrapper_plans" in tile else []
        assert launch(plans, of[torch.int64]) == MARSHALLED_STEPS


@pytest.mark.cuda
@pytest.mark.parametrize("borrowed", [False, True])
def test_small_masked_row_buffer_pair_matches_the_reference_on_device(
    borrowed: bool,
) -> None:
    """The pair that leads the seeds of a 128-row buffer, compiled as a
    search compiles it, and the buffer's default, the scalar tile that a
    call without autotuning runs: each stores the reference's rows."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires Blackwell datacenter tensor cores")
    generator = torch.Generator(device=DEVICE).manual_seed(128)
    # Ternary operands: every product and K256 sum is exact in BF16.
    a = torch.randint(-1, 2, (128, 256), generator=generator, device=DEVICE).bfloat16()
    weights = torch.randint(
        -1, 2, (4, 256, 256), generator=generator, device=DEVICE
    ).bfloat16()
    offsets = torch.zeros(5, dtype=torch.int64, device=DEVICE)
    out = torch.empty_like(a)
    args = (a, weights, offsets, out) if borrowed else (a, weights, offsets)
    kernel = with_index_type(_kernel(borrowed))
    bound = kernel.bind(args)
    default = bound.config_spec.default_config()
    assert default.get("tcgen05_grouped_mode") is None
    pair = bound.config_spec.compiler_seed_configs[0]
    assert pair.block_sizes == [256, 128, 64]
    assert pair["tcgen05_grouped_mode"] == "worklist_nm"
    assert pair["tcgen05_cluster_m"] == 2
    paired = bound.compile_config(pair)
    # Empty, one-row and unaligned groups; live rows short of the buffer; one
    # group that owns it; no live row.
    for ends in (
        [0, 0, 1, 77, 128],
        [0, 33, 33, 34, 101],
        [0, 128, 128, 128, 128],
        [0] * 5,
    ):
        offsets.copy_(torch.tensor(ends, device=DEVICE))
        a.neg_()
        expected = torch.full_like(out, -4096)
        for group, (lo, hi) in enumerate(pairwise(ends)):
            expected[lo:hi] = (a[lo:hi].float() @ weights[group].float().T).to(a.dtype)
        # A returned output owns no row beyond the last group.
        live = 128 if borrowed else ends[-1]
        for launch in (paired, kernel):
            out.fill_(-4096)
            result = launch(*args)
            torch.testing.assert_close(result[:live], expected[:live], rtol=0, atol=0)
    assert bound._config == default


def test_sampled_descriptor_is_judged_on_the_promoted_pair() -> None:
    """The search runs a 224 or 256 row tile on the CTA pair, whatever
    cluster the sample carries, and the pair's physical M tile of 256 output
    features does not divide N=384. The immutable descriptor of such a
    one-CTA sample goes before the output shift, which requires it, is
    judged: the sample decodes to a kernel, and to itself. On N=256 the
    pair's tile divides N and the sample keeps the descriptor, and the shift
    with it in a search that proposes the shift."""
    cases = [
        (columns, kept, proposed)
        for columns, kept in ((384, False), (256, True))
        for proposed in (False, True)
    ]
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        for columns, kept, proposed in cases:
            bound = _searched(columns, shift_proposed=proposed)
            spec = bound.config_spec
            assert spec.tcgen05.grouped_d_shift_supported
            generation = spec.create_config_generation()
            for source in (224, 256):
                sample = _nm_worklist(1)
                sample.config.update({SOURCE: source, IMMUTABLE: True, SHIFTED: True})
                decoded = generation.unflatten(generation.flatten(sample))
                assert decoded["tcgen05_cluster_m"] == 2 and decoded[SOURCE] == source
                assert decoded.get(IMMUTABLE, False) is kept
                assert decoded.get(SHIFTED, False) is (kept and proposed)
                assert spec.normalized_config(decoded) == decoded
                assert generation.unflatten(generation.flatten(decoded)) == decoded
                (group,) = (
                    plan
                    for plan in wrapper_plans(bound.to_code(decoded))
                    if plan["kind"] == "tcgen05_grouped_static_persistent"
                )
                assert group["orientation"] == "nm" and group["cluster_m"] == 2


@pytest.mark.parametrize(("source", "height"), [(None, None), (96, None), (224, 96)])
def test_sampled_descriptor_is_judged_on_the_repaired_row_tile(
    source: int | None, height: int | None
) -> None:
    """A row tile that names no device row tile (``None``, or a value outside
    the choices) is dropped, and the worklist runs on the default 224 rows,
    which the search runs on the CTA pair. The row tile is repaired before
    the options that are judged on it, so the sample decodes as the one that
    omits the key does. On N=384 it loses the immutable descriptor and the
    output shift together. (Repaired behind them, the shift outlived the
    descriptor it requires, and strict normalization and codegen refused the
    decoded config.) On N=256 it keeps both: the config that names the shift
    wherever it is normalized, its flat decode in a search that proposes the
    shift, and the descriptor alone in a search that does not. The flat
    decode hands the pass a ``None`` row tile as an absent key, so ``None``
    reaches it through ``normalize`` on the config itself.

    An MMA height that names no profile (96 on a 224-row tile) hides the
    profile from those options in the same way and is repaired behind them.
    Whatever key does that, the worklist projection settles it: where it drops
    the descriptor, the shift goes with it, and the epilogue rounds, which
    an N,M worklist stores in only with the shift, are judged after that.
    The height is no search field, so it reaches the pass through
    ``normalize`` too."""
    unusable = SOURCE if height is None else HEIGHT

    def sample(*, omit_unusable: bool = False) -> dict[str, object]:
        config = dict(_nm_worklist(1).config)
        config.update({SOURCE: source, IMMUTABLE: True, SHIFTED: True, ROUNDS: 2})
        if height is not None:
            config[HEIGHT] = height
        if omit_unusable:
            config.pop(unusable)
        return config

    cases = [
        (columns, kept, proposed)
        for columns, kept in ((384, False), (256, True))
        for proposed in (False, True)
    ]
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        for columns, kept, proposed in cases:
            bound = _searched(columns, shift_proposed=proposed)
            spec = bound.config_spec
            generation = spec.create_config_generation()
            repaired, omitted = sample(), sample(omit_unusable=True)
            with bound.env:
                spec.normalize(repaired, _fix_invalid=True)
                spec.normalize(omitted, _fix_invalid=True)
            assert repaired == omitted and unusable not in repaired
            assert repaired.get(IMMUTABLE, False) is kept
            assert repaired.get(SHIFTED, False) is kept
            assert repaired.get(ROUNDS, 1) == (2 if kept else 1)
            # (an unusable height reaches the repair through ``normalize``
            # alone, so strict normalization is asked of its result directly)
            strict = helion.Config.from_dict(repaired)
            assert spec.normalized_config(strict) == strict
            # the flat decode of a transferred config
            decoded = generation.unflatten(
                generation.flatten(helion.Config.from_dict(sample()))
            )
            assert decoded["tcgen05_cluster_m"] == 2 and unusable not in decoded.config
            assert decoded.get(IMMUTABLE, False) is kept
            assert decoded.get(SHIFTED, False) is (kept and proposed)
            assert spec.normalized_config(decoded) == decoded
            assert generation.unflatten(generation.flatten(decoded)) == decoded
            # the repaired config and the sample transfer to the same
            # searched config, the fixed point above
            assert (
                generation.unflatten(
                    generation.flatten(helion.Config.from_dict(repaired))
                )
                == decoded
            )
            (group,) = (
                plan
                for plan in wrapper_plans(bound.to_code(decoded))
                if plan["kind"] == "tcgen05_grouped_static_persistent"
            )
            assert group["orientation"] == "nm" and group["cluster_m"] == 2


def test_actual_k1_metadata_adds_deep_immutable_seed_without_changing_the_prefix():
    args = (
        torch.empty((8192, 2048), dtype=torch.bfloat16),
        torch.empty((16, 1536, 2048), dtype=torch.bfloat16),
        torch.arange(17, dtype=torch.int32) * 512,
    )
    original = heuristics._tcgen05_grouped_device_tile_seeds

    def legacy(*arguments, **keywords):
        if (
            keywords["source_m_tile"] in (224, 256)
            and keywords.get("physical_k") is None
        ):
            return []
        return original(*arguments, **keywords)

    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        with (
            patch.object(
                heuristics, "_tcgen05_grouped_device_tile_seeds", side_effect=legacy
            ),
            # The deepest-ring witnesses follow the larger profiles.
            patch.object(
                heuristics, "_tcgen05_grouped_deep_ring_seeds", return_value=[]
            ),
        ):
            before = cpu_bind(_kernel(), args)
            old_seeds = [
                seed
                for seed in before.config_spec.compiler_seed_configs
                if seed.get(ORIENTATION) != "mn"
            ]
            old_default = before.config_spec.compiler_default_config
        bound = cpu_bind(_kernel(), args)
        spec = bound.config_spec
        seeds = spec.compiler_seed_configs
        # The M,N tiles follow every N,M seed, so the additions extend the
        # N,M seeds ahead of them.
        nm = [seed for seed in seeds if seed.get(ORIENTATION) != "mn"]
        mn = [seed for seed in seeds if seed.get(ORIENTATION) == "mn"]
        assert mn and seeds == [*nm, *mn]
        assert nm[: len(old_seeds)] == old_seeds
        assert spec.compiler_default_config == old_default
        assert spec.block_sizes[2].max_size == 64
        expected = _matching(seeds)
        assert len(expected) == 1 and expected[0]["tcgen05_ab_stages"] == 6
        normalized = spec.normalized_config(expected[0])
        assert normalized.block_sizes == [256, 128, 64]
        assert normalized.get(PHYSICAL_K) is None
        code = bound.to_code(normalized)
        assert "'ab_stage_count': 6" in code
        assert "'full_allocation_a': True" in code
        assert "CtaGroup.TWO, (256, 256)" in code
        assert _matching(seeds, source=224)
        generation = spec.create_config_generation()
        transferred = [config for _, config in generation.seed_flat_config_pairs()]
        transferred_match = _matching(transferred)
        assert len(transferred_match) == 1
        assert transferred_match[0]["tcgen05_ab_stages"] == 6
        assert bound.to_code(transferred_match[0]) == code


def test_deepest_ring_witnesses_follow_each_nm_device_profile():
    """Each N,M device profile (CTA group, row tile, physical K block,
    immutable A) is also seeded at the deepest AB ring that its per-CTA
    footprint and the reduction admit, where the established seeds stop
    below it. Seven stages no longer bound these rings: the footprint does,
    as for M,N, and weights that stream from DRAM gain from each stage. The
    established seeds keep their order and the default. The immutable
    profile's bounded D shift is a seed, and so has a deepest ring of its
    own, only in a search that proposes the shift."""
    args = (
        torch.empty((256, 3584), dtype=torch.bfloat16),
        torch.empty((4, 1024, 3584), dtype=torch.bfloat16),
        torch.arange(5, dtype=torch.int64) * 64,
    )
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        for proposed in (False, True):
            with d_shift_proposals() if proposed else nullcontext():
                with patch.object(
                    heuristics, "_tcgen05_grouped_deep_ring_seeds", return_value=[]
                ):
                    before = cpu_bind(with_index_type(_kernel()), args)
                    old_seeds = list(before.config_spec.compiler_seed_configs)
                    old_default = before.config_spec.compiler_default_config
                bound = cpu_bind(with_index_type(_kernel()), args)
                spec = bound.config_spec
                seeds = spec.compiler_seed_configs
                assert spec.compiler_default_config == old_default
                added = [seed for seed in seeds if seed not in old_seeds]
                assert [seed for seed in seeds if seed in old_seeds] == old_seeds

                def profile(seed):
                    return (
                        seed.get("tcgen05_cluster_m"),
                        seed.get(SOURCE),
                        seed.get(IMMUTABLE) is True,
                        seed.get(SHIFTED) is True,
                    )

                deepest = {profile(seed): seed["tcgen05_ab_stages"] for seed in added}
                # one CTA of 32 rows; two CTAs of 128 rows, plain, with
                # immutable A, and that one's bounded D shift where the
                # search proposes it
                assert deepest == {
                    (1, 32, False, False): 10,
                    (2, 128, False, False): 8,
                    (2, 128, True, False): 8,
                } | ({(2, 128, True, True): 8} if proposed else {})
                for seed in added:
                    assert seed.get("tcgen05_grouped_worklist_orientation") is None
                    assert seed.block_sizes == [256, 128, 64]
                    # deeper than every established seed of its profile ...
                    assert seed["tcgen05_ab_stages"] > max(
                        old["tcgen05_ab_stages"]
                        for old in old_seeds
                        if profile(old) == profile(seed)
                        and old.block_sizes == seed.block_sizes
                        and old.get(PHYSICAL_K) is None
                        and old.get("tcgen05_grouped_worklist_orientation") is None
                    )
                    # ... at the last stage that fits
                    cluster_m = seed["tcgen05_cluster_m"]

                    def footprint(ab_stages, seed=seed, cluster_m=cluster_m):
                        return tcgen05_grouped_worklist_smem_bytes(
                            group_count=4,
                            device_split_sizes=True,
                            sched_stage_count=1,
                            bm=128 * cluster_m,
                            bn=seed[SOURCE],
                            bk=64,
                            dtype_bytes=2,
                            output_dtype_bytes=2,
                            ab_stages=ab_stages,
                            acc_stages=2,
                            c_stages=2,
                            cluster_m=cluster_m,
                            immutable_ab_tensormaps=seed.get(IMMUTABLE) is True,
                            immutable_d_tensormap=seed.get(SHIFTED) is True,
                        )

                    assert footprint(seed["tcgen05_ab_stages"]) <= 232448 - 4096
                    assert footprint(seed["tcgen05_ab_stages"] + 1) > 232448 - 4096
                    normalized = spec.normalized_config(seed)
                    assert normalized["tcgen05_ab_stages"] == seed["tcgen05_ab_stages"]
                generation = spec.create_config_generation()
                transferred = [
                    config for _, config in generation.seed_flat_config_pairs()
                ]
                for key, stages in deepest.items():
                    match = [
                        config
                        for config in transferred
                        if profile(config) == key
                        and config["tcgen05_ab_stages"] == stages
                        and config.get("tcgen05_grouped_worklist_orientation") == "nm"
                        and config.get(PHYSICAL_K) is None
                    ]
                    assert match, key
                    if key[2:] == (False, False):
                        code = bound.to_code(match[0])
                        assert f"'ab_stage_count': {stages}" in code
                        assert "'kind': 'tcgen05_grouped_static_persistent'" in code

        # Eight K blocks bound the one-CTA ring before its footprint does.
        short = cpu_bind(
            with_index_type(_kernel()),
            (
                torch.empty((256, 512), dtype=torch.bfloat16),
                torch.empty((4, 1024, 512), dtype=torch.bfloat16),
                torch.arange(5, dtype=torch.int64) * 64,
            ),
        )
        assert {
            seed["tcgen05_ab_stages"]
            for seed in short.config_spec.compiler_seed_configs
            if seed.get("tcgen05_cluster_m") == 1
            and seed.get(SOURCE) == 32
            and seed.get("tcgen05_grouped_worklist_orientation") is None
            and seed["tcgen05_ab_stages"] > 7
        } == {8}


def test_static_aot_keeps_the_helpers_of_a_grouped_worklist(tmp_path: Path) -> None:
    args = (
        torch.empty((256, 3584), dtype=torch.bfloat16),
        torch.empty((4, 1024, 3584), dtype=torch.bfloat16),
        torch.arange(5, dtype=torch.int64) * 64,
    )
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(with_index_type(_kernel()), args)
        with bound.env.without_per_call_facts():
            code = bound.to_code(bound.config_spec.default_config())

    def export(
        source: str, name: str = bound.kernel.name, *, exact: bool = True
    ) -> Path:
        return generate_standalone_file(
            name,
            [source],
            "",
            tmp_path,
            dispatch_keys=[_standalone_call_key(args)] if exact else None,
        )

    published = export(code).read_text()
    for helper in ("tensormap_alloc_class", "_tcgen05_prologue_runtime"):
        (statement,) = (
            line
            for line in code.splitlines()
            if line.startswith(("import ", "from ")) and helper in line
        )
        assert statement in published

    # The user kernel's device name is a prefix of the prologue helper. Its
    # variant suffix belongs only to the generated device function.
    short = export(code.replace(bound.kernel.name, "tc"), "tc").read_text()
    assert "_helion_tc_c0(" in short and "_helion_tc_c0_pro" not in short
    assert "_helion_tc_pro." in short
    # A real bind at the exact helper name also has to work before packaging.
    # Its ordinary device function would shadow the imported module.
    renamed = inspect.getsource(_grouped_offsets_k64.fn).replace(
        "def _grouped_offsets_k64(", "def tc_pro("
    )
    # A source parameter already owns the first alternative.
    renamed = re.sub(r"\ba\b", "_cute_tcgen05_prologue", renamed)
    module = PyCodeCache.load(
        "import torch\nimport helion\nimport helion.language as hl\n" + renamed
    )
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        collision = cpu_bind(with_index_type(module.tc_pro), args)
        collision_code = collision.to_code(collision.config_spec.default_config())
    assert "def _helion_tc_pro(" in collision_code
    assert "_cute_tcgen05_prologue_." in collision_code
    corrected = export(collision_code, "tc_pro").read_text()
    assert "def _helion_tc_pro_c0(" in corrected
    assert "_cute_tcgen05_prologue_." in corrected

    # A user parameter may also have the preferred name on an ordinary kernel.
    parameter = re.sub(
        r"\boffsets\b", "_helion_tc_pro", inspect.getsource(_grouped_offsets_k64.fn)
    )
    module = PyCodeCache.load(
        "import torch\nimport helion\nimport helion.language as hl\n" + parameter
    )
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        original = cpu_bind(with_index_type(module._grouped_offsets_k64), args)
        parameter_code = original.to_code(original.config_spec.default_config())
    assert "_cute_tcgen05_prologue." in parameter_code
    assert "_helion_tc_pro.make_umma_async_pipeline(" not in parameter_code

    with pytest.raises(ValueError, match="unsupported Helion import"):
        export(code, exact=False)

    # The capped persistent grid asks the installed runtime for this helper,
    # which Triton's dependency-free launcher does not embed.
    installed = export(
        code + "\n_grid_capacity = helion.runtime.get_max_active_clusters\n"
    )
    assert "helion.runtime.get_max_active_clusters" in installed.read_text()
    unknown = code.replace("_tcgen05_prologue_runtime as", "_undeclared_helper as")
    with pytest.raises(ValueError, match="unsupported Helion import"):
        export(unknown)


def test_a_bind_that_an_aot_cache_holds_compiles_what_its_export_does():
    """The exact static export and the measured callable use the same guard
    for a deep ring. A rendering without the host entry cannot use it."""
    args = (
        torch.empty((256, 3584), dtype=torch.bfloat16),
        torch.empty((4, 1024, 3584), dtype=torch.bfloat16),
        torch.arange(5, dtype=torch.int64) * 64,
    )
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(with_index_type(_kernel()), args)
        spec = bound.config_spec
        (eight,) = (
            config
            for config in spec.compiler_seed_configs
            if config.get("tcgen05_cluster_m") == 2
            and config.get(SOURCE) == 128
            and config["tcgen05_ab_stages"] == 8
            and config.get(IMMUTABLE) is None
            and config.get(PHYSICAL_K) is None
            and config.get("tcgen05_grouped_worklist_orientation") is None
        )
        default = spec.default_config()
        assert default["tcgen05_ab_stages"] == 7
        assert "'ab_stage_count': 8" in bound.to_code(eight)
        refusal = "tcgen05_ab_stages=8 is more than the 7 stages an N,M worklist"
        with (
            bound.env.without_per_call_facts(),
            pytest.raises(exc.BackendUnsupported, match=refusal),
        ):
            bound.to_code(eight)
        assert bound.env.per_call_facts_enforced
        cache = object.__new__(AOTAutotuneCache)
        cache.kernel = bound
        with patch.object(bound, "_forget_compiled_configs") as forgotten:
            cache._hold_to_exported_code(bound)
            cache._hold_to_exported_code(bound)
        assert forgotten.call_count == 1
        assert bound.env.per_call_facts_released
        assert not bound.env.per_call_facts_enforced
        measured = bound.to_code(eight)
        entry = measured[measured.index(f"def {bound.kernel.name}(") :]
        assert entry.index("_helion_check_static_worklist_call(") < entry.index(
            "torch.empty("
        )
        assert "'ab_stage_count': 8" in measured
        with bound.env.without_per_call_facts(static_aot=True):
            assert bound.to_code(eight) == measured
        with bound.env.without_per_call_facts():
            with pytest.raises(exc.BackendUnsupported, match=refusal):
                bound.to_code(eight)
            with (
                bound.env.without_per_call_facts(static_aot=True),
                pytest.raises(exc.BackendUnsupported, match=refusal),
            ):
                bound.to_code(eight)
        assert eight in spec.compiler_seed_configs
        ordinary = bound.to_code(default)
        assert "'ab_stage_count': 7" in ordinary
        assert "_helion_check_static_worklist_call" not in ordinary


def test_guarded_static_aot_calls_require_plain_tensors_and_their_layouts() -> None:
    class Subclass(torch.Tensor):
        pass

    class Forward(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            raise AssertionError("the guard consulted overridden tensor metadata")

    x = torch.empty((2, 3))
    spec = (("torch.float32", (2, 3), (3, 1), "cpu"),)
    validate_static_worklist_call("project", (x,), spec, (10, 3))
    validate_static_worklist_call("project", (torch.nn.Parameter(x),), spec, (10, 3))
    with pytest.raises(exc.BackendUnsupported, match="layout"):
        validate_static_worklist_call("project", (x.T,), spec, (10, 3))
    with pytest.raises(exc.BackendUnsupported, match="subclass"):
        validate_static_worklist_call(
            "project", (x.as_subclass(Subclass),), spec, (10, 3)
        )
    liar = torch.empty((3, 2)).T
    liar.stride = lambda: (3, 1)
    with pytest.raises(exc.BackendUnsupported, match="overrides a method"):
        validate_static_worklist_call("project", (liar,), spec, (10, 3))

    # Another innocent tensor attribute changes neither its layout nor its methods.
    x.note = "caller metadata"
    validate_static_worklist_call("project", (x,), spec, (10, 3))
    # A real Buffer's instance attributes do not replace any Tensor methods.
    validate_static_worklist_call("project", (torch.nn.Buffer(x),), spec, (10, 3))
    other = torch.empty((2, 3), device=torch.device("meta"))
    mixed = (*spec, ("torch.float32", (2, 3), (3, 1), "meta"))
    with pytest.raises(exc.BackendUnsupported, match="devices differ"):
        validate_static_worklist_call("project", (x, other), mixed, (10, 3))
    with Forward(), pytest.raises(exc.BackendUnsupported, match="torch mode"):
        validate_static_worklist_call("project", (x,), spec, (10, 3))


def test_nm_ring_depth_is_bounded_by_its_footprint_not_by_seven_stages():
    """An N,M worklist ring is as deep as its per-CTA footprint admits, the
    rule the M,N orientation has: eight stages of a 128-row tile and ten of
    a one-CTA 32-row tile render, the 224-row default still ends at seven.
    An explicit config a stage deeper is refused by name of the footprint,
    and a sampled one is clamped to the deepest ring of its profile."""
    args = (
        torch.empty((256, 3584), dtype=torch.bfloat16),
        torch.empty((4, 1024, 3584), dtype=torch.bfloat16),
        torch.arange(5, dtype=torch.int64) * 64,
    )
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(with_index_type(_kernel()), args)
        spec = bound.config_spec
        generation = spec.create_config_generation()

        def seed(cluster_m, source, stages):
            return next(
                config
                for config in spec.compiler_seed_configs
                if config.get("tcgen05_cluster_m") == cluster_m
                and config.get(SOURCE) == source
                and config["tcgen05_ab_stages"] == stages
                and config.get(IMMUTABLE) is None
                and config.get(PHYSICAL_K) is None
                and config.get("tcgen05_grouped_worklist_orientation") is None
            )

        for cluster_m, source, deepest in ((2, 128, 8), (2, 224, 7), (1, 32, 10)):
            base = seed(cluster_m, source, deepest)
            assert f"'ab_stage_count': {deepest}" in bound.to_code(base)
            for stages in (deepest + 1, 12):
                deeper = helion.Config.from_dict(
                    base.config | {"tcgen05_ab_stages": stages}
                )
                with pytest.raises(
                    helion.exc.InvalidConfig,
                    match=f"tcgen05_ab_stages={stages} exceeds the grouped N,M "
                    "worklist per-CTA SMEM footprint",
                ):
                    bound.to_code(deeper)
                clamped = generation.unflatten(generation.flatten(deeper))
                assert clamped["tcgen05_ab_stages"] == deepest
                assert clamped.get(SOURCE) == source
                assert clamped.get("tcgen05_cluster_m") == cluster_m
        # The worklist shape itself still starts at four stages and ends at
        # the largest ring any footprint could hold.
        default_ring = dict(seed(2, 224, 7).config)
        tcgen05 = spec._cute_tcgen05_config
        for stages in (3, TCGEN05_GROUPED_WORKLIST_MAX_AB_STAGES + 1):
            mismatch = smem._grouped_worklist_nm_ab_config_mismatch(
                tcgen05, default_ring, stages
            )
            assert mismatch is not None
            assert "outside the grouped N,M worklist envelope" in mismatch
        assert (
            smem._grouped_worklist_nm_ab_config_mismatch(tcgen05, default_ring, 7)
            is None
        )


@pytest.mark.parametrize("offset_dtype", [torch.int32, torch.int64])
def test_split_sizes_receive_the_same_large_source_device_pipeline(offset_dtype):
    args = (
        torch.empty((2048, 512), dtype=torch.bfloat16),
        torch.empty((8, 512, 512), dtype=torch.bfloat16),
        torch.full((8,), 256, dtype=offset_dtype),
    )
    kernel = helion.kernel(
        _device_split_sizes_kernel.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
    )
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(kernel, args)
        assert bound.config_spec.block_sizes[2].max_size == 64
        seeds = _matching(bound.config_spec.compiler_seed_configs)
        assert seeds
        for seed in seeds:
            normalized = bound.config_spec.normalized_config(seed)
            assert normalized.get(PHYSICAL_K) is None
            assert "'device_layout_kind': 'split_sizes'" in bound.to_code(normalized)


@pytest.mark.parametrize(
    ("groups", "columns", "reduction", "major", "immutable"),
    [
        (16, 1536, 2048, "k", True),
        (16, 160, 2048, "k", False),
        (2048, 256, 4096, "k", False),
        (16, 1536, 2048, "n", False),
    ],
)
def test_large_source_helper_keeps_feature_signed_domain_and_resource_guards(
    groups, columns, reduction, major, immutable
):
    args = (
        torch.empty((512, 256), dtype=torch.bfloat16),
        torch.empty((2, 256, 256), dtype=torch.bfloat16),
        torch.tensor([0, 256, 512], dtype=torch.int32),
    )
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(_kernel(), args)
        seeds = heuristics._tcgen05_grouped_device_tile_seeds(
            bound.config_spec,
            groups=groups,
            n=columns,
            k=reduction,
            b_major=major,
            dtype_bytes=2,
            output_dtype_bytes=2,
            capacity_bytes=232448,
            source_m_tile=256,
        )
        assert seeds
        assert any(seed.get(IMMUTABLE) is True for seed in seeds) == immutable
        for seed in seeds:
            assert seed.block_sizes == [256, 128, 64]
            assert seed.get(PHYSICAL_K) is None
            assert (
                tcgen05_grouped_worklist_smem_bytes(
                    group_count=groups,
                    device_split_sizes=True,
                    sched_stage_count=1,
                    bm=256,
                    bn=256,
                    bk=64,
                    dtype_bytes=2,
                    output_dtype_bytes=2,
                    ab_stages=seed["tcgen05_ab_stages"],
                    acc_stages=2,
                    c_stages=2,
                    cluster_m=2,
                )
                <= 232448
            )


def test_retire_idle_seeds_take_the_family_ring_and_the_direct_ring():
    """Where idle workers can retire, the default source tile's two-CTA
    pipeline is seeded with them twice: on the ring this family's physical
    sizes leave it (six stages of a 3,584-column reduction) under the full
    register grant, and on the worklist's direct ring and register ceiling
    (seven stages, 240), the config a launch whose workers all have work
    runs under. A reduction of four 64-column tiles has one ring."""
    idle_key = "tcgen05_grouped_balanced_workers"
    args = (
        torch.empty((512, 256), dtype=torch.bfloat16),
        torch.empty((2, 256, 256), dtype=torch.bfloat16),
        torch.tensor([0, 256, 512], dtype=torch.int32),
    )
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(_kernel(), args)
        state = bound.config_spec._cute_tcgen05_config

        def rings(supported: bool, reduction: int) -> list[tuple[int, int]]:
            with patch.object(state, "grouped_retire_idle_supported", supported):
                seeds = heuristics._tcgen05_grouped_device_tile_seeds(
                    bound.config_spec,
                    groups=4,
                    n=6144,
                    k=reduction,
                    b_major="k",
                    dtype_bytes=2,
                    output_dtype_bytes=2,
                    capacity_bytes=232448,
                    source_m_tile=224,
                )
            return [
                (seed["tcgen05_ab_stages"], seed["tcgen05_consumer_regs"])
                for seed in seeds
                if seed.get(idle_key) == "retire_idle"
            ]

        assert rings(True, 3584) == [(6, 256), (7, 240)]
        assert rings(True, 256) == [(4, 256)]
        assert rings(False, 3584) == []


def test_retire_idle_direct_ring_stays_inside_shared_memory():
    """The direct ring's seventh stage takes the kilobyte of headroom the
    family's budget keeps. The group tables of 21 groups put it past the
    232,448 bytes of the target, where the key's normalization refuses the
    config: such a bind is seeded with the family ring alone."""
    idle_key = "tcgen05_grouped_balanced_workers"
    groups = 32
    args = (
        torch.empty((32 * groups, 512), dtype=torch.bfloat16),
        torch.empty((groups, 1024, 512), dtype=torch.bfloat16),
        torch.arange(groups + 1, dtype=torch.int32) * 32,
        torch.empty((32 * groups, 1024), dtype=torch.bfloat16),
    )
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(with_index_type(_kernel(borrowed=True)), args)
        spec = bound.config_spec
        assert spec._cute_tcgen05_config.grouped_retire_idle_supported

        def rings(count: int) -> list[tuple[int, int]]:
            seeds = heuristics._tcgen05_grouped_device_tile_seeds(
                spec,
                groups=count,
                n=1024,
                k=512,
                b_major="k",
                dtype_bytes=2,
                output_dtype_bytes=2,
                capacity_bytes=232448,
                source_m_tile=224,
            )
            return [
                (seed["tcgen05_ab_stages"], seed["tcgen05_consumer_regs"])
                for seed in seeds
                if seed.get(idle_key) == "retire_idle"
            ]

        assert rings(20) == [(6, 256), (7, 240)]
        assert rings(21) == [(6, 256)]
        # The bind's own seeds: the family ring renders, and the direct
        # ring, asked for, is refused.
        (idle,) = (
            seed
            for seed in spec.compiler_seed_configs
            if seed.get(idle_key) == "retire_idle"
        )
        assert (idle["tcgen05_ab_stages"], idle["tcgen05_consumer_regs"]) == (6, 256)
        bound.to_code(idle)
        direct = helion.Config(
            **{**idle.config, "tcgen05_ab_stages": 7, "tcgen05_consumer_regs": 240}
        )
        with pytest.raises(exc.InvalidConfig, match="tcgen05_ab_stages=7 exceeds"):
            bound.to_code(direct)
