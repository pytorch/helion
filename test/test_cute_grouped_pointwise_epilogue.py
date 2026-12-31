"""Tests for grouped tcgen05 worklist pointwise epilogues and scatter-add sinks.

Covers:
1. Composing ``pointwise_epilogue.lower_pointwise_to_tensorssa`` with per-group
   rowvec (``b[group, col]``) and per-row scalar (``rw[row]``) aux loads on
   TMA-stored grouped worklists (``silu``, ``gelu``, ``gelu_tanh``, padded and
   unpadded ``offs``, both M,N and N,M orientations).
2. D-less fp32 scatter-add sinks
   (``hl.atomic_add(out, [tok[row], col], torch.where(valid[:, None], ..., 0.0))``)
   with optional per-group bias, across M,N (alignment-proven vectorized
   ``red.global.add.v4.f32`` and scalar fallback on misaligned views) and N,M
   orientations, ragged ``S`` / ``N`` dimensions (``S=4000, N=2880`` and
   ``S=32``), and CTA-0 ``+0.0`` canonicalization of pre-existing ``-0.0`` in
   row 0 without ``fast_math`` (modulo the single-thread underflow-then-invalid
   residual documented in ``atomic_ops._cute_where_zero_elision``).
3. Soundness declines: non-zero ``where`` false branch, non-relaxed atomics,
   extra foreign atomics beside warp roles, output/aux aliasing, and wrong-axis
   aux broadcasts.
"""

from __future__ import annotations

from copy import deepcopy
import re
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

import helion
from helion._compiler.cute.autotune.heuristics.cute import (
    CuteTcgen05GroupedWorklistHeuristic,
)
from helion._compiler.cute.state import cute_env_state
from helion._compiler.cute.tcgen05_config import surface as tcgen05_surface
from helion._compiler.cute.tcgen05_constants import tcgen05_grouped_worklist_smem_bytes
from helion._testing import DEVICE
from helion._testing import cute_epilogue
from helion._testing import cute_offline
from helion._testing.cute_codegen import HostStorage
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_dense_tcgen05 import require_blackwell_tcgen05_runtime
from helion.autotuner.config_generation import ConfigGeneration
import helion.language as hl
from helion.runtime.cute import launcher

if TYPE_CHECKING:
    from pathlib import Path

    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only


@helion.kernel(static_shapes=True)
def _grouped_bias_act_kernel(
    x: torch.Tensor,
    w: torch.Tensor,
    offsets: torch.Tensor,
    b: torch.Tensor,
    rw: torch.Tensor,
    act_kind: hl.constexpr,
) -> torch.Tensor:
    rows, reduction = x.shape
    groups, columns, _ = w.shape
    block_m = hl.register_block_size(128)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    out = torch.empty([rows, columns], dtype=x.dtype, device=x.device)
    for group_tile, row_tile, col_tile in hl.tile(
        [groups, rows, columns], block_size=[1, block_m, block_n]
    ):
        group = group_tile.index.sum()
        start = offsets[group]
        extent = offsets[group + 1] - offsets[group]
        row_index = start + row_tile.index
        valid = row_tile.index < extent
        acc = hl.zeros([row_tile, col_tile], dtype=torch.float32)
        for inner in hl.tile(reduction, block_size=block_k):
            left = hl.load(x, [row_index, inner], extra_mask=valid[:, None])
            acc = torch.addmm(acc, left, w[group, col_tile, inner].T)
        y = acc.to(x.dtype).to(torch.float32)
        y = (
            (y + b[group, col_tile].to(torch.float32)[None, :])
            .to(x.dtype)
            .to(torch.float32)
        )
        if act_kind == "gelu":
            a = F.gelu(y)
        elif act_kind == "gelu_tanh":
            a = F.gelu(y, approximate="tanh")
        else:
            a = F.silu(y)
        r = hl.load(rw, [row_index], extra_mask=valid)
        hl.store(
            out,
            [row_index, col_tile],
            (a.to(x.dtype).to(torch.float32) * r[:, None]).to(x.dtype),
            extra_mask=valid[:, None],
        )
    return out


@helion.kernel(static_shapes=True)
def _grouped_bias_act_unpadded_kernel(
    x: torch.Tensor,
    w: torch.Tensor,
    offs: torch.Tensor,
    b: torch.Tensor,
    rw: torch.Tensor,
) -> torch.Tensor:
    rows, reduction = x.shape
    groups, columns, _ = w.shape
    block_m = hl.register_block_size(128)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    out = torch.empty([rows, columns], dtype=x.dtype, device=x.device)
    for group_tile, row_tile, col_tile in hl.tile(
        [groups, rows, columns], block_size=[1, block_m, block_n]
    ):
        group = group_tile.index.sum()
        start = hl.load(offs, [group - 1], extra_mask=group > 0)
        extent = offs[group] - start
        row_index = start + row_tile.index
        valid = row_tile.index < extent
        acc = hl.zeros([row_tile, col_tile], dtype=torch.float32)
        for inner in hl.tile(reduction, block_size=block_k):
            left = hl.load(x, [row_index, inner], extra_mask=valid[:, None])
            acc = torch.addmm(acc, left, w[group, col_tile, inner].T)
        y = (
            acc.to(x.dtype).to(torch.float32)
            + b[group, col_tile].to(torch.float32)[None, :]
        )
        r = hl.load(rw, [row_index], extra_mask=valid)
        hl.store(
            out,
            [row_index, col_tile],
            (F.silu(y) * r[:, None]).to(x.dtype),
            extra_mask=valid[:, None],
        )
    return out


@helion.kernel(static_shapes=True)
def _grouped_combine_kernel(
    h: torch.Tensor,
    w2: torch.Tensor,
    offsets: torch.Tensor,
    rw: torch.Tensor,
    tok: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    use_bias: hl.constexpr,
) -> torch.Tensor:
    rows, reduction = h.shape
    groups, columns, _ = w2.shape
    block_m = hl.register_block_size(128)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    for group_tile, row_tile, col_tile in hl.tile(
        [groups, rows, columns], block_size=[1, block_m, block_n]
    ):
        group = group_tile.index.sum()
        start = offsets[group]
        extent = offsets[group + 1] - offsets[group]
        row_index = start + row_tile.index
        valid = row_tile.index < extent
        acc = hl.zeros([row_tile, col_tile], dtype=torch.float32)
        for inner in hl.tile(reduction, block_size=block_k):
            left = hl.load(h, [row_index, inner], extra_mask=valid[:, None])
            acc = torch.addmm(acc, left, w2[group, col_tile, inner].T)
        y = acc.to(h.dtype)
        if use_bias:
            y = (
                y.to(torch.float32) + b[group, col_tile].to(torch.float32)[None, :]
            ).to(h.dtype)
        r = hl.load(rw, [row_index], extra_mask=valid)
        token = hl.load(tok, [row_index], extra_mask=valid)
        hl.atomic_add(
            out,
            [token, col_tile],
            torch.where(valid[:, None], y.to(torch.float32) * r[:, None], 0.0),
        )
    return out


@helion.kernel(static_shapes=True)
def _grouped_combine_nonzero_false_branch(
    h: torch.Tensor,
    w2: torch.Tensor,
    offsets: torch.Tensor,
    rw: torch.Tensor,
    tok: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    rows, reduction = h.shape
    groups, columns, _ = w2.shape
    block_m = hl.register_block_size(128)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    for group_tile, row_tile, col_tile in hl.tile(
        [groups, rows, columns], block_size=[1, block_m, block_n]
    ):
        group = group_tile.index.sum()
        start = offsets[group]
        extent = offsets[group + 1] - offsets[group]
        row_index = start + row_tile.index
        valid = row_tile.index < extent
        acc = hl.zeros([row_tile, col_tile], dtype=torch.float32)
        for inner in hl.tile(reduction, block_size=block_k):
            left = hl.load(h, [row_index, inner], extra_mask=valid[:, None])
            acc = torch.addmm(acc, left, w2[group, col_tile, inner].T)
        r = hl.load(rw, [row_index], extra_mask=valid)
        token = hl.load(tok, [row_index], extra_mask=valid)
        hl.atomic_add(
            out,
            [token, col_tile],
            torch.where(valid[:, None], acc * r[:, None], 1.0),
        )
    return out


@helion.kernel(static_shapes=True)
def _grouped_combine_non_relaxed(
    h: torch.Tensor,
    w2: torch.Tensor,
    offsets: torch.Tensor,
    rw: torch.Tensor,
    tok: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    rows, reduction = h.shape
    groups, columns, _ = w2.shape
    block_m = hl.register_block_size(128)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    for group_tile, row_tile, col_tile in hl.tile(
        [groups, rows, columns], block_size=[1, block_m, block_n]
    ):
        group = group_tile.index.sum()
        start = offsets[group]
        extent = offsets[group + 1] - offsets[group]
        row_index = start + row_tile.index
        valid = row_tile.index < extent
        acc = hl.zeros([row_tile, col_tile], dtype=torch.float32)
        for inner in hl.tile(reduction, block_size=block_k):
            left = hl.load(h, [row_index, inner], extra_mask=valid[:, None])
            acc = torch.addmm(acc, left, w2[group, col_tile, inner].T)
        r = hl.load(rw, [row_index], extra_mask=valid)
        token = hl.load(tok, [row_index], extra_mask=valid)
        hl.atomic_add(
            out,
            [token, col_tile],
            torch.where(valid[:, None], acc * r[:, None], 0.0),
            sem="acq_rel",
        )
    return out


@helion.kernel(static_shapes=True)
def _grouped_combine_extra_atomic(
    h: torch.Tensor,
    w2: torch.Tensor,
    offsets: torch.Tensor,
    rw: torch.Tensor,
    tok: torch.Tensor,
    out: torch.Tensor,
    counter: torch.Tensor,
) -> torch.Tensor:
    rows, reduction = h.shape
    groups, columns, _ = w2.shape
    block_m = hl.register_block_size(128)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    for group_tile, row_tile, col_tile in hl.tile(
        [groups, rows, columns], block_size=[1, block_m, block_n]
    ):
        group = group_tile.index.sum()
        start = offsets[group]
        extent = offsets[group + 1] - offsets[group]
        row_index = start + row_tile.index
        valid = row_tile.index < extent
        acc = hl.zeros([row_tile, col_tile], dtype=torch.float32)
        for inner in hl.tile(reduction, block_size=block_k):
            left = hl.load(h, [row_index, inner], extra_mask=valid[:, None])
            acc = torch.addmm(acc, left, w2[group, col_tile, inner].T)
        r = hl.load(rw, [row_index], extra_mask=valid)
        token = hl.load(tok, [row_index], extra_mask=valid)
        hl.atomic_add(
            out,
            [token, col_tile],
            torch.where(valid[:, None], acc * r[:, None], 0.0),
        )
        hl.atomic_add(counter, [0], 1)
    return out


@helion.kernel(static_shapes=True)
def _grouped_wrong_axis_broadcast_kernel(
    x: torch.Tensor,
    w: torch.Tensor,
    offsets: torch.Tensor,
    rw: torch.Tensor,
) -> torch.Tensor:
    rows, reduction = x.shape
    groups, columns, _ = w.shape
    block_mn = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    out = torch.empty([rows, columns], dtype=x.dtype, device=x.device)
    for group_tile, row_tile, col_tile in hl.tile(
        [groups, rows, columns], block_size=[1, block_mn, block_mn]
    ):
        group = group_tile.index.sum()
        start = offsets[group]
        extent = offsets[group + 1] - offsets[group]
        row_index = start + row_tile.index
        valid = row_tile.index < extent
        acc = hl.zeros([row_tile, col_tile], dtype=torch.float32)
        for inner in hl.tile(reduction, block_size=block_k):
            left = hl.load(x, [row_index, inner], extra_mask=valid[:, None])
            acc = torch.addmm(acc, left, w[group, col_tile, inner].T)
        # Wrong axis: bare 1D row_scalar (broadcasts along trailing dim) on a
        # shared block_mn tile where shapes match so tracing succeeds.
        r = hl.load(rw, [row_index], extra_mask=valid)
        hl.store(
            out,
            [row_index, col_tile],
            (acc * r).to(x.dtype),
            extra_mask=valid[:, None],
        )
    return out


def _split_mn_nm(
    seeds: list[helion.Config],
) -> tuple[list[helion.Config], list[helion.Config]]:
    mn = [c for c in seeds if c.get("tcgen05_grouped_worklist_orientation") == "mn"]
    nm = [c for c in seeds if c.get("tcgen05_grouped_worklist_orientation") != "mn"]
    return mn, nm


@pytest.mark.parametrize("act_kind", ["silu", "gelu", "gelu_tanh"])
def test_grouped_bias_act_seeds_and_codegen_cpu(act_kind: str) -> None:
    with gb300_target(), forbid_cuda_work():
        E, M, K, N = 32, 4096, 512, 768
        x = torch.empty(M, K, dtype=torch.bfloat16)
        w = torch.empty(E, K, N, dtype=torch.bfloat16).transpose(1, 2)
        offs = torch.arange(0, M + 1, M // E, dtype=torch.int32)
        b = torch.empty(E, N, dtype=torch.bfloat16)
        rw = torch.empty(M, dtype=torch.float32)
        bk = _grouped_bias_act_kernel._bind_isolated((x, w, offs, b, rw, act_kind))
        seeds = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
            bk.env, bk.host_function.device_ir
        )
        mn, nm = _split_mn_nm(seeds)
        assert mn and nm
        for cfg in (mn[0], nm[0]):
            code = bk.to_triton_code(cfg)
            assert "_helion_tc_gepi" in code
            assert "tcgen05_bSG_gD" in code


def test_grouped_bias_act_unpadded_offs_codegen_cpu() -> None:
    with gb300_target(), forbid_cuda_work():
        E, M, K, N = 32, 4096, 512, 768
        x = torch.empty(M, K, dtype=torch.bfloat16)
        w = torch.empty(E, K, N, dtype=torch.bfloat16).transpose(1, 2)
        offs = torch.arange(M // E, M + 1, M // E, dtype=torch.int32)
        b = torch.empty(E, N, dtype=torch.bfloat16)
        rw = torch.empty(M, dtype=torch.float32)
        bk = _grouped_bias_act_unpadded_kernel._bind_isolated((x, w, offs, b, rw))
        seeds = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
            bk.env, bk.host_function.device_ir
        )
        mn, nm = _split_mn_nm(seeds)
        assert mn and nm
        code = bk.to_triton_code(mn[0])
        assert "'offsets_implicit_zero': True" in code
        assert "_helion_tc_gepi" in code


@pytest.mark.parametrize(
    ("E", "S", "K", "N", "T", "use_bias"),
    [
        (32, 4096, 512, 768, 1024, False),
        (32, 4096, 512, 768, 1024, True),
        (32, 4000, 2880, 2880, 1000, True),
        (8, 32, 1024, 512, 16, False),
    ],
)
def test_grouped_combine_dless_scatter_seeds_and_codegen_cpu(
    E: int, S: int, K: int, N: int, T: int, use_bias: bool
) -> None:
    with gb300_target(), forbid_cuda_work():
        h = torch.empty(S, K, dtype=torch.bfloat16)
        w2 = torch.empty(E, K, N, dtype=torch.bfloat16).transpose(1, 2)
        offs = torch.arange(0, S + 1, max(1, S // E), dtype=torch.int32)[: E + 1]
        rw = torch.empty(S, dtype=torch.float32)
        tok = torch.zeros(S, dtype=torch.int32)
        b = torch.empty(E, N, dtype=torch.bfloat16)
        out = torch.empty(T, N, dtype=torch.float32)
        bk = _grouped_combine_kernel._bind_isolated(
            (h, w2, offs, rw, tok, b, out, use_bias)
        )
        seeds = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
            bk.env, bk.host_function.device_ir
        )
        mn, nm = _split_mn_nm(seeds)
        assert mn and nm
        # Verify search-repair preserves narrow carrier block sizes (S=32, N=2880).
        repaired = deepcopy(mn[0])
        bk.config_spec.normalize(repaired, _fix_invalid=True)
        assert repaired["block_sizes"][0] == bk.config_spec.tcgen05.grouped_carrier_bm
        assert repaired["block_sizes"][1] == bk.config_spec.tcgen05.grouped_carrier_bn
        code_mn = bk.to_triton_code(mn[0])
        assert "_helion_tc_gepi.scatter_add_row_v4" in code_mn
        assert "tcgen05_bSG_gD" not in code_mn
        # Aligned contiguous out proves v4 vectorization; fast_math=False emits
        # one-shot row-0 +0.0 canonicalization from CTA 0.
        assert re.search(r"scatter_add_row_v4\([^\n]*, True\)", code_mn)
        assert "_helion_tc_gepi.scatter_add_row0_zeros_once(" in code_mn
        code_nm = bk.to_triton_code(nm[0])
        assert "_helion_tc_gepi.scatter_add_by_coords_nm" in code_nm
        assert "tcgen05_bSG_gD" not in code_nm

        # Verify CLC and (when avg_rows <= 128) 1-CTA M,N scatter-add seeds render.
        clc_mn = [
            s
            for s in mn
            if s.config.get("tcgen05_persistence_model") == "clc_persistent"
        ]
        assert clc_mn
        code_clc = bk.to_triton_code(clc_mn[0])
        assert "_helion_tc_gepi.scatter_add_row_v4" in code_clc
        assert "'grouped_mailbox_clc': True" in code_clc
        assert "cute.arch.grid_dim()[2]" in code_clc
        if S / E <= 128.0:
            one_cta_mn = [
                s
                for s in mn
                if s.config.get("tcgen05_cluster_m") == 1
                and s.config.get("tcgen05_grouped_worklist_source_m_tile") == 128
            ]
            assert one_cta_mn
            code_1cta = bk.to_triton_code(one_cta_mn[0])
            assert "_helion_tc_gepi.scatter_add_row_v4" in code_1cta


def _footprint(groups: int, stages: int) -> int:
    """The price of a pair's 256 x 256 tile whose rows add up."""
    return tcgen05_grouped_worklist_smem_bytes(
        group_count=groups,
        device_split_sizes=True,
        sched_stage_count=1,
        bm=256,
        bn=256,
        bk=64,
        dtype_bytes=2,
        ab_stages=stages,
        acc_stages=2,
        c_stages=2,
        cluster_m=2,
        orientation="mn",
        output_staging="registers",
    )


def _combine_on_the_host(groups: int, use_bias: bool) -> tuple[object, ...]:
    S, K, N, T = 8192, 512, 256, 512
    return (
        torch.empty(S, K, dtype=torch.bfloat16),
        torch.empty(groups, K, N, dtype=torch.bfloat16).transpose(1, 2),
        torch.zeros(groups + 1, dtype=torch.int32),
        torch.empty(S),
        torch.zeros(S, dtype=torch.int32),
        torch.empty(groups, N, dtype=torch.bfloat16),
        torch.empty(T, N),
        use_bias,
    )


def _pair_config(bound: BoundKernel, stages: int) -> helion.Config:
    """The config of a pair's 256 x 256 tile, with the maps of the inputs that a launch
    rewrites for each group."""
    mn, _ = _split_mn_nm(list(bound.config_spec.compiler_seed_configs))
    seed = next(
        c.config
        for c in mn
        if c["tcgen05_grouped_worklist_source_m_tile"] == 256
        and c["tcgen05_grouped_worklist_mma_n"] == 256
        and c["tcgen05_ab_stages"] == 6
    )
    return helion.Config.from_dict(
        seed | {"tcgen05_grouped_full_allocation_a": False, "tcgen05_ab_stages": stages}
    )


def _shared_bytes(code: str, args: tuple[object, ...], folder: Path) -> int:
    """What ptxas allocates for the kernel."""
    source = folder / "combine.py"
    source.write_text(code)
    host = [
        arg.as_subclass(HostStorage) if isinstance(arg, torch.Tensor) else arg
        for arg in args
    ]
    maps = torch.empty((152, 3, 128), dtype=torch.uint8).as_subclass(HostStorage)
    with patch.object(
        launcher, "_tcgen05_grouped_dynamic_tensormap_workspace", return_value=maps
    ):
        (cubin,) = cute_offline.offline_cubins(
            source,
            _grouped_combine_kernel.name,
            host,
            target=cute_epilogue.gb300_render_target,
            arch="sm_103a",
            num_sm=152,
        )
    # (without the 1024 bytes that it adds, which the capacity does not count)
    (shared,) = cute_offline.cubin_shared_bytes(cubin).values()
    return shared - 1024


def test_grouped_footprint_is_what_ptxas_lays_out(tmp_path: Path) -> None:
    """The kernel declares the array of its last allocation first. In the order of the
    allocations, seven stages beside 129 groups would be 232432 bytes and fit, where
    ptxas counts 232452 of the 232448 and refuses them."""
    args = _combine_on_the_host(129, use_bias=False)
    with cute_epilogue.gb300_render_target():
        bound = _grouped_combine_kernel._bind_isolated(args)
        code = bound.to_triton_code(_pair_config(bound, 6))
        assert _footprint(129, 7) == 232452
        with pytest.raises(helion.exc.InvalidConfig, match="per-CTA SMEM footprint"):
            bound.to_triton_code(_pair_config(bound, 7))
    assert _shared_bytes(code, args, tmp_path) == _footprint(129, 6)


def test_grouped_scatter_misaligned_out_falls_back_to_scalar_cpu() -> None:
    """A misaligned row stride (``N + 1``) must disable ``red.global.add.v4.f32``."""
    with gb300_target(), forbid_cuda_work():
        E, S, K, N, T = 8, 2048, 512, 512, 512
        h = torch.empty(S, K, dtype=torch.bfloat16)
        w2 = torch.empty(E, K, N, dtype=torch.bfloat16).transpose(1, 2)
        offs = torch.arange(0, S + 1, S // E, dtype=torch.int32)
        rw = torch.empty(S, dtype=torch.float32)
        tok = torch.zeros(S, dtype=torch.int32)
        b = torch.empty(E, N, dtype=torch.bfloat16)
        out_misaligned = torch.empty(T, N + 1, dtype=torch.float32)[:, :N]
        bk = _grouped_combine_kernel._bind_isolated(
            (h, w2, offs, rw, tok, b, out_misaligned, False)
        )
        mn, _ = _split_mn_nm(
            CuteTcgen05GroupedWorklistHeuristic._seed_configs(
                bk.env, bk.host_function.device_ir
            )
        )
        assert mn
        code_mn = bk.to_triton_code(mn[0])
        assert "scatter_add_row_v4(" in code_mn
        # use_vec4=False for misaligned row stride!
        assert re.search(r"scatter_add_row_v4\([^\n]*, False\)", code_mn)


def test_grouped_epilogue_declines_unsound_forms_cpu() -> None:
    with gb300_target(), forbid_cuda_work():
        E, S, K, N, T = 8, 2048, 512, 512, 512
        h = torch.empty(S, K, dtype=torch.bfloat16)
        w2 = torch.empty(E, K, N, dtype=torch.bfloat16).transpose(1, 2)
        offs = torch.arange(0, S + 1, S // E, dtype=torch.int32)
        rw = torch.empty(S, dtype=torch.float32)
        tok = torch.zeros(S, dtype=torch.int32)
        b = torch.empty(E, N, dtype=torch.bfloat16)
        out = torch.empty(T, N, dtype=torch.float32)
        counter = torch.zeros(1, dtype=torch.int32)

        # 1. Non-zero where false branch
        bk1 = _grouped_combine_nonzero_false_branch._bind_isolated(
            (h, w2, offs, rw, tok, out)
        )
        assert (
            CuteTcgen05GroupedWorklistHeuristic._seed_configs(
                bk1.env, bk1.host_function.device_ir
            )
            == []
        )

        # 2. Non-relaxed atomic_add
        bk2 = _grouped_combine_non_relaxed._bind_isolated((h, w2, offs, rw, tok, out))
        assert (
            CuteTcgen05GroupedWorklistHeuristic._seed_configs(
                bk2.env, bk2.host_function.device_ir
            )
            == []
        )

        # 3. Extra foreign atomic beside warp roles
        bk3 = _grouped_combine_extra_atomic._bind_isolated(
            (h, w2, offs, rw, tok, out, counter)
        )
        assert (
            CuteTcgen05GroupedWorklistHeuristic._seed_configs(
                bk3.env, bk3.host_function.device_ir
            )
            == []
        )

        # 4. Output aliasing aux input (rw viewed from out's storage)
        rw_aliased = out.view(-1)[:S]
        bk4 = _grouped_combine_kernel._bind_isolated(
            (h, w2, offs, rw_aliased, tok, b, out, False)
        )
        assert (
            CuteTcgen05GroupedWorklistHeuristic._seed_configs(
                bk4.env, bk4.host_function.device_ir
            )
            == []
        )

        # 5. Wrong-axis broadcast (row_scalar broadcast via [None, :])
        bk5 = _grouped_wrong_axis_broadcast_kernel._bind_isolated((h, w2, offs, rw))
        assert (
            CuteTcgen05GroupedWorklistHeuristic._seed_configs(
                bk5.env, bk5.host_function.device_ir
            )
            == []
        )


def test_grouped_epilogue_1cta_mn_and_clc_seeds_cpu() -> None:
    with gb300_target(), forbid_cuda_work():
        E, S, K, N = 8, 512, 512, 1024
        x = torch.empty(S, K, dtype=torch.bfloat16)
        w = torch.empty(E, K, N, dtype=torch.bfloat16).transpose(1, 2)
        offs = torch.arange(0, S + 1, S // E, dtype=torch.int32)
        b = torch.empty(E, N, dtype=torch.bfloat16)
        rw = torch.empty(S, dtype=torch.float32)

        bk = _grouped_bias_act_kernel._bind_isolated((x, w, offs, b, rw, "silu"))
        seeds = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
            bk.env, bk.host_function.device_ir
        )
        one_cta_mn = [
            s
            for s in seeds
            if s.config.get("tcgen05_grouped_worklist_orientation") == "mn"
            and s.config.get("tcgen05_cluster_m") == 1
            and s.config.get("tcgen05_grouped_worklist_source_m_tile") == 128
            and s.config.get("tcgen05_grouped_worklist_mma_n") == 128
        ]
        clc_mn = [
            s
            for s in seeds
            if s.config.get("tcgen05_grouped_worklist_orientation") == "mn"
            and s.config.get("tcgen05_persistence_model") == "clc_persistent"
        ]
        assert one_cta_mn
        assert clc_mn
        code_1cta = bk.to_triton_code(one_cta_mn[0])
        assert "_helion_tc_gepi.load_rowvec_slice" in code_1cta
        assert "'full_allocation_b_rank3': True" in code_1cta
        assert code_1cta.count("update_tensormap") == 1
        code_clc = bk.to_triton_code(clc_mn[0])
        assert "'grouped_mailbox_clc': True" in code_clc
        assert "'full_allocation_b_rank3': True" in code_clc
        assert code_clc.count("update_tensormap") == 1
        assert "cute.arch.grid_dim()[2]" in code_clc
        # M,N device-layout worklists gate d_tensormap SMEM init to warp 0, skip
        # the redundant CTA-wide sync_threads() after tmem.allocate() on
        # clustered launches, and omit fence_view_async_shared() after
        # GROUPED_MAILBOX CLC consumer_wait (keeping it after clc_response).
        assert (
            "if tcgen05_warp_idx == cutlass.Int32(0):\n"
            "        tcgen05_grouped_d_tensormap_manager.init_tensormap_from_atom("
        ) in code_clc
        assert (
            "    cute.arch.sync_threads()\n    if tcgen05_exec_active or tcgen05_epi_active:"
            not in code_clc
        )
        assert (
            "tcgen05_sched_pipeline.consumer_wait("
            "tcgen05_sched_pipeline_consumer_state)\n"
            "        cute.arch.fence_view_async_shared()"
        ) not in code_clc
        assert (
            "tcgen05_sched_pipeline.consumer_wait("
            "tcgen05_sched_pipeline_consumer_state)\n"
            "            cute.arch.fence_view_async_shared()"
        ) not in code_clc
        assert "cute.arch.clc_response(" in code_clc
        assert "cute.arch.fence_view_async_shared()" in code_clc

        # 1-CTA M,N smt=64 is refused strictly on non-dual-B grouped epilogue
        # (16x256b T2R does not give each lane a single row) and repaired to 128.
        bad_cfg = dict(one_cta_mn[0].config)
        bad_cfg["tcgen05_grouped_worklist_source_m_tile"] = 64
        with pytest.raises(helion.exc.InvalidConfig, match="source_m_tile=128"):
            bk.config_spec.normalize(dict(bad_cfg), _fix_invalid=False)
        repaired = dict(bad_cfg)
        bk.config_spec.normalize(repaired, _fix_invalid=True)
        assert repaired["tcgen05_grouped_worklist_source_m_tile"] == 128


@pytest.mark.cuda
@pytest.mark.parametrize("act_kind", ["silu", "gelu"])
def test_grouped_bias_act_gpu(act_kind: str) -> None:
    require_blackwell_tcgen05_runtime()
    torch.manual_seed(7)
    E, S, K, N = 8, 1024, 256, 320
    counts = torch.tensor(
        [0, 3, 0, 261, 128, 0, 632, 0], dtype=torch.int32, device=DEVICE
    )
    offs = torch.cat(
        [
            torch.zeros(1, dtype=torch.int32, device=DEVICE),
            counts.cumsum(0, dtype=torch.int32),
        ]
    )
    x = torch.randn(S, K, dtype=torch.bfloat16, device=DEVICE) * 0.1
    w = (torch.randn(E, K, N, dtype=torch.bfloat16, device=DEVICE) * 0.1).transpose(
        1, 2
    )
    b = torch.randn(E, N, dtype=torch.bfloat16, device=DEVICE) * 0.1
    rw = torch.randn(S, dtype=torch.float32, device=DEVICE) * 0.5
    ref = torch.empty(S, N, dtype=torch.bfloat16, device=DEVICE)
    for g in range(E):
        s0, e0 = int(offs[g]), int(offs[g + 1])
        if s0 == e0:
            continue
        y = (x[s0:e0].float() @ w[g].float().T).to(torch.bfloat16).float()
        y = (y + b[g].float()[None, :]).to(torch.bfloat16).float()
        a = F.gelu(y) if act_kind == "gelu" else F.silu(y)
        ref[s0:e0] = (a.to(torch.bfloat16).float() * rw[s0:e0, None]).to(torch.bfloat16)

    bk = _grouped_bias_act_kernel._bind_isolated((x, w, offs, b, rw, act_kind))
    mn, nm = _split_mn_nm(
        CuteTcgen05GroupedWorklistHeuristic._seed_configs(
            bk.env, bk.host_function.device_ir
        )
    )
    for cfg in (mn[0], nm[0]):
        kfn = helion.kernel(_grouped_bias_act_kernel.fn, config=cfg, static_shapes=True)
        got = kfn(x, w, offs, b, rw, act_kind)
        torch.testing.assert_close(got, ref, atol=2e-2, rtol=2e-2)


@pytest.mark.cuda
@pytest.mark.parametrize("use_bias", [False, True])
def test_grouped_combine_scatter_gpu(use_bias: bool) -> None:
    require_blackwell_tcgen05_runtime()
    torch.manual_seed(11)
    E, S, K, N, T = 8, 1024, 256, 320, 256
    counts = torch.tensor(
        [0, 3, 0, 261, 128, 0, 632, 0], dtype=torch.int32, device=DEVICE
    )
    offs = torch.cat(
        [
            torch.zeros(1, dtype=torch.int32, device=DEVICE),
            counts.cumsum(0, dtype=torch.int32),
        ]
    )
    x = torch.randn(S, K, dtype=torch.bfloat16, device=DEVICE) * 0.1
    w = (torch.randn(E, K, N, dtype=torch.bfloat16, device=DEVICE) * 0.1).transpose(
        1, 2
    )
    b = torch.randn(E, N, dtype=torch.bfloat16, device=DEVICE) * 0.1
    rw = torch.randn(S, dtype=torch.float32, device=DEVICE) * 0.5
    tok = torch.randint(1, T, (S,), dtype=torch.int32, device=DEVICE)

    ref_out = torch.zeros(T, N, dtype=torch.float32, device=DEVICE)
    for g in range(E):
        s0, e0 = int(offs[g]), int(offs[g + 1])
        if s0 == e0:
            continue
        y = (x[s0:e0].float() @ w[g].float().T).to(torch.bfloat16)
        if use_bias:
            y = (y.float() + b[g].float()[None, :]).to(torch.bfloat16)
        ref_out.index_add_(0, tok[s0:e0].long(), y.float() * rw[s0:e0, None])

    dummy = torch.zeros(T, N, dtype=torch.float32, device=DEVICE)
    bk = _grouped_combine_kernel._bind_isolated(
        (x, w, offs, rw, tok, b, dummy, use_bias)
    )
    mn, nm = _split_mn_nm(
        CuteTcgen05GroupedWorklistHeuristic._seed_configs(
            bk.env, bk.host_function.device_ir
        )
    )
    mn_1cta = next(
        s
        for s in mn
        if s.config.get("tcgen05_cluster_m") == 1
        and s.config.get("tcgen05_persistence_model") == "static_persistent"
    )
    mn_clc = next(
        s for s in mn if s.config.get("tcgen05_persistence_model") == "clc_persistent"
    )
    compiled_kfns = [
        helion.kernel(_grouped_combine_kernel.fn, config=cfg, static_shapes=True)
        for cfg in (mn[0], mn_1cta, mn_clc, nm[0])
    ]
    for kfn in compiled_kfns:
        # Pre-populate row 0 with -0.0 (all valid tokens are >= 1) to verify
        # exact +0.0 tail adds canonicalize -0.0 -> +0.0 under fast_math=False.
        out = torch.zeros(T, N, dtype=torch.float32, device=DEVICE)
        out[0].fill_(-0.0)
        kfn(x, w, offs, rw, tok, b, out, use_bias)
        torch.testing.assert_close(out, ref_out, atol=3e-2, rtol=3e-2)
        assert not torch.signbit(out[0]).any().item()

    if not use_bias:
        # Reuse the already-compiled MN/NM callables on exact tile-multiple
        # ([128] * 8 -> zero partial tails) and all-empty ([0] * 8 -> zero
        # scheduled tiles) groups to verify -0.0 -> +0.0 without fast_math.
        for counts_case in ([128] * E, [0] * E):
            offs_case = torch.cat(
                [
                    torch.zeros(1, dtype=torch.int32, device=DEVICE),
                    torch.tensor(counts_case, dtype=torch.int32, device=DEVICE).cumsum(
                        0, dtype=torch.int32
                    ),
                ]
            )
            for kfn in compiled_kfns:
                out_case = torch.zeros(T, N, dtype=torch.float32, device=DEVICE)
                out_case[0].fill_(-0.0)
                kfn(x, w, offs_case, rw, tok, b, out_case, False)
                assert not torch.signbit(out_case[0]).any().item()

        # Single-group padded offsets: [0, S] and [0, S + 1] cover every row
        # 0..S-1 without invalid or clipped rows so out[0] preserves -0.0,
        # whereas [1, S + 1] clips row S and adds +0.0.
        w1 = w[:1].transpose(1, 2).contiguous().transpose(1, 2)
        b1 = b[:1].contiguous()
        offs_full = torch.tensor([0, S], dtype=torch.int32, device=DEVICE)
        offs_over = torch.tensor([0, S + 1], dtype=torch.int32, device=DEVICE)
        offs_clip = torch.tensor([1, S + 1], dtype=torch.int32, device=DEVICE)
        bk1 = _grouped_combine_kernel._bind_isolated(
            (x, w1, offs_full, rw, tok, b1, dummy, False)
        )
        mn1, _ = _split_mn_nm(
            CuteTcgen05GroupedWorklistHeuristic._seed_configs(
                bk1.env, bk1.host_function.device_ir
            )
        )
        kfn1 = helion.kernel(
            _grouped_combine_kernel.fn, config=mn1[0], static_shapes=True
        )
        for offs_keep in (offs_full, offs_over):
            out_full = torch.zeros(T, N, dtype=torch.float32, device=DEVICE)
            out_full[0].fill_(-0.0)
            kfn1(x, w1, offs_keep, rw, tok, b1, out_full, False)
            assert torch.signbit(out_full[0]).all().item()

        out_clip = torch.zeros(T, N, dtype=torch.float32, device=DEVICE)
        out_clip[0].fill_(-0.0)
        kfn1(x, w1, offs_clip, rw, tok, b1, out_clip, False)
        assert not torch.signbit(out_clip[0]).any().item()

        # Also verify misaligned row-stride view falls back cleanly to scalar adds.
        out_misaligned = torch.zeros(T, N + 1, dtype=torch.float32, device=DEVICE)[
            :, :N
        ]
        kfn_mis = helion.kernel(
            _grouped_combine_kernel.fn, config=mn[0], static_shapes=True
        )
        kfn_mis(x, w, offs, rw, tok, b, out_misaligned, False)
        torch.testing.assert_close(out_misaligned, ref_out, atol=3e-2, rtol=3e-2)


def test_grouped_bias_act_silu_gelu_fast_math_epi32_and_worklist_lock() -> None:
    """Grouped bias+act uses op-major ``_cute_silu_exact_f32x2``, lowers
    ``F.gelu`` under ``fast_math=True`` without NameError, elides the redundant
    terminal bf16 roundtrip before ``.to(BFloat16)``, seeds compact ``(128, 32)``
    explicit epilogue tiles, and locks ``tcgen05_grouped_mode`` search choices
    to ``('worklist_nm',)``."""
    with forbid_cuda_work(), gb300_target():
        E, S, K, N = 8, 2048, 512, 1024
        x = torch.empty(S, K, dtype=torch.bfloat16)
        w = torch.empty(E, K, N, dtype=torch.bfloat16).transpose(1, 2)
        offs = torch.empty(E + 1, dtype=torch.int32)
        b = torch.empty(E, N, dtype=torch.bfloat16)
        rw = torch.empty(S, dtype=torch.float32)

        bk_silu = _grouped_bias_act_kernel._bind_isolated((x, w, offs, b, rw, "silu"))
        cg = ConfigGeneration(bk_silu.config_spec)
        seeds = [cfg for _, cfg in cg.seed_flat_config_pairs()]
        epi32 = [
            cfg
            for cfg in seeds
            if cfg.config.get("tcgen05_layout_strategy") == "explicit_epi_tile"
            and cfg.config.get("tcgen05_layout_overrides_epi_tile_m") == 128
            and cfg.config.get("tcgen05_layout_overrides_epi_tile_n") == 32
            and cfg.config.get("tcgen05_layout_overrides_d_store_box_n") == 32
        ]
        assert epi32
        assert all(
            cfg.config.get("tcgen05_grouped_worklist_source_m_tile") == 256
            for cfg in epi32
        )
        gm_frag = tcgen05_surface.flat_fields(bk_silu.config_spec._cute_tcgen05_config)[
            "tcgen05_grouped_mode"
        ]
        assert gm_frag.search_choices == ("worklist_nm",)

        # Mutating source_m_tile from 256 -> 128 strips invalid explicit_epi_tile.
        mutated = deepcopy(epi32[0].config)
        mutated["tcgen05_grouped_worklist_source_m_tile"] = 128
        bk_silu.config_spec.normalize(mutated, _fix_invalid=True)
        assert mutated.get("tcgen05_layout_strategy") == "default"
        assert mutated.get("tcgen05_layout_overrides_epi_tile_n") is None

        src_silu = bk_silu.to_triton_code(epi32[0])
        assert "_cute_silu_exact_f32x2(" in src_silu
        assert "exact_div=True" not in src_silu
        assert "silu_div_exact_f32x2" not in src_silu
        # 3 intermediate packed bf16 roundtrips (acc, y+b, silu) plus 1 terminal
        # .to(cutlass.BFloat16) store cast (eliding a redundant 4th roundtrip).
        assert src_silu.count("_cute_bf16_roundtrip_f32x2(") == 3
        assert src_silu.count(".to(cutlass.BFloat16)") == 1

        k_silu_exact_div = helion.kernel(
            _grouped_bias_act_kernel.fn,
            static_shapes=True,
            cute_exact_division=True,
        )
        bk_silu_exact_div = k_silu_exact_div._bind_isolated((x, w, offs, b, rw, "silu"))
        src_silu_exact_div = bk_silu_exact_div.to_triton_code(epi32[0])
        assert "_cute_silu_exact_f32x2(" in src_silu_exact_div
        assert "exact_div=True" in src_silu_exact_div

        k_gelu_fm = helion.kernel(
            _grouped_bias_act_kernel.fn, static_shapes=True, fast_math=True
        )
        bk_gelu_fm = k_gelu_fm._bind_isolated((x, w, offs, b, rw, "gelu"))
        src_gelu_fm = bk_gelu_fm.to_triton_code(epi32[0])
        assert "_cute_gelu_erf_exact_f32x2(" in src_gelu_fm
        assert "fastmath=True" in src_gelu_fm
        assert "= gelu_erf\n" not in src_gelu_fm


@pytest.mark.cuda
@pytest.mark.parametrize("act_kind", ["silu", "gelu"])
def test_grouped_bias_act_epi32_and_fast_math_gpu(act_kind: str) -> None:
    require_blackwell_tcgen05_runtime()
    torch.manual_seed(19)
    E, S, K, N = 4, 1024, 256, 512
    counts = torch.tensor([256, 256, 256, 256], dtype=torch.int32, device=DEVICE)
    offs = torch.cat(
        [
            torch.zeros(1, dtype=torch.int32, device=DEVICE),
            counts.cumsum(0, dtype=torch.int32),
        ]
    )
    x = torch.randn(S, K, dtype=torch.bfloat16, device=DEVICE) * 0.2
    w = (torch.randn(E, K, N, dtype=torch.bfloat16, device=DEVICE) * 0.2).transpose(
        1, 2
    )
    b = torch.randn(E, N, dtype=torch.bfloat16, device=DEVICE) * 0.1
    rw = torch.randn(S, dtype=torch.float32, device=DEVICE) * 0.5
    ref = torch.empty(S, N, dtype=torch.bfloat16, device=DEVICE)
    for g in range(E):
        s0, e0 = int(offs[g]), int(offs[g + 1])
        y = (x[s0:e0].float() @ w[g].float().T).to(torch.bfloat16).float()
        y = (y + b[g].float()[None, :]).to(torch.bfloat16).float()
        a = F.gelu(y) if act_kind == "gelu" else F.silu(y)
        ref[s0:e0] = (a.to(torch.bfloat16).float() * rw[s0:e0, None]).to(torch.bfloat16)

    bk = _grouped_bias_act_kernel._bind_isolated((x, w, offs, b, rw, act_kind))
    epi32_cfg = next(
        cfg
        for _, cfg in ConfigGeneration(bk.config_spec).seed_flat_config_pairs()
        if cfg.config.get("tcgen05_layout_overrides_epi_tile_n") == 32
    )
    for fm in (False, True):
        kfn = helion.kernel(
            _grouped_bias_act_kernel.fn,
            config=epi32_cfg,
            static_shapes=True,
            fast_math=fm,
        )
        got = kfn(x, w, offs, b, rw, act_kind)
        torch.testing.assert_close(got, ref, atol=3e-2, rtol=3e-2)


def test_grouped_epilogue_declines_wider_output_than_weights_n_cpu() -> None:
    """Outputs wider than the weights' logical N must not match grouped epilogues."""

    @helion.kernel(static_shapes=True)
    def _wider_out_store(
        x: torch.Tensor,
        w: torch.Tensor,
        offs: torch.Tensor,
        b: torch.Tensor,
        out: torch.Tensor,
    ) -> torch.Tensor:
        groups, n_dim, k_dim = w.shape
        slots = x.shape[0]
        bm = hl.register_block_size(slots)
        bn = hl.register_block_size(n_dim)
        bk_s = hl.register_block_size(k_dim)
        for gt, mt, nt in hl.tile([groups, slots, n_dim], block_size=[1, bm, bn]):
            g = gt.index.sum()
            st = offs[g]
            ext = offs[g + 1] - st
            rows = st + mt.index
            valid = mt.index < ext
            acc = hl.zeros([mt, nt], dtype=torch.float32)
            for kt in hl.tile(k_dim, block_size=bk_s):
                lhs = hl.load(x, [rows, kt], extra_mask=valid[:, None])
                acc = torch.addmm(acc, lhs, w[g, nt, kt].T)
            val = acc + b[g, nt].to(torch.float32)[None, :]
            hl.store(out, [rows, nt], val.to(out.dtype), extra_mask=valid[:, None])
        return out

    with gb300_target(), forbid_cuda_work():
        E, S, K, N = 8, 1024, 256, 256
        x = torch.empty(S, K, dtype=torch.bfloat16)
        w = torch.empty(E, N, K, dtype=torch.bfloat16)
        offs = torch.arange(0, S + 1, S // E, dtype=torch.int32)
        b = torch.empty(E, N, dtype=torch.bfloat16)
        out_wide = torch.empty(S, N + 64, dtype=torch.bfloat16)
        bk = _wider_out_store._bind_isolated((x, w, offs, b, out_wide))
        assert not bk.config_spec.tcgen05.grouped_epilogue


def test_grouped_epilogue_runtime_in_cache_dependencies_cpu() -> None:
    """Module-level import of ``_tcgen05_grouped_epilogue_runtime`` must cause
    ``referenced_helper_sources`` to include both the epilogue runtime and its
    transitive ``_tcgen05_row_placement_runtime`` import in the disk-cache key."""
    from torch._inductor.codecache import PyCodeCache

    from helion.runtime.cute.compile_cache import function_globals
    from helion.runtime.cute.source_dependencies import referenced_helper_sources

    with gb300_target(), forbid_cuda_work():
        E, S, K, N = 8, 1024, 256, 512
        x = torch.empty(S, K, dtype=torch.bfloat16)
        w = torch.empty(E, K, N, dtype=torch.bfloat16).transpose(1, 2)
        offs = torch.arange(0, S + 1, S // E, dtype=torch.int32)
        b = torch.empty(E, N, dtype=torch.bfloat16)
        rw = torch.empty(S, dtype=torch.float32)
        bk = _grouped_bias_act_kernel._bind_isolated((x, w, offs, b, rw, "silu"))
        mn, _ = _split_mn_nm(
            CuteTcgen05GroupedWorklistHeuristic._seed_configs(
                bk.env, bk.host_function.device_ir
            )
        )
        assert mn
        mod = PyCodeCache.load(bk.to_triton_code(mn[0]))
        cute_kernel = getattr(mod, f"_helion_{_grouped_bias_act_kernel.fn.__name__}")
        deps = referenced_helper_sources(function_globals(cute_kernel))
        assert deps is not None
        dep_paths = {path for path, _ in deps}
        assert "_compiler/cute/_tcgen05_grouped_epilogue_runtime.py" in dep_paths
        assert "_compiler/cute/_tcgen05_row_placement_runtime.py" in dep_paths


def test_grouped_scatter_direct_fp32_new_var_alias_cpu() -> None:
    """Rebinding the accumulator (``y = acc``, emitting ``_tracing_ops._new_var``)
    in a direct-fp32 scatter-add epilogue matches the grouped worklist."""

    @helion.kernel(static_shapes=True)
    def _direct_fp32_combine(
        h: torch.Tensor,
        w2: torch.Tensor,
        offsets: torch.Tensor,
        rw: torch.Tensor,
        tok: torch.Tensor,
        b: torch.Tensor,
        out: torch.Tensor,
        use_bias: hl.constexpr,
    ) -> torch.Tensor:
        rows, reduction = h.shape
        groups, columns, _ = w2.shape
        bm = hl.register_block_size(128)
        bn = hl.register_block_size(128)
        bk_s = hl.register_block_size(64)
        for gt, mt, nt in hl.tile([groups, rows, columns], block_size=[1, bm, bn]):
            g = gt.index.sum()
            st = offsets[g]
            ext = offsets[g + 1] - st
            ri = st + mt.index
            valid = mt.index < ext
            acc = hl.zeros([mt, nt], dtype=torch.float32)
            for kt in hl.tile(reduction, block_size=bk_s):
                lhs = hl.load(h, [ri, kt], extra_mask=valid[:, None])
                acc = torch.addmm(acc, lhs, w2[g, nt, kt].T)
            y = acc
            if use_bias:
                y = y + b[g, nt].to(torch.float32)[None, :]
            r = hl.load(rw, [ri], extra_mask=valid)
            t = hl.load(tok, [ri], extra_mask=valid)
            hl.atomic_add(
                out, [t, nt], torch.where(valid[:, None], y * r[:, None], 0.0)
            )
        return out

    with gb300_target(), forbid_cuda_work():
        E, T, k, K, N = 128, 4096, 8, 768, 2048
        S = T * k
        h = torch.empty((S, K), dtype=torch.bfloat16)
        w2 = torch.empty((E, K, N), dtype=torch.bfloat16).transpose(1, 2)
        offs = torch.arange(0, S + 1, S // E, dtype=torch.int32)
        rw = torch.empty((S,), dtype=torch.float32)
        tok = torch.zeros((S,), dtype=torch.int32)
        b = torch.empty((E, N), dtype=torch.bfloat16)
        out = torch.empty((T, N), dtype=torch.float32)
        for use_bias in (False, True):
            bk = _direct_fp32_combine._bind_isolated(
                (h, w2, offs, rw, tok, b, out, use_bias)
            )
            assert bk.config_spec.tcgen05.grouped_epilogue
            assert bk.config_spec.tcgen05.grouped_scatter_add
            seeds = [
                cfg
                for _, cfg in ConfigGeneration(bk.config_spec).seed_flat_config_pairs()
            ]
            assert seeds
            assert all(
                s.config.get("tcgen05_grouped_mode") == "worklist_nm" for s in seeds
            )
            code = bk.to_triton_code(seeds[0])
            assert "_helion_tc_gepi.scatter_add_" in code


@pytest.mark.cuda
def test_grouped_dual_b_with_aux_bias_gpu() -> None:
    """Dual-B shared-A M,N grouped epilogue with a per-group bias aux load
    must partition row ownership with the single-accumulator store MMA."""
    require_blackwell_tcgen05_runtime()

    @helion.kernel(static_shapes=True)
    def _dual_b_bias_swiglu(
        x: torch.Tensor,
        wg: torch.Tensor,
        wu: torch.Tensor,
        bg: torch.Tensor,
        offs: torch.Tensor,
    ) -> torch.Tensor:
        groups, n_dim, k_dim = wg.shape
        slots = x.shape[0]
        out = torch.empty((slots, n_dim), device=x.device, dtype=x.dtype)
        bm = hl.register_block_size(slots)
        bn = hl.register_block_size(n_dim)
        bk_s = hl.register_block_size(k_dim)
        for gt, mt, nt in hl.tile([groups, slots, n_dim], block_size=[1, bm, bn]):
            g = gt.index.sum()
            st = offs[g]
            ext = offs[g + 1] - st
            rows = st + mt.index
            valid = mt.index < ext
            a0 = hl.zeros([mt, nt], dtype=torch.float32)
            a1 = hl.zeros([mt, nt], dtype=torch.float32)
            for kt in hl.tile(k_dim, block_size=bk_s):
                lhs = hl.load(x, [rows, kt], extra_mask=valid[:, None])
                a0 = torch.addmm(a0, lhs, wg[g, nt, kt].T)
                a1 = torch.addmm(a1, lhs, wu[g, nt, kt].T)
            gate = a0 + bg[g, nt].to(torch.float32)[None, :]
            val = (F.silu(gate) * a1).to(out.dtype)
            hl.store(out, [rows, nt], val, extra_mask=valid[:, None])
        return out

    torch.manual_seed(31)
    E, S, K, N = 8, 1024, 256, 512
    offs = torch.arange(0, S + 1, S // E, dtype=torch.int32, device=DEVICE)
    x = torch.randn(S, K, dtype=torch.bfloat16, device=DEVICE) * 0.2
    wg = torch.randn(E, N, K, dtype=torch.bfloat16, device=DEVICE) * 0.2
    wu = torch.randn(E, N, K, dtype=torch.bfloat16, device=DEVICE) * 0.2
    bg = torch.randn(E, N, dtype=torch.bfloat16, device=DEVICE) * 0.1
    ref = torch.empty(S, N, dtype=torch.bfloat16, device=DEVICE)
    for g in range(E):
        s0, e0 = int(offs[g]), int(offs[g + 1])
        g0 = x[s0:e0].float() @ wg[g].float().T + bg[g].float()[None, :]
        u0 = x[s0:e0].float() @ wu[g].float().T
        ref[s0:e0] = (F.silu(g0) * u0).to(torch.bfloat16)

    bk = _dual_b_bias_swiglu.bind((x, wg, wu, bg, offs))
    seeds = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
        bk.env, bk.host_function.device_ir
    )
    assert seeds[0].config.get("tcgen05_cluster_m") == 1
    assert seeds[0].config.get("tcgen05_grouped_worklist_source_m_tile") == 128
    mn_seed = next(
        s
        for s in seeds
        if s.config.get("tcgen05_grouped_worklist_orientation") == "mn"
        and s.config.get("tcgen05_cluster_m") == 2
        and s.config.get("tcgen05_grouped_worklist_mma_n") == 256
    )
    assert seeds[0].config != mn_seed.config
    for cfg in (seeds[0], mn_seed):
        kfn = helion.kernel(_dual_b_bias_swiglu.fn, static_shapes=True, config=cfg)
        got = kfn(x, wg, wu, bg, offs)
        torch.testing.assert_close(got, ref, atol=3e-2, rtol=3e-2)


def test_grouped_dual_b_with_aux_omits_1cta_smt64_cpu() -> None:
    """Dual-B epilogues with aux loads assert ``lanes_own_rows`` in M,N, so
    1-CTA M,N seeds must omit source_m_tile=64 (16x256b T2R) and repair must
    refuse/promote smt=64 (clearing stale mma_m=64) to 128."""
    with gb300_target(), forbid_cuda_work():

        @helion.kernel(static_shapes=True)
        def _dual_b_aux_bias(
            x: torch.Tensor,
            wg: torch.Tensor,
            wu: torch.Tensor,
            offs: torch.Tensor,
            bg: torch.Tensor,
        ) -> torch.Tensor:
            s, k = x.shape
            e, n, _ = wg.shape
            out = torch.empty((s, n), dtype=x.dtype, device=x.device)
            for tg, tm, tn in hl.tile([e, s, n], block_size=[1, None, None]):
                gi = tg.index.sum()
                st = offs[gi]
                ex = offs[gi + 1] - st
                r = st + tm.index
                valid = tm.index < ex
                acc_g = hl.zeros([tm, tn], dtype=torch.float32)
                acc_u = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    a = hl.load(x, [r, tk], extra_mask=valid[:, None])
                    acc_g = torch.addmm(acc_g, a, wg[gi, tn, tk].T)
                    acc_u = torch.addmm(acc_u, a, wu[gi, tn, tk].T)
                b_g = hl.load(bg, [gi, tn]).to(torch.float32)
                val = (F.silu(acc_g + b_g[None, :]) * acc_u).to(out.dtype)
                hl.store(out, [r, tn], val, extra_mask=valid[:, None])
            return out

        E, S, K, N = 8, 1024, 256, 256
        x = torch.empty((S, K), dtype=torch.bfloat16)
        wg = torch.empty((E, N, K), dtype=torch.bfloat16)
        wu = torch.empty((E, N, K), dtype=torch.bfloat16)
        offs = torch.arange(0, S + 1, S // E, dtype=torch.int32)
        bg = torch.empty((E, N), dtype=torch.bfloat16)
        bk = _dual_b_aux_bias._bind_isolated((x, wg, wu, offs, bg))
        seeds = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
            bk.env, bk.host_function.device_ir
        )
        assert seeds
        assert all(
            not (
                s.config.get("tcgen05_cluster_m") == 1
                and s.config.get("tcgen05_grouped_worklist_source_m_tile") == 64
            )
            for s in seeds
        )
        # Seed 0 renders cleanly with lanes_own_rows.
        assert "lanes_own_rows" in bk.to_triton_code(seeds[0])
        bad_cfg = dict(seeds[0].config)
        bad_cfg["tcgen05_cluster_m"] = 1
        bad_cfg["tcgen05_grouped_worklist_source_m_tile"] = 64
        bad_cfg["tcgen05_grouped_worklist_mma_m"] = 64
        with pytest.raises(helion.exc.InvalidConfig, match="source_m_tile=128"):
            bk.config_spec.normalize(dict(bad_cfg), _fix_invalid=False)
        repaired = dict(bad_cfg)
        bk.config_spec.normalize(repaired, _fix_invalid=True)
        repaired_twice = dict(repaired)
        bk.config_spec.normalize(repaired_twice, _fix_invalid=True)
        assert repaired == repaired_twice
        assert repaired["tcgen05_grouped_worklist_source_m_tile"] == 128
        assert repaired.get("tcgen05_grouped_worklist_mma_m") != 64
        assert "lanes_own_rows" in bk.to_triton_code(helion.Config.from_dict(repaired))


@pytest.mark.cuda
def test_dense_tcgen05_scalar_relu_and_scalar_where_gpu() -> None:
    """Exercise ``pointwise_epilogue`` scalar ``relu`` on dense tcgen05 and
    all-scalar ``where`` (wrapped ``cutlass.select_``) on grouped M,N epilogue."""
    require_blackwell_tcgen05_runtime()

    @helion.kernel(
        static_shapes=True,
        config=helion.Config(
            block_sizes=[256, 256, 128],
            pid_type="persistent_interleaved",
            tcgen05_persistence_model="static_persistent",
            tcgen05_cluster_m=2,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=3,
        ),
    )
    def _dense_scalar_relu(
        a: torch.Tensor, b: torch.Tensor, scale: torch.Tensor
    ) -> torch.Tensor:
        m, k = a.shape
        n = b.shape[1]
        out = torch.empty((m, n), device=a.device, dtype=a.dtype)
        for tm, tn in hl.tile([m, n]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                acc = torch.addmm(acc, a[tm, tk], b[tk, tn])
            out[tm, tn] = (acc * torch.relu(scale[()])).to(out.dtype)
        return out

    @helion.kernel(static_shapes=True)
    def _grouped_scalar_where(
        x: torch.Tensor,
        w: torch.Tensor,
        offs: torch.Tensor,
        rw: torch.Tensor,
    ) -> torch.Tensor:
        groups, n_dim, k_dim = w.shape
        slots = x.shape[0]
        out = torch.empty((slots, n_dim), device=x.device, dtype=x.dtype)
        bm = hl.register_block_size(slots)
        bn = hl.register_block_size(n_dim)
        bk_s = hl.register_block_size(k_dim)
        for gt, mt, nt in hl.tile([groups, slots, n_dim], block_size=[1, bm, bn]):
            g = gt.index.sum()
            st = offs[g]
            ext = offs[g + 1] - st
            rows = st + mt.index
            valid = mt.index < ext
            acc = hl.zeros([mt, nt], dtype=torch.float32)
            for kt in hl.tile(k_dim, block_size=bk_s):
                lhs = hl.load(x, [rows, kt], extra_mask=valid[:, None])
                acc = torch.addmm(acc, lhs, w[g, nt, kt].T)
            r = hl.load(rw, [rows], extra_mask=valid)[:, None]
            s = torch.where(r > 0.0, torch.relu(r), r + 0.5)
            val = (acc * s).to(out.dtype)
            hl.store(out, [rows, nt], val, extra_mask=valid[:, None])
        return out

    torch.manual_seed(37)
    a = torch.randn(512, 256, dtype=torch.bfloat16, device=DEVICE) * 0.2
    b = torch.randn(256, 512, dtype=torch.bfloat16, device=DEVICE) * 0.2
    for s_val in (1.5, -2.0, 0.0):
        scale = torch.tensor(s_val, dtype=torch.float32, device=DEVICE)
        got = _dense_scalar_relu(a, b, scale)
        ref = ((a.float() @ b.float()) * torch.relu(scale)).to(torch.bfloat16)
        torch.testing.assert_close(got, ref, atol=3e-2, rtol=3e-2)

    E, S, K, N = 4, 1024, 256, 512
    offs = torch.arange(0, S + 1, S // E, dtype=torch.int32, device=DEVICE)
    x = torch.randn(S, K, dtype=torch.bfloat16, device=DEVICE) * 0.2
    w = torch.randn(E, N, K, dtype=torch.bfloat16, device=DEVICE) * 0.2
    rw = torch.randn(S, dtype=torch.float32, device=DEVICE)
    ref_g = torch.empty(S, N, dtype=torch.bfloat16, device=DEVICE)
    for g in range(E):
        s0, e0 = int(offs[g]), int(offs[g + 1])
        r_g = rw[s0:e0]
        s_g = torch.where(r_g > 0.0, torch.relu(r_g), r_g + 0.5)
        ref_g[s0:e0] = ((x[s0:e0].float() @ w[g].float().T) * s_g[:, None]).to(
            torch.bfloat16
        )
    bk = _grouped_scalar_where.bind((x, w, offs, rw))
    mn_seed = next(
        s
        for s in CuteTcgen05GroupedWorklistHeuristic._seed_configs(
            bk.env, bk.host_function.device_ir
        )
        if s.config.get("tcgen05_grouped_worklist_orientation") == "mn"
    )
    code_g = bk.to_triton_code(mn_seed)
    assert "cutlass.Float32(cutlass.select_(" in code_g
    assert "cute.arch.fmax(" in code_g
    got_g = helion.kernel(_grouped_scalar_where.fn, static_shapes=True, config=mn_seed)(
        x, w, offs, rw
    )
    torch.testing.assert_close(got_g, ref_g, atol=3e-2, rtol=3e-2)


@pytest.mark.cuda
def test_grouped_bias_act_1cta_mn_and_clc_gpu() -> None:
    require_blackwell_tcgen05_runtime()
    torch.manual_seed(41)
    E, S, K, N = 8, 512, 512, 1024
    counts = torch.tensor(
        [0, 33, 95, 64, 0, 128, 70, 122], dtype=torch.int32, device=DEVICE
    )
    offs = torch.cat(
        [
            torch.zeros(1, dtype=torch.int32, device=DEVICE),
            counts.cumsum(0, dtype=torch.int32),
        ]
    )
    x = torch.randn(S, K, dtype=torch.bfloat16, device=DEVICE) * 0.2
    w = torch.randn(E, K, N, dtype=torch.bfloat16, device=DEVICE) * 0.2
    b = torch.randn(E, N, dtype=torch.bfloat16, device=DEVICE) * 0.1
    rw = torch.randn(S, dtype=torch.float32, device=DEVICE) * 0.5
    ref = torch.empty(S, N, dtype=torch.bfloat16, device=DEVICE)
    for g in range(E):
        s0, e0 = int(offs[g]), int(offs[g + 1])
        if e0 > s0:
            y = (x[s0:e0].float() @ w[g].float()) + b[g].float()[None, :]
            ref[s0:e0] = (torch.nn.functional.silu(y) * rw[s0:e0, None]).to(
                torch.bfloat16
            )
    k_fm = helion.kernel(
        _grouped_bias_act_kernel.fn, static_shapes=True, fast_math=True
    )
    bk = k_fm._bind_isolated((x, w.transpose(1, 2), offs, b, rw, "silu"))
    seeds = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
        bk.env, bk.host_function.device_ir
    )
    one_cta_clc = [
        s
        for s in seeds
        if s.config.get("tcgen05_grouped_worklist_orientation") == "mn"
        and s.config.get("tcgen05_cluster_m") == 1
        and s.config.get("tcgen05_grouped_worklist_mma_n") == 128
        and s.config.get("tcgen05_persistence_model") == "clc_persistent"
    ]
    two_cta_clc = [
        s
        for s in seeds
        if s.config.get("tcgen05_grouped_worklist_orientation") == "mn"
        and s.config.get("tcgen05_cluster_m") == 2
        and s.config.get("tcgen05_persistence_model") == "clc_persistent"
    ]
    assert one_cta_clc and two_cta_clc
    for cfg in (one_cta_clc[0], two_cta_clc[0]):
        got = helion.kernel(
            _grouped_bias_act_kernel.fn,
            static_shapes=True,
            fast_math=True,
            config=cfg,
        )(x, w.transpose(1, 2), offs, b, rw, "silu")
        torch.testing.assert_close(got, ref, atol=3e-2, rtol=3e-2)


def test_grouped_epilogue_and_a_producer_contracts_cpu() -> None:
    """CPU regression guards for grouped epilogue / A-producer contracts:
    1) bare 1-D ``valid.expand_as(acc)`` (column broadcast) is rejected while
       explicit row-broadcast ``valid[:, None].expand_as(acc)`` and
       ``bias[g, col][None, :].expand_as(acc)`` are accepted;
    2) literal ``extra_mask=False`` on index/aux loads is rejected;
    3) gathered-A + scatter-add emits no ``mma_n=512`` or 1-CTA ``source_m_tile=64``
       seeds, rejects ``mma_n=512`` in strict repair, and renders ``seeds[0]``;
    4) specialized plain ints clear ``caller_held_without_host_code`` across
       32-bit, 64-bit ``index_dtype``, and 3-D argument-view prologues;
    5) decoupled 2-CTA M,N cpasync keeps ``consumer_try_wait`` live while
       merged 2-CTA cluster_n=2 cpasync omits it;
    6) grouped dual-B preserves mixed bf16 -> fp16 output admission.
    """

    @helion.kernel(backend="cute", static_shapes=True)
    def _dual_b_fp16_kernel(
        x: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        offs: torch.Tensor,
    ) -> torch.Tensor:
        rows, k = x.shape
        e, n, _ = w1.shape
        bm = hl.register_block_size(128)
        bn = hl.register_block_size(128)
        bk = hl.register_block_size(64)
        out = torch.empty([rows, n], dtype=torch.float16, device=x.device)
        for gt, rt, ct in hl.tile([e, rows, n], block_size=[1, bm, bn]):
            g = gt.index.sum()
            start = hl.load(offs, [g - 1], extra_mask=g > 0)
            extent = offs[g] - start
            row_idx = start + rt.index
            valid = rt.index < extent
            acc1 = hl.zeros([rt, ct], dtype=torch.float32)
            acc2 = hl.zeros([rt, ct], dtype=torch.float32)
            for kt in hl.tile(k, block_size=bk):
                a = hl.load(x, [row_idx, kt], extra_mask=valid[:, None])
                acc1 = torch.addmm(acc1, a, w1[g, ct, kt].T)
                acc2 = torch.addmm(acc2, a, w2[g, ct, kt].T)
            hl.store(
                out,
                [row_idx, ct],
                (F.silu(acc1) * acc2).to(out.dtype),
                extra_mask=valid[:, None],
            )
        return out

    @helion.kernel(backend="cute", static_shapes=True)
    def _bare_expand_mask_kernel(
        x: torch.Tensor,
        w: torch.Tensor,
        offs: torch.Tensor,
        bias: torch.Tensor,
    ) -> torch.Tensor:
        rows, k = x.shape
        e, n, _ = w.shape
        b_mn = hl.register_block_size(128)
        bk = hl.register_block_size(64)
        out = torch.empty([rows, n], dtype=x.dtype, device=x.device)
        for gt, rt, ct in hl.tile([e, rows, n], block_size=[1, b_mn, b_mn]):
            g = gt.index.sum()
            start = hl.load(offs, [g - 1], extra_mask=g > 0)
            extent = offs[g] - start
            row_idx = start + rt.index
            valid = rt.index < extent
            acc = hl.zeros([rt, ct], dtype=torch.float32)
            for kt in hl.tile(k, block_size=bk):
                a = hl.load(x, [row_idx, kt], extra_mask=valid[:, None])
                acc = torch.addmm(acc, a, w[g, ct, kt].T)
            y = (acc.to(x.dtype) + bias[g, ct][None, :]).to(x.dtype)
            hl.store(out, [row_idx, ct], y, extra_mask=valid.expand_as(acc))
        return out

    @helion.kernel(backend="cute", static_shapes=True)
    def _nested_bare_expand_mask_kernel(
        x: torch.Tensor,
        w: torch.Tensor,
        offs: torch.Tensor,
        bias: torch.Tensor,
    ) -> torch.Tensor:
        rows, k = x.shape
        e, n, _ = w.shape
        b_mn = hl.register_block_size(128)
        bk = hl.register_block_size(64)
        out = torch.empty([rows, n], dtype=x.dtype, device=x.device)
        for gt, rt, ct in hl.tile([e, rows, n], block_size=[1, b_mn, b_mn]):
            g = gt.index.sum()
            start = hl.load(offs, [g - 1], extra_mask=g > 0)
            extent = offs[g] - start
            row_idx = start + rt.index
            valid = rt.index < extent
            acc = hl.zeros([rt, ct], dtype=torch.float32)
            for kt in hl.tile(k, block_size=bk):
                a = hl.load(x, [row_idx, kt], extra_mask=valid[:, None])
                acc = torch.addmm(acc, a, w[g, ct, kt].T)
            y = (acc.to(x.dtype) + bias[g, ct][None, :]).to(x.dtype)
            hl.store(
                out,
                [row_idx, ct],
                y,
                extra_mask=valid.expand(1, -1).expand_as(acc),
            )
        return out

    @helion.kernel(backend="cute", static_shapes=True)
    def _valid_row_and_bias_expand_kernel(
        x: torch.Tensor,
        w: torch.Tensor,
        offs: torch.Tensor,
        bias: torch.Tensor,
    ) -> torch.Tensor:
        rows, k = x.shape
        e, n, _ = w.shape
        bm = hl.register_block_size(128)
        bn = hl.register_block_size(128)
        bk = hl.register_block_size(64)
        out = torch.empty([rows, n], dtype=x.dtype, device=x.device)
        for gt, rt, ct in hl.tile([e, rows, n], block_size=[1, bm, bn]):
            g = gt.index.sum()
            start = hl.load(offs, [g - 1], extra_mask=g > 0)
            extent = offs[g] - start
            row_idx = start + rt.index
            valid = rt.index < extent
            acc = hl.zeros([rt, ct], dtype=torch.float32)
            for kt in hl.tile(k, block_size=bk):
                a = hl.load(x, [row_idx, kt], extra_mask=valid[:, None])
                acc = torch.addmm(acc, a, w[g, ct, kt].T)
            y = (acc.to(x.dtype) + bias[g, ct][None, :].expand_as(acc)).to(x.dtype)
            hl.store(out, [row_idx, ct], y, extra_mask=valid[:, None].expand_as(acc))
        return out

    @helion.kernel(backend="cute", static_shapes=True)
    def _literal_false_mask_prologue_kernel(
        x: torch.Tensor,
        idx: torch.Tensor,
        scale: torch.Tensor,
        w: torch.Tensor,
        offs: torch.Tensor,
    ) -> torch.Tensor:
        rows = idx.size(0)
        e, n, k = w.shape
        bm = hl.register_block_size(128)
        bn = hl.register_block_size(128)
        bk = hl.register_block_size(64)
        out = torch.empty([rows, n], dtype=x.dtype, device=x.device)
        for gt, rt, ct in hl.tile([e, rows, n], block_size=[1, bm, bn]):
            g = gt.index.sum()
            start = hl.load(offs, [g - 1], extra_mask=g > 0)
            extent = offs[g] - start
            row_idx = start + rt.index
            valid = rt.index < extent
            tok = hl.load(idx, [row_idx], extra_mask=valid)
            sc = hl.load(scale, [row_idx], extra_mask=False)
            acc = hl.zeros([rt, ct], dtype=torch.float32)
            for kt in hl.tile(k, block_size=bk):
                a = (
                    hl.load(x, [tok, kt], extra_mask=valid[:, None]).float()
                    * sc[:, None]
                ).to(x.dtype)
                acc = torch.addmm(acc, a, w[g, ct, kt].T)
            hl.store(out, [row_idx, ct], acc.to(x.dtype), extra_mask=valid[:, None])
        return out

    @helion.kernel(backend="cute", static_shapes=True)
    def _gathered_a_scatter_add_kernel(
        x: torch.Tensor,
        idx: torch.Tensor,
        out_idx: torch.Tensor,
        w: torch.Tensor,
        offs: torch.Tensor,
        rw: torch.Tensor,
        out: torch.Tensor,
    ) -> torch.Tensor:
        rows = idx.size(0)
        e, n, k = w.shape
        bm = hl.register_block_size(128)
        bn = hl.register_block_size(128)
        bk = hl.register_block_size(64)
        for gt, rt, ct in hl.tile([e, rows, n], block_size=[1, bm, bn]):
            g = gt.index.sum()
            start = hl.load(offs, [g - 1], extra_mask=g > 0)
            extent = offs[g] - start
            row_idx = start + rt.index
            valid = rt.index < extent
            tok = hl.load(idx, [row_idx], extra_mask=valid)
            dst = hl.load(out_idx, [row_idx], extra_mask=valid)
            weight = hl.load(rw, [row_idx], extra_mask=valid)
            acc = hl.zeros([rt, ct], dtype=torch.float32)
            for kt in hl.tile(k, block_size=bk):
                a = hl.load(x, [tok, kt], extra_mask=valid[:, None])
                acc = torch.addmm(acc, a, w[g, ct, kt].T)
            hl.atomic_add(
                out,
                [dst, ct],
                torch.where(valid[:, None], acc * weight[:, None], 0.0),
                sem="relaxed",
            )
        return out

    @helion.kernel(backend="cute", static_shapes=True)
    def _specialized_int_prologue_kernel(
        x: torch.Tensor,
        idx: torch.Tensor,
        w: torch.Tensor,
        offs: torch.Tensor,
        shift: int,
    ) -> torch.Tensor:
        rows = idx.size(0)
        e, n, k = w.shape
        sh = hl.specialize(shift)
        bm = hl.register_block_size(128)
        bn = hl.register_block_size(128)
        bk = hl.register_block_size(64)
        out = torch.empty([rows, n], dtype=x.dtype, device=x.device)
        for gt, rt, ct in hl.tile([e, rows, n], block_size=[1, bm, bn]):
            g = gt.index.sum()
            start = hl.load(offs, [g - 1], extra_mask=g > 0)
            extent = offs[g] - start
            row_idx = start + rt.index
            valid = rt.index < extent
            tok = hl.load(idx, [row_idx], extra_mask=valid)
            acc = hl.zeros([rt, ct], dtype=torch.float32)
            for kt in hl.tile(k, block_size=bk):
                a = (
                    hl.load(x, [tok, kt], extra_mask=valid[:, None]).float() + float(sh)
                ).to(x.dtype)
                acc = torch.addmm(acc, a, w[g, ct, kt].T)
            hl.store(out, [row_idx, ct], acc.to(x.dtype), extra_mask=valid[:, None])
        return out

    with forbid_cuda_work(), gb300_target():
        e, s, k, n = 8, 2048, 512, 1024
        x = torch.empty((s, k), dtype=torch.bfloat16)
        w = torch.empty((e, k, n), dtype=torch.bfloat16).transpose(1, 2)
        offs = torch.empty((e,), dtype=torch.int32)
        bias = torch.empty((e, n), dtype=torch.bfloat16)
        idx = torch.empty((s,), dtype=torch.int32)
        sc = torch.empty((s,), dtype=torch.float32)
        out_f32 = torch.empty((s, n), dtype=torch.float32)

        # 1. Bare 1-D expand_as(acc) is column broadcast -> rejected; explicit
        #    valid[:, None].expand_as(acc) + bias[g, ct][None, :].expand_as(acc)
        #    are accepted.
        bk_exp = _bare_expand_mask_kernel._bind_isolated((x, w, offs, bias))
        assert not bk_exp.config_spec.tcgen05.grouped_epilogue
        bk_nested_exp = _nested_bare_expand_mask_kernel._bind_isolated(
            (x, w, offs, bias)
        )
        assert not bk_nested_exp.config_spec.tcgen05.grouped_epilogue
        bk_ok_exp = _valid_row_and_bias_expand_kernel._bind_isolated((x, w, offs, bias))
        assert bk_ok_exp.config_spec.tcgen05.grouped_epilogue

        # 2. Literal extra_mask=False on row aux load -> rejected.
        bk_lit = _literal_false_mask_prologue_kernel._bind_isolated(
            (x, idx, sc, w, offs)
        )
        assert not bk_lit.config_spec.tcgen05.grouped_a_prologue_required

        # 3. Gathered-A + scatter-add: no mma_n=512, no 1-CTA source_m_tile=64,
        #    strict repair rejects mma_n=512, and seeds[0] renders cleanly.
        w_kmaj = torch.empty((e, n, k), dtype=torch.bfloat16)
        out_idx = torch.empty((s,), dtype=torch.int32)
        bk_gs = _gathered_a_scatter_add_kernel._bind_isolated(
            (x, idx, out_idx, w_kmaj, offs, sc, out_f32)
        )
        assert bk_gs.config_spec.tcgen05.grouped_a_gather_required
        assert bk_gs.config_spec.tcgen05.grouped_scatter_add
        cg_gs = ConfigGeneration(bk_gs.config_spec)
        gs_seeds = [cfg for _, cfg in cg_gs.seed_flat_config_pairs()]
        assert gs_seeds
        assert all(
            c.config.get("tcgen05_grouped_worklist_mma_n") != 512 for c in gs_seeds
        )
        assert all(
            not (
                c.config.get("tcgen05_cluster_m", 1) == 1
                and c.config.get("tcgen05_grouped_worklist_source_m_tile") == 64
            )
            for c in gs_seeds
        )
        bad_w512 = deepcopy(gs_seeds[0].config)
        bad_w512["tcgen05_grouped_worklist_mma_n"] = 512
        with pytest.raises(helion.exc.InvalidConfig):
            bk_gs.config_spec.normalize(bad_w512)
        src_gs0 = bk_gs.to_triton_code(gs_seeds[0])
        assert src_gs0
        # 5. Decoupled 2-CTA M,N cluster_n=1 cpasync keeps consumer_try_wait live,
        #    while merged 2-CTA cluster_n=2 cpasync omits the dead try-wait.
        mn_dec = next(
            (
                c
                for c in gs_seeds
                if c.config.get("tcgen05_grouped_worklist_orientation") == "mn"
                and c.config.get("tcgen05_cluster_m") == 2
                and c.config.get("tcgen05_cluster_n", 1) == 1
                and c.config.get("tcgen05_grouped_a_producer") == "cpasync"
            ),
            None,
        )
        assert mn_dec is not None
        assert "consumer_try_wait(" in bk_gs.to_triton_code(mn_dec)
        mn_merged = next(
            (
                c
                for c in gs_seeds
                if c.config.get("tcgen05_grouped_worklist_orientation") == "mn"
                and c.config.get("tcgen05_cluster_m") == 2
                and c.config.get("tcgen05_cluster_n") == 2
                and c.config.get("tcgen05_grouped_a_producer") == "cpasync"
            ),
            None,
        )
        assert mn_merged is not None
        assert "consumer_try_wait(" not in bk_gs.to_triton_code(mn_merged)

        # 4. Specialized plain int clears caller_held_without_host_code across
        #    32-bit, 64-bit index_dtype, and 3-D argument-view prologues.
        bk_int = _specialized_int_prologue_kernel._bind_isolated((x, idx, w, offs, 1))
        assert not cute_env_state(bk_int.env).caller_held_without_host_code
        k_int64 = helion.kernel(
            _specialized_int_prologue_kernel.fn,
            backend="cute",
            static_shapes=True,
            index_dtype=torch.int64,
        )
        bk_int64 = k_int64._bind_isolated((x, idx, w, offs, 1))
        assert not cute_env_state(bk_int64.env).caller_held_without_host_code
        assert not cute_env_state(bk_int64.env).prologue_view_held

        @helion.kernel(backend="cute", static_shapes=True)
        def _view_int_prologue_kernel(
            x2: torch.Tensor,
            w_: torch.Tensor,
            offs_: torch.Tensor,
            shift: int,
        ) -> torch.Tensor:
            rows_, two_k = x2.shape
            k_ = two_k // 2
            e_, n_, _ = w_.shape
            sh = hl.specialize(shift)
            xv = x2.view(rows_, k_, 2)
            bm = hl.register_block_size(128)
            bn = hl.register_block_size(128)
            bk_ = hl.register_block_size(64)
            out_ = torch.empty([rows_, n_], dtype=x2.dtype, device=x2.device)
            for gt, rt, ct in hl.tile([e_, rows_, n_], block_size=[1, bm, bn]):
                g = gt.index.sum()
                start = hl.load(offs_, [g - 1], extra_mask=g > 0)
                extent = offs_[g] - start
                row_idx = start + rt.index
                valid = rt.index < extent
                acc = hl.zeros([rt, ct], dtype=torch.float32)
                for kt in hl.tile(k_, block_size=bk_):
                    a0 = hl.load(
                        xv, [row_idx, kt, 0], extra_mask=valid[:, None]
                    ).float()
                    a1 = hl.load(
                        xv, [row_idx, kt, 1], extra_mask=valid[:, None]
                    ).float()
                    a = (a0 * a1 + float(sh)).to(x2.dtype)
                    acc = torch.addmm(acc, a, w_[g, ct, kt].T)
                hl.store(
                    out_, [row_idx, ct], acc.to(x2.dtype), extra_mask=valid[:, None]
                )
            return out_

        x2 = torch.empty((s, k * 2), dtype=torch.bfloat16)
        bk_vint = _view_int_prologue_kernel._bind_isolated((x2, w, offs, 1))
        assert not cute_env_state(bk_vint.env).caller_held_without_host_code
        assert not cute_env_state(bk_vint.env).prologue_view_held

        # 6. Dual-B keeps mixed bf16 -> fp16 output admission.
        w1 = torch.empty((e, n, k), dtype=torch.bfloat16)
        w2 = torch.empty((e, n, k), dtype=torch.bfloat16)
        bk_db_fp16 = _dual_b_fp16_kernel._bind_isolated((x, w1, w2, offs))
        assert bk_db_fp16.config_spec.tcgen05.grouped_dual_b
