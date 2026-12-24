from __future__ import annotations

import ast
import os
from typing import TYPE_CHECKING
from typing import Any
from unittest.mock import patch

import pytest
import torch

from test.test_cute_shared_rhs_grouped import _target as _cpu_codegen_target

import helion
from helion._compat import requires_cuda_version
from helion._compiler.cute import cutedsl_compat
from helion._compiler.cute import target_facts
from helion._compiler.cute.cute_mma import _TCGEN05_INSTR_DESC_N_FIELD_SHIFT
from helion._compiler.cute.cute_mma import _TCGEN05_INSTR_DESC_N_LOW_BITS
from helion._compiler.cute.device_state import Tcgen05GroupedSchedulerMode
from helion._compiler.cute.strategies import TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY
from helion._compiler.cute.tcgen05_config import facts
from helion._compiler.cute.tcgen05_config import smem
from helion._compiler.cute.tcgen05_constants import TCGEN05_GROUPED_MODE_CONFIG_KEY
from helion._compiler.cute.tcgen05_constants import TCGEN05_GROUPED_MODE_WORKLIST_NM
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_GROUPED_RUNTIME_DIRECT_CLC_MAX_CLUSTERS,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_GROUPED_RUNTIME_DIRECT_CONFIG_KEY,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_GROUPED_RUNTIME_TILE_FIELD_COUNT,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_GROUPED_WORKLIST_LARGE_SOURCE_M_TILE,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_GROUPED_WORKLIST_MAILBOX_FIELD_COUNT,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_GROUPED_WORKLIST_SMALL_SOURCE_M_TILE,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_DEFAULT,
)
from helion._compiler.cute.tcgen05_constants import Tcgen05GroupedRuntimeTileField
from helion._testing import DEVICE
from helion._testing import matchesBackends
from helion._testing import patch_cute_mma_support
from helion._testing import skipUnlessTcgen05RuntimeNPtx
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_codegen import mock_cuda_unavailable
import helion.language as hl
from helion.runtime.cute.launcher import _append_cute_wrapper_plan
from helion.runtime.cute.launcher import _tcgen05_grouped_runtime_nm_tile_records
from helion.runtime.cute.launcher import _validate_tcgen05_grouped_dynamic_ab_tensormaps
from helion.runtime.cute.launcher import _validate_tcgen05_grouped_fixed_tensormaps
from helion.runtime.cute.launcher import (
    _validate_tcgen05_grouped_runtime_direct_clc_grid,
)

if TYPE_CHECKING:
    from collections.abc import Callable

if matchesBackends(["cute"]):
    pytest.importorskip("cutlass")
    pytest.importorskip("cutlass.cute")


def _aligned_m(
    actual_m: int,
    tile: int = TCGEN05_GROUPED_WORKLIST_LARGE_SOURCE_M_TILE,
) -> int:
    return ((actual_m + tile - 1) // tile) * tile


def _selected_config(
    block_k: int = 128,
    source_m_tile: int | None = None,
    *,
    ab_stages: int | None = None,
    cluster_m: int = 2,
    consumer_regs: int | None = None,
    runtime_direct: bool | None = None,
    clc: bool = False,
) -> helion.Config:
    if source_m_tile is None:
        source_m_tile = (
            TCGEN05_GROUPED_WORKLIST_LARGE_SOURCE_M_TILE
            if block_k == 128
            else TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_DEFAULT
        )
    # BK64/source-256 cannot fit the historical AB7 schedule in CTA SMEM.
    if ab_stages is None:
        if block_k == 64:
            ab_stages = (
                6
                if source_m_tile == TCGEN05_GROUPED_WORKLIST_LARGE_SOURCE_M_TILE
                else 7
            )
        else:
            ab_stages = 3
    config = helion.Config(
        block_sizes=[256, 128, block_k],
        l2_groupings=[1],
        loop_orders=[[0, 1, 2]],
        num_stages=7,
        num_warps=8,
        pid_type="persistent_interleaved",
        tcgen05_cluster_m=cluster_m,
        tcgen05_cluster_n=1,
        tcgen05_ab_stages=ab_stages,
        tcgen05_acc_stages=2,
        tcgen05_c_stages=2,
        tcgen05_num_epi_warps=4,
    )
    config.config[TCGEN05_GROUPED_MODE_CONFIG_KEY] = TCGEN05_GROUPED_MODE_WORKLIST_NM
    config.config[TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY] = source_m_tile
    if consumer_regs is not None:
        config.config["tcgen05_consumer_regs"] = consumer_regs
    if runtime_direct is not None:
        config.config[TCGEN05_GROUPED_RUNTIME_DIRECT_CONFIG_KEY] = runtime_direct
    if clc:
        if runtime_direct is not True:
            raise ValueError("grouped CLC test config requires runtime_direct=True")
        config.config.update(
            {
                "tcgen05_strategy": "role_local_with_scheduler",
                "tcgen05_warp_spec_scheduler_warps": 1,
                "tcgen05_persistence_model": "clc_persistent",
            }
        )
    return config


@helion.kernel(backend="cute", static_shapes=False)
def _selected_kernel(
    a_packed: torch.Tensor,
    b_grouped: torch.Tensor,
    work_tile_metadata: torch.Tensor,
    row_alpha: hl.constexpr = 1,  # pyrefly: ignore[bad-function-definition]
    mask_offset: hl.constexpr = 0,  # pyrefly: ignore[bad-function-definition]
) -> torch.Tensor:
    m_total_aligned, k = a_packed.shape
    _g, n, k2 = b_grouped.shape
    assert k == k2
    assert work_tile_metadata.size(1) >= 4
    block_m = hl.register_block_size(256)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    out = torch.empty(
        m_total_aligned,
        n,
        dtype=a_packed.dtype,
        device=a_packed.device,
    )
    for work_tile, tile_m, tile_n in hl.tile(
        [work_tile_metadata.size(0), 256, n],
        block_size=[1, block_m, block_n],
    ):
        work_id = work_tile.begin
        group_id = work_tile_metadata[work_id, 0]
        global_m_start = work_tile_metadata[work_id, 1]
        valid_m = work_tile_metadata[work_id, 2]
        store_m = work_tile_metadata[work_id, 3]
        local_m = tile_m.index
        if row_alpha == 1:
            row_index = global_m_start + local_m
        else:
            row_index = torch.add(global_m_start, local_m, alpha=2)
        valid_rows = local_m < valid_m
        if mask_offset != 0:
            valid_rows = (
                local_m + mask_offset < valid_m  # pyrefly: ignore[unsupported-operation]
            )
        store_rows = local_m < store_m
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=block_k):
            a_blk = hl.load(
                a_packed,
                [row_index, tile_k],
                extra_mask=valid_rows[:, None],  # pyrefly: ignore[bad-index]
            )
            acc = torch.addmm(
                acc,
                a_blk,
                b_grouped[group_id, tile_n, tile_k].T,
            )
        hl.store(
            out,
            [row_index, tile_n],
            acc.to(out.dtype),
            extra_mask=store_rows[:, None],  # pyrefly: ignore[bad-index]
        )
    return out


def _make_args(
    m_sizes: tuple[int, ...] = (17, 11),
    *,
    n: int = 128,
    k: int = 128,
    dtype: torch.dtype = torch.bfloat16,
    dirty_padding: bool = False,
    mn_major_b: bool = False,
    source_m_tile: int = TCGEN05_GROUPED_WORKLIST_LARGE_SOURCE_M_TILE,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    starts: list[int] = []
    cursor = 0
    for actual_m in m_sizes:
        starts.append(cursor)
        cursor += _aligned_m(actual_m, source_m_tile)

    a_packed = torch.zeros((cursor, k), device=DEVICE, dtype=dtype)
    for start, actual_m in zip(starts, m_sizes, strict=True):
        a_packed[start : start + actual_m].normal_()
        if dirty_padding:
            a_packed[
                start + actual_m : start + _aligned_m(actual_m, source_m_tile)
            ].normal_()
    b_grouped = torch.randn((len(m_sizes), n, k), device=DEVICE, dtype=dtype)
    if mn_major_b:
        b_grouped = b_grouped.transpose(1, 2).contiguous().transpose(1, 2)
    work_tile_metadata = torch.tensor(
        [
            [group, start, actual_m, _aligned_m(actual_m, source_m_tile)]
            for group, (start, actual_m) in enumerate(zip(starts, m_sizes, strict=True))
        ],
        device=DEVICE,
        dtype=torch.int32,
    )
    return a_packed, b_grouped, work_tile_metadata


def _configured_bound(
    args: tuple[torch.Tensor, ...],
    block_k: int = 128,
    *,
    ab_stages: int | None = None,
    source_m_tile: int | None = None,
    cluster_m: int = 2,
    consumer_regs: int | None = None,
    l2_swizzle_size: int | None = None,
    runtime_direct: bool | None = None,
    clc: bool = False,
):
    _selected_kernel.reset()
    bound = _selected_kernel.bind(args)
    bound.env.config_spec.tcgen05.search_enabled = True
    config = _selected_config(
        block_k,
        source_m_tile,
        ab_stages=ab_stages,
        cluster_m=cluster_m,
        consumer_regs=consumer_regs,
        runtime_direct=runtime_direct,
        clc=clc,
    )
    if l2_swizzle_size is not None:
        config.config[TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY] = l2_swizzle_size
    bound.set_config(config)
    return bound


def _code_for(
    args: tuple[torch.Tensor, ...],
    config: helion.Config,
) -> str:
    _selected_kernel.reset()
    bound = _selected_kernel.bind(args)
    bound.env.config_spec.tcgen05.search_enabled = True
    with (
        patch.dict(os.environ, {"HELION_CUTE_MMA_IMPL": "tcgen05"}, clear=False),
        patch_cute_mma_support(),
    ):
        return bound.to_code(config)


def _wrapper_plans(code: str) -> list[dict[str, object]]:
    marker = "._helion_cute_wrapper_plans = "
    payload = next(line for line in code.splitlines() if marker in line).split(
        marker, 1
    )[1]
    return list(ast.literal_eval(payload))


def _scheduler_mailbox_publish_fields(code: str) -> tuple[set[int], set[int]]:
    from helion._compiler.cute.tcgen05.scheduler_pids import (
        _literal_mailbox_access_fields,
    )

    tree = ast.parse(code)
    scheduler_roles = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and any(
            isinstance(stmt, ast.Assign)
            and "StaticPersistentGroupTileScheduler.create" in ast.unparse(stmt)
            for stmt in node.body
        )
    ]
    assert len(scheduler_roles) == 1
    scheduler_role = scheduler_roles[0]
    scheduler_loops = [
        (index, stmt)
        for index, stmt in enumerate(scheduler_role.body)
        if isinstance(stmt, ast.While)
        and ast.unparse(stmt.test).endswith(".is_valid_tile")
    ]
    assert len(scheduler_loops) == 1
    loop_index, scheduler_loop = scheduler_loops[0]
    steady_writes = _literal_mailbox_access_fields(
        ast.Module(body=scheduler_loop.body, type_ignores=[]),
        "tcgen05_work_tile_smem",
    )[1]
    terminal_writes = _literal_mailbox_access_fields(
        ast.Module(body=scheduler_role.body[loop_index + 1 :], type_ignores=[]),
        "tcgen05_work_tile_smem",
    )[1]
    return steady_writes, terminal_writes


def _runtime_tile_record_load_fields(node: ast.AST) -> set[int]:
    records_name = "tcgen05_grouped_runtime_tile_records"
    source = ast.unparse(node)
    fields = {
        int(field)
        for field in Tcgen05GroupedRuntimeTileField
        if (
            f"cutlass.Int32({int(field)}) * "
            f"cutlass.Int32({records_name}.layout.stride[1])"
        )
        in source
    }
    # Each direct literal load names the table exactly three times: its base
    # iterator and its two strides. These checks reject duplicate, nonliteral,
    # or aliased accesses instead of silently accepting incomplete coverage.
    assert source.count(f"{records_name}.iterator") == len(fields)
    assert source.count(records_name) == 3 * len(fields)
    return fields


def _call_count(
    tree: ast.AST,
    receiver: str,
    method: str,
    first_arg: str | None = None,
) -> int:
    return sum(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == receiver
        and node.func.attr == method
        and (
            first_arg is None
            or (
                bool(node.args)
                and isinstance(node.args[0], ast.Name)
                and node.args[0].id == first_arg
            )
        )
        for node in ast.walk(tree)
    )


def test_grouped_worklist_nm_runtime_tile_table_mapping() -> None:
    rows = [[2, 0, 257, 448], [0, 448, 513, 672], [1, 1120, 65, 224]]
    problem_sizes = [(12_800, row[3], 128, 1) for row in rows]
    records = _tcgen05_grouped_runtime_nm_tile_records(
        rows,
        problem_sizes,
        source_tile_m=224,
        source_tile_n=256,
        l2_swizzle_size=8,
    )
    assert records.shape[1] == TCGEN05_GROUPED_RUNTIME_TILE_FIELD_COUNT

    cursor = 0
    for metadata_idx, (real_group, start, actual_m, aligned_m) in enumerate(rows):
        m_tiles = aligned_m // 224
        n_tiles = 50
        count = m_tiles * n_tiles
        group_records = records[cursor : cursor + count].tolist()
        coords = [
            (
                record[Tcgen05GroupedRuntimeTileField.CTA_M],
                record[Tcgen05GroupedRuntimeTileField.CTA_N],
            )
            for record in group_records
        ]
        assert sorted(coords) == [
            (tile_m, tile_n) for tile_m in range(m_tiles) for tile_n in range(n_tiles)
        ]
        if metadata_idx == 0:
            assert coords[:32] == [
                *((tile_m, tile_n) for tile_m in (0, 1) for tile_n in range(8)),
                *((tile_m, tile_n) for tile_m in (1, 0) for tile_n in range(8, 16)),
            ]
        for record in group_records:
            tile_m = record[Tcgen05GroupedRuntimeTileField.CTA_M]
            assert tuple(
                record[field]
                for field in (
                    Tcgen05GroupedRuntimeTileField.METADATA_IDX,
                    Tcgen05GroupedRuntimeTileField.GROUP_IDX,
                    Tcgen05GroupedRuntimeTileField.PROBLEM_M,
                    Tcgen05GroupedRuntimeTileField.PROBLEM_N,
                    Tcgen05GroupedRuntimeTileField.PROBLEM_K,
                    Tcgen05GroupedRuntimeTileField.GLOBAL_M_START,
                )
            ) == (
                metadata_idx,
                real_group,
                aligned_m,
                12_800,
                128,
                start,
            )
            assert record[Tcgen05GroupedRuntimeTileField.VALID_M] == min(
                224, max(actual_m - tile_m * 224, 0)
            )
            assert record[Tcgen05GroupedRuntimeTileField.STORE_M] == min(
                224, aligned_m - tile_m * 224
            )
        cursor += count
    assert cursor == len(records)


@pytest.mark.parametrize("l2_swizzle_size", [1, 8])
def test_grouped_worklist_nm_runtime_tile_table_is_built_on_the_host(
    l2_swizzle_size: int,
) -> None:
    """The launcher keeps the table for every eager stream, behind a
    blocking copy from the host.  Under a default device (``torch.device``
    as a context, ``torch.set_default_device``) a factory without a device
    makes a device tensor, whose values are queued on the building stream
    alone: the table is a host tensor whatever the default is."""
    rows = [[2, 0, 257, 448], [0, 448, 513, 672], [1, 1120, 65, 224]]
    problem_sizes = [(12_800, row[3], 128, 1) for row in rows]

    def build() -> torch.Tensor:
        return _tcgen05_grouped_runtime_nm_tile_records(
            rows,
            problem_sizes,
            source_tile_m=224,
            source_tile_n=256,
            l2_swizzle_size=l2_swizzle_size,
        )

    expected = build()
    # A default device without data stands in for a GPU.
    with torch.device("meta"):
        records = build()
    assert records.device.type == "cpu"
    assert torch.equal(records, expected)


@pytest.mark.parametrize(
    "problem_size",
    (
        (128, 64, 64, 2),
        (128, 32, 64, 1),
    ),
)
def test_grouped_worklist_nm_runtime_tile_table_rejects_invalid_problem_shape(
    problem_size: tuple[int, int, int, int],
) -> None:
    with pytest.raises(
        helion.exc.BackendUnsupported,
        match="require batch 1 and problem M matching",
    ):
        _tcgen05_grouped_runtime_nm_tile_records(
            [[0, 0, 33, 64]],
            [problem_size],
            source_tile_m=32,
            source_tile_n=128,
            l2_swizzle_size=1,
        )


def test_grouped_worklist_nm_small_tile_table_matches_reference() -> None:
    rows = [[2, 0, 33, 64], [0, 64, 65, 96]]
    problem_sizes = [(896, row[3], 128, 1) for row in rows]
    records = _tcgen05_grouped_runtime_nm_tile_records(
        rows,
        problem_sizes,
        source_tile_m=32,
        source_tile_n=128,
        l2_swizzle_size=3,
    )

    expected: list[list[int]] = []
    for metadata_idx, (real_group, start, actual_m, aligned_m) in enumerate(rows):
        m_tiles = aligned_m // 32
        n_tiles = 7
        panel_size = 3
        for local_idx in range(m_tiles * n_tiles):
            panel_span = panel_size * m_tiles
            panel_idx = local_idx // panel_span
            panel_linear = local_idx % panel_span
            panel_width = min(panel_size, n_tiles - panel_idx * panel_size)
            tile_m = panel_linear // panel_width
            tile_n = panel_idx * panel_size + panel_linear % panel_width
            if panel_idx % 2:
                tile_m = m_tiles - 1 - tile_m
            expected.append(
                [
                    tile_m,
                    tile_n,
                    metadata_idx,
                    real_group,
                    aligned_m,
                    896,
                    128,
                    start,
                    min(32, max(actual_m - tile_m * 32, 0)),
                    32,
                ]
            )

    assert len(records) == 35
    assert records.tolist() == expected


@pytest.mark.parametrize("l2_swizzle_size", (1, 8))
def test_grouped_worklist_nm_tile_table_excludes_zero_tile_groups(
    l2_swizzle_size: int,
) -> None:
    records = _tcgen05_grouped_runtime_nm_tile_records(
        [[0, 0, 0, 0], [1, 0, 33, 224]],
        [(256, 0, 128, 1), (256, 224, 128, 1)],
        source_tile_m=224,
        source_tile_n=256,
        l2_swizzle_size=l2_swizzle_size,
    )

    # The zero-tile row is absent before either raster path performs division
    # or modulo; the surviving row retains its original metadata index.
    assert records.tolist() == [[0, 0, 1, 1, 224, 256, 128, 0, 33, 224]]


def test_grouped_worklist_nm_runtime_direct_clc_checks_grid_z_limit() -> None:
    _validate_tcgen05_grouped_runtime_direct_clc_grid(
        TCGEN05_GROUPED_RUNTIME_DIRECT_CLC_MAX_CLUSTERS
    )
    with pytest.raises(
        helion.exc.BackendUnsupported,
        match="requires at most 65535 exact tile records",
    ):
        _validate_tcgen05_grouped_runtime_direct_clc_grid(
            TCGEN05_GROUPED_RUNTIME_DIRECT_CLC_MAX_CLUSTERS + 1
        )


def _assert_output(
    out: torch.Tensor,
    args: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> None:
    a_packed, b_grouped, work_tile_metadata = args
    for group, start, valid_m, store_m in work_tile_metadata.cpu().tolist():
        expected = (
            a_packed[start : start + valid_m].float() @ b_grouped[group].float().T
        ).to(out.dtype)
        torch.testing.assert_close(
            out[start : start + valid_m],
            expected,
            rtol=3e-2,
            atol=3e-2,
        )
        torch.testing.assert_close(
            out[start + valid_m : start + store_m],
            torch.zeros_like(out[start + valid_m : start + store_m]),
            rtol=0,
            atol=0,
        )


def _capture_and_replay(
    bound: Callable[..., torch.Tensor],
    args: tuple[torch.Tensor, ...],
    *,
    poison: float = float("nan"),
) -> torch.Tensor:
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = bound(*args)
    torch.cuda.synchronize()

    captured.fill_(poison)
    graph.replay()
    torch.cuda.synchronize()
    return captured


def _run_graph_replay(
    args: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    block_k: int = 128,
    *,
    ab_stages: int | None = None,
    source_m_tile: int | None = None,
    cluster_m: int = 2,
    consumer_regs: int | None = None,
    l2_swizzle_size: int | None = None,
    runtime_direct: bool | None = None,
    clc: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    with patch.dict(os.environ, {"HELION_CUTE_MMA_IMPL": "tcgen05"}, clear=False):
        bound = _configured_bound(
            args,
            block_k,
            ab_stages=ab_stages,
            source_m_tile=source_m_tile,
            cluster_m=cluster_m,
            consumer_regs=consumer_regs,
            l2_swizzle_size=l2_swizzle_size,
            runtime_direct=runtime_direct,
            clc=clc,
        )
        warmup = bound(*args)
        torch.cuda.synchronize()
        _assert_output(warmup, args)
        warmup = warmup.clone()
        captured = _capture_and_replay(bound, args)

    assert bool(torch.isfinite(captured).all().item())
    _assert_output(captured, args)
    return warmup, captured


def _run_standard_graph_replay_case(
    m_sizes: tuple[int, ...],
    *,
    n: int,
    k: int,
    source_m_tile: int,
    block_k: int = 64,
    ab_stages: int | None = None,
    cluster_m: int = 2,
    consumer_regs: int | None = None,
    mn_major_b: bool = False,
    l2_swizzle_size: int | None = None,
    runtime_direct: bool | None = None,
    expected_metadata: list[list[int]] | None = None,
    exact_replay: bool = False,
) -> None:
    _require_runtime_cuda13_sm100_or_newer()
    args = _make_args(
        m_sizes,
        n=n,
        k=k,
        dirty_padding=True,
        mn_major_b=mn_major_b,
        source_m_tile=source_m_tile,
    )
    expected_b_stride = (n * k, 1, n) if mn_major_b else (n * k, k, 1)
    assert tuple(args[1].stride()) == expected_b_stride
    if expected_metadata is not None:
        assert args[2].cpu().tolist() == expected_metadata

    warmup, captured = _run_graph_replay(
        args,
        block_k,
        ab_stages=ab_stages,
        source_m_tile=source_m_tile,
        cluster_m=cluster_m,
        consumer_regs=consumer_regs,
        l2_swizzle_size=l2_swizzle_size,
        runtime_direct=runtime_direct,
    )
    if exact_replay:
        torch.testing.assert_close(captured, warmup, rtol=0, atol=0)


def _refresh_worklist_without_recompile(
    bound: Any,
    args: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    m_sizes: tuple[int, ...],
    group_ids: tuple[int, ...],
    source_m_tile: int,
) -> None:
    cached_path = bound.get_cached_path()
    compile_cache_size = len(bound._compile_cache)
    metadata = []
    start = 0
    for group, actual_m in zip(group_ids, m_sizes, strict=True):
        store_m = _aligned_m(actual_m, source_m_tile)
        metadata.append([group, start, actual_m, store_m])
        start += store_m
    assert start == args[0].size(0)
    args[0].normal_()
    args[2].copy_(torch.tensor(metadata, device=DEVICE, dtype=torch.int32))
    refreshed = bound(*args)
    torch.cuda.synchronize()
    _assert_output(refreshed, args)
    assert len(bound._compile_cache) == compile_cache_size
    assert bound.get_cached_path() == cached_path


def _require_codegen_cuda() -> None:
    if DEVICE.type != "cuda":
        pytest.skip("tcgen05 selected-path codegen needs CUDA fake inputs")


def _require_runtime_cuda13_sm100_or_newer() -> None:
    _require_codegen_cuda()
    if not requires_cuda_version("13"):
        pytest.skip("tcgen05 selected-path runtime needs CUDA >= 13")
    from helion._compiler.cute.mma_support import get_cute_mma_support

    with torch.cuda.device(DEVICE):
        major, _minor = torch.cuda.get_device_capability(DEVICE)
    if major < 10:
        pytest.skip("tcgen05 requires SM100+")
    if not get_cute_mma_support().tcgen05_f16bf16:
        pytest.skip("tcgen05 F16/BF16 MMA is not supported on this machine")


def test_grouped_worklist_nm_unmatched_gb300_uses_generic_default() -> None:
    _require_runtime_cuda13_sm100_or_newer()
    if torch.cuda.get_device_name(DEVICE) != "NVIDIA GB300":
        pytest.skip("the unmatched-product promotion gate is specific to GB300")

    args = _make_args(
        (1901, 1913, 1925, 1937, 1949, 1961, 1973, 1985),
        n=512,
        k=256,
        dirty_padding=True,
        source_m_tile=TCGEN05_GROUPED_WORKLIST_LARGE_SOURCE_M_TILE,
    )
    kernel = helion.kernel(
        _selected_kernel.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
    )
    with patch.dict(os.environ, {"HELION_CUTE_MMA_IMPL": "tcgen05"}, clear=False):
        bound = kernel.bind(args)
        grouped_seeds = [
            config
            for config in bound.config_spec.compiler_seed_configs
            if config.config.get(TCGEN05_GROUPED_MODE_CONFIG_KEY)
            == TCGEN05_GROUPED_MODE_WORKLIST_NM
        ]
        assert grouped_seeds
        assert bound.config_spec.compiler_default_config == grouped_seeds[0]

        out = bound(*args)
        torch.cuda.synchronize()

    _assert_output(out, args)


@skipUnlessTcgen05RuntimeNPtx
def test_grouped_worklist_nm_codegen_and_wrapper_plan() -> None:
    _require_codegen_cuda()

    code = _code_for(
        _make_args((1, 127, 224, 256), n=224, k=128),
        _selected_config(runtime_direct=True),
    )

    assert "StaticPersistentGroupTileScheduler.create" not in code
    assert "tcgen05_grouped_runtime_tile_records.iterator" in code
    assert "TensorMapManager" in code
    assert "update_tensormap" in code
    assert "cute.nvgpu.tcgen05.CtaGroup.TWO" in code
    assert "cute.local_tile(tma_tensor_a, (256, 128)" in code
    assert "cute.local_tile(tcgen05_tma_tensor_b_tail, (256, 128)" in code
    assert "cute.local_tile(tcgen05_tma_store_tensor, (256, 256)," in code
    assert "StMatrix8x8x16bOp(transpose=True, num_matrices=4)" in code

    plan = next(
        plan
        for plan in _wrapper_plans(code)
        if plan["kind"] == "tcgen05_grouped_static_persistent"
    )
    assert {
        "orientation": plan["orientation"],
        "worklist_metadata": plan["worklist_metadata"],
        "dynamic_ab_tensormaps": plan["dynamic_ab_tensormaps"],
        "dynamic_d_tensormap": plan["dynamic_d_tensormap"],
        "scheduler_mode": plan["scheduler_mode"],
        "bm": plan["bm"],
    } == {
        "orientation": "nm",
        "worklist_metadata": True,
        "dynamic_ab_tensormaps": True,
        "dynamic_d_tensormap": True,
        "scheduler_mode": Tcgen05GroupedSchedulerMode.RUNTIME_DIRECT.value,
        "bm": 256,
    }
    assert "problem_sizes_arg" not in plan
    assert "starts_arg" not in plan
    assert "real_groups_arg" not in plan
    assert "tcgen05_grouped_problem_sizes" not in code
    assert "tcgen05_grouped_starts" not in code
    d_plan = next(
        plan for plan in _wrapper_plans(code) if plan["kind"] == "tcgen05_d_tma"
    )
    assert (d_plan["bm"], d_plan["bn"], d_plan["orientation"]) == (256, 256, "nm")
    assert not {
        "problem_sizes_arg",
        "starts_arg",
        "real_groups_arg",
    }.intersection(plan)
    wrapper_body: list[str] = []
    wrapper_call_args: list[str] = []
    _append_cute_wrapper_plan(wrapper_body, wrapper_call_args, plan, num_sm=148)
    assert plan["sched_params_arg"] not in wrapper_call_args


@skipUnlessTcgen05RuntimeNPtx
def test_grouped_worklist_nm_runtime_direct_clc_uses_exact_record_ids() -> None:
    _require_codegen_cuda()

    config = _selected_config(
        block_k=64,
        source_m_tile=256,
        ab_stages=6,
        consumer_regs=256,
        runtime_direct=True,
        clc=True,
    )
    config.config[TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY] = 8
    code = _code_for(
        _make_args((1, 127, 256, 256), n=512, k=128),
        config,
    )

    assert "_cute_issue_clc_query_nomulticast" in code
    assert "StaticPersistentGroupTileScheduler.create" not in code
    assert "tcgen05_grouped_runtime_tile_records.iterator" in code
    # (the 2-CTA cluster's consumers read the mailbox stage whole before
    # releasing it to the leader)
    assert "_runtime_direct_linear_idx = tcgen05_role_local_0_mailbox[2]" in code
    assert (
        "tcgen05_clc_cluster_bidz = cutlass.Int32(cute.arch.block_idx()[2])"
    ) in code
    assert TCGEN05_GROUPED_RUNTIME_TILE_FIELD_COUNT == 10
    tree = ast.parse(code)
    kernel = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_helion__selected_kernel"
    )
    runtime_role_nodes = [
        node
        for node in kernel.body
        if isinstance(node, ast.If)
        and any(
            isinstance(name, ast.Name)
            and name.id == "tcgen05_grouped_runtime_tile_records"
            for name in ast.walk(node)
        )
    ]
    record_name = "tcgen05_grouped_runtime_tile_records"
    assert sum(
        sum(
            isinstance(name, ast.Name) and name.id == record_name
            for name in ast.walk(node)
        )
        for node in runtime_role_nodes
    ) == sum(
        isinstance(name, ast.Name) and name.id == record_name
        for name in ast.walk(kernel)
    )
    runtime_roles = [
        (ast.unparse(node.test), _runtime_tile_record_load_fields(node))
        for node in runtime_role_nodes
    ]
    assert runtime_roles == [
        (
            "cute.arch.make_warp_uniform(cute.arch.warp_idx()) == cutlass.Int32(5)",
            {
                int(Tcgen05GroupedRuntimeTileField.CTA_M),
                int(Tcgen05GroupedRuntimeTileField.CTA_N),
                int(Tcgen05GroupedRuntimeTileField.GROUP_IDX),
                int(Tcgen05GroupedRuntimeTileField.GLOBAL_M_START),
                int(Tcgen05GroupedRuntimeTileField.VALID_M),
            },
        ),
        (
            "cute.arch.make_warp_uniform(cute.arch.warp_idx()) == cutlass.Int32(4)",
            {int(Tcgen05GroupedRuntimeTileField.VALID_M)},
        ),
        (
            "cute.arch.make_warp_uniform(cute.arch.warp_idx()) < cutlass.Int32(4)",
            {
                int(Tcgen05GroupedRuntimeTileField.CTA_M),
                int(Tcgen05GroupedRuntimeTileField.CTA_N),
                int(Tcgen05GroupedRuntimeTileField.GLOBAL_M_START),
                int(Tcgen05GroupedRuntimeTileField.VALID_M),
            },
        ),
    ]
    assert sum(len(fields) for _predicate, fields in runtime_roles) == 10
    plans = _wrapper_plans(code)
    grouped_plan = next(
        plan for plan in plans if plan["kind"] == "tcgen05_grouped_static_persistent"
    )
    assert (
        grouped_plan["scheduler_mode"] == Tcgen05GroupedSchedulerMode.RUNTIME_CLC.value
    )
    wrapper_body: list[str] = []
    wrapper_call_args: list[str] = []
    _append_cute_wrapper_plan(
        wrapper_body,
        wrapper_call_args,
        grouped_plan,
        num_sm=148,
    )
    assert "    grid_z = tcgen05_grouped_total_clusters" in wrapper_body
    assert grouped_plan["sched_params_arg"] not in wrapper_call_args
    assert not any(
        "StaticPersistentGroupTileScheduler.get_grid_shape" in line
        for line in wrapper_body
    )
    ab_plan = next(plan for plan in plans if plan["kind"] == "tcgen05_ab_tma")
    assert ab_plan["use_pdl"] is True


def test_grouped_worklist_nm_k_major_b_swizzle_override_is_load_bearing() -> None:
    _require_codegen_cuda()

    config = _selected_config(
        block_k=64,
        source_m_tile=TCGEN05_GROUPED_WORKLIST_SMALL_SOURCE_M_TILE,
        cluster_m=1,
        runtime_direct=True,
    )
    config.config["tcgen05_layout_overrides_smem_swizzle_b"] = 128
    code = _code_for(
        _make_args(
            (1, 17),
            n=256,
            k=128,
            source_m_tile=TCGEN05_GROUPED_WORKLIST_SMALL_SOURCE_M_TILE,
        ),
        config,
    )

    device_b_layouts = [
        line.strip()
        for line in code.splitlines()
        if line.strip().startswith("sB_layout = ")
    ]
    assert device_b_layouts
    assert all("SmemLayoutAtomKind.K_SW128" in line for line in device_b_layouts)
    assert all("order=(1, 2, 3)" in line for line in device_b_layouts)

    ab_plan = next(
        plan for plan in _wrapper_plans(code) if plan["kind"] == "tcgen05_ab_tma"
    )
    assert ab_plan["b_k_major"] is True
    assert ab_plan["smem_swizzle_b"] == 128
    wrapper_body: list[str] = []
    wrapper_call_args: list[str] = []
    _append_cute_wrapper_plan(wrapper_body, wrapper_call_args, ab_plan)
    wrapper_source = "\n".join(wrapper_body)
    assert "SmemLayoutAtomKind.K_SW128" in wrapper_source
    assert "order=(1, 2, 3)" in wrapper_source


def test_grouped_worklist_nm_runtime_direct_clc_rejects_dynamic_tensormaps() -> None:
    _require_codegen_cuda()

    config = _selected_config(
        block_k=64,
        source_m_tile=256,
        ab_stages=6,
        consumer_regs=256,
        runtime_direct=True,
        clc=True,
    )
    with pytest.raises(
        helion.exc.BackendUnsupported,
        match="requires fixed full-allocation TensorMaps",
    ):
        # N=224 is a valid worklist extent, but it is not a whole 256-wide
        # CtaGroup.TWO MMA tile and therefore needs per-CTA dynamic TensorMaps.
        _code_for(_make_args((1, 127, 256), n=224, k=128), config)


def test_grouped_worklist_nm_can_retain_scheduler_mailbox() -> None:
    from helion._compiler.cute.tcgen05.scheduler_pids import (
        _literal_mailbox_access_fields,
    )

    _require_codegen_cuda()

    with (
        patch(
            "helion._compiler.cute.cute_mma.tcgen05_runtime_n_ptx_compatible",
            return_value=False,
        ),
        patch(
            "helion._compiler.cute.cute_mma.warn_tcgen05_runtime_n_ptx_fallback"
        ) as warn_fallback,
    ):
        code = _code_for(
            _make_args((1, 127, 224, 256), n=224, k=128),
            _selected_config(runtime_direct=False),
        )

    assert "StaticPersistentGroupTileScheduler.create" in code
    assert "tcgen05_grouped_runtime_tile_records.iterator" not in code
    assert "cutlass.experimental.primitives.inline_ptx(" not in code
    assert "cute.gemm(" in code
    warn_fallback.assert_not_called()
    assert "tcgen05_work_tile_smem" in code
    assert (
        "cutlass.Int32(0) < tcgen05_grouped_selected_source_m_tiles <= "
        "tcgen05_grouped_selected_source_n_tiles"
    ) in code
    assert TCGEN05_GROUPED_WORKLIST_MAILBOX_FIELD_COUNT == 9
    alloc_fn = (
        "cutlass.utils.SmemAllocator().allocate_array"
        if cutedsl_compat.requires_dynamic_tcgen05_smem(torch.device(DEVICE))
        else "cute.arch.alloc_smem"
    )
    assert (
        f"{alloc_fn}(cutlass.Int32, {TCGEN05_GROUPED_WORKLIST_MAILBOX_FIELD_COUNT},"
    ) in code
    consumer_fields, producer_fields = _literal_mailbox_access_fields(
        ast.parse(code), "tcgen05_work_tile_smem"
    )
    assert (
        consumer_fields
        == producer_fields
        == set(range(TCGEN05_GROUPED_WORKLIST_MAILBOX_FIELD_COUNT))
    )
    assert _scheduler_mailbox_publish_fields(code) == (
        set(range(TCGEN05_GROUPED_WORKLIST_MAILBOX_FIELD_COUNT)),
        {2},
    )
    role_sources = {
        ast.unparse(node.test): ast.unparse(node)
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.If) and "while tcgen05_role_local_" in ast.unparse(node)
    }
    expected_role_fields = {
        "cute.arch.make_warp_uniform(cute.arch.warp_idx()) == cutlass.Int32(4)": {
            0,
            1,
            2,
            5,
            6,
        },
        "cute.arch.make_warp_uniform(cute.arch.warp_idx()) == cutlass.Int32(5)": set(
            range(TCGEN05_GROUPED_WORKLIST_MAILBOX_FIELD_COUNT)
        ),
        "cute.arch.make_warp_uniform(cute.arch.warp_idx()) < cutlass.Int32(4)": {
            0,
            1,
            2,
            3,
            5,
            6,
            8,
        },
    }
    assert {
        predicate: _literal_mailbox_access_fields(
            ast.parse(source), "tcgen05_work_tile_smem"
        )[0]
        for predicate, source in role_sources.items()
    } == expected_role_fields
    for predicate in (
        "cute.arch.make_warp_uniform(cute.arch.warp_idx()) == cutlass.Int32(4)",
        "cute.arch.make_warp_uniform(cute.arch.warp_idx()) == cutlass.Int32(5)",
    ):
        role_source = role_sources[predicate]
        assert "tcgen05_grouped_selected_tile_start" not in role_source
        assert "tcgen05_grouped_valid_m =" not in role_source
        assert "tcgen05_grouped_store_m =" not in role_source
    epi_source = role_sources[
        "cute.arch.make_warp_uniform(cute.arch.warp_idx()) < cutlass.Int32(4)"
    ]
    assert "tcgen05_grouped_selected_tile_start" in epi_source
    assert "tcgen05_grouped_valid_m =" in epi_source
    assert "tcgen05_grouped_store_m =" not in epi_source
    plan = next(
        plan
        for plan in _wrapper_plans(code)
        if plan["kind"] == "tcgen05_grouped_static_persistent"
    )
    assert plan["dynamic_ab_tensormaps"] is True
    assert plan["dynamic_d_tensormap"] is True
    assert (
        plan["scheduler_mode"] == Tcgen05GroupedSchedulerMode.DEVICE_GROUP_SEARCH.value
    )


def test_grouped_worklist_nm_codegen_backstop_rejects_generated_smem() -> None:
    config = _selected_config(
        64,
        TCGEN05_GROUPED_WORKLIST_LARGE_SOURCE_M_TILE,
        ab_stages=7,
    )
    with (
        forbid_cuda_work(),
        mock_cuda_unavailable(),
        _cpu_codegen_target(),
        patch(f"{__name__}.DEVICE", torch.device("cpu")),
    ):
        args = _make_args(
            (224, 256),
            n=224,
            k=64,
            source_m_tile=TCGEN05_GROUPED_WORKLIST_LARGE_SOURCE_M_TILE,
        )
        _selected_kernel.reset()
        bound = cpu_bind(_selected_kernel, args)
        bound.env.config_spec.tcgen05.search_enabled = True
        bound.env.config_spec.tcgen05.ab_stages_three_search_constraints = None
        with (
            patch.dict(os.environ, {"HELION_CUTE_MMA_IMPL": "tcgen05"}, clear=False),
            patch_cute_mma_support(),
            patch.object(
                target_facts,
                "per_cta_smem_capacity_bytes",
                return_value=1,
            ),
            pytest.raises(
                helion.exc.BackendUnsupported,
                match=(
                    "tcgen05 grouped worklist proved allocations require "
                    "246784 bytes of per-CTA SMEM, exceeding the 1-byte capacity"
                ),
            ),
        ):
            bound.to_code(config)


def test_grouped_worklist_nm_rejects_alpha_scaled_row() -> None:
    _require_codegen_cuda()

    args = (*_make_args((224, 256), n=224, k=128), 2)
    _selected_kernel.reset()
    bound = _selected_kernel.bind(args)
    assert not bound.env.config_spec.tcgen05.search_enabled
    bound.env.config_spec.tcgen05.search_enabled = True
    with (
        patch.dict(os.environ, {"HELION_CUTE_MMA_IMPL": "tcgen05"}, clear=False),
        patch_cute_mma_support(),
        pytest.raises(
            helion.exc.BackendUnsupported,
            match="rank3 grouped semantic proof failed",
        ),
    ):
        bound.to_code(_selected_config())


def test_tcgen05_runtime_instr_desc_n_field_matches_cutlass() -> None:
    import cutlass
    from cutlass.experimental.primitives import Tcgen05InstrDesc

    def build(n_dim: int) -> int:
        # Mirror the pinned BF16/F32 K-major layout used by the grouped tail.
        return int(
            Tcgen05InstrDesc.build(
                c_dtype=cutlass.Float32,
                a_dtype=cutlass.BFloat16,
                b_dtype=cutlass.BFloat16,
                a_major=0,
                b_major=0,
                n_dim=n_dim,
                m_dim=256,
            )
        )

    runtime_n = 32
    encoded = build(0) | (
        (runtime_n >> _TCGEN05_INSTR_DESC_N_LOW_BITS)
        << _TCGEN05_INSTR_DESC_N_FIELD_SHIFT
    )
    assert encoded == build(runtime_n)


@pytest.mark.parametrize(
    ("block_k", "source_m_tile"),
    (
        (64, TCGEN05_GROUPED_WORKLIST_SMALL_SOURCE_M_TILE),
        (64, TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_DEFAULT),
        (64, TCGEN05_GROUPED_WORKLIST_LARGE_SOURCE_M_TILE),
        (128, TCGEN05_GROUPED_WORKLIST_SMALL_SOURCE_M_TILE),
        (128, TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_DEFAULT),
        (128, TCGEN05_GROUPED_WORKLIST_LARGE_SOURCE_M_TILE),
    ),
)
def test_grouped_worklist_nm_runtime_n_tail_descriptors_codegen(
    block_k: int,
    source_m_tile: int,
) -> None:
    _require_codegen_cuda()

    config = _selected_config(
        block_k,
        source_m_tile,
        ab_stages=3,
        cluster_m=(
            1 if source_m_tile == TCGEN05_GROUPED_WORKLIST_SMALL_SOURCE_M_TILE else 2
        ),
        runtime_direct=True,
    )
    with patch(
        "helion._compiler.cute.cute_mma.tcgen05_runtime_n_ptx_compatible",
        return_value=True,
    ):
        code = _code_for(
            _make_args((1, 257), n=512, k=128, source_m_tile=source_m_tile),
            config,
        )

    is_two_cta = source_m_tile != TCGEN05_GROUPED_WORKLIST_SMALL_SOURCE_M_TILE
    assert "cutlass.experimental.primitives.inline_ptx(" in code
    if is_two_cta:
        assert (
            "tcgen05_tma_b_peer_delta = mma_slice_tidx * "
            "(tcgen05_tma_runtime_mma_n // cutlass.Int32(2) - "
            f"cutlass.Int32({source_m_tile // 2}))"
        ) in code
        assert (
            "tcgen05_tma_tensor_b_tail = cute.domain_offset("
            "(tcgen05_tma_b_peer_delta, 0), tma_tensor_b)"
        ) in code
        assert (
            f"cute.local_tile(tcgen05_tma_tensor_b_tail, "
            f"({source_m_tile}, {block_k})" in code
        )
    else:
        assert "tcgen05_tma_b_peer_delta" not in code
        assert "tcgen05_tma_tensor_b_tail" not in code
        assert f"cute.local_tile(tma_tensor_b, ({source_m_tile}, {block_k})" in code
    assert f"n_dim=0, m_dim={256 if is_two_cta else 128}" in code
    assert f"if tcgen05_runtime_mma_n == cutlass.Int32({source_m_tile}):" in code
    assert f"tcgen05.mma.cta_group::{2 if is_two_cta else 1}.kind::f16" in code
    tree = ast.parse(code)
    instr_desc_call = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and ast.unparse(node.func).endswith("Tcgen05InstrDesc.build")
    )
    instr_desc_dtypes = {
        keyword.arg: ast.unparse(keyword.value)
        for keyword in instr_desc_call.keywords
        if keyword.arg in {"a_dtype", "b_dtype", "c_dtype"}
    }
    assert instr_desc_dtypes == {
        "a_dtype": "cutlass.BFloat16",
        "b_dtype": "cutlass.BFloat16",
        "c_dtype": "cutlass.Float32",
    }
    tail_predicate = f"tcgen05_grouped_valid_m <= cutlass.Int32({source_m_tile - 16})"
    tail_guards = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If) and ast.unparse(node.test) == tail_predicate
    ]
    assert len(tail_guards) == (2 if is_two_cta else 1)
    mma_guard = next(
        node for node in tail_guards if "Tcgen05InstrDesc.build" in ast.unparse(node)
    )
    assert "tcgen05_tma_b_peer_delta" not in ast.unparse(mma_guard)
    if is_two_cta:
        tma_guard = next(
            node
            for node in tail_guards
            if "tcgen05_tma_b_peer_delta" in ast.unparse(node)
        )
        assert "tcgen05_tma_tensor_b_tail" in ast.unparse(tma_guard)
        assert "Tcgen05InstrDesc.build" not in ast.unparse(tma_guard)
        # Keep both sides of the dynamic tail branch on the same CuTe pytree by
        # normalizing the full-N TensorMap with a DSL-typed zero domain offset.
        normalized_tail_runs = []
        for node in ast.walk(tree):
            body = getattr(node, "body", None)
            if not isinstance(body, list):
                continue
            for index in range(len(body) - 2):
                run = body[index : index + 3]
                if (
                    "tcgen05_tma_b_peer_delta = cutlass.Int32(0)" in ast.unparse(run[0])
                    and "tcgen05_tma_tensor_b_tail = cute.domain_offset("
                    in ast.unparse(run[1])
                    and run[2] is tma_guard
                ):
                    normalized_tail_runs.append(run)
        assert len(normalized_tail_runs) == 1


@pytest.mark.parametrize(
    ("block_k", "source_m_tile"),
    (
        (64, TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_DEFAULT),
        (128, TCGEN05_GROUPED_WORKLIST_LARGE_SOURCE_M_TILE),
    ),
)
def test_grouped_worklist_nm_fixed_full_allocation_tensormaps_codegen(
    block_k: int,
    source_m_tile: int,
) -> None:
    from helion._compiler.cute.tcgen05.scheduler_pids import (
        _literal_mailbox_access_fields,
    )

    _require_codegen_cuda()

    code = _code_for(
        _make_args((1, 257), n=512, k=128, source_m_tile=source_m_tile),
        _selected_config(block_k, source_m_tile),
    )

    assert "TensorMapManager" not in code
    assert "update_tensormap" not in code
    assert "tcgen05_grouped_tensormap" not in code
    assert "tcgen05_grouped_d_tensormap" not in code
    assert "tcgen05_tma_full_tile =" not in code
    consumer_fields, producer_fields = _literal_mailbox_access_fields(
        ast.parse(code), "tcgen05_work_tile_smem"
    )
    assert consumer_fields == producer_fields == {0, 1, 2, 3, 4, 8}
    assert _scheduler_mailbox_publish_fields(code) == ({0, 1, 2, 3, 4, 8}, {2})
    alloc_fn = (
        "cutlass.utils.SmemAllocator().allocate_array"
        if cutedsl_compat.requires_dynamic_tcgen05_smem(torch.device(DEVICE))
        else "cute.arch.alloc_smem"
    )
    assert (
        f"{alloc_fn}(cutlass.Int32, {TCGEN05_GROUPED_WORKLIST_MAILBOX_FIELD_COUNT},"
    ) in code

    plans = _wrapper_plans(code)
    grouped_plan = next(
        plan for plan in plans if plan["kind"] == "tcgen05_grouped_static_persistent"
    )
    assert grouped_plan["source_m_tile"] == source_m_tile
    assert grouped_plan["fixed_tensormaps"] is True
    assert grouped_plan["dynamic_ab_tensormap_rank"] == 2
    assert "dynamic_ab_tensormaps" not in grouped_plan
    assert "dynamic_d_tensormap" not in grouped_plan

    ab_plan = next(plan for plan in plans if plan["kind"] == "tcgen05_ab_tma")
    assert ab_plan["bn"] == source_m_tile
    assert ab_plan["fixed_ab_tensormaps"] is True
    assert "dynamic_ab_tensormaps" not in ab_plan

    d_plan = next(plan for plan in plans if plan["kind"] == "tcgen05_d_tma")
    assert d_plan["fixed_tensormap"] is True
    assert d_plan["rank3_mnl_tensor"] is True


def test_grouped_worklist_nm_partial_m_store_builds_identity_mask() -> None:
    _require_codegen_cuda()

    source_m_tile = TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_DEFAULT
    code = _code_for(
        _make_args((1, 257), n=512, k=128, source_m_tile=source_m_tile),
        _selected_config(64, source_m_tile),
    )
    tree = ast.parse(code)
    valid_m_guards = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and ast.unparse(node.test)
        == f"tcgen05_grouped_valid_m == cutlass.Int32({source_m_tile})"
    ]
    assert len(valid_m_guards) == 1
    valid_m_guard = valid_m_guards[0]
    full_body = ast.Module(body=valid_m_guard.body, type_ignores=[])
    tail_body = ast.Module(body=valid_m_guard.orelse, type_ignores=[])
    assert _call_count(full_body, "cute", "make_identity_tensor") == 0
    assert _call_count(full_body, "cute", "where") == 0
    assert _call_count(tail_body, "cute", "make_identity_tensor") == 1
    assert _call_count(tail_body, "cute", "where") == 1


@pytest.mark.parametrize(
    "source_m_tile",
    (
        TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_DEFAULT,
        TCGEN05_GROUPED_WORKLIST_LARGE_SOURCE_M_TILE,
    ),
)
def test_grouped_worklist_nm_bk128_ab2_keeps_unsplit_tma_store_codegen(
    source_m_tile: int,
) -> None:
    _require_codegen_cuda()

    config = _selected_config(128, source_m_tile, ab_stages=2)
    code = _code_for(
        _make_args(
            (224, 449, 256),
            n=512,
            k=256,
            source_m_tile=source_m_tile,
        ),
        config,
    )

    assert "while tcgen05_role_local_2_valid:" in code
    assert "tcgen05_role_local_2_full_valid" not in code
    assert "tcgen05_role_local_2_edge_valid" not in code
    assert "tcgen05_edge_src" not in code
    assert "cute.copy(tcgen05_tma_store_atom" in code


@pytest.mark.parametrize("runtime_direct", (False, True))
def test_grouped_worklist_nm_one_cta_codegen(runtime_direct: bool) -> None:
    _require_codegen_cuda()

    source_m_tile = TCGEN05_GROUPED_WORKLIST_SMALL_SOURCE_M_TILE
    config = _selected_config(
        64,
        source_m_tile,
        cluster_m=1,
        runtime_direct=runtime_direct,
    )
    with patch(
        "helion._compiler.cute.cute_mma.tcgen05_runtime_n_ptx_compatible",
        return_value=True,
    ):
        code = _code_for(
            _make_args((24, 23), n=512, k=128, source_m_tile=source_m_tile),
            config,
        )

    assert config.block_sizes[:3] == [256, 128, 64]
    assert "cute.nvgpu.tcgen05.CtaGroup.ONE" in code
    assert "cute.nvgpu.tcgen05.CtaGroup.TWO" not in code
    assert "tcgen05_tma_b_peer_delta" not in code
    assert "tcgen05_tma_tensor_b_tail" not in code
    assert "cute.gemm(" in code
    assert ("cutlass.experimental.primitives.inline_ptx(" in code) is runtime_direct
    assert ("tcgen05.mma.cta_group::1.kind::f16" in code) is runtime_direct
    assert "tcgen05.mma.cta_group::2.kind::f16" not in code
    assert "cute.local_tile(tma_tensor_a, (128, 64)" in code
    assert f"cute.local_tile(tma_tensor_b, ({source_m_tile}, 64)" in code
    tma_role_predicate = (
        "cute.arch.make_warp_uniform(cute.arch.warp_idx()) == cutlass.Int32(5)"
    )
    tma_role_sources = [
        ast.unparse(node)
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == tma_role_predicate
        and "while tcgen05_role_local_0" in ast.unparse(node)
    ]
    assert len(tma_role_sources) == 1
    assert "tcgen05_grouped_valid_m =" not in tma_role_sources[0]

    plans = _wrapper_plans(code)
    grouped_plan = next(
        plan for plan in plans if plan["kind"] == "tcgen05_grouped_static_persistent"
    )
    expected_scheduler = (
        Tcgen05GroupedSchedulerMode.RUNTIME_DIRECT
        if runtime_direct
        else Tcgen05GroupedSchedulerMode.DEVICE_GROUP_SEARCH
    )
    assert grouped_plan["scheduler_mode"] == expected_scheduler.value
    assert ("StaticPersistentGroupTileScheduler.create" in code) is not runtime_direct
    assert ("tcgen05_grouped_runtime_tile_records.iterator" in code) is runtime_direct
    if not runtime_direct:
        from helion._compiler.cute.tcgen05.scheduler_pids import (
            _literal_mailbox_access_fields,
        )

        consumer_fields, producer_fields = _literal_mailbox_access_fields(
            ast.parse(code), "tcgen05_work_tile_smem"
        )
        assert consumer_fields == producer_fields == {0, 1, 2, 3, 4, 8}
        assert _scheduler_mailbox_publish_fields(code) == (
            {0, 1, 2, 3, 4, 8},
            {2},
        )
    assert "num_sm_multiplier" not in grouped_plan
    assert {
        "bm": grouped_plan["bm"],
        "bn": grouped_plan["bn"],
        "bk": grouped_plan["bk"],
        "cluster_m": grouped_plan["cluster_m"],
        "cluster_n": grouped_plan["cluster_n"],
        "source_m_tile": grouped_plan["source_m_tile"],
        "fixed_tensormaps": grouped_plan["fixed_tensormaps"],
    } == {
        "bm": 128,
        "bn": source_m_tile,
        "bk": 64,
        "cluster_m": 1,
        "cluster_n": 1,
        "source_m_tile": source_m_tile,
        "fixed_tensormaps": True,
    }

    ab_plan = next(plan for plan in plans if plan["kind"] == "tcgen05_ab_tma")
    assert (ab_plan["bm"], ab_plan["bn"], ab_plan["bk"]) == (
        128,
        source_m_tile,
        64,
    )
    d_plan = next(plan for plan in plans if plan["kind"] == "tcgen05_d_tma")
    assert (d_plan["bm"], d_plan["bn"]) == (128, source_m_tile)


@pytest.mark.parametrize("runtime_n_ptx", (False, True))
@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
def test_grouped_worklist_nm_one_cta_runtime_direct_uses_physical_n_tile(
    runtime_n_ptx: bool,
    dtype: torch.dtype,
) -> None:
    _require_codegen_cuda()

    source_m_tile = TCGEN05_GROUPED_WORKLIST_SMALL_SOURCE_M_TILE
    config = _selected_config(
        64,
        source_m_tile,
        cluster_m=1,
        runtime_direct=True,
    )
    with (
        patch(
            "helion._compiler.cute.cute_mma.tcgen05_runtime_n_ptx_compatible",
            return_value=runtime_n_ptx,
        ),
        patch(
            "helion._compiler.cute.cute_mma.warn_tcgen05_runtime_n_ptx_fallback"
        ) as warn_fallback,
    ):
        code = _code_for(
            _make_args((24, 23, 19, 17, 20, 15), n=4096, k=128, dtype=dtype),
            config,
        )

    assert warn_fallback.call_count == (not runtime_n_ptx)

    assert "cute.nvgpu.tcgen05.CtaGroup.ONE" in code
    uses_runtime_n_ptx = runtime_n_ptx and dtype == torch.bfloat16
    assert ("cutlass.experimental.primitives.inline_ptx(" in code) is uses_runtime_n_ptx
    assert ("tcgen05.mma.cta_group::1.kind::f16" in code) is uses_runtime_n_ptx
    assert "cute.gemm(" in code
    assert "tcgen05.mma.cta_group::2.kind::f16" not in code
    assert "StaticPersistentGroupTileScheduler.create" not in code
    assert "tcgen05_grouped_runtime_tile_records.iterator" in code
    grouped_plan = next(
        plan
        for plan in _wrapper_plans(code)
        if plan["kind"] == "tcgen05_grouped_static_persistent"
    )
    assert (
        grouped_plan["scheduler_mode"]
        == Tcgen05GroupedSchedulerMode.RUNTIME_DIRECT.value
    )
    assert grouped_plan["bm"] == 128
    assert "problem_sizes_arg" not in grouped_plan
    assert "starts_arg" not in grouped_plan
    assert "real_groups_arg" not in grouped_plan


@pytest.mark.parametrize(
    ("block_k", "ab_stages", "consumer_regs"),
    ((64, 7, 240), (128, 5, 256)),
)
def test_grouped_worklist_nm_one_cta_fixed_tensormap_mn_major_b_codegen(
    block_k: int,
    ab_stages: int,
    consumer_regs: int,
) -> None:
    _require_codegen_cuda()

    source_m_tile = TCGEN05_GROUPED_WORKLIST_SMALL_SOURCE_M_TILE
    config = _selected_config(
        block_k,
        source_m_tile,
        ab_stages=ab_stages,
        cluster_m=1,
        consumer_regs=consumer_regs,
    )
    code = _code_for(
        _make_args(
            (24, 23, 19, 17, 20, 18),
            n=512,
            k=2 * block_k,
            mn_major_b=True,
            source_m_tile=source_m_tile,
        ),
        config,
    )

    assert "cute.nvgpu.tcgen05.CtaGroup.ONE" in code
    assert (
        "cutlass.BFloat16, cutlass.BFloat16, "
        "cute.nvgpu.OperandMajorMode.MN, cute.nvgpu.OperandMajorMode.K"
    ) in code
    assert f"cute.local_tile(tma_tensor_a, (128, {block_k}, 1)" in code
    assert "tcgen05_grouped_cta_tile_idx_n, None, tcgen05_grouped_group_idx" in code

    plans = _wrapper_plans(code)
    grouped_plan = next(
        plan for plan in plans if plan["kind"] == "tcgen05_grouped_static_persistent"
    )
    assert grouped_plan["orientation"] == "nm"
    assert grouped_plan["fixed_tensormaps"] is True
    assert grouped_plan["bm"] == 128
    ab_plan = next(plan for plan in plans if plan["kind"] == "tcgen05_ab_tma")
    assert (ab_plan["bm"], ab_plan["bn"], ab_plan["bk"]) == (
        128,
        source_m_tile,
        block_k,
    )
    assert ab_plan["fixed_ab_tensormaps"] is True
    assert ab_plan["fixed_grouped_b_rank3"] is True
    assert ab_plan["a_k_major"] is False
    assert ab_plan["b_k_major"] is True


def test_grouped_worklist_nm_one_cta_runtime_direct_upper_n_record_count() -> None:
    rows = [
        [group, group * 32, actual_m, 32]
        for group, actual_m in enumerate((24, 23, 19, 17, 20, 15))
    ]
    records = _tcgen05_grouped_runtime_nm_tile_records(
        rows,
        [(7168, 32, 2048, 1)] * len(rows),
        source_tile_m=32,
        source_tile_n=128,
        l2_swizzle_size=1,
    )

    assert len(records) == 6 * 56
    for metadata_idx in range(6):
        group_records = records[metadata_idx * 56 : (metadata_idx + 1) * 56]
        assert group_records[:, 1].tolist() == list(range(56))
        assert set(group_records[:, 2].tolist()) == {metadata_idx}


def test_grouped_worklist_nm_panel_raster_codegen_and_mapping() -> None:
    _require_codegen_cuda()

    source_m_tile = TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_DEFAULT
    args = _make_args(
        (257, 513),
        n=2560,
        k=128,
        source_m_tile=source_m_tile,
    )
    runtime_panel_config = _selected_config(
        64,
        source_m_tile,
        runtime_direct=True,
    )
    runtime_panel_config.config[TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY] = 8
    runtime_panel_code = _code_for(args, runtime_panel_config)
    grouped_plan = next(
        plan
        for plan in _wrapper_plans(runtime_panel_code)
        if plan["kind"] == "tcgen05_grouped_static_persistent"
    )
    assert (
        grouped_plan["scheduler_mode"]
        == Tcgen05GroupedSchedulerMode.RUNTIME_DIRECT.value
    )
    panel_l2_swizzle_size = grouped_plan["l2_swizzle_size"]
    assert panel_l2_swizzle_size == 8


@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
def test_grouped_worklist_nm_fixed_tensormap_rejects_misaligned_d(
    dtype: torch.dtype,
) -> None:
    _require_codegen_cuda()

    m_total = 224
    n = 256
    k = 128
    a_packed = torch.empty((m_total, k), dtype=dtype, device=DEVICE)
    b_grouped = torch.empty((1, n, k), dtype=dtype, device=DEVICE)
    work_tile_metadata = torch.tensor(
        [[0, 0, m_total, m_total]],
        dtype=torch.int32,
        device=DEVICE,
    )
    aligned_output = torch.empty((m_total, n), dtype=dtype, device=DEVICE)
    d_storage = torch.empty(m_total * n + 1, dtype=dtype, device=DEVICE)
    output = d_storage[1:].view(m_total, n)
    assert output.data_ptr() % 16 != 0

    code = _code_for(
        (a_packed, b_grouped, work_tile_metadata),
        _selected_config(64, m_total),
    )
    plans = _wrapper_plans(code)
    plan = next(
        candidate
        for candidate in plans
        if candidate["kind"] == "tcgen05_grouped_static_persistent"
    )
    cute_kernel = type("FixedTensorMapKernel", (), {})()
    cute_kernel._helion_cute_wrapper_plans = plans

    _validate_tcgen05_grouped_fixed_tensormaps(
        cute_kernel,
        plan,
        (work_tile_metadata, a_packed, b_grouped, aligned_output),
    )
    mismatched_output = aligned_output.to(
        torch.bfloat16 if dtype == torch.float16 else torch.float16
    )
    with pytest.raises(
        helion.exc.BackendUnsupported,
        match="matching contiguous FP16/BF16 D",
    ):
        _validate_tcgen05_grouped_fixed_tensormaps(
            cute_kernel,
            plan,
            (work_tile_metadata, a_packed, b_grouped, mismatched_output),
        )
    with pytest.raises(
        helion.exc.BackendUnsupported,
        match="16-byte-aligned D base",
    ):
        _validate_tcgen05_grouped_fixed_tensormaps(
            cute_kernel,
            plan,
            (work_tile_metadata, a_packed, b_grouped, output),
        )


def test_grouped_worklist_nm_validator_accepts_exact_mn_major_b_only() -> None:
    _require_codegen_cuda()

    a_packed = torch.empty((32, 64), dtype=torch.bfloat16, device=DEVICE)
    physical_gkn = torch.empty((2, 64, 32), dtype=torch.bfloat16, device=DEVICE)
    mn_major_b = physical_gkn.transpose(1, 2)
    padded_gkn = torch.empty((2, 64, 33), dtype=torch.bfloat16, device=DEVICE)
    padded_mn_major_b = padded_gkn[:, :, :32].transpose(1, 2)
    plan: dict[str, object] = {
        "fixed_ab_tensormaps": True,
        "dynamic_ab_tensormap_rank": 2,
        "orientation": "nm",
        "lhs_idx": 0,
        "rhs_idx": 1,
    }

    _validate_tcgen05_grouped_dynamic_ab_tensormaps(
        plan,
        (a_packed, mn_major_b),
    )
    with pytest.raises(
        helion.exc.BackendUnsupported,
        match="only for the N,M worklist path",
    ):
        _validate_tcgen05_grouped_dynamic_ab_tensormaps(
            {**plan, "orientation": "mn"},
            (a_packed, mn_major_b),
        )
    with pytest.raises(
        helion.exc.BackendUnsupported,
        match="contiguous K-major or MN-major grouped B",
    ):
        _validate_tcgen05_grouped_dynamic_ab_tensormaps(
            plan,
            (a_packed, padded_mn_major_b),
        )


def test_grouped_worklist_nm_legacy_bk64_codegen() -> None:
    _require_codegen_cuda()

    config = _selected_config(64)
    config.config.pop(TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY)
    with patch(
        "helion._compiler.cute.cute_mma.tcgen05_runtime_n_ptx_compatible",
        return_value=False,
    ):
        code = _code_for(
            _make_args(
                (1, 127, 224, 256),
                n=224,
                k=64,
                source_m_tile=TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_DEFAULT,
            ),
            config,
        )

    assert "(256, 224, 64)" in code
    assert "cute.local_tile(tma_tensor_a, (256, 64)" in code
    assert "tcgen05_tma_tensor_b_tail" not in code
    # The rows are 2**16 elements and more: a group's row map holds the
    # device's fetch window, and the tile starts behind the rows in front.
    assert (
        "cute.local_tile(cute.domain_offset("
        "(tcgen05_grouped_tensormap_row_shift, 0), tma_tensor_b), (224, 64)" in code
    )
    plan = next(
        plan
        for plan in _wrapper_plans(code)
        if plan["kind"] == "tcgen05_grouped_static_persistent"
    )
    assert plan["bk"] == 64
    assert plan["source_m_tile"] == TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_DEFAULT
    d_plan = next(
        plan for plan in _wrapper_plans(code) if plan["kind"] == "tcgen05_d_tma"
    )
    assert (d_plan["bm"], d_plan["bn"], d_plan["orientation"]) == (256, 224, "nm")


def test_grouped_worklist_nm_compiler_facts_reject_over_budget_profile() -> None:
    _require_codegen_cuda()

    # Source-256/BK64/AB7 exceeds the exact B200 worklist footprint.  Compiler
    # seeds register the host allocation facts, so normalization rejects this
    # profile before the generated-allocation backstop.
    config = _selected_config(
        64,
        TCGEN05_GROUPED_WORKLIST_LARGE_SOURCE_M_TILE,
        ab_stages=7,
    )
    args = _make_args(
        (224, 256),
        n=224,
        k=64,
        source_m_tile=TCGEN05_GROUPED_WORKLIST_LARGE_SOURCE_M_TILE,
    )
    # The rejection and the facts below are those of 32-bit row indices,
    # which the bind names: under 64-bit ones (``HELION_INDEX_DTYPE=int64``)
    # no worklist's schedule reads the caller's int32 table
    # (``cute_mma.worklist_schedule_reads_layout``).
    kernel = helion.kernel(
        _selected_kernel.fn,
        backend="cute",
        static_shapes=False,
        index_dtype=torch.int32,
    )
    bound = kernel.bind(args)
    bound.env.config_spec.tcgen05.search_enabled = True
    facts.register_grouped_worklist_smem_facts(
        bound.env.config_spec.tcgen05,
        group_count=int(args[2].size(0)),
        device_split_sizes=False,
    )
    with (
        patch.dict(os.environ, {"HELION_CUTE_MMA_IMPL": "tcgen05"}, clear=False),
        patch_cute_mma_support(),
        pytest.raises(
            helion.exc.InvalidConfig,
            match="tcgen05_ab_stages=7 exceeds the grouped N,M worklist per-CTA "
            "SMEM footprint",
        ),
    ):
        bound.to_code(config)
    # The rejection names what the config missed: the footprint for a
    # worklist-shaped ring of up to seven stages; the envelope for a ring
    # outside the worklist shape (cluster_n=2, a third C stage, fewer than
    # four AB stages). What a deeper ring is refused for (this kernel's
    # missing static shapes, the reach of its row indices, the footprint)
    # is bound on a CPU: ``REFUSALS`` of test_cute_grouped_admissions.py
    # ("static", "reach") and the footprint refusals of
    # test_cute_grouped_large_device_seeds.py.
    tcgen05 = bound.env.config_spec._cute_tcgen05_config
    values = dict(config.config)
    footprint = smem._grouped_worklist_nm_ab_config_mismatch(tcgen05, values, 7)
    assert footprint is not None
    assert "per-CTA SMEM footprint" in footprint
    assert smem._grouped_worklist_nm_ab_config_mismatch(tcgen05, values, 6) is None
    for override, ab_stages in (
        ({"tcgen05_cluster_n": 2}, 6),
        ({"tcgen05_c_stages": 4}, 6),
        ({}, 3),
    ):
        mismatch = smem._grouped_worklist_nm_ab_config_mismatch(
            tcgen05, {**values, **override}, ab_stages
        )
        assert mismatch is not None
        assert "outside the grouped N,M worklist envelope" in mismatch


def test_grouped_worklist_nm_rejects_shifted_load_mask() -> None:
    _require_codegen_cuda()

    args = (*_make_args((224, 256), n=224, k=128), 1, 1)
    _selected_kernel.reset()
    bound = _selected_kernel.bind(args)
    assert not bound.env.config_spec.tcgen05.search_enabled
    bound.env.config_spec.tcgen05.search_enabled = True
    with (
        patch.dict(os.environ, {"HELION_CUTE_MMA_IMPL": "tcgen05"}, clear=False),
        patch_cute_mma_support(),
        pytest.raises(
            helion.exc.BackendUnsupported,
            match="rank3 grouped semantic proof failed",
        ),
    ):
        bound.to_code(_selected_config())


def test_grouped_worklist_nm_rejects_extra_metadata_columns() -> None:
    _require_codegen_cuda()

    a_packed, b_grouped, worklist = _make_args((224, 256), n=224, k=128)
    extra_column = torch.zeros(
        (worklist.size(0), 1),
        dtype=worklist.dtype,
        device=worklist.device,
    )
    args = (a_packed, b_grouped, torch.cat((worklist, extra_column), dim=1))
    _selected_kernel.reset()
    bound = _selected_kernel.bind(args)
    assert not bound.env.config_spec.tcgen05.search_enabled
    bound.env.config_spec.tcgen05.search_enabled = True
    with (
        patch.dict(os.environ, {"HELION_CUTE_MMA_IMPL": "tcgen05"}, clear=False),
        patch_cute_mma_support(),
        pytest.raises(
            helion.exc.BackendUnsupported,
            match=(
                "rank3 grouped semantic proof failed|MMA RHS was not grouped rank-3"
                "|MMA operands did not expose group metadata"
            ),
        ),
    ):
        bound.to_code(_selected_config())


@pytest.mark.parametrize(
    ("case", "match"),
    (
        ("fp32", "rank3 grouped semantic proof failed"),
        ("k96", "k_multiple_block_k"),
        ("n196", f"{TCGEN05_GROUPED_MODE_CONFIG_KEY}|n_multiple_32"),
        ("strided_b", f"{TCGEN05_GROUPED_MODE_CONFIG_KEY}|contiguous_b_grouped"),
    ),
)
def test_grouped_worklist_nm_rejects_ineligible_inputs(case: str, match: str) -> None:
    _require_codegen_cuda()
    if case == "fp32":
        args = _make_args(dtype=torch.float32)
    elif case == "k96":
        args = _make_args(k=96)
    elif case == "n196":
        args = _make_args(n=196)
    else:
        a_packed, b_grouped, work_tile_metadata = _make_args()
        padded_b = torch.empty(
            (b_grouped.size(0), b_grouped.size(1), 2 * b_grouped.size(2)),
            device=DEVICE,
            dtype=b_grouped.dtype,
        )
        strided_b = padded_b[:, :, ::2]
        strided_b.copy_(b_grouped)
        args = (a_packed, strided_b, work_tile_metadata)

    with pytest.raises(helion.exc.BackendUnsupported, match=match):
        _code_for(args, _selected_config())


@pytest.mark.parametrize(
    ("block_k", "source_m_tile"),
    (
        (64, TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_DEFAULT),
        (128, TCGEN05_GROUPED_WORKLIST_LARGE_SOURCE_M_TILE),
        (64, TCGEN05_GROUPED_WORKLIST_SMALL_SOURCE_M_TILE),
    ),
)
@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
def test_grouped_worklist_nm_runtime_and_graph_replay(
    block_k: int,
    source_m_tile: int,
    dtype: torch.dtype,
) -> None:
    _require_runtime_cuda13_sm100_or_newer()

    small_source = source_m_tile == TCGEN05_GROUPED_WORKLIST_SMALL_SOURCE_M_TILE
    m_sizes = (24, 23, 19, 17, 20, 18) if small_source else (224, 449, 256)
    args = _make_args(
        m_sizes,
        n=4096 if small_source else 512,
        k=2048 if small_source else 2 * block_k,
        dirty_padding=True,
        source_m_tile=source_m_tile,
        dtype=dtype,
    )
    expected_metadata = []
    start = 0
    for group, actual_m in enumerate(m_sizes):
        store_m = _aligned_m(actual_m, source_m_tile)
        expected_metadata.append([group, start, actual_m, store_m])
        start += store_m
    assert args[2].cpu().tolist() == expected_metadata
    panel8_shape_profile = (
        block_k == 64
        and source_m_tile == TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_DEFAULT
    )
    with patch.dict(os.environ, {"HELION_CUTE_MMA_IMPL": "tcgen05"}, clear=False):
        bound = _configured_bound(
            args,
            block_k,
            source_m_tile=source_m_tile,
            consumer_regs=256 if panel8_shape_profile else None,
            l2_swizzle_size=8 if panel8_shape_profile else None,
            runtime_direct=True,
        )
        warmup = bound(*args)
        torch.cuda.synchronize()
        _assert_output(warmup, args)
        # Reuse the same bound kernel with different runtime group boundaries
        # and a non-identity metadata-row-to-group mapping.  Total aligned M is
        # unchanged, so this exercises the scheduler metadata refresh rather
        # than recompilation or a new allocation shape.
        if small_source:
            mutated_m_sizes = (15, 20, 17, 19, 23, 24)
            mutated_group_ids = (5, 4, 3, 2, 1, 0)
        else:
            mutated_m_sizes = (
                (225, 224, 449)
                if source_m_tile == TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_DEFAULT
                else (257, 224, 256)
            )
            mutated_group_ids = (2, 0, 1)
        _refresh_worklist_without_recompile(
            bound,
            args,
            mutated_m_sizes,
            mutated_group_ids,
            source_m_tile,
        )

        args[0].normal_()
        captured = _capture_and_replay(bound, args, poison=-7.0)

    _assert_output(captured, args)
    if small_source:
        a_packed, b_grouped, work_tile_metadata = args
        for group, start, valid_m, _store_m in work_tile_metadata.cpu().tolist():
            oracle = (
                a_packed[start : start + valid_m].float() @ b_grouped[group].float().T
            ).double()
            actual = captured[start : start + valid_m].double()
            denominator = (actual.square() + oracle.square()).sum()
            diff = 1 - 2 * (actual * oracle).sum() / denominator
            assert float(diff.item()) <= 1e-5


@pytest.mark.parametrize("runtime_direct", (False, True))
def test_grouped_worklist_nm_zero_token_groups_runtime_and_graph_replay(
    runtime_direct: bool,
) -> None:
    _require_runtime_cuda13_sm100_or_newer()

    source_m_tile = TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_DEFAULT
    args = _make_args(
        (0, 224, 0, 449),
        n=512,
        k=128,
        dirty_padding=True,
        source_m_tile=source_m_tile,
    )
    args[2][2, 1] = 0
    assert args[2].cpu().tolist() == [
        [0, 0, 0, 0],
        [1, 0, 224, 224],
        [2, 0, 0, 0],
        [3, 224, 449, 672],
    ]
    _run_graph_replay(
        args,
        64,
        source_m_tile=source_m_tile,
        runtime_direct=runtime_direct,
    )


@skipUnlessTcgen05RuntimeNPtx
def test_grouped_worklist_nm_zero_valid_tail_runtime_and_graph_replay() -> None:
    _require_runtime_cuda13_sm100_or_newer()

    source_m_tile = TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_DEFAULT
    n = 256
    k = 128
    aligned_m = 2 * source_m_tile
    args = (
        torch.randn((aligned_m, k), device=DEVICE, dtype=torch.bfloat16),
        torch.randn((1, n, k), device=DEVICE, dtype=torch.bfloat16),
        torch.tensor(
            [[0, 0, 1, aligned_m]],
            device=DEVICE,
            dtype=torch.int32,
        ),
    )
    records = _tcgen05_grouped_runtime_nm_tile_records(
        args[2].cpu().tolist(),
        [(n, aligned_m, k, 1)],
        source_tile_m=source_m_tile,
        source_tile_n=256,
        l2_swizzle_size=1,
    )
    assert records[:, [0, 8, 9]].tolist() == [
        [0, 1, source_m_tile],
        [1, 0, source_m_tile],
    ]

    config = _selected_config(
        64,
        source_m_tile,
        ab_stages=3,
        runtime_direct=True,
    )
    code = _code_for(args, config)
    assert "max(tcgen05_grouped_valid_m, cutlass.Int32(1))" in code
    assert "tcgen05_runtime_mma_n = cutlass.Int32(0)" not in code
    assert f"tcgen05_tma_runtime_mma_n = cutlass.Int32({source_m_tile})" in code
    _run_graph_replay(
        args,
        64,
        ab_stages=3,
        source_m_tile=source_m_tile,
        runtime_direct=True,
    )


@pytest.mark.parametrize(
    ("m_sizes", "overlap", "ab_stages", "match"),
    (
        pytest.param(
            (224, 224),
            True,
            None,
            "overlapping A rows",
            id="overlap",
        ),
        pytest.param((0, 0), False, 3, "all-empty worklist", id="all-empty"),
    ),
)
def test_grouped_worklist_nm_invalid_metadata_is_rejected_at_launch(
    m_sizes: tuple[int, ...],
    overlap: bool,
    ab_stages: int | None,
    match: str,
) -> None:
    _require_runtime_cuda13_sm100_or_newer()

    source_m_tile = TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_DEFAULT
    args = _make_args(
        m_sizes,
        n=512,
        k=128,
        source_m_tile=source_m_tile,
    )
    if overlap:
        args[2][1, 1] = 0
    with patch.dict(os.environ, {"HELION_CUTE_MMA_IMPL": "tcgen05"}, clear=False):
        bound = _configured_bound(
            args,
            64,
            ab_stages=ab_stages,
            source_m_tile=source_m_tile,
            runtime_direct=True,
        )
        with pytest.raises(
            helion.exc.BackendUnsupported,
            match=match,
        ):
            bound(*args)


@pytest.mark.parametrize(
    ("source_m_tile", "mn_major_b", "consumer_regs", "l2_swizzle_size"),
    (
        pytest.param(
            TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_DEFAULT,
            True,
            224,
            16,
            id="source224-n-major-r224-panel16",
        ),
        pytest.param(
            TCGEN05_GROUPED_WORKLIST_LARGE_SOURCE_M_TILE,
            True,
            224,
            16,
            id="source256-n-major-r224-panel16",
        ),
        pytest.param(
            TCGEN05_GROUPED_WORKLIST_LARGE_SOURCE_M_TILE,
            False,
            256,
            8,
            id="source256-k-major-r256-panel8",
        ),
        pytest.param(
            TCGEN05_GROUPED_WORKLIST_LARGE_SOURCE_M_TILE,
            False,
            240,
            1,
            id="source256-k-major-r240-panel1",
        ),
        pytest.param(
            TCGEN05_GROUPED_WORKLIST_LARGE_SOURCE_M_TILE,
            False,
            256,
            1,
            id="source256-k-major-r256-panel1",
        ),
    ),
)
def test_grouped_worklist_nm_clc_runtime_and_graph_replay(
    source_m_tile: int,
    mn_major_b: bool,
    consumer_regs: int,
    l2_swizzle_size: int,
) -> None:
    _require_runtime_cuda13_sm100_or_newer()

    m_sizes = (1024, 1024, 1024)
    n = 4096
    args = _make_args(
        m_sizes,
        n=n,
        k=128,
        dirty_padding=True,
        mn_major_b=mn_major_b,
        source_m_tile=source_m_tile,
    )
    logical_clusters = sum(
        _aligned_m(actual_m, source_m_tile) // source_m_tile for actual_m in m_sizes
    ) * (n // 256)
    assert (
        logical_clusters
        > torch.cuda.get_device_properties(DEVICE).multi_processor_count // 2
    )
    with patch.dict(os.environ, {"HELION_CUTE_MMA_IMPL": "tcgen05"}, clear=False):
        bound = _configured_bound(
            args,
            64,
            ab_stages=6,
            source_m_tile=source_m_tile,
            consumer_regs=consumer_regs,
            l2_swizzle_size=l2_swizzle_size,
            runtime_direct=True,
            clc=True,
        )
        warmup = bound(*args)
        torch.cuda.synchronize()
        _assert_output(warmup, args)
        mutated_m_sizes = (767, 1024, 1280)
        mutated_group_ids = (2, 0, 1)
        _refresh_worklist_without_recompile(
            bound,
            args,
            mutated_m_sizes,
            mutated_group_ids,
            source_m_tile,
        )

        args[0].normal_()
        captured = _capture_and_replay(bound, args)

    assert bool(torch.isfinite(captured).all().item())
    _assert_output(captured, args)


def test_grouped_worklist_nm_panel_raster_runtime_and_graph_replay() -> None:
    _run_standard_graph_replay_case(
        (257, 513),
        n=2560,
        k=128,
        source_m_tile=TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_DEFAULT,
        l2_swizzle_size=8,
        runtime_direct=True,
        exact_replay=True,
    )


def test_grouped_worklist_nm_bk128_ab2_runtime_and_graph_replay() -> None:
    _run_standard_graph_replay_case(
        (224, 449, 256),
        n=512,
        k=256,
        source_m_tile=TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_DEFAULT,
        block_k=128,
        ab_stages=2,
    )


def test_grouped_worklist_nm_one_cta_mn_major_legacy_graph_replay() -> None:
    _run_standard_graph_replay_case(
        (24, 23, 19, 17, 20, 18),
        n=512,
        k=128,
        source_m_tile=TCGEN05_GROUPED_WORKLIST_SMALL_SOURCE_M_TILE,
        mn_major_b=True,
        cluster_m=1,
        consumer_regs=240,
    )


def test_grouped_worklist_nm_one_cta_direct_graph_replay() -> None:
    source_m_tile = TCGEN05_GROUPED_WORKLIST_SMALL_SOURCE_M_TILE
    # Include a <=16-row group so CTA-group::1 exercises its runtime UMMA-N=16
    # descriptor path in addition to the full physical N=32 path.
    actual_ms = (24, 23, 19, 17, 20, 15)
    expected_metadata = []
    start = 0
    for group, actual_m in enumerate(actual_ms):
        expected_metadata.append([group, start, actual_m, source_m_tile])
        start += source_m_tile
    _run_standard_graph_replay_case(
        actual_ms,
        n=4096,
        k=2048,
        source_m_tile=source_m_tile,
        cluster_m=1,
        runtime_direct=True,
        expected_metadata=expected_metadata,
    )


@pytest.mark.parametrize(
    ("block_k", "ab_stages", "consumer_regs", "mn_major_b"),
    (
        pytest.param(128, 5, 256, False, id="k-major-bk128"),
        pytest.param(64, 7, 240, True, id="mn-major-bk64"),
    ),
)
def test_grouped_worklist_nm_one_cta_promoted_profiles_graph_replay(
    block_k: int,
    ab_stages: int,
    consumer_regs: int,
    mn_major_b: bool,
) -> None:
    _run_standard_graph_replay_case(
        (24, 23, 19, 17, 20, 18),
        n=512,
        k=2 * block_k,
        source_m_tile=TCGEN05_GROUPED_WORKLIST_SMALL_SOURCE_M_TILE,
        block_k=block_k,
        ab_stages=ab_stages,
        cluster_m=1,
        consumer_regs=consumer_regs,
        mn_major_b=mn_major_b,
        runtime_direct=True,
        exact_replay=True,
    )


def test_grouped_worklist_nm_one_cta_multitile_dynamic_graph_replay() -> None:
    _run_standard_graph_replay_case(
        (65, 33),
        n=160,
        k=128,
        source_m_tile=TCGEN05_GROUPED_WORKLIST_SMALL_SOURCE_M_TILE,
        cluster_m=1,
        expected_metadata=[
            [0, 0, 65, 96],
            [1, 96, 33, 64],
        ],
        exact_replay=True,
    )
