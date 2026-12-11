"""CPU tests for the output-dominated row-stream search seed."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._compiler.metal.output_row_stream_heuristic import (
    MetalOutputRowStreamHeuristic,
)
from helion._compiler.metal.scalar_partition import full_thread_tile_config
from helion._testing import skipUnlessBackends
from helion._testing.metal import render_msl
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]


@helion.kernel(backend="metal", static_shapes=True)
def output_stream(
    x: torch.Tensor,
    labels: torch.Tensor,
    out: torch.Tensor,
    scratch: torch.Tensor,
    variation: hl.constexpr,
) -> None:
    m, n = x.shape
    for row in hl.tile(m):
        acc = hl.zeros([row], dtype=torch.float32)
        for col in hl.tile(n):
            if variation == "atomic_before":
                hl.atomic_add(scratch, [row, col], 1.0)
            if variation == "column_lookup":
                hit = (labels[col.index % 32][None, :] == row.index[:, None]).to(
                    torch.float32
                )
            else:
                index = (row.index // 4) * 9 + row.index % 4
                hit = (labels[index][:, None] == col.index[None, :]).to(torch.float32)
            if variation == "atomic_after":
                hl.atomic_add(scratch, [row, col], 1.0)
            if variation == "bulk_first":
                hit = hit * x[row, col].float()
            acc = acc + hit.sum(-1)
        for col in hl.tile(n):
            if variation == "gathered_read":
                # Re-reads the first 32 columns, which no tile axis resolves.
                value = x[row, col.index % 32].float() - acc[:, None]
            else:
                value = x[row, col].float() - acc[:, None]
            out[row, col] = value
            if variation == "two_stores" or variation == "strided_second":
                scratch[row, col] = value


# Both passes run over [2**31 - 65_920, 2**31 - 383): 65,537 columns.
@helion.kernel(backend="metal", static_shapes=True)
def output_stream_near_int_max(
    x: torch.Tensor, labels: torch.Tensor, out: torch.Tensor
) -> None:
    m, _n = x.shape
    for row in hl.tile(m):
        acc = hl.zeros([row], dtype=torch.float32)
        for col in hl.tile(2**31 - 65_920, 2**31 - 383):
            index = (row.index // 4) * 9 + row.index % 4
            column = col.index + (65_920 - 2**31)
            hit = (labels[index][:, None] == column[None, :]).to(torch.float32)
            acc = acc + hit.sum(-1)
        for col in hl.tile(2**31 - 65_920, 2**31 - 383):
            value = x[row, col.index + (65_920 - 2**31)].float() - acc[:, None]
            out[row, col.index + (65_920 - 2**31)] = value


def _args(
    variation: str, n: int = 131_081
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, str]:
    # Uninitialized CPU allocations: rendering uses only tensor metadata.
    m = 256
    x = torch.empty((m, n), dtype=torch.bfloat16)
    labels = torch.empty((m * 3,), dtype=torch.int64)
    out = (
        torch.empty((n, m), dtype=x.dtype).T
        if variation == "strided_write"
        else torch.empty_like(x)
    )
    match variation:
        case "two_stores":
            scratch = torch.empty_strided((m, n), (n + 7, 1), dtype=torch.float32)
        case "strided_second":
            scratch = torch.empty((n, m), dtype=torch.float32).T
        case "atomic_before" | "atomic_after":
            scratch = torch.empty((m, n), dtype=torch.float32)
        case _:
            scratch = torch.empty(0, dtype=torch.float32)
    return x, labels, out, scratch, variation


def test_output_stream_defaults_to_a_single_lane_layout() -> None:
    args = _args("row_lookup")
    spec = output_stream.bind(args).config_spec
    assert spec.autotuner_heuristics == [
        MetalOutputRowStreamHeuristic.name,
        "metal_row_reduction",
    ]
    seed = spec.compiler_seed_configs[0]
    assert seed == helion.Config(
        block_sizes=[1, 512, 512], num_threads=[1, 512, 512], num_warps=16
    )
    # The seed is the default; the autotuning reference stays the generic one.
    assert spec.compiler_default_config == seed
    default = spec.default_config()
    assert default.block_sizes == [1, 512, 512]
    assert default.num_threads == [1, 512, 512]
    assert spec.autotune_reference_config().block_sizes == [16, 16, 16]
    msl = render_msl(output_stream, args, seed)
    assert "required_threads_per_threadgroup(512, 1, 1)" in msl
    assert "< 131081" in msl


def test_scalar_partition_charges_concurrent_axes_and_reuses_sibling_frame() -> None:
    bound = output_stream.bind(_args("row_lookup"))
    spec = bound.config_spec
    outer, first, final = (b.block_id for b in spec.block_sizes)
    tiles = {outer: 1, first: 512, final: 512}
    seed = full_thread_tile_config(spec, tiles, [(outer, first), (outer, final)])
    assert seed == spec.compiler_seed_configs[0]
    # Same counts are too wide if their axes run together; a shared launch
    # cannot be sized by max(stage thread count) when the frames differ.
    assert full_thread_tile_config(spec, tiles, [(outer, first, final)]) is None
    assert (
        full_thread_tile_config(
            spec, {**tiles, final: 256}, [(outer, first), (outer, final)]
        )
        is None
    )


def test_output_stream_seeds_medium_padded_rows_with_two_stores() -> None:
    extent = 49_157
    args = _args("two_stores", extent)
    spec = output_stream.bind(args).config_spec
    seed = spec.compiler_seed_configs[0]
    fixed = helion.Config(
        block_sizes=[1, 256, 256], num_threads=[1, 256, 256], num_warps=8
    )
    assert seed == fixed
    assert spec.compiler_default_config == seed
    msl = render_msl(output_stream, args, seed)
    assert "required_threads_per_threadgroup(256, 1, 1)" in msl
    assert f"< {extent}" in msl
    assert "out[" in msl and "scratch[" in msl


@pytest.mark.parametrize(
    "variation, extent",
    [
        ("row_lookup", 32_767),
        ("strided_write", 131_081),
        ("bulk_first", 131_081),
        ("column_lookup", 131_081),
        ("strided_second", 49_157),
        ("gathered_read", 131_081),
        # A per-column atomic in the first pass, whichever slot it shares.
        ("atomic_before", 49_157),
        ("atomic_after", 49_157),
    ],
)
def test_output_stream_seed_declines_other_access_patterns(
    variation: str, extent: int
) -> None:
    spec = output_stream.bind(_args(variation, extent)).config_spec
    assert MetalOutputRowStreamHeuristic.name not in spec.autotuner_heuristics


def test_output_stream_seed_keeps_pass_counters_within_int() -> None:
    # 129 steps of 512 would end at 2**31 + 128, past INT_MAX; 257 steps of
    # 256 end at 2**31 - 128, so the seed takes the quarter threadgroup.
    x = torch.empty((256, 65_537), dtype=torch.bfloat16)
    labels = torch.empty((256 * 3,), dtype=torch.int64)
    spec = output_stream_near_int_max.bind((x, labels, torch.empty_like(x))).config_spec
    assert MetalOutputRowStreamHeuristic.name in spec.autotuner_heuristics
    assert spec.compiler_seed_configs[0].block_sizes == [1, 256, 256]
