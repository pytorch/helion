"""The seed of the sweeps that walk a grid cell by a gathered coordinate.

``helion/_compiler/cute/autotune/heuristics/cute_gathered_sweeps.py``: a
kernel that reduces beside a store through a computed coordinate and has no
other seed starts its search from one CTA of four warps a cell.  Rendered on
CPU.
"""

from __future__ import annotations

import pytest
import torch

import helion
from helion._compiler.cute.autotune.heuristics.cute_gathered_sweeps import (
    CuteGatheredSweepHeuristic,
)
from helion._compiler.cute.autotune.search_surface import reducing_gathered_store_sites
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_native_compile
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion.autotuner.compiler_coverage import append_compiler_coverage
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


@helion.kernel(static_shapes=True)
def _normalize_fp64(
    x: torch.Tensor, running: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per channel of an [N, C, H*W] view of a contiguous NCHW tensor: the
    mean of the channel's flat (n, h, w) elements, which updates a running
    mean in place, then the channel minus its mean (the two sweeps of a
    BatchNorm in training, in one kernel)."""
    batch, channels, plane = x.shape
    count = batch * plane
    x_flat = x.view(-1)
    mean_out = torch.empty([channels], dtype=torch.float32, device=x.device)
    out = torch.empty([batch * channels * plane], dtype=x.dtype, device=x.device)
    for tile_c in hl.tile(channels):
        total = hl.zeros([tile_c], dtype=torch.float64)
        for tile_r in hl.tile(count):
            r = tile_r.index
            index = (
                (r // plane)[:, None] * (channels * plane)
                + tile_c.index[None, :] * plane
                + (r % plane)[:, None]
            )
            total = total + torch.sum(x_flat[index].to(torch.float64), dim=0)
        mean = (total / count).to(torch.float32)
        mean_out[tile_c] = mean
        running[tile_c] = running[tile_c] * 0.9 + mean * 0.1
        for tile_r in hl.tile(count):
            r = tile_r.index
            index = (
                (r // plane)[:, None] * (channels * plane)
                + tile_c.index[None, :] * plane
                + (r % plane)[:, None]
            )
            centered = x_flat[index].to(torch.float32) - mean[None, :]
            out[index] = centered.to(out.dtype)
    return mean_out, out


@helion.kernel(static_shapes=True)
def _normalize_fp32(
    x: torch.Tensor, running: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_normalize_fp64`` with the channel's sum in fp32."""
    batch, channels, plane = x.shape
    count = batch * plane
    x_flat = x.view(-1)
    mean_out = torch.empty([channels], dtype=torch.float32, device=x.device)
    out = torch.empty([batch * channels * plane], dtype=x.dtype, device=x.device)
    for tile_c in hl.tile(channels):
        total = hl.zeros([tile_c], dtype=torch.float32)
        for tile_r in hl.tile(count):
            r = tile_r.index
            index = (
                (r // plane)[:, None] * (channels * plane)
                + tile_c.index[None, :] * plane
                + (r % plane)[:, None]
            )
            total = total + torch.sum(x_flat[index].to(torch.float32), dim=0)
        mean = (total / count).to(torch.float32)
        mean_out[tile_c] = mean
        running[tile_c] = running[tile_c] * 0.9 + mean * 0.1
        for tile_r in hl.tile(count):
            r = tile_r.index
            index = (
                (r // plane)[:, None] * (channels * plane)
                + tile_c.index[None, :] * plane
                + (r % plane)[:, None]
            )
            centered = x_flat[index].to(torch.float32) - mean[None, :]
            out[index] = centered.to(out.dtype)
    return mean_out, out


@helion.kernel(static_shapes=True)
def _normalize_two_widths(
    x: torch.Tensor, running: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``_normalize_fp32`` with the centered channel stored in fp32 and
    then in the input's type."""
    batch, channels, plane = x.shape
    count = batch * plane
    x_flat = x.view(-1)
    mean_out = torch.empty([channels], dtype=torch.float32, device=x.device)
    wide = torch.empty([batch * channels * plane], dtype=torch.float32, device=x.device)
    out = torch.empty([batch * channels * plane], dtype=x.dtype, device=x.device)
    for tile_c in hl.tile(channels):
        total = hl.zeros([tile_c], dtype=torch.float32)
        for tile_r in hl.tile(count):
            r = tile_r.index
            index = (
                (r // plane)[:, None] * (channels * plane)
                + tile_c.index[None, :] * plane
                + (r % plane)[:, None]
            )
            total = total + torch.sum(x_flat[index].to(torch.float32), dim=0)
        mean = (total / count).to(torch.float32)
        mean_out[tile_c] = mean
        running[tile_c] = running[tile_c] * 0.9 + mean * 0.1
        for tile_r in hl.tile(count):
            r = tile_r.index
            index = (
                (r // plane)[:, None] * (channels * plane)
                + tile_c.index[None, :] * plane
                + (r % plane)[:, None]
            )
            centered = x_flat[index].to(torch.float32) - mean[None, :]
            wide[index] = centered
            out[index] = centered.to(out.dtype)
    return mean_out, wide, out


@helion.kernel(static_shapes=True)
def _channel_sums(x: torch.Tensor) -> torch.Tensor:
    """The first sweep alone: no store through a gathered coordinate."""
    batch, channels, plane = x.shape
    count = batch * plane
    x_flat = x.view(-1)
    out = torch.empty([channels], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(channels):
        total = hl.zeros([tile_c], dtype=torch.float32)
        for tile_r in hl.tile(count):
            r = tile_r.index
            index = (
                (r // plane)[:, None] * (channels * plane)
                + tile_c.index[None, :] * plane
                + (r % plane)[:, None]
            )
            total = total + torch.sum(x_flat[index].to(torch.float32), dim=0)
        out[tile_c] = total
    return out


def _args(
    batch: int = 128, dtype: torch.dtype = torch.bfloat16
) -> tuple[torch.Tensor, ...]:
    return (
        torch.empty(batch, 24, 196, dtype=dtype),
        torch.empty(24, dtype=torch.float32),
    )


def test_a_kernel_that_reduces_beside_a_gathered_store_gets_the_seed() -> None:
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(_normalize_fp64, _args())
        spec = bound.config_spec
        assert reducing_gathered_store_sites(spec)
        (seed,) = spec.compiler_seed_configs
        assert spec.autotuner_lead_seeds == [seed]
        assert spec.autotuner_heuristics == [CuteGatheredSweepHeuristic.name]
        config = seed.config
        # One channel a CTA; four warps and sixteen elements a thread a trip
        # on both sweeps: a run of neighbours in the sweep that sums, 8-byte
        # packets side by side in the one that stores.
        assert config["block_sizes"] == [1, 2048, 2048]
        assert config["num_threads"] == [1, 128, 128]
        assert config["cute_vector_widths"] == [1, 1, 4]
        assert config["cute_lane_layouts"] == ["blocked", "blocked", "strided"]
        assert config["cute_lane_unroll"] == 4
        for knob in (
            "cute_defer_tile_reduce",
            "cute_uniform_lane_compares",
            "cute_unrolled_lane_packets",
            "cute_fixed_point_sums",
            "cute_owner_epilogue",
        ):
            assert config[knob] is True, knob
        # A seed, not the default: a compile without a search is as before.
        default = spec.default_config().config
        assert default["block_sizes"] == [16, 16, 16]
        assert default["cute_lane_unroll"] == 1
        assert default["cute_fixed_point_sums"] is False
        assert default["cute_unrolled_lane_packets"] is False
        code = bound.to_code(seed)
    # The first sweep's lanes as a packet a block of four, summed in
    # integers; the second sweep's four packets of a thread loaded first.
    assert "_run in cutlass.range_constexpr(1):" in code
    assert code.count("_cute_fx_group(") == 1
    assert "ir.VectorType.get([4], cutlass.Uint16.mlir_type)" in code
    assert "* 128 + cutlass.Int32(cute.arch.thread_idx()[0])) * 4" in code


def test_the_seed_names_only_the_knobs_the_kernel_offers() -> None:
    with mock_cuda_unavailable(), forbid_native_compile():
        spec = cpu_bind(_normalize_fp32, _args()).config_spec
        (seed,) = spec.compiler_seed_configs
        assert seed.config["cute_unrolled_lane_packets"] is True
        assert seed.config["cute_defer_tile_reduce"] is True
        assert seed.config["cute_uniform_lane_compares"] is True
        for knob in ("cute_fixed_point_sums", "cute_owner_epilogue"):
            assert knob not in seed.config, knob
        # fp32 elements: the sweep that stores takes two of them a packet.
        wide = cpu_bind(_normalize_fp32, _args(dtype=torch.float32)).config_spec
        (seed,) = wide.compiler_seed_configs
        assert seed.config["cute_vector_widths"] == [1, 1, 2]
        # A sweep that stores fp32 and then bf16: the wider element's two,
        # not four elements, which were 16 bytes of the fp32 store.
        both = cpu_bind(_normalize_two_widths, _args()).config_spec
        (seed,) = both.compiler_seed_configs
        assert seed.config["cute_vector_widths"] == [1, 1, 2]


def test_the_seed_carries_no_witness_of_a_knob_it_holds() -> None:
    # The seed has ``cute_unrolled_lane_packets`` on, and a carrier of a
    # knob's witnesses holds every covered knob at its default: the seed is
    # the knob's candidate as it is, and no witness of it is turned away.
    key = "cute_unrolled_lane_packets"
    with mock_cuda_unavailable(), forbid_native_compile():
        for kernel in (_normalize_fp32, _normalize_fp64):
            spec = cpu_bind(kernel, _args()).config_spec
            (seed,) = spec.compiler_seed_configs
            assert seed.config[key] is True
            (group,) = [
                group for group in spec.compiler_coverage_groups if group.key == key
            ]
            assert not group.witnesses
            _rows, outcomes = append_compiler_coverage(
                [],
                spec.create_config_generation(),
                cached_configs=list,
                pin=lambda config: None,
            )
            assert not [
                entry.outcome
                for entry in outcomes
                if entry.mechanism == "cute.unrolled_lane_packets"
            ]


def test_other_kernels_get_no_seed_from_it() -> None:
    with mock_cuda_unavailable(), forbid_native_compile():
        # No store through a gathered coordinate.
        sums = cpu_bind(_channel_sums, _args()[:1]).config_spec
        assert not reducing_gathered_store_sites(sums)
        assert CuteGatheredSweepHeuristic.name not in sums.autotuner_heuristics
        # A channel of fewer elements than a CTA's threads.
        short = cpu_bind(
            _normalize_fp32,
            (torch.empty(1, 24, 100, dtype=torch.bfloat16), _args()[1]),
        ).config_spec
        assert reducing_gathered_store_sites(short)
        assert CuteGatheredSweepHeuristic.name not in short.autotuner_heuristics
