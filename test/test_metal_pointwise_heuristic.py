"""CPU-only checks of the Metal pointwise search seeds and promoted default."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._compiler.metal.pointwise_heuristic import MetalNDPointwiseHeuristic
from helion._compiler.metal.pointwise_heuristic import MetalPointwiseHeuristic
from helion._testing import skipUnlessBackends
from helion._testing.metal import render_msl
from helion.autotuner.config_generation import ConfigGeneration
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]


def add_2d(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for ty, tx in hl.tile(x.shape):
        out[ty, tx] = x[ty, tx] + w[tx].reshape(1, tx.block_size)


add_2d_static = helion.kernel(add_2d, backend="metal", static_shapes=True)


@helion.kernel(backend="metal", static_shapes=True)
def add_3d(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for tz, ty, tx in hl.tile(x.shape):
        out[tz, ty, tx] = x[tz, ty, tx] + w[tx].reshape(1, 1, tx.block_size)


@helion.kernel(backend="metal", static_shapes=True, autotune_effort="none")
def stream_1d(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.numel()):
        out[tile] = (x[tile].float() + bias[()].float()).to(x.dtype)
    return out


@helion.kernel(backend="metal", static_shapes=True, autotune_effort="none")
def masked_short_operand(x: torch.Tensor, short: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.numel()):
        v = hl.load(short, [tile], extra_mask=tile.index < short.numel())
        out[tile] = x[tile] + v
    return out


@pytest.mark.parametrize("shape", [(300, 1027), (128, 48, 27)])
def test_common_contiguous_dimension_seeds_only_the_search(
    shape: tuple[int, ...],
) -> None:
    if len(shape) == 2:
        kernel = add_2d_static
        strides = (shape[1] + 13, 1)
        layout = [1, 256]
        block = "256, 1, 1"
    else:
        kernel = add_3d
        strides = (shape[1] * shape[2] + 7, shape[2], 1)
        layout = [1, 8, 32]
        block = "32, 8, 1"
    x = torch.empty_strided(shape, strides, dtype=torch.float16)
    args = x, torch.empty(shape[-1], dtype=x.dtype), torch.empty(shape, dtype=x.dtype)
    spec = kernel.bind(args).config_spec
    assert spec.autotuner_heuristics == [MetalNDPointwiseHeuristic.name]
    assert spec.compiler_default_config is None
    assert spec.default_config() == spec.autotune_reference_config()
    ((_, seed),) = ConfigGeneration(spec).seed_flat_config_pairs()
    assert seed.block_sizes == layout and seed.num_threads == layout
    assert seed.pid_type == "xyz"
    msl = render_msl(kernel, args, seed)
    assert f"required_threads_per_threadgroup({block})" in msl
    assert "for (int lane_" not in msl
    assert f"indices_{len(shape) - 1} = (offset_{len(shape) - 1} + tid[0])" in msl
    assert f"< {shape[-1]}" in msl


@pytest.mark.parametrize(
    "kind", ["strided_write", "strided_read", "dynamic", "small", "too_narrow"]
)
def test_common_contiguous_dimension_declines_unprofitable_or_unproved_layouts(
    kind: str,
) -> None:
    rows, cols = (16384, 7) if kind == "too_narrow" else (300, 1027)
    if kind == "small":
        rows, cols = 8, 1027
    x = (
        torch.empty((rows, cols * 2))[:, ::2]
        if kind == "strided_read"
        else torch.empty(rows, cols)
    )
    out = (
        torch.empty(cols, rows).T
        if kind == "strided_write"
        else torch.empty(rows, cols)
    )
    kernel = (
        helion.kernel(add_2d, backend="metal", static_shapes=False)
        if kind == "dynamic"
        else add_2d_static
    )
    spec = kernel.bind((x, torch.empty(cols), out)).config_spec
    assert MetalNDPointwiseHeuristic.name not in spec.autotuner_heuristics
    assert spec.compiler_default_config is None


def test_nd_seed_prefers_a_tile_that_covers_the_grid() -> None:
    # 384 contiguous channels: 128 threads cover them in three full tiles;
    # 256 would leave the second tile half masked.
    x = torch.empty(25088, 384, dtype=torch.bfloat16)
    args = x, torch.empty(384, dtype=x.dtype), torch.empty_like(x)
    spec = add_2d_static.bind(args).config_spec
    ((_, seed),) = ConfigGeneration(spec).seed_flat_config_pairs()
    assert seed.block_sizes == [1, 128] and seed.num_threads == [1, 128]


def test_nd_seed_declines_a_scaled_unit_stride_subscript() -> None:
    @helion.kernel(backend="metal", static_shapes=True)
    def stride_two(x: torch.Tensor, out: torch.Tensor) -> None:
        for ty, tx in hl.tile(out.shape):
            out[ty, tx] = hl.load(
                x, [ty, tx.index * 2], extra_mask=tx.index < out.size(1)
            )

    args = torch.empty(300, 2054), torch.empty(300, 1027)
    spec = stride_two.bind(args).config_spec
    assert MetalNDPointwiseHeuristic.name not in spec.autotuner_heuristics


def test_large_contiguous_stream_promotes_wider_group() -> None:
    # A masked tail and a scalar operand keep the promotion.
    spec = stream_1d.bind((torch.empty(262_145), torch.empty(()))).config_spec
    assert spec.autotuner_heuristics == [MetalPointwiseHeuristic.name]
    assert spec.compiler_default_config == spec.compiler_seed_configs[0]
    config = spec.default_config()
    assert config.block_sizes == [256] and config.num_threads == [256]
    assert spec.autotune_reference_config().block_sizes == [32]


def test_masked_short_strided_operand_keeps_default() -> None:
    x = torch.empty(262_145)
    short = torch.empty(524_288)[::2]
    spec = masked_short_operand.bind((x, short)).config_spec
    assert MetalPointwiseHeuristic.name not in spec.autotuner_heuristics


@pytest.mark.parametrize("n,stride", [(8_193, 1), (262_145, 2)])
def test_small_or_nonunit_stride_stream_keeps_default(n: int, stride: int) -> None:
    x = torch.empty(n * stride)[::stride]
    spec = stream_1d.bind((x, torch.empty(()))).config_spec
    assert MetalPointwiseHeuristic.name not in spec.autotuner_heuristics
