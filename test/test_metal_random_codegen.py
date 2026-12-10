"""CPU tests for Metal explicit uniform RNG code generation."""

from __future__ import annotations

import ast
import textwrap
from typing import cast

import pytest
import torch

import helion
from helion._compiler.metal.export import MetalLaunch
from helion._compiler.metal.export import capture_metal_launches
from helion._compiler.metal.repeated_loop import inspect_pinned_for
from helion._testing import skipUnlessBackends
from helion._testing.metal import mpp_only
from helion._testing.metal_random import LANE_RUNS
from helion._testing.metal_random import ROW_LANES
from helion._testing.metal_random import explicit_uniform
from helion._testing.metal_random import int_seed_uniform
from helion._testing.metal_random import literal_width_uniform
from helion._testing.metal_random import matmul_uniform
from helion._testing.metal_random import repeated_block_uniform
from helion._testing.metal_random import row_uniform
from helion._testing.metal_random import tiled_uniform
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]


@helion.kernel(backend="metal", static_shapes=True)
def _sliced(x: torch.Tensor, seed: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        values = x[row, :]
        cols = values.size(1)
        counter = row.index.reshape([-1, 1]) * cols + hl.arange(cols)
        draw = hl.rand([], seed=seed[()], offsets=counter)
        out[row, :] = draw + values.sum(-1).reshape([-1, 1])


@helion.kernel(backend="metal", static_shapes=True, fp_contraction=True)
def _draw_multiply_adds(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for tile in hl.tile(x.size(0)):
        draw = hl.rand([tile], seed=7)
        out[0, tile] = x[tile] * w[tile] + draw
        out[1, tile] = draw * w[tile] + x[tile]


@helion.kernel(backend="metal", static_shapes=True)
def _integer(out: torch.Tensor, seed: torch.Tensor) -> None:
    for tile in hl.tile(out.numel()):
        out[tile] = hl.randint([tile], low=0, high=7, seed=seed[()])


def _capture(
    kernel: helion.Kernel[None] | helion.Kernel[torch.Tensor],
    args: tuple[object, ...],
    config: helion.Config,
) -> list[MetalLaunch]:
    # The capture helper observes launches, not the Python return type.
    return capture_metal_launches(cast("helion.Kernel[object]", kernel), args, config)


_DRAW = "helion_philox_uniform("


def _body(launch: MetalLaunch) -> str:
    return launch.source[launch.source.index("kernel void") :]


@pytest.mark.parametrize("offset_dtype", [torch.int64, torch.int32, torch.float32])
def test_explicit_uniform_codegen(offset_dtype: torch.dtype) -> None:
    offsets = torch.empty(37, dtype=offset_dtype)
    data = (
        offsets,
        torch.zeros((), dtype=torch.int64),
        torch.empty(37),
        torch.empty(37, dtype=torch.bfloat16),
    )
    (launch,) = _capture(explicit_uniform, data, helion.Config(block_sizes=[32]))
    src = launch.source
    assert all(param.name != "helion_philox_uniform" for param in launch.msl.params)
    if offset_dtype == torch.float32:
        assert "helion_philox_uniform(" not in src
    else:
        assert src.count("helion_philox_uniform(") == 2  # helper and one shared draw
        assert "static_cast<uint>(offset >> 32)" in src
        assert "static_cast<uint>(seed_bits >> 32)" in src
        assert "static_cast<ulong>(a) * A" in src
        assert "static_cast<bfloat>" in src


def test_sliced_uniform_uses_a_distinct_counter_per_lane() -> None:
    data = torch.empty(9, 512), torch.zeros((), dtype=torch.int64), torch.empty(9, 512)
    (launch,) = _capture(
        _sliced, data, helion.Config(block_sizes=[1], num_warps=8, pid_type="flat")
    )
    draws = [
        line
        for line in launch.source.splitlines()
        if "= helion_philox_uniform(" in line
    ]
    assert len(draws) == 2
    for lane, draw in enumerate(draws):
        assert draw.split(", ", 1)[1].endswith(f"__lane{lane});")


def test_only_uniform_rand_specializes() -> None:
    (launch,) = _capture(
        _integer,
        (torch.empty(37, dtype=torch.int32), torch.zeros((), dtype=torch.int64)),
        helion.Config(block_sizes=[32]),
    )
    assert "helion_philox_uniform" not in launch.source


def test_tiled_literal_seed_codegen() -> None:
    (launch,) = _capture(
        tiled_uniform, (torch.empty(17, 37),), helion.Config(block_sizes=[8, 16])
    )
    assert launch.source.count("helion_philox_uniform(") == 2


def test_int_seed_draws_in_vector_runs() -> None:
    # An int argument binds as a long; a draw computes per lane, so the lane
    # loop still loads and stores four elements at a time.
    (launch,) = _capture(int_seed_uniform, (torch.empty(37), 7), LANE_RUNS)
    body = _body(launch)
    assert "constant long& seed" in body
    assert body.count(_DRAW) == 1
    assert body.count("_helion_vload4_selected(") == 1
    assert body.count("_helion_vstore4(") == 1


def test_repeated_block_draws_at_each_position() -> None:
    data = (
        torch.empty(3, 8, 8, dtype=torch.int64),
        torch.zeros((), dtype=torch.int64),
        torch.empty(3, 8, 8),
    )
    config = helion.Config(block_sizes=[1])
    (launch,) = _capture(repeated_block_uniform, data, config)
    body = _body(launch)
    assert body.count(_DRAW) == 1
    assert body.index("position_lane") < body.index(_DRAW)


def test_row_draw_leaves_the_column_lanes() -> None:
    data = (
        torch.empty(64, 256),
        torch.empty(64, dtype=torch.int64),
        torch.zeros((), dtype=torch.int64),
    )
    (launch,) = _capture(row_uniform, data, ROW_LANES)
    body = _body(launch)
    assert body.count(_DRAW) == 1
    assert body.index(_DRAW) < body.index("for (int lane_1 ")


def test_literal_width_counters_draw() -> None:
    data = (torch.empty(16, 128, dtype=torch.int64), torch.zeros((), dtype=torch.int64))
    config = helion.Config(block_sizes=[4])
    (launch,) = _capture(literal_width_uniform, data, config)
    assert _body(launch).count(_DRAW) == 1


def test_matmul_epilogue_draws_at_each_element() -> None:
    data = (
        torch.empty(32, 64),
        torch.empty(64, 32),
        torch.empty(32, 32, dtype=torch.int64),
        torch.zeros((), dtype=torch.int64),
    )
    config = mpp_only(matmul_uniform, data, None)
    (launch,) = _capture(matmul_uniform, data, config)
    body = _body(launch)
    # The element loops draw at each element of the cooperative tensor rather
    # than read the sum back through a threadgroup snapshot.
    assert "threadgroup float" not in body
    assert "threadgroup_barrier" not in body
    assert body.index("for (ushort _ei") < body.index(_DRAW)


def test_draws_fuse_into_multiply_adds() -> None:
    # The draw is a float, as the conversion that ended the generic lowering
    # was, so a product plus a draw and a draw times a value plus another fuse.
    data = (torch.empty(1000), torch.empty(1000), torch.empty(2, 1000))
    config = helion.Config(block_sizes=[256])
    (launch,) = _capture(_draw_multiply_adds, data, config)
    body = _body(launch)
    assert body.count(_DRAW) == 1
    assert body.count("metal::fma(") == 2


def test_pinned_loop_with_a_draw_is_inspectable() -> None:
    # A loop that lane placement repeats whole may draw: like the casts and
    # arithmetic it replaces, the draw touches no memory.
    src = """
    for r in tl.range(0, 1024, BLOCK):
        v = tl.load(a + r, None) * helion_philox_uniform(seed, r)
        tl.store(out + r, v, None)
    """
    (loop,) = ast.parse(textwrap.dedent(src)).body
    assert inspect_pinned_for(loop, {"a": "a", "out": "out"}) == ({"a"}, {"out"})
