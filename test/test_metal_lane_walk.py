"""``metal_lane_walk``: a ``reduction_loops`` entry of None over a row wider
than its threads walks the row in lanes, each thread holding its share in
registers, instead of rolling it into chunks (``metal/search_surface.py``).
The search offers the key only where a row can walk, the default config
leaves it out, and every config without it, or whose rows hold chunks,
renders as before."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion import exc
from helion._compiler.metal.lane_fold import _copy_base
from helion._compiler.metal.search_surface import LANE_WALK_MAX_LANES
from helion._compiler.metal.search_surface import METAL_LANE_WALK
from helion._compiler.metal.search_surface import lane_walk_blocks
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.metal import lane_named_local
from helion._testing.metal import norm_add_norm
from helion._testing.metal import render_msl
from helion._testing.metal import row_sums_and_positives
from helion.autotuner.config_fragment import EnumFragment
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Iterator

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]

#: A rolled reduction's chunk loop over the row.
ROLLED = "for (int roffset_1 = 0; roffset_1 < "

#: norm_add_norm with its row extent known only at run time: no lanes.
norm_add_norm_dynamic = helion.kernel(
    norm_add_norm.fn, backend="metal", static_shapes=False
)


@helion.kernel(backend="metal", static_shapes=True)
def two_row_sums(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Two rows of different widths, each summed: a fold of either row's
    lanes would sit beside the other reduction dim."""
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(x.size(0)):
        out[tile_m] = x[tile_m, :].float().sum(-1) + y[tile_m, :].float().sum(-1)
    return out


@pytest.fixture(autouse=True)
def _no_cuda_work() -> Iterator[None]:
    with forbid_cuda_work():
        yield


def _args(h: int) -> tuple[torch.Tensor, ...]:
    return (
        torch.randn(4, h, dtype=torch.bfloat16),
        torch.randn(4, h, dtype=torch.bfloat16),
        torch.randn(h),
        torch.randn(h),
    )


def _config(loop: int | None, num_warps: int = 32, **extra: object) -> helion.Config:
    return helion.Config(
        block_sizes=[1], reduction_loops=[loop], num_warps=num_warps, **extra
    )


def test_search_offers_the_walk_of_a_wide_row() -> None:
    """A 6656 row on at most 1024 threads: the search draws the key, a seed
    walks the row on a whole threadgroup, and the default config rolls it
    without the key."""
    spec = cpu_bind(norm_add_norm, _args(6656)).config_spec
    field = spec._flat_fields()[METAL_LANE_WALK]
    assert isinstance(field, EnumFragment)
    assert field.choices == (False, True)
    assert METAL_LANE_WALK not in spec.default_config().config
    assert spec.default_config().config["reduction_loops"] != [None]
    seeds = [c for c in spec.autotune_seed_configs() if c.config.get(METAL_LANE_WALK)]
    assert len(seeds) == 1
    assert seeds[0].config["reduction_loops"] == [None]
    assert seeds[0].config["num_warps"] == 32
    with pytest.raises(exc.InvalidConfig, match="must be a bool"):
        spec.normalize(_config(None, metal_lane_walk=1))


def test_the_walk_holds_the_row_in_lanes() -> None:
    """With the key the row's seven lanes per thread are read once, beside
    both reductions; without it the same config rolls the row into chunks,
    the render of a config that pins them."""
    args = _args(6656)
    walked = render_msl(norm_add_norm, args, _config(None, metal_lane_walk=True))
    assert ROLLED not in walked
    assert "load__lane6 = " in walked
    assert "load__lane7" not in walked
    rolled = render_msl(norm_add_norm, args, _config(None))
    assert ROLLED in rolled
    assert rolled == render_msl(norm_add_norm, args, _config(1024))


def test_pinned_chunks_render_as_before() -> None:
    """A config whose row holds a chunk renders the chunk with or without the
    key, which normalization drops: it changes nothing there."""
    args = _args(6656)
    spec = cpu_bind(norm_add_norm, args).config_spec
    for loop in (1024, 2048):
        keyed = _config(loop, metal_lane_walk=True)
        assert spec.normalized_config(keyed) == spec.normalized_config(_config(loop))
        assert render_msl(norm_add_norm, args, keyed) == render_msl(
            norm_add_norm, args, _config(loop)
        )


def test_lane_bound() -> None:
    """Past LANE_WALK_MAX_LANES lanes per thread at the config's threadgroup
    budget the row rolls, key or not: 6656 elements walk on 256 threads (26
    lanes) but not on 128 (52), and a vocabulary-wide row is never offered
    the key."""
    assert LANE_WALK_MAX_LANES == 32
    args = _args(6656)
    spec = cpu_bind(norm_add_norm, args).config_spec
    (block,) = lane_walk_blocks(spec)
    assert lane_walk_blocks(spec, {"num_warps": 8}) == {block}
    assert lane_walk_blocks(spec, {"num_warps": 4}) == set()
    on_256 = render_msl(norm_add_norm, args, _config(None, 8, metal_lane_walk=True))
    assert ROLLED not in on_256
    on_128 = _config(None, 4, metal_lane_walk=True)
    assert METAL_LANE_WALK not in spec.normalized_config(on_128).config
    assert ROLLED in render_msl(norm_add_norm, args, on_128)
    wide = _args(202048)
    wide_spec = cpu_bind(norm_add_norm, wide).config_spec
    assert METAL_LANE_WALK not in wide_spec._flat_fields()
    assert not any(
        c.config.get(METAL_LANE_WALK) for c in wide_spec.autotune_seed_configs()
    )
    assert ROLLED in render_msl(
        norm_add_norm, wide, _config(None, metal_lane_walk=True)
    )


def test_rows_codegen_cant_walk_get_no_key() -> None:
    """The key is offered only on a row codegen can walk in lanes: not on
    one of runtime extent (its lanes would be fixed from the first call's),
    nor on one summed beside another reduction dim (the fold refuses it),
    nor on one an override keeps persistent already."""
    args = _args(6656)
    spec = cpu_bind(norm_add_norm_dynamic, args).config_spec
    assert METAL_LANE_WALK not in spec._flat_fields()
    assert not any(c.config.get(METAL_LANE_WALK) for c in spec.autotune_seed_configs())
    pair = (torch.empty(4, 1536), torch.empty(4, 2048))
    assert (
        METAL_LANE_WALK not in cpu_bind(two_row_sums, pair).config_spec._flat_fields()
    )
    overridden = helion.kernel(
        norm_add_norm.fn,
        backend="metal",
        static_shapes=True,
        autotune_config_overrides={"reduction_loops": [None]},
    )
    assert METAL_LANE_WALK not in cpu_bind(overridden, args).config_spec._flat_fields()


@helion.kernel(backend="metal")
def twin_rowmax_and_row_sum(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A row max over a 40-wide dim, which takes a power-of-two padded twin,
    beside a 1536-wide row sum."""
    m_block = hl.register_block_size(x.size(0))
    n = hl.specialize(x.size(1))
    hl.specialize(y.size(1))
    out = x.new_empty([x.size(0)], dtype=torch.float32)
    sums = x.new_empty([x.size(0)], dtype=torch.float32)
    cols = x.new_empty([(x.size(0) + m_block - 1) // m_block, n], dtype=torch.float32)
    for tile_c in hl.tile(x.size(0), block_size=m_block):
        acc = x.new_zeros(n, dtype=torch.float32)
        for tile_m in hl.tile(tile_c.begin, tile_c.end):
            xt = x[tile_m, :].to(torch.float32)
            acc += xt.sum(0)
            out[tile_m] = xt.amax(-1)
            sums[tile_m] = y[tile_m, :].to(torch.float32).sum(-1)
        cols[tile_c.id, :] = acc
    return out, sums, cols


def test_bind_beside_a_padded_twin() -> None:
    """Recording the rows codegen can walk reads no padded twin, whose
    analysis needs the device IR bind hasn't published: a kernel with a twin
    and a wide row binds, and the row, summed beside other reduction dims,
    gets no key."""
    args = (torch.empty(8, 40), torch.empty(8, 1536))
    spec = cpu_bind(twin_rowmax_and_row_sum, args).config_spec
    assert METAL_LANE_WALK not in spec._flat_fields()


def test_walk_the_msl_refuses_fails_its_config() -> None:
    """A lane walk whose fold the MSL translation can't unroll (an if on each
    element) fails its config with that refusal, as other Metal refusals at
    launch do, rather than rendering rolled; without the key the row rolls."""
    x = torch.empty(1, 1536, dtype=torch.float16)
    args = (x, torch.empty_like(x))
    with pytest.raises(
        exc.BackendUnsupported, match="has control flow on a lane-dependent value"
    ):
        render_msl(row_sums_and_positives, args, _config(None, metal_lane_walk=True))
    assert ROLLED in render_msl(row_sums_and_positives, args, _config(None))


def test_lane_copies_keep_apart_from_a_local_spelled_like_one() -> None:
    # A 128-wide slice on 16 threads copies indices_1 for 8 lanes; the
    # kernel's own indices_1__lane0 keeps its load, the copies another base.
    msl = render_msl(
        lane_named_local, (torch.randn(16, 128),), helion.Config(block_sizes=[16])
    )
    body = msl[msl.index("kernel void") :]
    assert "indices_1__lane0 = (tid[0]" not in body, body
    for lane in range(8):
        assert f"indices_1_0__lane{lane} = " in body, body


def test_lane_copy_bases_keep_apart_from_the_kernels_names() -> None:
    # A family moves to n_<k> only when a taken name is spelled like one of
    # its copies or like their coherent vector: n__lanes is neither.
    assert _copy_base("n", {"n__lanes", "n_lane0"}) == "n"
    taken = {"n__lane0"}
    assert _copy_base("n", taken) == "n_0"
    assert "n_0" in taken
    assert _copy_base("n", {"n__vec4"}) == "n_0"
    assert _copy_base("n", {"n__lane0__lane1", "n_0__vec0"}) == "n_1"
