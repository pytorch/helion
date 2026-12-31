"""Three layouts ``CutePointwiseVecHeuristic`` seeds for kernels whose rows its
packet tiles do not fit, each the layout cold searches of such a kernel ended
on when they reached it and missed when they did not:

- rows that start off a packet boundary and that no packet divides (a
  concatenation of 3025-element bf16 planes): an unflattened row tile in
  packets with ``cute_realign_packet_loads``, which a flattened seed gives
  nothing to rewrite;
- loads that take no packets along the vector axis (a pooling window at a
  stride): a flattened tile of two elements a thread, one at a time;
- a narrow stride-1 axis in a group whose ``tile.index`` the kernel reads (a
  padding): the flattened tile under ``cute_proven_bounds``, one packet a
  thread, behind the tile seeds such a group keeps.
"""

from __future__ import annotations

import pytest
import torch

import helion
from helion._compiler.cute.autotune.heuristics.cute import CutePointwiseVecHeuristic
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.predicated_load_kernels import padded_window_max
from helion._testing.realigned_load_kernels import padded_planes
from helion._testing.realigned_load_kernels import relu_concat
import helion.language as hl

pytestmark = pytest.mark.cpu_only

REALIGN = "cute_realign_packet_loads"


@helion.kernel(backend="cute", static_shapes=True)
def strided_window_max(x: torch.Tensor) -> torch.Tensor:
    """3x3 max pooling at stride 2 of ``[P, H, W]`` planes: nine loads, none
    of them along a tile at its stride-1 position."""
    planes, height, width = x.shape
    out_h = (height - 3) // 2 + 1
    out_w = (width - 3) // 2 + 1
    out = torch.empty([planes, out_h, out_w], dtype=x.dtype, device=x.device)
    for tile_p, tile_h, tile_w in hl.tile([planes, out_h, out_w]):
        row = (tile_h.index * 2)[:, None]
        col = (tile_w.index * 2)[None, :]
        best = x[tile_p, row, col].to(torch.float32)
        for offset in hl.static_range(1, 9):
            best = torch.maximum(
                best, x[tile_p, row + offset // 3, col + offset % 3].to(torch.float32)
            )
        out[tile_p, tile_h, tile_w] = best.to(out.dtype)
    return out


def _concat(plane: int):
    x0 = torch.zeros(16, 64, plane, dtype=torch.bfloat16)
    x1 = torch.zeros(16, 64, plane, dtype=torch.bfloat16)
    _storage, out = padded_planes(16, 128, plane, torch.bfloat16, "cpu")
    return cpu_bind(relu_concat, (x0, x1, out))


def _seeds(bound) -> list[dict[str, object]]:
    return [dict(seed.config) for seed in bound.config_spec.compiler_seed_configs]


def test_rows_off_a_packet_boundary_seed_a_realigned_row_tile() -> None:
    """Planes of 3025 bf16: no packet divides a row, so the tile seeds
    flatten the grid and none of them forms a lane loop the knob rewrites.
    The realigned row tile is one packet a thread along the row, unflattened
    and with the knob, with and without the primary's cache policies (and
    each seed's proven-bounds twin); it renders realigned packet loads."""
    with mock_cuda_unavailable(), cpu_render_target():
        bound = _concat(3025)
        seeds = _seeds(bound)
        realigned = [seed for seed in seeds if seed.get(REALIGN)]
        assert realigned
        assert all(
            seed.get("flatten_loops") == [True]
            for seed in seeds
            if seed not in realigned
        )
        for seed in realigned:
            assert seed["block_sizes"] == [1, 1, 1024]
            assert seed["num_threads"] == [0, 0, 128]
            assert seed["cute_vector_widths"] == [1, 1, 8]
            assert not any(seed.get("flatten_loops", [False]))
        assert {"load_eviction_policies" in seed for seed in realigned} == {True, False}
        code = bound.to_code(
            bound.config_spec.normalized_config(helion.Config.from_dict(realigned[0]))
        )
        assert "_cute_realigned_packet_load(" in code


def test_rows_on_packet_boundaries_get_no_realigned_tile() -> None:
    """Planes of 3024 bf16 start every row on a packet boundary: nothing to
    realign, no such seed."""
    with mock_cuda_unavailable(), cpu_render_target():
        assert not [seed for seed in _seeds(_concat(3024)) if seed.get(REALIGN)]


def test_loads_without_packets_seed_a_scalar_lane_tile() -> None:
    """A stride-2 pooling window: flattened tiles of two elements a thread
    on 256 and on 128 threads with a vector width of one and the hardware
    extremum (and their proven-bounds twins) store element by element; the
    vector seeds pack the stores of lanes whose loads are scalars."""
    with mock_cuda_unavailable(), cpu_render_target():
        bound = cpu_bind(
            strided_window_max, (torch.zeros(8192, 55, 55, dtype=torch.bfloat16),)
        )
        spec = bound.config_spec
        # The window's own seeds (whole planes, ``cute_staged_load``) are
        # ``CuteWindowSpanSeedsHeuristic``'s.
        seeds = [seed for seed in _seeds(bound) if not seed.get("cute_staged_load")]
        scalar = [seed for seed in seeds if seed["cute_vector_widths"] == [1, 1, 1]]
        shapes = set()
        for seed in scalar:
            assert seed["flatten_loops"] == [True]
            assert seed["cute_fmnmx_extrema"] is True
            blocks, threads = seed["block_sizes"], seed["num_threads"]
            assert isinstance(blocks, list) and isinstance(threads, list)
            shapes.add(
                (
                    blocks[0] * blocks[1] * blocks[2],
                    threads[0] * threads[1] * threads[2],
                    bool(seed.get("cute_proven_bounds")),
                )
            )
        assert shapes == {
            (512, 256, False),
            (512, 256, True),
            (256, 128, False),
            (256, 128, True),
        }
        assert len(scalar) == 4
        code = bound.to_code(spec.normalized_config(helion.Config.from_dict(scalar[0])))
        assert "for lane_0_1_2 in range(2):" in code
        assert "_cute_store_u16_vec(" not in code
        packed = next(seed for seed in seeds if seed["cute_vector_widths"] != [1, 1, 1])
        assert "_cute_store_u16_vec(" in bound.to_code(
            spec.normalized_config(helion.Config.from_dict(packed))
        )


def test_loads_that_take_packets_get_no_scalar_lane_tile() -> None:
    with mock_cuda_unavailable(), cpu_render_target():
        seeds = _seeds(_concat(3025))
        assert not [seed for seed in seeds if seed["cute_vector_widths"] == [1, 1, 1]]


@helion.kernel(backend="cute", static_shapes=True)
def zero_pad_planes(x: torch.Tensor) -> torch.Tensor:
    """``[P, Q, K]`` planes padded with zeros to ``[P, Q + 7, K + 7]``: each
    element reads its row and column index for the window's mask."""
    planes, q_len, k_len = x.shape
    out = torch.empty([planes, q_len + 7, k_len + 7], dtype=x.dtype, device=x.device)
    for tile_p, tile_q, tile_k in hl.tile([planes, q_len + 7, k_len + 7]):
        inside = (tile_q.index < q_len)[:, None] & (tile_k.index < k_len)[None, :]
        value = hl.load(x, [tile_p, tile_q, tile_k], extra_mask=inside[None, :, :])
        out[tile_p, tile_q, tile_k] = torch.where(inside[None, :, :], value, 0.0)
    return out


def _flat(seed: dict[str, object]) -> bool:
    return seed.get("flatten_loops") == [True]


def _proven_flat(seed: dict[str, object]) -> bool:
    """A flattened tile of ``_proven_flat_tile_seeds``: under proven bounds
    and without the guarded lanes of the row tiles' flattened twins
    (``_row_tile_seeds``)."""
    return (
        _flat(seed)
        and seed.get("cute_proven_bounds") is True
        and not seed.get("cute_guarded_lanes")
    )


def test_a_padding_seeds_the_flattened_tile_under_proven_bounds() -> None:
    """Rows of 56 bf16 take packets but no CTA of them, and the kernel reads
    its tile indices: the tile seeds are one row a CTA on 8 threads, with
    their flattened twins under guarded lanes.  Behind them come two
    flattened tiles of one packet a thread on 256 threads under proven
    bounds, with the default store policy and with streaming stores; such a
    packet takes its row and plane once and its column as the base's
    remainder plus the lane."""
    with mock_cuda_unavailable(), cpu_render_target():
        bound = cpu_bind(
            zero_pad_planes, (torch.zeros(8192, 49, 49, dtype=torch.bfloat16),)
        )
        spec = bound.config_spec
        seeds = _seeds(bound)
        flat = [seed for seed in seeds if _proven_flat(seed)]
        assert flat == seeds[-2:]
        assert not _flat(seeds[0])
        assert seeds[0]["block_sizes"] == [1, 1, 64]
        assert seeds[0]["num_threads"] == [0, 0, 8]
        assert len(seeds) > 2
        for seed in flat:
            blocks, threads = seed["block_sizes"], seed["num_threads"]
            assert isinstance(blocks, list) and isinstance(threads, list)
            assert blocks[0] * blocks[1] * blocks[2] == 2048
            assert threads[0] * threads[1] * threads[2] == 256
            assert seed["cute_vector_widths"] == [1, 1, 8]
            assert seed["cute_proven_bounds"] is True
            assert not seed.get("cute_guarded_lanes")
        assert [seed.get("cute_store_policy") for seed in flat] == [None, "streaming"]
        code = bound.to_code(spec.normalized_config(helion.Config.from_dict(flat[0])))
        assert "for vec_lane_0_1_2 in cutlass.range_constexpr(8):" in code
        assert "% cutlass.Uint32(56)) + vec_lane_0_1_2" in code


@pytest.mark.parametrize(
    "shape",
    [(4, 49, 2041), (64, 49, 48), (64, 49, 47)],
    ids=["a_cta_of_packets", "no_packet", "a_partial_packet"],
)
def test_other_rows_get_no_proven_flat_tile(shape: tuple[int, int, int]) -> None:
    """Rows wide enough for a CTA of packets keep their tile seeds alone;
    rows no packet divides (55 elements) flatten already; rows that take
    only a partial packet (54 elements: two lanes) keep their tile seeds
    and those seeds' own flattened twins: a full packet of the flattened
    tile would cross a row."""
    with mock_cuda_unavailable(), cpu_render_target():
        seeds = _seeds(
            cpu_bind(zero_pad_planes, (torch.zeros(*shape, dtype=torch.bfloat16),))
        )
    if shape[2] + 7 == 55:
        assert all(_flat(seed) for seed in seeds)
    else:
        assert seeds
        assert not any(_proven_flat(seed) for seed in seeds)
        assert (shape[2] + 7 == 54) or not any(_flat(seed) for seed in seeds)


def test_the_proven_flat_tiles_come_behind_every_other_family() -> None:
    """A padded pooling window reads its tile indices too, and has gather
    tiles behind its tile seeds: the two flat tiles are the last seeds, so a
    search that takes only the first ones loses none it had."""
    with mock_cuda_unavailable(), cpu_render_target():
        bound = cpu_bind(
            padded_window_max,
            (
                torch.zeros(64, 112, 112, dtype=torch.bfloat16),
                torch.zeros(64, 56, 56, dtype=torch.bfloat16),
            ),
        )
        seeds = [
            dict(seed.config)
            for seed in CutePointwiseVecHeuristic.get_seed_configs(
                bound.env, bound.host_function.device_ir
            )
        ]
    gather = [
        index
        for index, seed in enumerate(seeds)
        if seed.get("cute_predicated_element_loads")
    ]
    flat = [index for index, seed in enumerate(seeds) if _proven_flat(seed)]
    assert gather
    assert flat == [len(seeds) - 2, len(seeds) - 1]
    assert max(gather) < min(flat)


@helion.kernel(backend="cute", static_shapes=True)
def pad_rows_one_at_a_time(x: torch.Tensor) -> torch.Tensor:
    """``zero_pad_planes`` over ``[Q, K]`` rows with a fixed tile of one
    row: the row tile has no block size to set."""
    q_len, k_len = x.shape
    out = torch.empty([q_len, k_len + 7], dtype=x.dtype, device=x.device)
    for tile_q, tile_k in hl.tile([q_len, k_len + 7], block_size=[1, None]):
        inside = (tile_k.index < k_len)[None, :]
        value = hl.load(x, [tile_q, tile_k], extra_mask=inside)
        out[tile_q, tile_k] = torch.where(inside, value, 0.0)
    return out


def test_a_group_with_a_fixed_tile_keeps_its_tile_seeds_alone() -> None:
    """The flattened tile sets a block size on every axis of its group; a
    group with a fixed tile has none for that axis and keeps the seeds it
    had."""
    with mock_cuda_unavailable(), cpu_render_target():
        bound = cpu_bind(
            pad_rows_one_at_a_time, (torch.zeros(4096, 49, dtype=torch.bfloat16),)
        )
        # The heuristic itself, whose errors the seed collection swallows.
        seeds = [
            dict(seed.config)
            for seed in CutePointwiseVecHeuristic.get_seed_configs(
                bound.env, bound.host_function.device_ir
            )
        ]
    assert seeds
    assert seeds[0]["block_sizes"] == [64]
    assert not any(_flat(seed) for seed in seeds)


def test_a_tile_the_planner_keeps_nd_gets_no_proven_flat_tile() -> None:
    """A tile the per-thread planner lays out N-D whatever its
    ``flatten_loops`` entry would not render the flattened packet."""
    with mock_cuda_unavailable(), cpu_render_target():
        bound = cpu_bind(
            zero_pad_planes, (torch.zeros(8192, 49, 49, dtype=torch.bfloat16),)
        )
        spec = bound.config_spec
        (group,) = spec.flatten_loops
        spec.cute_nd_tile_loops = frozenset({tuple(group.block_ids)})
        seeds = CutePointwiseVecHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
    assert seeds
    assert not any(_proven_flat(dict(seed.config)) for seed in seeds)
