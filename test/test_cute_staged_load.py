"""CPU tests: ``cute_staged_load`` reads a CTA's loads of one tensor from a
shared-memory image its threads fill with coalesced packets or padded scalars,
declining wherever the generated kernel is not proved to read a box of rows of
each staged tensor; the autotuner offers the knob on a transposing kernel's
structure."""

from __future__ import annotations

import ast
import functools
import itertools
import math
import re
from typing import TYPE_CHECKING
from typing import cast
from unittest.mock import patch

import numpy as np
import pytest
import torch

import helion
from helion._compiler.cute import staged_loads
from helion._compiler.cute import staged_stores
from helion._compiler.cute._ast_pass_utils import deep_clone
from helion._compiler.cute.address_maps import AddressMaps
from helion._compiler.cute.address_maps import thread_symbol
from helion._compiler.cute.autotune.heuristics import cute_transposed_store_seeds
from helion._compiler.cute.autotune.heuristics.cute_transposed_store_seeds import (
    CuteTransposedStoreSeedsHeuristic,
)
from helion._compiler.cute.staged_loads import _match_axis_bound
from helion._compiler.cute.staged_loads import _thread_index_subscripted_only
from helion._compiler.cute.staged_stores import _Affine
from helion._compiler.cute.staged_stores import _Grid
from helion._compiler.cute.staged_stores import _Symbol
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import matrix_transpose_seeds
import helion.language as hl

if TYPE_CHECKING:
    from typing import Any

    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def copy3d(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile_z, tile_y, tile_x in hl.tile(out.size()):
        out[tile_z, tile_y, tile_x] = x[tile_z, tile_y, tile_x]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def scaled_copy3d(x: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for tile_z, tile_y, tile_x in hl.tile(out.size()):
        out[tile_z, tile_y, tile_x] = x[tile_z, tile_y, tile_x] * 2.0 + b[tile_x]


# A store-side config of a [z, 64, 64] tile: x vectors of 8 bf16 per thread
# (16-byte stores), 4 y values per thread, 16 x 8 threads.
_STORE_SIDE = {
    "block_sizes": [1, 64, 64],
    "num_threads": [1, 16, 8],
    "cute_vector_widths": [1, 1, 8],
}


def _transposed(
    z: int = 2, y: int = 128, x: int = 192, dtype: torch.dtype = torch.bfloat16
) -> tuple[torch.Tensor, torch.Tensor]:
    """``x`` of stride 1 along y (a transposed view), ``out`` contiguous."""
    return (
        torch.empty(z, x, y, dtype=dtype).transpose(1, 2),
        torch.empty(z, y, x, dtype=dtype),
    )


def _bound(kernel: Any, args: tuple[object, ...]) -> BoundKernel[Any]:
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        return cpu_bind(kernel, args)


def _code(kernel: Any, args: tuple[object, ...], config: dict[str, object]) -> str:
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(kernel, args)
        return bound.to_code(
            bound.config_spec.normalized_config(helion.Config.from_dict(config))
        )


_STRIPS = {
    "block_sizes": [1, 32, 32],
    "num_threads": [1, 2, 32],
    "loop_orders": [[2, 1, 0]],
    "cute_vector_widths": [1, 1, 1],
    "cute_lane_layouts": ["blocked"] * 3,
    "cute_staged_load": True,
}


def test_matrix_transpose_reads_whole_shared_packets() -> None:
    args = _transposed(y=56, x=67)
    old = _code(copy3d, args, _STRIPS)
    assert old == _code(copy3d, args, {**_STRIPS, "cute_matrix_transpose": False})
    assert "_cta_image" in old and "_cta_strip" not in old
    code = _code(copy3d, args, {**_STRIPS, "cute_matrix_transpose": True})
    assert code.count("cute.arch.load(_cta_image +") == 2
    assert code.index("sync_threads()") < code.index("_cta_strip")
    assert ".bitcast(cutlass.BFloat16) if " in code
    strided = _code(
        copy3d,
        args,
        {
            **_STRIPS,
            "cute_matrix_transpose": True,
            "cute_lane_layouts": ["blocked", "strided", "blocked"],
        },
    )
    assert "_cta_strip" not in strided


def test_matrix_transpose_declines_overlapping_storage() -> None:
    src, dst = _transposed(y=64, x=65)
    config = {**_STRIPS, "cute_matrix_transpose": True}
    assert "_cta_strip" in _code(copy3d, (src, dst), config)
    backing = torch.empty(src.numel() + 8, dtype=src.dtype)
    src = backing[: src.numel()].view(2, 65, 64).mT
    for offset in (0, 8):
        dst = backing.narrow(0, offset, src.numel()).view(src.size())
        assert "_cta_image" not in _code(copy3d, (src, dst), config)


def test_matrix_transpose_search_is_the_same_at_every_extent_and_dtype() -> None:
    # ``autotune_multi`` refuses two bindings of a kernel whose full
    # fingerprints differ. The two extents get different seeds, and of these
    # dtypes the pass reads fp16 and bf16 alone in packets.
    fingerprints = {
        _bound(
            copy3d, _transposed(y=y, x=x, dtype=dtype)
        ).config_spec.structural_fingerprint()
        for y, x in ((64, 128), (53, 67))
        for dtype in (
            torch.bfloat16,
            torch.float16,
            torch.float32,
            torch.int32,
            torch.int16,
        )
    }
    (fingerprint,) = fingerprints
    keys = {row[0] for row in fingerprint}
    assert {"cute_staged_load", "cute_matrix_transpose"} <= keys

    # It hands each config as the first binding normalizes it to the others:
    # a bf16 copy reads strips behind an fp32 one, and the fp32 copy renders
    # what it does without the option.
    halves, words = _transposed(), _transposed(dtype=torch.float32)
    requested = helion.Config.from_dict({**_STRIPS, "cute_matrix_transpose": True})
    codes = []
    for first, other in ((words, halves), (halves, words)):
        spec = _bound(copy3d, first).config_spec
        config = spec.normalized_config(requested).config
        codes.append(_code(copy3d, other, config))
    assert "_cta_strip" in codes[0]
    assert "_cta_image" in codes[1]
    assert codes[1] == _code(copy3d, words, _STRIPS)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def plane_plus_tile(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for tile_z, tile_y, tile_x in hl.tile(out.size()):
        out[tile_z, tile_y, tile_x] = (
            a[None, tile_y, tile_x] + b[tile_z, tile_y, tile_x]
        )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def plane_plus_batch(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for tile_z, tile_y, tile_x in hl.tile(out.size()):
        out[tile_z, tile_y, tile_x] = (
            a[None, tile_y, tile_x] + b[tile_z.begin, tile_y, tile_x][None, :]
        )


def test_matrix_transpose_needs_a_load_of_the_whole_tile() -> None:
    # The transposed plane ``a`` opens ``cute_staged_load`` and is no tile of
    # the store. ``b[tile_z, tile_y, tile_x]`` is one; ``tile_z.begin`` has
    # the block of ``tile_z`` and reads one batch of it.
    out = torch.empty(4, 128, 192, dtype=torch.bfloat16)
    args = (torch.empty(192, 128, dtype=out.dtype).t(), torch.empty_like(out), out)
    tile, batch = (
        _bound(kernel, args).config_spec
        for kernel in (plane_plus_tile, plane_plus_batch)
    )
    for spec, offered in ((tile, True), (batch, False)):
        keys = {row[0] for row in spec.structural_fingerprint()}
        assert "cute_staged_load" in keys
        assert ("cute_matrix_transpose" in keys) is offered
    config = helion.Config.from_dict({**_STRIPS, "cute_matrix_transpose": True})
    tile.normalized_config(config)
    with pytest.raises(
        helion.exc.InvalidConfig, match="cute_matrix_transpose requires"
    ):
        batch.normalized_config(config)


def test_matrix_transpose_is_one_config_without_a_staged_load() -> None:
    spec = _bound(copy3d, _transposed()).config_spec
    direct = {**_STRIPS, "cute_staged_load": False}
    for matrix in (False, True):
        cfg = helion.Config.from_dict({**direct, "cute_matrix_transpose": matrix})
        assert spec.normalized_config(cfg) == spec.normalized_config(
            helion.Config.from_dict(direct)
        )


def test_matrix_transpose_seed_for_unaligned_destination() -> None:
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(copy3d, _transposed(y=96, x=129))
        with bound.env:
            seeds = CuteTransposedStoreSeedsHeuristic.get_seed_configs(
                bound.env, bound.host_function.device_ir
            )
        strips = [s for s in seeds if s.get("cute_matrix_transpose")]
        assert len(strips) == 3
        code = bound.to_code(bound.config_spec.normalized_config(strips[0]))
        assert "_cta_strip" in code


def test_matrix_transpose_seed_for_packet_destination() -> None:
    src, dst = _transposed(y=52, x=72, dtype=torch.float16)
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(copy3d, (src, dst))
        with bound.env:
            seeds = CuteTransposedStoreSeedsHeuristic.get_seed_configs(
                bound.env, bound.host_function.device_ir
            )
        seed = next(s for s in seeds if s.get("cute_matrix_transpose"))
        code = bound.to_code(bound.config_spec.normalized_config(seed))
        assert code.index("sync_threads()") < code.index("_cta_matrix = ")
        assert code.count("_cta_matrix.append(_cute_ldmatrix_x4_trans(") == 2
        assert ".bitcast(cutlass.Float16) if " in code
        assert "_cute_store_u16_vec(" in code
        old = {**seed.config, "cute_matrix_transpose": False}
        assert "_cta_matrix" not in _code(copy3d, (src, dst), old)
        alias = src.mT.view(dst.size())
        assert "_cta_image" not in _code(copy3d, (src, alias), seed.config)


def test_a_transposing_copy_reads_its_footprint_through_a_swizzled_image() -> None:
    code = _code(copy3d, _transposed(), {**_STORE_SIDE, "cute_staged_load": True})
    # 64 rows of x by 64 contiguous y: the image of a CTA's footprint, filled
    # by 4 rounds of 16-byte packets of its 128 threads, read after one
    # barrier.
    assert "cute.arch.alloc_smem(cutlass.BFloat16, 4096, alignment=16)" in code
    assert code.count("cute.arch.sync_threads()") == 1
    assert code.count("cute.arch.load(x.iterator + (") == 4
    # The load reads the image, its 16-byte chunk swizzled by the row's bits
    # 3-5 (the shift under which the warp's reads take the fewest wavefronts,
    # the larger of two that tie; the fill's 4 rounds swizzle the same way);
    # no load reads x directly.
    loads = re.findall(r"load = (.*)\.load\(\)", code)
    assert len(loads) == 1
    assert loads[0].startswith("(_cta_image + (")
    # The swizzle of a thread's loads is its x coordinate's low bits (rows
    # 8 apart: the row's bits 3-5), computed once per thread.
    assert "_cta_image_swizzle = _cta_thread_1 >> 0 & 7" in code
    assert "^ _cta_image_swizzle" in loads[0]
    assert code.count(">> 3 & 7") == 4
    assert code.count("x.iterator") == 4
    # The threads relabeled so that each warp's 16-byte stores run along x
    # (8 threads on a row), and the CTAs ordered x-block first (3 of them).
    assert "_cta_thread_1 = _cta_image_thread // 1 % 8" in code
    assert "_cta_order_digit_2 = _cta_order_block % 3" in code


def test_the_staged_load_keeps_the_rest_of_the_body() -> None:
    # Another load (b, contiguous along x) stays direct; only x is staged.
    b = torch.empty(192, dtype=torch.bfloat16)
    x, out = _transposed()
    code = _code(scaled_copy3d, (x, b, out), {**_STORE_SIDE, "cute_staged_load": True})
    assert "cute.arch.alloc_smem(cutlass.BFloat16, 4096, alignment=16)" in code
    assert "(b.iterator + " in code
    assert code.count("cute.arch.load(x.iterator + (") == 4


def test_fp32_stages_32_wide_rows() -> None:
    x, out = _transposed(dtype=torch.float32)
    config = {
        "block_sizes": [1, 32, 32],
        "num_threads": [1, 8, 8],
        "cute_vector_widths": [1, 1, 4],
        "cute_staged_load": True,
    }
    code = _code(copy3d, (x, out), config)
    # 32 rows of 32 fp32: 4 KB of image in 16-byte chunks of 4 elements.
    assert "cute.arch.alloc_smem(cutlass.Float32, 1024, alignment=16)" in code
    assert code.count("cute.arch.sync_threads()") == 1


def test_declines_leave_the_loads_direct() -> None:
    # With the knob off, loads stay direct.
    args, config = _transposed(), dict(_STORE_SIDE)
    code = _code(copy3d, args, config)
    assert "_cta_image" not in code
    assert "cute.arch.sync_threads()" not in code


def test_partial_tile_stages_with_predicated_fill_and_warp_relabeling() -> None:
    # A partial tile (y=100, bf16 -> 8B aligned) stages through SMEM using
    # predicated 8B loads (_cute_load_v8b_if), keeping each load's original
    # mask and relabeling threads for coalesced stores.
    args, config = _transposed(y=100), {**_STORE_SIDE, "cute_staged_load": True}
    code = _code(copy3d, args, config)
    assert "cute.arch.alloc_smem(cutlass.BFloat16, 4096, alignment=16)" in code
    assert "_cute_load_v8b_if(x.iterator +" in code
    assert "_cta_thread_1 =" in code
    assert code.count("cute.arch.sync_threads()") == 1


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def add_transposed3d(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    for tile_z, tile_y, tile_x in hl.tile(out.size()):
        out[tile_z, tile_y, tile_x] = (
            x[tile_z, tile_y, tile_x] + y[tile_z, tile_y, tile_x]
        )


def test_multi_tensor_and_outer_batch_loop_stage_together() -> None:
    # Two transposed inputs inside an outer batch loop (block_sizes[0] = 4)
    # both stage into SMEM allocated once above the loop, sharing one barrier
    # after both fills and one barrier at the end of each batch iteration.
    x = torch.empty(8, 192, 58, dtype=torch.bfloat16).transpose(1, 2)
    y = torch.empty(8, 192, 58, dtype=torch.bfloat16).transpose(1, 2)
    out = torch.empty(8, 58, 192, dtype=torch.bfloat16)
    config = {
        "block_sizes": [4, 32, 64],
        "num_threads": [1, 16, 8],
        "cute_vector_widths": [1, 1, 8],
        "cute_staged_load": True,
    }
    code = _code(add_transposed3d, (x, y, out), config)
    assert code.count("cute.arch.alloc_smem(cutlass.BFloat16, 2048, alignment=16)") == 2
    assert "_cute_load_v4b_if(x.iterator +" in code
    assert "_cute_load_v4b_if(y.iterator +" in code
    assert code.count("cute.arch.sync_threads()") == 2
    assert "_cta_thread_1 =" in code


def test_the_knob_is_offered_on_transposing_loads_only() -> None:
    assert _bound(copy3d, _transposed()).config_spec.cute_transposed_load_sites
    contiguous = (
        torch.empty(2, 128, 192, dtype=torch.bfloat16),
        torch.empty(2, 128, 192, dtype=torch.bfloat16),
    )
    assert not _bound(copy3d, contiguous).config_spec.cute_transposed_load_sites


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def copy2d(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y, tile_x in hl.tile(out.size()):
        out[tile_y, tile_x] = x[tile_y, tile_x]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def copy4d(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile_n, tile_h, tile_w, tile_c in hl.tile(out.size()):
        out[tile_n, tile_h, tile_w, tile_c] = x[tile_n, tile_h, tile_w, tile_c]


@pytest.mark.parametrize(
    "case",
    # A rank-2 transpose in int32; NCHW to channels-last (rank 4, a box of
    # 64 channels by 64 positions of W per CTA; its four grid digits keep
    # the CTA order).
    ["rank2_int32", "nchw_to_nhwc"],
)
def test_other_ranks_and_dtypes_stage(case: str) -> None:
    if case == "rank2_int32":
        kernel = copy2d
        args = (
            torch.empty(256, 256, dtype=torch.int32).t(),
            torch.empty(256, 256, dtype=torch.int32),
        )
        config = {
            "block_sizes": [32, 32],
            "num_threads": [8, 8],
            "cute_vector_widths": [1, 4],
        }
    else:
        kernel = copy4d
        args = (
            torch.empty(4, 128, 16, 64, dtype=torch.bfloat16).permute(0, 2, 3, 1),
            torch.empty(4, 16, 64, 128, dtype=torch.bfloat16),
        )
        config = {
            "block_sizes": [1, 1, 64, 64],
            "num_threads": [1, 1, 16, 8],
            "cute_vector_widths": [1, 1, 1, 8],
        }
    code = _code(kernel, args, {**config, "cute_staged_load": True})
    assert code.count("cute.arch.sync_threads()") == 1
    assert "_cta_image_swizzle" in code
    assert ("_cta_order_index" in code) == (case == "rank2_int32")


def test_one_element_per_thread_reads_relabeled_coordinates_it_defines() -> None:
    # A thread per element on both tiles: the grid strategy names each
    # thread's indices at the top of the body, ahead of the load loop; the
    # relabeled coordinates open the body, before those statements.
    config = {
        "block_sizes": [1, 32, 32],
        "num_threads": [1, 32, 32],
        "cute_staged_load": True,
    }
    code = _code(copy3d, _transposed(), config)
    assert "_cta_image" in code
    body = code[code.index("def _helion_copy3d") :]
    first_use = body.index("_cta_thread_", body.index("indices_"))
    for definition in re.findall(r"(_cta_thread_\d+) = ", body):
        assert body.index(f"{definition} = ") < first_use


def test_the_transposed_store_seeds_plant_a_staged_load() -> None:
    x, out = _transposed(z=4, y=512, x=768)
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(copy3d, (x, out))
        with bound.env:
            seeds = CuteTransposedStoreSeedsHeuristic.get_seed_configs(
                bound.env, bound.host_function.device_ir
            )
        staged = [seed for seed in seeds if seed.config.get("cute_staged_load")]
        assert len(staged) == 4
        assert all(seed.get("cute_matrix_transpose") for seed in staged[1:])
        assert [dict(seed.config) for seed in staged[:1]] == [
            {
                "block_sizes": [1, 64, 64],
                "num_threads": [1, 16, 8],
                "cute_vector_widths": [1, 1, 8],
                "cute_staged_load": True,
            }
        ]
        code = bound.to_code(bound.config_spec.normalized_config(staged[0]))
    assert "_cta_image" in code


def _tile(seed: dict[str, object]) -> tuple[int, object, int]:
    """Threads, block sizes, values of a store."""
    threads = math.prod(cast("list[int]", seed["num_threads"]))
    return (
        threads,
        seed["block_sizes"],
        cast("list[int]", seed["cute_vector_widths"])[-1],
    )


@pytest.mark.parametrize(
    ("shape", "tiles", "barriers"),
    [
        (
            (2048, 256, 192),
            [(128, [1, 64, 64], 16), (64, [1, 128, 16], 8), (256, [1, 128, 64], 8)],
            1,
        ),
        # The first tile reads by ldmatrix.  The others cover a row of 24 whole or
        # take 16 of it.
        (
            (4096, 512, 24),
            [
                (128, [1, 64, 32], 8),
                (128, [1, 128, 32], 8),
                (64, [1, 128, 16], 8),
                (256, [1, 256, 32], 8),
            ],
            1,
        ),
        ((4096, 256, 8), [(64, [1, 256, 8], 8)], 1),
        # Too few y for 64 threads: several z, whose rows follow in memory.  The
        # tile reaches past the last y, so the pass stages one trip of its lane
        # loop at a time, with two barriers each.
        ((4096, 100, 8), [(64, [2, 128, 8], 8)], 2),
        # Rows that take 8-byte stores only.
        ((2048, 192, 540), [(64, [1, 32, 32], 4), (256, [1, 64, 64], 4)], 1),
        # Rows that take no packets: one element per store.
        (
            (2048, 192, 517),
            [(64, [1, 32, 32], 1), (128, [1, 32, 64], 1), (64, [1, 16, 64], 1)],
            1,
        ),
        # ... of a source whose own rows take none either.
        (
            (2048, 195, 517),
            [(128, [1, 32, 64], 1), (64, [1, 16, 64], 1), (64, [1, 32, 32], 1)],
            1,
        ),
    ],
    ids=["wide", "24", "8", "short-y", "540", "odd", "odd-pitch"],
)
def test_the_staged_tiles_of_a_layout_change(
    shape: tuple[int, int, int], tiles: list[tuple[int, list[int], int]], barriers: int
) -> None:
    seeds = matrix_transpose_seeds(_bound(copy3d, _transposed(*shape)))
    assert [_tile(seed) for seed in seeds] == tiles
    code = _code(copy3d, _transposed(*shape), seeds[0])
    assert code.count("cute.arch.sync_threads()") == barriers
    # After the first barrier the threads read the image, not the source.
    fill, _, body = code.partition("cute.arch.sync_threads()")
    assert "= cute.arch.alloc_smem(cutlass.BFloat16, " in fill
    assert "x.iterator" in fill
    assert "x.iterator" not in body
    assert ("_cute_store_u16_vec(" in body) is (tiles[0][-1] > 1)


def test_the_search_starts_at_a_staged_tile_below_its_smallest_block() -> None:
    # On this grid the search draws blocks of z from 16 up.  A tile of one z is in
    # it only as a seed.
    spec = _bound(copy3d, _transposed(8192, 512, 8)).config_spec
    assert spec.block_sizes[0]._fragment(spec).low == 16
    pairs = spec.create_config_generation().seed_flat_config_pairs()
    assert [1, 256, 8] in [dict(config.config)["block_sizes"] for _, config in pairs]


def test_a_cropped_transpose_gets_the_staged_tiles() -> None:
    # 250 of 256 positions: the last tile of y ends inside a packet, which the
    # image's fill narrows.  A direct load takes no packets there.
    x = torch.empty(1024, 96, 256, dtype=torch.bfloat16)[:, :, :250].transpose(1, 2)
    args = (x, torch.empty(1024, 250, 96, dtype=torch.bfloat16))
    seeds = matrix_transpose_seeds(_bound(copy3d, args))
    assert [_tile(seed)[1] for seed in seeds] == [
        [1, 64, 64],
        [1, 128, 16],
        [1, 128, 64],
    ]
    assert "_cta_image" in _code(copy3d, args, seeds[0])


def _copy_tiles(x: torch.Tensor, kernel: Any = copy3d, *begins: int) -> list[object]:
    """The block sizes of the staged tiles of a copy of ``x``; the last one is
    rendered, and stages."""
    args = (x, *begins, torch.empty(x.shape, dtype=x.dtype))
    seeds = matrix_transpose_seeds(_bound(kernel, args))
    if seeds:
        assert "_cta_image" in _code(kernel, args, seeds[-1])
    return [_tile(seed)[1] for seed in seeds]


def test_several_z_are_staged_only_where_their_rows_are_one_run() -> None:
    tiles = _copy_tiles
    # y of 16 takes 8 z for 64 threads.  The rows of the next z follow only where
    # the tile is as wide as x and nothing lies between two z.  A row of 24 is
    # left with the tile of 32 threads that ldmatrix asks for.
    assert tiles(_transposed(4096, 16, 16)[0]) == [[8, 16, 16], [8, 16, 16]]
    assert tiles(_transposed(4096, 16, 24)[0]) == [[1, 16, 32]]
    gap = torch.empty(4096, 32, 16, dtype=torch.bfloat16)[:, :16].transpose(1, 2)
    assert tiles(gap) == []


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _copy_of_few_z(x: torch.Tensor, out: torch.Tensor) -> None:
    block_z = hl.register_block_size(1, 2)
    for tile_z, tile_y, tile_x in hl.tile(out.size(), block_size=[block_z, None, None]):
        out[tile_z, tile_y, tile_x] = x[tile_z, tile_y, tile_x]


def test_no_staged_tile_that_the_pass_or_the_kernel_refuses() -> None:
    tiles = _copy_tiles
    x = _transposed(4096, 256, 64)[0]
    assert len(tiles(x)) == 3
    # The pass reads fp16 and bf16 images in packets.
    for dtype in (torch.int16, torch.float32):
        assert tiles(_transposed(4096, 256, 64, dtype)[0]) == []
    # ... whose tensors start on a packet: this one starts 8 bytes into its buffer.
    buffer = torch.empty(x.numel() + 4, dtype=x.dtype)
    assert tiles(buffer[4:].view(4096, 64, 256).transpose(1, 2)) == []
    # A tile longer than the pitch of the source is staged a trip at a time: not
    # with stores of one value, and never beyond the grid the pass walks.
    assert tiles(_transposed(4096, 10, 133)[0]) == []
    assert tiles(_transposed(4096, 20, 133)[0]) == [[1, 16, 64]]
    # The kernel's own bound on the blocks of z.
    assert tiles(_transposed(4096, 16, 16)[0], _copy_of_few_z) == []


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _copy_in_tall_tiles(x: torch.Tensor, out: torch.Tensor) -> None:
    block_y = hl.register_block_size(32, 256)
    for tile_z, tile_y, tile_x in hl.tile(out.size(), block_size=[None, block_y, None]):
        out[tile_z, tile_y, tile_x] = x[tile_z, tile_y, tile_x]


def test_no_staged_tile_below_a_registered_smallest_block() -> None:
    # 32 y where the loop has 16, or 48, which takes a tile of 32.
    for y, tiles in ((16, []), (48, [[32, 1, 32]])):
        x, out = _transposed(64, y, 32)
        seeds = matrix_transpose_seeds(_bound(_copy_in_tall_tiles, (x, out)))
        assert [_tile(seed)[1] for seed in seeds][:1] == tiles


def _windows(
    size: int, step: int, x: int = 128, gap: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """``x`` windows of ``size`` neighbours along y, one every ``step``, and ``gap``
    elements between two z."""
    length = (x - 1) * step + size
    source = torch.empty(512, length + gap, dtype=torch.bfloat16)[:, :length]
    windows = source.unfold(1, size, step).transpose(1, 2)
    return windows, torch.empty(windows.shape, dtype=torch.bfloat16)


@pytest.mark.parametrize(
    ("windows", "tiles"),
    [
        # The windows of 128 overlap.  The 64 of each that the first tile reads do
        # not; the other tiles are one run of memory.
        ({"size": 128, "step": 96}, [[1, 64, 64], [1, 128, 16], [1, 128, 64]]),
        # The 16 y of a trip are one step.
        ({"size": 64, "step": 16}, [[1, 64, 64]]),
        # Each thread holds all of x: the tile is one run, and the pass takes that in
        # whole packets only,
        ({"size": 256, "step": 64, "x": 8}, [[1, 256, 8]]),
        # so not where the run has a part of a packet,
        ({"size": 256, "step": 36, "x": 8, "gap": 4}, []),
        # where z starts off a packet,
        ({"size": 256, "step": 64, "x": 8, "gap": 1}, []),
        # where the last x ends inside the tile (an [1, 256, 16] of 12 x),
        ({"size": 256, "step": 48, "x": 12, "gap": 0}, [[1, 64, 16]]),
        # and not where the last y ends inside the tile.
        ({"size": 250, "step": 64, "x": 8}, []),
    ],
)
def test_windows_get_the_tiles_that_stage(
    windows: dict[str, int], tiles: list[list[int]]
) -> None:
    args = _windows(**windows)
    seeds = matrix_transpose_seeds(_bound(copy3d, args))
    assert [_tile(seed)[1] for seed in seeds] == tiles
    if seeds:
        assert "_cta_image" in _code(copy3d, args, seeds[-1])


def test_windows_along_x_are_staged_where_z_does_not_move_their_columns() -> None:
    # 1,024 windows of 24 rows, one from every row or every second one.  A tile of 32
    # x is masked by ``x < 24``, and the row of the source is z + x or 2 * z + x.
    rows = torch.empty(2 * 1023 + 24, 512, dtype=torch.bfloat16)
    assert _copy_tiles(rows[: 1023 + 24].unfold(0, 24, 1)) == []
    assert len(_copy_tiles(rows.unfold(0, 24, 2))) == 4
    # 32 x are a whole tile, without a mask.
    assert len(_copy_tiles(rows[: 1023 + 32].unfold(0, 32, 1))) == 4


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _copy_from(
    x: torch.Tensor, first_y: hl.constexpr, first_x: hl.constexpr, out: torch.Tensor
) -> None:
    for tile_z, tile_y, tile_x in hl.tile([0, first_y, first_x], out.size()):
        out[tile_z, tile_y, tile_x] = x[tile_z, tile_y, tile_x]


def test_a_tile_in_one_run_is_whole_and_starts_on_a_packet() -> None:
    # A y that starts at 8, or at 1.
    for first, tiles in ((8, [[1, 256, 8]]), (1, [])):
        windows = _windows(first + 256, 64, 8, gap=8 - first)[0]
        assert _copy_tiles(windows, _copy_from, first, 0) == tiles
    # Two z in one run, for 512 z or 513.
    for z, tiles in ((512, [[2, 128, 8]]), (513, [])):
        run = torch.empty(z * 128 + 112, dtype=torch.bfloat16).unfold(0, 128, 16)
        assert _copy_tiles(run.view(z, 8, 128).transpose(1, 2)) == tiles


def test_no_staged_tile_of_a_tensor_beyond_32_bit_indices() -> None:
    def tiles(limit: int, kernel: Any, args: tuple[object, ...]) -> int:
        with patch.object(cute_transposed_store_seeds, "INDEX_LIMIT", limit):
            return len(matrix_transpose_seeds(_bound(kernel, args)))

    # Two z of 200 x in rows of 256 y.  The last tile of 16 x ends at the 208th x of
    # the second z, that of 32 x at the 224th, those of 64 x at the 256th.
    x, out = _transposed(2, 256, 200)
    for end, count in ((256, 4), (255, 2), (224, 2), (223, 1), (208, 1), (207, 0)):
        assert tiles((201 + end) * 256, copy3d, (x, out)) == count
    # From the ninth of 192 x on, the last tile of every size ends at the 200th.
    x, out = _transposed(2, 256, 192)
    for end, count in ((200, 4), (199, 0)):
        assert tiles((193 + end) * 256, _copy_from, (x, 0, 8, out)) == count


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _copy_from_the_ninth_y(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile_z, tile_y, tile_x in hl.tile(out.size()):
        out[tile_z, tile_y, tile_x] = x[tile_z, tile_y + 8, tile_x]


def test_a_load_that_adds_to_y_gets_no_staged_tile() -> None:
    # Its bound ``y + 8 < 264`` stays in the kernel although no tile is cut off, and
    # the pass does not find it with z between y and x in memory.
    x = torch.empty(512, 64, 264, dtype=torch.bfloat16).permute(1, 2, 0)
    out = torch.empty(64, 256, 512, dtype=torch.bfloat16)
    assert matrix_transpose_seeds(_bound(_copy_from_the_ninth_y, (x, out))) == []


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _flat_beside_full(
    a: torch.Tensor, shift: hl.constexpr, flat: torch.Tensor, full: torch.Tensor
) -> None:
    n, h, w = a.shape
    for z, y, x in hl.tile([n, h, w]):
        rows = z.index.reshape([z, 1, 1]) * (h * w) + y.index.reshape([y, 1]) * w
        flat[rows + x.index + shift] = a[z, y, x]
        full[z, y, x] = a[z, y, x]


@pytest.mark.parametrize(
    ("shift", "beyond", "tiles"),
    [
        (16, 0, [[1, 64, 64]]),
        (16, 8, [[1, 64, 32]]),
        (8, 0, [[1, 64, 32]]),
        (4, 0, []),
        (1, 0, [[1, 32, 32]]),
    ],
)
def test_a_flat_output_gets_the_first_tile_of_the_packets_it_takes(
    shift: int, beyond: int, tiles: list[list[int]]
) -> None:
    # Its offset and its length are whole packets.  An output in the layout of the
    # source has no tiles of its own.
    a = _transposed(128, 64, 784)[0]
    flat = torch.empty(a.numel() + shift + beyond, dtype=a.dtype)
    args = (a, shift, flat, torch.empty_like(a))
    seeds = matrix_transpose_seeds(_bound(_flat_beside_full, args))
    assert [_tile(seed)[1] for seed in seeds] == tiles
    if seeds:
        code = _code(_flat_beside_full, args, seeds[0])
        assert "_cta_image" in code
        assert ("_cute_store_u16_vec(" in code) is (shift % 8 == 0)


def test_a_widened_odd_row_is_staged_only_from_rows_without_whole_packets() -> None:
    # An odd row of fp32 is stored in single values, of 4 bytes each.  Direct loads
    # of 16-byte packets are ahead of the image there; rows of 98 take none.
    for y, tiles in ((96, []), (98, [[1, 32, 64], [1, 16, 64], [1, 32, 32]])):
        x = _transposed(2048, y, 129)[0]
        out = torch.empty(x.shape, dtype=torch.float32)
        seeds = matrix_transpose_seeds(_bound(copy3d, (x, out)))
        assert [_tile(seed)[1] for seed in seeds] == tiles


def test_a_tile_staged_a_trip_at_a_time_counts_its_trips_in_the_grid() -> None:
    # [2, 128, 8] over rows of 100, and [1, 256, 8] over 250 of 256 or over windows of
    # 300 every 256, whose tile is one run of memory with a masked end.  Each CTA
    # makes 4 trips of its y lanes; the pass walks every trip of every CTA, up to a
    # limit.
    short = _transposed(4096, 100, 8)
    cropped = _transposed(2048, 256, 8)[0][:, :250]
    whole = (cropped, torch.empty(cropped.shape, dtype=cropped.dtype))
    windows = _windows(300, 256, 8)
    for args, tile, grid in (
        (short, [2, 128, 8], 2048),
        (whole, [1, 256, 8], 2048),
        (windows, [1, 256, 8], 1024),
    ):
        for limit, seeded in ((4 * grid, True), (2 * grid, False)):
            with patch.object(staged_stores, "_MAX_BLOCKS", limit):
                seeds = matrix_transpose_seeds(_bound(copy3d, args))
            assert (tile in [_tile(seed)[1] for seed in seeds]) is seeded


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_flat_copies(
    a: torch.Tensor, first: torch.Tensor, second: torch.Tensor
) -> None:
    n, h, w = a.shape
    for z, y, x in hl.tile([n, h, w]):
        rows = z.index.reshape([z, 1, 1]) * (h * w) + y.index.reshape([y, 1]) * w
        first[rows + x.index] = a[z, y, x].to(first.dtype)
        second[rows + x.index] = a[z, y, x].to(second.dtype)


@pytest.mark.parametrize(
    ("dtype", "start", "beyond"),
    [
        (torch.float32, 0, 0),
        (torch.int32, 0, 0),
        (torch.bfloat16, 4, 0),
        (torch.bfloat16, 0, 1),
    ],
)
def test_the_order_of_two_flat_outputs_picks_no_seeds(
    dtype: torch.dtype, start: int, beyond: int
) -> None:
    # The second one has another dtype, starts off a packet or ends in a part of one.
    a = _transposed(128, 64, 784)[0]
    flat = torch.empty(a.numel(), dtype=torch.bfloat16)
    twin = torch.empty(start + a.numel() + beyond, dtype=dtype)[start:]
    seeds = [
        set(_bound(_two_flat_copies, (a, *outs)).config_spec.compiler_seed_configs)
        for outs in ((flat, twin), (twin, flat))
    ]
    assert seeds[0] == seeds[1]


def test_each_flat_output_brings_seeds_of_the_stores_it_takes() -> None:
    a = _transposed(128, 64, 784)[0]
    whole, late, odd = (
        torch.empty(start + a.numel() + beyond, dtype=a.dtype)[start:]
        for start, beyond in ((0, 0), (4, 0), (0, 1))
    )
    # An output that starts 8 bytes off a packet takes stores of 4 values, one of an
    # odd length single ones, whatever is beside it.
    for outs, widest in (((whole, odd), 16), ((late, odd), 4)):
        bound = _bound(_two_flat_copies, (a, *outs))
        with cpu_render_target(reduction_smem_budget_bytes=232448), bound.env:
            seeds = CuteTransposedStoreSeedsHeuristic.get_seed_configs(
                bound.env, bound.host_function.device_ir
            )
        assert max(_tile(dict(seed.config))[-1] for seed in seeds) == widest


def test_a_cropped_y_is_staged_only_where_its_rows_are_innermost() -> None:
    def args(order: tuple[int, int, int], y: int) -> tuple[torch.Tensor, torch.Tensor]:
        size = {0: 64, 1: 256, 2: 512}
        x = torch.empty([size[d] for d in order], dtype=torch.bfloat16)
        x = x.permute([order.index(d) for d in range(3)])[:, :y]
        return x, torch.empty(64, y, 512, dtype=torch.bfloat16)

    def count(order: tuple[int, int, int], y: int) -> int:
        return len(matrix_transpose_seeds(_bound(copy3d, args(order, y))))

    # z between y and x in memory: the pass does not follow ``y < 250`` there.  Only
    # a tile that divides y has no such bound: the one of 64 divides 192, none 224.
    assert [count((0, 2, 1), y) for y in (256, 250, 224)] == [3, 3, 3]
    assert [count((2, 0, 1), y) for y in (256, 250, 224, 192)] == [3, 0, 0, 1]
    # One z, cropped out of four, has a stride below that of x but no other rows.
    one = torch.empty(512, 4, 256, dtype=torch.bfloat16)[:, :1, :250].permute(1, 2, 0)
    out = torch.empty(one.shape, dtype=torch.bfloat16)
    assert len(matrix_transpose_seeds(_bound(copy3d, (one, out)))) == 3
    between = args((2, 0, 1), 256)
    assert "_cta_image" in _code(
        copy3d, between, matrix_transpose_seeds(_bound(copy3d, between))[0]
    )


@pytest.mark.parametrize(
    ("body", "relabels"),
    [
        ("i = cutlass.Int32(cute.arch.thread_idx()[1]) * 8", True),
        # A name as the axis, a lane index, the index unpacked whole: reads
        # of the thread's identity the relabeling would not rewrite.
        ("axis = 0\nsaved = cute.arch.thread_idx()[axis]", False),
        ("lane = cute.arch.lane_idx()", False),
        ("tx, ty, tz = cute.arch.thread_idx()", False),
    ],
)
def test_threads_relabel_only_where_every_read_is_rewritten(
    body: str, relabels: bool
) -> None:
    assert _thread_index_subscripted_only(ast.parse(body).body) is relabels


def _capture_stage(
    kernel: Any, args: tuple[object, ...], config: dict[str, object]
) -> tuple[tuple[ast.stmt, ...], dict[str, Any]]:
    """The kernel body and the arguments ``stage_cta_loads`` takes when
    ``kernel`` renders ``config``."""
    seen: dict[str, Any] = {}
    original = staged_loads.stage_cta_loads

    def capture(body: list[ast.stmt], **kwargs: Any) -> bool:
        seen["body"] = tuple(deep_clone(statement) for statement in body)
        seen["kwargs"] = kwargs
        return original(body, **kwargs)

    with patch.object(staged_loads, "stage_cta_loads", capture):
        _code(kernel, args, config)
    return seen["body"], seen["kwargs"]


@functools.cache
def _captured_stage() -> tuple[tuple[ast.stmt, ...], dict[str, Any]]:
    """The kernel body and the arguments ``stage_cta_loads`` takes when the
    transposing copy renders with the knob on (a body it stages)."""
    return _capture_stage(
        copy3d, _transposed(), {**_STORE_SIDE, "cute_staged_load": True}
    )


def _staged_body(source: str, threads: tuple[int, int, int]) -> str:
    """``source``, a body that copies bf16 rows 32 elements apart from ``x``
    to ``out``, as ``stage_cta_loads`` leaves it with
    ``cute_matrix_transpose``.  The target of a nested loop carries no Store
    context, as in a loop the code generator built itself."""
    body = ast.parse(source).body
    for statement in body:
        for loop in ast.walk(statement):
            if isinstance(loop, ast.For) and loop is not statement:
                assert isinstance(loop.target, ast.Name)
                loop.target.ctx = ast.Load()
    names = itertools.count()
    tensors = {name: torch.empty(64, 32, dtype=torch.bfloat16) for name in ("x", "out")}
    assert staged_loads.stage_cta_loads(
        body,
        tensors=tensors,
        parameters=set(tensors),
        base_aligned=lambda tensor: True,
        proven_disjoint_tensor_pairs={frozenset(tensors)},
        proven_tensor_stride_values={},
        constexpr_values={},
        thread_block_dims=threads,
        block_grid_dims=(1, 1, 1),
        index_type="cutlass.Int32",
        dtype_str=lambda dtype: "cutlass.BFloat16",
        smem_budget=4096,
        new_var=lambda name: f"{name}_{next(names)}",
        packet_policies={},
        matrix_transpose=True,
    )
    return ast.unparse(ast.Module(body=body, type_ignores=[]))


@pytest.mark.parametrize(
    ("nest", "matrix"),
    [
        # Packet j under i = j, which picks regs[i].
        ("for j in range(i, i + 1):", True),
        # Both packets under i = 0, or i = 1: regs[i] is one of them twice.
        ("for j in range(2 - 2 * i):", False),
        ("for j in range(2 * i):", False),
        # Packet j under i = 1 - j: regs[i] is the other one.
        ("for j in range(1 - i, 2 - i):", False),
        # i is 0 at every load: a nested loop binds it again.
        ("for i in range(1):\n        pass\n    for j in range(k, k + 1):", False),
    ],
    ids=["own-trip", "first-trip", "second-trip", "other-trip", "bound-again"],
)
def test_a_matrix_packet_is_the_one_its_loop_variable_picks(
    nest: str, matrix: bool
) -> None:
    """32 threads copy the 32 x 16 box as two packets of ``ldmatrix``: thread
    t takes rows 8 * (t % 4) + v of columns t // 4 and t // 4 + 8. All of
    these bodies load the same elements in packets of eight v's."""
    source = f"""
t = cutlass.Int32(cute.arch.thread_idx()[0])
k = 0
for i in range(2):
    {nest}
        for v in cutlass.range_constexpr(8):
            row = t % 4 * 8 + v
            col = t // 4 + j * 8
            value = (x.iterator + row * 32 + col).load()
            (out.iterator + col * 32 + row).store(value)
    k = k + 1
"""
    code = _staged_body(source, (32, 1, 1))
    assert code.count("_cute_ldmatrix_x4_trans(") == (2 if matrix else 0)
    # Without the packets the loads read the image element by element.
    assert ("value = (_cta_image_" in code) is not matrix


@pytest.mark.parametrize(
    ("nest", "col", "strip"),
    [
        ("", "i", True),
        # i is 1 at every load, and the counter k takes the address on.
        ("for i in range(2):\n        pass", "k", False),
    ],
    ids=["own-trip", "bound-again"],
)
def test_a_strip_lane_is_the_one_its_loop_variable_picks(
    nest: str, col: str, strip: bool
) -> None:
    """32 x 2 threads copy a 32 x 32 box, sixteen columns a thread, which are
    the lanes of two 16-byte packets."""
    source = f"""
x_t = cutlass.Int32(cute.arch.thread_idx()[0])
y_t = cutlass.Int32(cute.arch.thread_idx()[1])
k = 0
for i in range(16):
    {nest or "pass"}
    col = y_t * 16 + {col}
    value = (x.iterator + x_t * 32 + col).load()
    (out.iterator + col * 32 + x_t).store(value)
    k = k + 1
"""
    code = _staged_body(source, (32, 2, 1))
    assert ("_cta_strip_" in code) is strip
    assert ("value = (_cta_image_" in code) is not strip


def _stages(*extra: str, **overrides: Any) -> bool:
    """Whether ``stage_cta_loads`` stages the captured body with the
    statements ``extra`` appended and ``overrides`` for its arguments."""
    body, kwargs = _captured_stage()
    names = itertools.count()
    statements = [deep_clone(statement) for statement in body]
    statements += [ast.parse(text).body[0] for text in extra]
    arguments = {**kwargs, "new_var": lambda name: f"{name}_{next(names)}"}
    return staged_loads.stage_cta_loads(statements, **{**arguments, **overrides})


@pytest.mark.parametrize(
    ("extra", "overrides", "staged"),
    [
        ((), {}, True),
        # A dependent-launch marker is no memory effect.
        (("cute.arch.griddepcontrol_wait()",), {}, True),
        # Control flow the interpreter cannot follow.
        (("while c:\n    c = c - 1",), {}, False),
        (("return",), {}, False),
        # A store whose address names no kernel tensor.
        (("(other.iterator + 0).store(cutlass.BFloat16(0.0))",), {}, False),
        # A call that may have an effect the proof does not model.
        (("side_effect()",), {}, False),
        # The staged tensor named outside the addresses of its loads.
        (("alias = x",), {}, False),
        # An inexact launch or grid.
        ((), {"thread_block_dims": None}, False),
        ((), {"block_grid_dims": None}, False),
        # A load whose stride the binding does not prove is no site.
        ((), {"proven_tensor_stride_values": {}}, False),
    ],
    ids=[
        "control",
        "pdl-marker",
        "while-loop",
        "return",
        "unknown-store",
        "unproven-call",
        "tensor-alias",
        "inexact-launch",
        "no-grid",
        "unproven-stride",
    ],
)
def test_the_staging_declines_what_it_cannot_prove(
    extra: tuple[str, ...], overrides: dict[str, Any], staged: bool
) -> None:
    assert _stages(*extra, **overrides) is staged


# A name bound to a 16-byte bf16 packet of a tensor, and the packed half
# fold of a name.
_PACKET = (
    "{} = cute.arch.load({}.iterator, ir.VectorType.get([8], cutlass.Uint16.mlir_type))"
)
_HALF_FOLD = "m = _cute_half_packet_extremum_f32({}, 8, cutlass.BFloat16, 'max')"
_HALF_FOLD_CALL = _HALF_FOLD.format("packet").removeprefix("m = ")


def test_the_packed_calls_of_paired_lanes_do_not_end_the_staging() -> None:
    # ``pair_lane_math`` and ``pack_half_extremum_folds`` run before this
    # pass, and by default.  What they put into a lane loop stands for
    # arithmetic the effects proof takes, and is register arithmetic too.
    lanes = "(a, a_b)"
    for pair in (
        (f"p, p_b = cute.arch.mul_packed_f32x2({lanes}, {lanes})",),
        (f"p, p_b = cute.arch.add_packed_f32x2({lanes}, {lanes})",),
        (f"p, p_b = cute.arch.sub_packed_f32x2({lanes}, {lanes})",),
        (f"p, p_b = cute.arch.fma_packed_f32x2({lanes}, {lanes}, {lanes})",),
        (f"p, p_b, s, s_b = _cute_exp_f32x2_parts{lanes}",),
        (f"p, p_b = _cute_log1p_f32x2{lanes}",),
        # The half fold reads a loaded packet, as the pass that emits it
        # requires.
        (_PACKET.format("packet", "out"), _HALF_FOLD.format("packet")),
    ):
        assert _stages(*pair), pair
    # The exact division's helper is no call the proof takes, paired or not.
    assert not _stages("q, q_b = _cute_exact_div_fast_f32x2(a, a_b, d, y)")
    assert not _stages("q = _cute_exact_div_fast_f32(a, d, y)")


def test_a_packed_call_is_taken_only_under_the_module_s_name() -> None:
    # The proof knows the calls of paired lanes by name, and it runs apart
    # from the passes that emit them.  So it takes one only in a body the
    # pairing takes: no statement of it, and no parameter of the kernel,
    # binds a name the pairing reads as the generated module's.  Bound to
    # ``cute.arch.lane_idx``, the helper's name gives each thread its lane,
    # which the relabeling of the threads does not rewrite
    # (``_thread_index_subscripted_only`` sees no ``lane_idx()``).
    call = "lane = _cute_exp_f32x2_parts()"
    assert _stages(call)
    assert not _stages("_cute_exp_f32x2_parts = cute.arch.lane_idx", call)
    # Bound in an expression that is none of the pairing's forms.
    walrus = "unset = (_cute_exp_f32x2_parts := cute.arch.lane_idx) is None"
    assert not _stages(walrus, call)
    # The pipeline hands the pass the kernel's parameters.
    _, kwargs = _captured_stage()
    assert kwargs["parameters"] == {"x", "out"}
    parameters = {*kwargs["parameters"], "_cute_exp_f32x2_parts"}
    assert not _stages(call, parameters=parameters)


def test_the_image_fits_the_budget_and_its_packets() -> None:
    # The copy's 64 x 64 bf16 image takes 8 KB of shared memory, its rows
    # are 128 elements (256 bytes) apart in x and each CTA's box starts at a
    # multiple of 16 bytes.  One byte short of 8192 declines; odd strides
    # (129 elements, or batches 24577 elements apart) fall back to scalar fill
    # (bank-padded to 64 x 66 x 2 = 8448 bytes when it fits, or unpadded
    # 8192 bytes when tighter, declining below 8192).
    _, kwargs = _captured_stage()
    strides = kwargs["proven_tensor_stride_values"]
    image = 64 * 64 * 2
    padded = 64 * 66 * 2
    assert _stages(smem_budget=image)
    assert not _stages(smem_budget=image - 1)
    assert _stages(
        proven_tensor_stride_values={**strides, ("x", 2): 129}, smem_budget=padded
    )
    assert _stages(
        proven_tensor_stride_values={**strides, ("x", 2): 129}, smem_budget=image
    )
    assert not _stages(
        proven_tensor_stride_values={**strides, ("x", 2): 129}, smem_budget=image - 1
    )
    assert _stages(
        proven_tensor_stride_values={**strides, ("x", 0): 24577}, smem_budget=padded
    )
    assert _stages(proven_tensor_stride_values={**strides, ("x", 0): 24584})


def test_batch_loop_declines_loop_carried_address_and_oversized_domain() -> None:
    # A loop-carried integer written in the batch loop body (``j = j + 1``)
    # must not reuse its pre-loop value across iterations; a batch trip count
    # whose CTA * trips product exceeds _MAX_BLOCKS must also decline.
    x = torch.empty(8, 192, 58, dtype=torch.bfloat16).transpose(1, 2)
    out = torch.empty(8, 58, 192, dtype=torch.bfloat16)
    config = {
        "block_sizes": [4, 32, 64],
        "num_threads": [1, 16, 8],
        "cute_vector_widths": [1, 1, 8],
        "cute_staged_load": True,
    }
    captured: list[tuple[list[ast.stmt], dict[str, Any]]] = []
    original = staged_loads.stage_cta_loads

    def capture(body: list[ast.stmt], **kwargs: Any) -> bool:
        captured.append(([deep_clone(s) for s in body], kwargs))
        return original(body, **kwargs)

    with patch.object(staged_loads, "stage_cta_loads", capture):
        _code(copy3d, (x, out), config)
    body, kwargs = captured[0]
    assert original([deep_clone(s) for s in body], **kwargs)

    # Loop-carried variable j read in address then incremented in loop body.
    carried = [deep_clone(s) for s in body]
    carried.insert(0, ast.parse("j = 0").body[0])
    for stmt in carried:
        if isinstance(stmt, ast.For):
            # Replace indices_0 with j inside the loop body and update j.
            class _UseJ(ast.NodeTransformer):
                def visit_Name(self, node: ast.Name) -> ast.AST:
                    if node.id == "indices_0":
                        return ast.Name(id="j", ctx=node.ctx)
                    return node

            stmt.body = [
                cast("ast.stmt", _UseJ().visit(s))
                for s in stmt.body
                if not (
                    isinstance(s, ast.Assign)
                    and len(s.targets) == 1
                    and isinstance(s.targets[0], ast.Name)
                    and s.targets[0].id == "indices_0"
                )
            ]
            stmt.body.append(ast.parse("j = j + 1").body[0])
    assert not original(carried, **kwargs)

    # A dead-branch load of a staged tensor never executes during the proof
    # and must decline cleanly rather than raising KeyError in _emit.
    assert not _stages("if False:\n    dead = (x.iterator + 0).load()")

    # Grid * loop_trips > _MAX_BLOCKS declines before allocating _LoopGrid.
    assert not original(
        [deep_clone(s) for s in body], **{**kwargs, "block_grid_dims": (1 << 21, 1, 1)}
    )

    # Alias of a pre-loop symbol whose name is rebound inside the loop (both
    # to a new block-dependent expression and to a constant) or reused as the
    # loop target itself must decline cleanly without KeyError or misbinding.
    def _replace_indices_0(stmts: list[ast.stmt], target_name: str) -> list[ast.stmt]:
        class _Repl(ast.NodeTransformer):
            def visit_Name(self, node: ast.Name) -> ast.AST:
                if node.id == "indices_0":
                    return ast.Name(id=target_name, ctx=node.ctx)
                return node

        return [
            cast("ast.stmt", _Repl().visit(s))
            for s in stmts
            if not (
                isinstance(s, ast.Assign)
                and len(s.targets) == 1
                and isinstance(s.targets[0], ast.Name)
                and s.targets[0].id == "indices_0"
            )
        ]

    for rhs in ("cutlass.Int32(cute.arch.block_idx()[0]) + lane_0", "0"):
        aliased = [deep_clone(s) for s in body]
        aliased.insert(0, ast.parse("saved_j = j").body[0])
        aliased.insert(
            0, ast.parse("j = cutlass.Int32(cute.arch.block_idx()[0])").body[0]
        )
        for stmt in aliased:
            if isinstance(stmt, ast.For):
                stmt.body = [
                    ast.parse(f"j = {rhs}").body[0],
                    *_replace_indices_0(stmt.body, "saved_j"),
                ]
        assert not original(aliased, **kwargs)

    # Loop target itself reuses an earlier CTA-uniform symbol name (``for j in
    # range(4):`` after ``j = block_idx()[0]; saved_j = j``).
    shadowed = [deep_clone(s) for s in body]
    shadowed.insert(0, ast.parse("saved_j = j").body[0])
    shadowed.insert(0, ast.parse("j = cutlass.Int32(cute.arch.block_idx()[0])").body[0])
    for stmt in shadowed:
        if isinstance(stmt, ast.For):
            stmt.target = ast.Name(id="j", ctx=ast.Store())
            stmt.body = _replace_indices_0(stmt.body, "saved_j")
    assert not original(shadowed, **kwargs)


def test_staged_load_seed_caps_extent_and_handles_4d_channel_shuffle() -> None:
    # 3D C=58: want_rows caps the load tile at 32 (<= 58) instead of 64.
    x3 = torch.empty(8, 192, 58, dtype=torch.bfloat16).transpose(1, 2)
    out3 = torch.empty(8, 58, 192, dtype=torch.bfloat16)
    bound3 = _bound(copy3d, (x3, out3))
    staged3 = [
        dict(s.config)
        for s in bound3.config_spec.compiler_seed_configs
        if s.config.get("cute_staged_load")
        and not s.config.get("cute_matrix_transpose")
    ]
    assert len(staged3) == 1
    assert staged3[0]["block_sizes"][1] == 32
    assert staged3[0]["cute_vector_widths"] == [1, 1, 8]

    # 4D [8, 196, 58, 2]: store contiguous on dim 1 (196 -> 8B packet=4),
    # load contiguous on (dim 2, dim 3) = (58, 2) = 116 (8B aligned),
    # outer_block pairs dim 2 with dim 3 and sets store-innermost loop_orders.
    x4 = torch.empty(8, 196, 58, 2, dtype=torch.bfloat16)
    out4 = torch.empty_strided(
        (8, 196, 58, 2), (22736, 1, 196, 11368), dtype=torch.bfloat16
    )
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound4 = _bound(copy4d, (x4, out4))
        staged4 = [
            dict(s.config)
            for s in bound4.config_spec.compiler_seed_configs
            if s.config.get("cute_staged_load")
            and not s.config.get("cute_matrix_transpose")
        ]
        assert len(staged4) == 1
        assert staged4[0]["block_sizes"][1:] == [32, 32, 2]
        assert staged4[0]["cute_vector_widths"] == [1, 4, 1, 1]
        assert staged4[0]["loop_orders"] == [[0, 2, 3, 1]]
        code4 = bound4.to_code(
            bound4.config_spec.normalized_config(helion.Config.from_dict(staged4[0]))
        )
    assert "_cute_load_v8b_if(" in code4
    assert "_cute_store_u16_vec(" in code4
    # Batched fill issues multiple global loads before the first SMEM store.
    first_store = code4.index("cute.arch.store(_cta_image")
    assert code4[:first_store].count("_cute_load_v8b_if(") >= 2

    # 3D 4B-aligned store (58 bf16) paired with 16B-aligned load (784 fp32):
    # _staged_load_seed targets a full 128B store row ([..., 32, 64], vw=2)
    # and staged_loads proves the CTA-constant full-row mask (indices_2 < 58).
    x5 = torch.empty_strided((16, 784, 58), (45472, 1, 784), dtype=torch.float32)
    out5 = torch.empty((16, 784, 58), dtype=torch.bfloat16)
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound5 = _bound(copy3d, (x5, out5))
        staged5 = [
            dict(s.config)
            for s in bound5.config_spec.compiler_seed_configs
            if s.config.get("cute_staged_load")
            and not s.config.get("cute_matrix_transpose")
        ]
        assert len(staged5) == 1
        assert staged5[0]["block_sizes"] == [1, 32, 64]
        assert staged5[0]["num_threads"][1:] == [8, 32]
        assert staged5[0]["cute_vector_widths"] == [1, 1, 2]
        code5 = bound5.to_code(
            bound5.config_spec.normalized_config(helion.Config.from_dict(staged5[0]))
        )
    assert "_cute_load_v16b_if(" in code5
    assert "_cute_store_u16_vec(" in code5

    # On a large 16B-store grid where raise_grid_block_minimums lifts the batch
    # floor above 1, 16B seeds keep the search floor (unlike 4B seeds).
    x6 = torch.empty(128, 784, 64, dtype=torch.bfloat16).transpose(1, 2)
    out6 = torch.empty(128, 64, 784, dtype=torch.bfloat16)
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound6 = _bound(copy3d, (x6, out6))
        floor0 = bound6.config_spec.block_sizes[0]._fragment(bound6.config_spec).low
        staged6 = [
            dict(s.config)
            for s in bound6.config_spec.compiler_seed_configs
            if s.config.get("cute_staged_load")
        ]
        assert floor0 > 1 and len(staged6) == 3
        assert staged6[0]["block_sizes"][0] == floor0
        # The staged tiles get a single batch plane without changing the
        # search floor or the older seed.
        assert all(s["cute_matrix_transpose"] for s in staged6[1:])
        assert all(s["block_sizes"][0] == 1 for s in staged6[1:])
        assert "_cta_matrix" in _code(copy3d, (x6, out6), staged6[1])


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _dual_layout_add(
    a: torch.Tensor, b: torch.Tensor, out_nchw: torch.Tensor, out_nhwc: torch.Tensor
) -> None:
    for tile_z, tile_y, tile_x in hl.tile(out_nchw.size()):
        val = (
            a[tile_z, tile_y, tile_x].to(torch.float32)
            + b[tile_z, tile_y, tile_x].to(torch.float32)
        ).to(out_nchw.dtype)
        out_nchw[tile_z, tile_y, tile_x] = val
        out_nhwc[tile_z, tile_y, tile_x] = val


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _flat_shuffle_two_outputs(
    a: torch.Tensor, b_nhwc: torch.Tensor, out: torch.Tensor
) -> None:
    n, c, hw = a.size()
    for tile_z, tile_y, tile_x in hl.tile([n, c, hw]):
        v0 = a[tile_z, tile_y, tile_x]
        v1 = b_nhwc[tile_z, tile_y, tile_x]
        base = (
            tile_x.index
            + hw * (tile_y.index.reshape([tile_y, 1]) // 2)
            + (hw * c) * (tile_y.index.reshape([tile_y, 1]) % 2)
            + (2 * hw * c) * tile_z.index.reshape([tile_z, 1, 1])
        )
        out[base] = v0
        out[(hw * (c // 2)) + base] = v1


def test_transposed_store_stages_alongside_staged_loads_and_before_pdl() -> None:
    """In a dual-layout kernel writing one NCHW and one NHWC output,
    ``cute_staged_load`` stages both the NHWC loads and the transposed NHWC
    store into shared memory, flushes the store with coalesced packets before
    any trailing PDL release, and leaves zero scalar global stores."""
    a = torch.empty(16, 784, 40, dtype=torch.bfloat16).transpose(1, 2)
    b = torch.empty(16, 784, 40, dtype=torch.bfloat16).transpose(1, 2)
    out_nchw = torch.empty(16, 40, 784, dtype=torch.bfloat16)
    out_nhwc = torch.empty(16, 784, 40, dtype=torch.bfloat16).transpose(1, 2)
    config = {
        "block_sizes": [1, 32, 64],
        "num_threads": [1, 16, 8],
        "cute_vector_widths": [1, 1, 8],
        "cute_staged_load": True,
        "cute_pdl": True,
    }
    code = _code(_dual_layout_add, (a, b, out_nchw, out_nhwc), config)
    assert "_cta_image = cute.arch.alloc_smem(" in code
    assert "_cta_store = cute.arch.alloc_smem(" in code
    assert "_cute_store_u16_vec(" in code
    assert "cute.arch.store(out_nhwc.iterator" in code
    assert not re.search(r"out_nhwc\.iterator.*?\.store\(", code)


@functools.cache
def _captured_dual_layout_stage() -> tuple[tuple[ast.stmt, ...], dict[str, Any]]:
    """As ``_captured_stage``, for ``_dual_layout_add``: a body whose
    transposed stores of ``out_nhwc`` the pass stages beside the loads of
    ``a`` and ``b``."""
    a = torch.empty(16, 784, 40, dtype=torch.bfloat16).transpose(1, 2)
    b = torch.empty(16, 784, 40, dtype=torch.bfloat16).transpose(1, 2)
    out_nchw = torch.empty(16, 40, 784, dtype=torch.bfloat16)
    out_nhwc = torch.empty(16, 784, 40, dtype=torch.bfloat16).transpose(1, 2)
    config = {
        "block_sizes": [1, 32, 64],
        "num_threads": [1, 16, 8],
        "cute_vector_widths": [1, 1, 8],
        "cute_staged_load": True,
    }
    return _capture_stage(_dual_layout_add, (a, b, out_nchw, out_nhwc), config)


@pytest.mark.parametrize(
    ("extra", "image", "store"),
    [
        ((), True, True),
        # A packet of ``a``, which is proven apart from every output: the
        # fold reads a register value, and the load is one more read of
        # ``a`` (as a packet, so only the loads of ``b`` still stage).
        ((_PACKET.format("packet", "a"), _HALF_FOLD.format("packet")), True, True),
        # A packet of ``other``: the load is counted, and ``other`` may
        # overlap ``out_nhwc``, whose stores stay direct.
        ((_PACKET.format("packet", "other"), _HALF_FOLD.format("packet")), True, False),
        # ``other`` itself, an unbound name, and the parameter ``other``
        # read ahead of a statement that binds its name to a packet: none
        # is a loaded packet, and the helper may read memory.
        ((_HALF_FOLD.format("other"),), False, False),
        ((_HALF_FOLD.format("packet"),), False, False),
        ((_HALF_FOLD.format("other"), _PACKET.format("other", "a")), False, False),
        # Names bound from that parameter while it still holds the caller's
        # tensor, and a lambda's parameter named like a packet of the body.
        (
            ("p = other", _HALF_FOLD.format("p"), _PACKET.format("other", "a")),
            False,
            False,
        ),
        (
            (
                "box = [other]",
                "p = box[0]",
                _HALF_FOLD.format("p"),
                _PACKET.format("other", "a"),
            ),
            False,
            False,
        ),
        (
            (
                _PACKET.format("packet", "a"),
                f"m = max([other], key=lambda packet: {_HALF_FOLD_CALL})",
            ),
            False,
            False,
        ),
    ],
    ids=[
        "control",
        "packet",
        "packet-of-a-tensor-that-may-overlap",
        "tensor",
        "unbound-name",
        "parameter-bound-later",
        "alias-of-a-parameter-bound-later",
        "element-of-a-holder-of-that-parameter",
        "lambda-parameter-named-like-a-packet",
    ],
)
def test_a_half_fold_reads_a_loaded_packet_or_ends_the_staging(
    extra: tuple[str, ...], image: bool, store: bool
) -> None:
    """``_cute_half_packet_extremum_f32`` reads its first argument lane by
    lane: a register value for a loaded packet, which is what the fold gives
    it, and memory for a tensor.  The proof stages the stores of ``out_nhwc``
    only where every tensor the kernel reads is proven apart from it, and it
    counts the loads it knows: a tensor read through the helper alone would
    be no read, and the stores would stage across it.  ``other`` is a
    tensor that nothing proves apart from ``out_nhwc``."""
    body, kwargs = _captured_dual_layout_stage()
    names = itertools.count()
    statements = [deep_clone(statement) for statement in body]
    statements += [ast.parse(text).body[0] for text in extra]
    arguments = {
        **kwargs,
        "tensors": {
            **kwargs["tensors"],
            "other": torch.empty(64, dtype=torch.bfloat16),
        },
        "parameters": {*kwargs["parameters"], "other"},
        "base_aligned": lambda tensor: True,
        "new_var": lambda name: f"{name}_{next(names)}",
    }
    staged = staged_loads.stage_cta_loads(statements, **arguments)
    code = ast.unparse(ast.Module(body=statements, type_ignores=[]))
    assert staged is (image or store)
    assert ("_cta_image_" in code) is image
    assert ("_cta_store_" in code) is store


def test_flat_row_shifted_disjoint_stores_vectorize_and_stage_transposed_load() -> None:
    """Two disjoint 1-D flat-row shifted stores into one output beside a
    transposed NHWC input prove disjoint in ``address_maps`` (zero inner-loop
    barriers), vectorize both stores into ``_cute_store_u16_vec``, open
    ``cute_staged_load`` + its compiler seed, stage the NHWC input, and
    relabel threads for coalesced stores."""
    a = torch.empty(128, 58, 784, dtype=torch.bfloat16)
    b_nhwc = torch.empty(128, 784, 58, dtype=torch.bfloat16).transpose(1, 2)
    out = torch.empty(128 * 116 * 784, dtype=torch.bfloat16)
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = _bound(_flat_shuffle_two_outputs, (a, b_nhwc, out))
        assert bound.config_spec.cute_transposed_load_sites
        staged = [
            s
            for s in bound.config_spec.compiler_seed_configs
            if s.config.get("cute_staged_load")
        ]
        assert len(staged) == 1
        code = bound.to_code(bound.config_spec.normalized_config(staged[0]))
    assert "_cta_image = cute.arch.alloc_smem(" in code
    assert "_cta_thread_" in code
    assert code.count("_cute_store_u16_vec(") == 2
    assert not re.search(r"out\.iterator.*?\.store\(", code)
    # Verify via AST that zero ``sync_threads()`` barriers sit inside the
    # inner tile loops (``lane_1``, ``lane_2``); only the 2 outer ``lane_0``
    # batch-loop SMEM fill/trailing barriers remain.
    mod = ast.parse(code)
    kfn = next(
        node
        for node in mod.body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    )
    inner_barriers = sum(
        1
        for node in ast.walk(kfn)
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and node.target.id in ("lane_1", "lane_2")
        for sub in ast.walk(node)
        if isinstance(sub, ast.Call)
        and ast.unparse(sub.func) == "cute.arch.sync_threads"
    )
    total_barriers = sum(
        1
        for node in ast.walk(kfn)
        if isinstance(node, ast.Call)
        and ast.unparse(node.func) == "cute.arch.sync_threads"
    )
    assert inner_barriers == 0
    assert total_barriers == 2


def test_flat_row_shifted_partial_packet_store_stays_scalar() -> None:
    """A 1-D shifted or flat-row store whose destination length is not a
    multiple of V is rejected by tile-unroll flat-row vectorization so the
    partial trailing packet keeps scalar stores instead of dropping writes."""

    @helion.kernel(backend="cute", static_shapes=True)
    def _shifted_store(x: torch.Tensor, out: torch.Tensor) -> None:
        (n,) = x.size()
        for t in hl.tile(n):
            out[t.index + 8] = x[t]

    x = torch.empty(128, dtype=torch.float32)
    out = torch.empty(133, dtype=torch.float32)
    code = _code(
        _shifted_store,
        (x, out),
        {"block_sizes": [128], "num_threads": [32], "cute_vector_widths": [4]},
    )
    assert "_tile_store_vals_" not in code
    assert "out.iterator" in code and ".store(" in code

    # Multi-dim flat-row shifted store with partial destination length (261 % 4 != 0)
    # bypasses affine_vector_io and directly exercises ``for_store=True`` rejection.
    @helion.kernel(backend="cute", static_shapes=True)
    def _flat_row_partial(x2: torch.Tensor, out2: torch.Tensor) -> None:
        r, c = x2.size()
        for ty, tx in hl.tile([r, c]):
            out2[ty.index.reshape([ty, 1]) * c + tx.index + 8] = x2[ty, tx]

    x2 = torch.empty(2, 128, dtype=torch.float32)
    out2 = torch.empty(261, dtype=torch.float32)
    code2 = _code(
        _flat_row_partial,
        (x2, out2),
        {
            "block_sizes": [1, 128],
            "num_threads": [1, 32],
            "cute_vector_widths": [1, 4],
        },
    )
    assert "_tile_store_vals_" not in code2
    assert "out2.iterator" in code2 and ".store(" in code2


def test_batch_loop_store_staging_and_late_load_barrier() -> None:
    """Batch-loop store staging emits 2 barriers when every staged load
    precedes the store flush, keeps a 3rd trailing barrier when a staged load
    follows the last staged store, and 8-byte seeds plant pure batch tiles at
    ``min_size`` below the search floor."""
    a = torch.empty(16, 784, 40, dtype=torch.bfloat16).transpose(1, 2)
    b = torch.empty(16, 784, 40, dtype=torch.bfloat16).transpose(1, 2)
    out_nchw = torch.empty(16, 40, 784, dtype=torch.bfloat16)
    out_nhwc = torch.empty(16, 784, 40, dtype=torch.bfloat16).transpose(1, 2)
    # Batch loop (block_sizes[0] = 2) with both staged loads and staged store:
    # loads and store share the same loop site so 2 barriers suffice.
    batch_cfg = {
        "block_sizes": [2, 32, 64],
        "num_threads": [1, 16, 8],
        "cute_vector_widths": [1, 1, 8],
        "cute_staged_load": True,
    }
    code = _code(_dual_layout_add, (a, b, out_nchw, out_nhwc), batch_cfg)
    assert "_cta_image = cute.arch.alloc_smem(" in code
    assert "_cta_store = cute.arch.alloc_smem(" in code
    assert code.count("cute.arch.sync_threads()") == 2

    # Construct a batch-loop body where a staged load (of ``b``) sits in a
    # second top-level statement AFTER the last staged store (of ``out_nhwc``):
    # ``stage_cta_loads`` must keep a 3rd trailing barrier protecting ``_cta_image``.
    seen: dict[str, Any] = {}
    original = staged_loads.stage_cta_loads

    def capture(body: list[ast.stmt], **kwargs: Any) -> bool:
        seen["body"] = [deep_clone(s) for s in body]
        seen["kwargs"] = kwargs
        return original(body, **kwargs)

    @helion.kernel(backend="cute", static_shapes=True)
    def _two_separate_nests(
        x_nhwc: torch.Tensor,
        y_nhwc: torch.Tensor,
        out_nhwc_a: torch.Tensor,
        out_nchw_b: torch.Tensor,
    ) -> None:
        n, c, hw = x_nhwc.size()
        for tile_z, tile_y, tile_x in hl.tile([n, c, hw]):
            out_nhwc_a[tile_z, tile_y, tile_x] = x_nhwc[tile_z, tile_y, tile_x]
            out_nchw_b[tile_z, tile_y, tile_x] = y_nhwc[tile_z, tile_y, tile_x]

    with patch.object(staged_loads, "stage_cta_loads", capture):
        _code(_two_separate_nests, (a, b, out_nhwc, out_nchw), batch_cfg)
    stmts = [deep_clone(s) for s in seen["body"]]
    # Split the single inner loop inside the batch loop into two top-level
    # loops: loop 1 writes ``out_nhwc_a`` (reads ``x_nhwc``), loop 2 reads
    # ``y_nhwc`` (a staged load AFTER the last staged store!) and writes ``out_nchw_b``.
    batch_loop = next(s for s in stmts if isinstance(s, ast.For))
    inner_idx = next(i for i, s in enumerate(batch_loop.body) if isinstance(s, ast.For))
    loop_first = deep_clone(batch_loop.body[inner_idx])
    loop_second = deep_clone(batch_loop.body[inner_idx])
    assert isinstance(loop_first, ast.For) and isinstance(loop_second, ast.For)
    # Remove y_nhwc/out_nchw_b stmts from loop_first, and x_nhwc/out_nhwc_a from loop_second.

    def _filter_loop(node: ast.AST, drop_tokens: tuple[str, ...]) -> None:
        for child in ast.walk(node):
            body_list = getattr(child, "body", None)
            if isinstance(body_list, list):
                body_list[:] = [
                    s
                    for s in body_list
                    if isinstance(s, ast.For)
                    or not any(tok in ast.unparse(s) for tok in drop_tokens)
                ]

    _filter_loop(loop_first, ("y_nhwc", "out_nchw_b", "_tile_store_vals_"))
    _filter_loop(loop_second, ("x_nhwc", "out_nhwc_a"))
    batch_loop.body[inner_idx : inner_idx + 1] = [loop_first, loop_second]
    names = itertools.count()
    late_kwargs = {**seen["kwargs"], "new_var": lambda n: f"{n}_{next(names)}"}
    assert staged_loads.stage_cta_loads(stmts, **late_kwargs)
    late_src = ast.unparse(ast.Module(body=stmts, type_ignores=[]))
    assert "_cta_image_" in late_src and "alloc_smem(" in late_src
    assert "_cta_store_" in late_src
    assert late_src.count("cute.arch.sync_threads()") == 3

    # 8-byte staged-load seed (196 % 4 == 0, 196 % 8 == 4 -> 8B bf16 packets)
    # plants pure batch tile at natural min (1) strictly below the search floor.
    a8 = torch.empty(512, 196, 48, dtype=torch.bfloat16).transpose(1, 2)
    b8 = torch.empty(512, 48, 196, dtype=torch.bfloat16)
    o8_nchw = torch.empty(512, 48, 196, dtype=torch.bfloat16)
    o8_nhwc = torch.empty(512, 196, 48, dtype=torch.bfloat16).transpose(1, 2)
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        b_seed = _bound(_dual_layout_add, (a8, b8, o8_nchw, o8_nhwc))
        floor0 = b_seed.config_spec.block_sizes[0]._fragment(b_seed.config_spec).low
        staged8 = [
            s
            for s in b_seed.config_spec.compiler_seed_configs
            if s.config.get("cute_staged_load")
        ]
    assert floor0 > 1
    assert any(s.config["block_sizes"][0] == 1 for s in staged8)


def test_address_maps_python_mod_and_floor_div_decomposition() -> None:
    """``AddressMaps`` proves disjointness through ``_cute_python_mod``,
    divisible-coefficient ``//``/``%`` extraction, and ``_floor_divide_bound``,
    while keeping overlap conservative when remainders can collide."""
    defs = ast.parse(
        "tx = cutlass.Int32(cute.arch.thread_idx()[0])\n"
        "ty = cutlass.Int32(cute.arch.thread_idx()[1])\n"
        "base = tx + 784 * (ty // 2) + 45472 * _cute_python_mod(ty, 2)\n"
        "shifted = 22736 + base\n"
        "div_pull = (32 * tx + ty) // 2\n"
        "mod_pull = _cute_python_mod(32 * tx + ty, 2)\n"
        "overlap_a = _cute_python_mod(ty, 4)\n"
        "overlap_b = _cute_python_mod(ty + 1, 4)\n"
    ).body
    leaf = ast.parse("pass").body[0]
    amaps = AddressMaps(
        axis_sizes={0: 8, 1: 16},
        loop_counts={},
        leaves=[leaf],
        definitions=defs,
        renames={},
        loaded=(),
        constants={},
    )
    e_base = ast.parse("base", mode="eval").body
    e_shifted = ast.parse("shifted", mode="eval").body
    e_div = ast.parse("div_pull", mode="eval").body
    e_mod = ast.parse("mod_pull", mode="eval").body
    e_a = ast.parse("overlap_a", mode="eval").body
    e_b = ast.parse("overlap_b", mode="eval").body
    t_base = amaps.translate(e_base, leaf)
    t_shifted = amaps.translate(e_shifted, leaf)
    assert t_base is not None and t_shifted is not None
    ranges = amaps.pair_ranges({}, {})
    # Disjoint across all threads: ``same_thread`` returns both thread symbols.
    forced = amaps.same_thread([t_base], [t_shifted], ranges=ranges)
    assert {thread_symbol(0), thread_symbol(1)} <= forced

    # Divisible-coefficient extraction pulls ``32 * tx`` out of ``// 2`` and ``% 2``.
    t_div = amaps.translate(e_div, leaf)
    t_mod = amaps.translate(e_mod, leaf)
    assert t_div is not None and t_mod is not None
    assert thread_symbol(0) in t_div.free_symbols
    assert thread_symbol(0) not in t_mod.free_symbols

    # Overlapping ``_cute_python_mod(ty, 4)`` vs ``_cute_python_mod(ty + 1, 4)``
    # must NOT force ``ty`` equal across threads (so a barrier stays).
    t_a = amaps.translate(e_a, leaf)
    t_b = amaps.translate(e_b, leaf)
    assert t_a is not None and t_b is not None
    forced_overlap = amaps.same_thread([t_a], [t_b], ranges=ranges)
    assert thread_symbol(1) not in forced_overlap

    # Modular floor-divide recombination: ``(t % 128) // 32`` + ``t % 32`` +
    # ``t // 128`` uniquely determines ``t`` (as in MXFP8 scale-factor swizzle).
    swiz_defs = ast.parse(
        "t = cutlass.Int32(cute.arch.thread_idx()[0])\n"
        "swiz = 1024 * (t // 128) + 4 * (_cute_python_mod(t, 128) // 32) + 16 * _cute_python_mod(t, 32)\n"
    ).body
    leaf_swiz = ast.parse("pass").body[0]
    amaps_swiz = AddressMaps(
        axis_sizes={0: 256},
        loop_counts={},
        leaves=[leaf_swiz],
        definitions=swiz_defs,
        renames={},
        loaded=(),
        constants={},
    )
    e_swiz = ast.parse("swiz", mode="eval").body
    t_swiz = amaps_swiz.translate(e_swiz, leaf_swiz)
    assert t_swiz is not None
    assert thread_symbol(0) in amaps_swiz.same_thread(
        [t_swiz], [t_swiz], ranges=amaps_swiz.pair_ranges({}, {})
    )

    # Non-linear non-negative mask ``(ty - tx + 1) * (ty - tx + 1) < 1`` has
    # negative terms in its expansion, so ``ty`` must NOT be tightened to ``< 1``
    # and ``x[ty]`` vs ``x[ty + 1]`` must keep its cross-thread overlap.
    sq_defs = ast.parse(
        "tx = cutlass.Int32(cute.arch.thread_idx()[0])\n"
        "ty = cutlass.Int32(cute.arch.thread_idx()[1])\n"
        "m = (ty - tx + 1) * (ty - tx + 1) < 1\n"
    ).body
    leaf_sq = ast.parse("pass").body[0]
    amaps_sq = AddressMaps(
        axis_sizes={0: 32, 1: 32},
        loop_counts={},
        leaves=[leaf_sq],
        definitions=sq_defs,
        renames={},
        loaded=(),
        constants={},
    )
    sq_bounds = amaps_sq.bounds(leaf_sq, around=("m",))
    assert thread_symbol(1) not in sq_bounds
    e_ty = ast.parse("ty", mode="eval").body
    e_ty1 = ast.parse("ty + 1", mode="eval").body
    t_ty = amaps_sq.translate(e_ty, leaf_sq)
    t_ty1 = amaps_sq.translate(e_ty1, leaf_sq)
    assert t_ty is not None and t_ty1 is not None
    sq_ranges = amaps_sq.pair_ranges(sq_bounds, sq_bounds)
    assert sq_ranges[thread_symbol(1)] == 32
    assert thread_symbol(1) not in amaps_sq.same_thread(
        [t_ty], [t_ty1], ranges=sq_ranges
    )


def test_store_staging_requires_at_least_8_byte_flush_packets() -> None:
    """Transposed scalar stores stage through shared memory only when the flush
    width is at least 8 bytes: an 8-byte-aligned channels-last bf16 output
    (``C=44``, 4 x bf16) stages, while narrower 4-byte (``C=58``, 2 x bf16) or
    scalar (``C=49``) outputs decline store staging so they avoid the extra
    barrier and SMEM round-trip."""

    @helion.kernel(backend="cute", static_shapes=True)
    def dual_copy(
        x: torch.Tensor,
        out_nchw: torch.Tensor,
        out_nhwc: torch.Tensor,
    ) -> None:
        n, c, hw = x.size()
        for z, y, w in hl.tile([n, c, hw]):
            val = x[z, y, w]
            out_nchw[z, y, w] = val
            out_nhwc[z, y, w] = val

    with cpu_render_target(reduction_smem_budget_bytes=232448):
        for channels, expect_staged in ((44, True), (58, False), (49, False)):
            x = torch.empty(4, 64, channels, dtype=torch.bfloat16).transpose(1, 2)
            out_nchw = torch.empty(4, channels, 64, dtype=torch.bfloat16)
            out_nhwc = torch.empty(4, 64, channels, dtype=torch.bfloat16).transpose(
                1, 2
            )
            bound = cpu_bind(dual_copy, (x, out_nchw, out_nhwc))
            cfg = helion.Config.from_dict(
                {
                    "block_sizes": [1, 32, 32],
                    "num_threads": [1, 16, 4],
                    "cute_vector_widths": [1, 1, 8],
                    "cute_staged_load": True,
                }
            )
            code = bound.to_code(bound.config_spec.normalized_config(cfg))
            assert "_cta_image = cute.arch.alloc_smem(" in code
            if expect_staged:
                assert "_cta_store = cute.arch.alloc_smem(" in code
                assert code.count("cute.arch.sync_threads()") == 2
            else:
                assert "_cta_store = " not in code
                assert code.count("cute.arch.sync_threads()") == 1


def test_match_axis_bound_scaled_symbolic_and_cta_constant() -> None:
    """``_match_axis_bound`` matches ``m * axis - offset < 0`` (``m >= 2``) as
    ``axis < ceil(offset / m)`` for both symbolic and CTA-constant axes so
    sibling strided vector sub-lanes agree on the same canonical bound, and
    declines masks whose implied bound varies across threads."""
    pid_sym = _Symbol(
        name="pid_x",
        definition=ast.parse("cute.arch.block_idx()[0]", mode="eval").body,
        inputs={},
        position=0,
    )
    grid = _Grid({"pid_x": pid_sym}, {}, (4, 1, 1))
    axis_sym = _Affine(
        const=np.arange(8, dtype=np.int64),
        symbols=(("pid_x", 8),),
    )
    # 2 * axis + 1 < 58  <=>  2 * axis - 57 < 0  <=>  axis < ceil(57 / 2) = 29.
    diff_sym = _Affine(
        const=2 * np.arange(8, dtype=np.int64) - 57,
        symbols=(("pid_x", 16),),
    )
    assert _match_axis_bound(diff_sym, axis_sym, (8,), grid) == 29

    # 3 * axis < 58  <=>  3 * axis - 58 < 0  <=>  axis < ceil(58 / 3) = 20.
    diff_sym3 = _Affine(
        const=3 * np.arange(8, dtype=np.int64) - 58,
        symbols=(("pid_x", 24),),
    )
    assert _match_axis_bound(diff_sym3, axis_sym, (8,), grid) == 20

    # Non-constant implied limit across threads must be declined.
    bad_diff = _Affine(
        const=2 * np.arange(8, dtype=np.int64)
        - np.array([55, 57, 57, 57, 57, 57, 57, 57], dtype=np.int64),
        symbols=(("pid_x", 16),),
    )
    assert _match_axis_bound(bad_diff, axis_sym, (8,), grid) is None

    # CTA-constant (single-CTA) even and odd vector sub-lanes for 2*col + 1 < 58
    # must both resolve to canonical bound 29 (not 30 vs 29).
    single_cta = _Grid({"pid_x": pid_sym}, {}, (1, 1, 1))
    for sublane in (0, 1):
        axis_const = _Affine(
            const=2 * np.arange(16, dtype=np.int64) + sublane,
            symbols=(("pid_x", 32),),
        )
        diff_const = _Affine(
            const=2 * (2 * np.arange(16, dtype=np.int64) + sublane) - 57,
            symbols=(("pid_x", 64),),
        )
        assert _match_axis_bound(diff_const, axis_const, (16,), single_cta) == 29

    # Single-CTA non-linear mask (diff = axis // 2 - 14) must stay declined.
    non_mult_axis = _Affine(const=np.arange(16, dtype=np.int64), symbols=())
    non_mult_diff = _Affine(const=np.arange(16, dtype=np.int64) // 2 - 14, symbols=())
    assert _match_axis_bound(non_mult_diff, non_mult_axis, (16,), single_cta) is None

    # Single-element tile (a_max == a_min) retains exact offset matching.
    one_elem = _Grid({}, {}, (1, 1, 1))
    axis_one = _Affine(const=np.array([5], dtype=np.int64), symbols=())
    diff_one = _Affine(const=np.array([-53], dtype=np.int64), symbols=())
    assert _match_axis_bound(diff_one, axis_one, (1,), one_elem) == 58


def test_staged_load_with_scaled_extra_mask_stages_and_renders() -> None:
    """A transposed load guarded by a scaled extra_mask (``1 + 2*tile_x < 58``)
    stages through shared memory on both multi-CTA and single-CTA tile shapes
    with canonical bound ``< 29``."""

    @helion.kernel(backend="cute", static_shapes=True)
    def scaled_mask_transpose(x: torch.Tensor, out: torch.Tensor) -> None:
        n, h, w = out.size()
        for tile_z, tile_y, tile_x in hl.tile([n, h, w]):
            mask = (1 + 2 * tile_x.index) < 58
            val = hl.load(x, [tile_z, tile_y, tile_x], extra_mask=mask)
            out[tile_z, tile_y, tile_x] = val

    with cpu_render_target(reduction_smem_budget_bytes=232448):
        x = torch.empty(4, 58, 64, dtype=torch.bfloat16).transpose(1, 2)
        out = torch.empty(4, 64, 58, dtype=torch.bfloat16)
        bound = cpu_bind(scaled_mask_transpose, (x, out))
        for bs, nt, vw in (
            ([1, 32, 32], [1, 8, 16], [1, 1, 2]),
            ([1, 32, 64], [1, 8, 16], [1, 1, 2]),
        ):
            cfg = helion.Config.from_dict(
                {
                    "block_sizes": bs,
                    "num_threads": nt,
                    "cute_vector_widths": vw,
                    "cute_staged_load": True,
                }
            )
            code = bound.to_code(bound.config_spec.normalized_config(cfg))
            assert "_cta_image = cute.arch.alloc_smem(" in code
            assert "cute.arch.sync_threads()" in code
            assert "< 29" in code
