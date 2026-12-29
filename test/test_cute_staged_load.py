"""CPU tests: ``cute_staged_load`` reads a CTA's loads of one tensor from a
shared-memory image its threads fill with coalesced packets or padded scalars,
declining wherever the generated kernel is not proved to read a box of rows of
each staged tensor; the autotuner offers the knob on a transposing kernel's
structure."""

from __future__ import annotations

import ast
import functools
import itertools
import re
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import cast
from unittest.mock import patch

import numpy as np
import pytest
import torch

import helion
from helion._compiler.cute import staged_loads
from helion._compiler.cute._ast_pass_utils import deep_clone
from helion._compiler.cute.address_maps import AddressMaps
from helion._compiler.cute.address_maps import thread_symbol
from helion._compiler.cute.autotune.heuristics.cute_nest_storage import (
    addresses_are_traced,
)
from helion._compiler.cute.autotune.heuristics.cute_transposed_store_seeds import (
    CuteTransposedStoreSeedsHeuristic,
)
from helion._compiler.cute.pair_lane_math import _LIBRARY_PAIRS
from helion._compiler.cute.staged_loads import _match_axis_bound
from helion._compiler.cute.staged_loads import _thread_index_subscripted_only
from helion._compiler.cute.staged_stores import _Affine
from helion._compiler.cute.staged_stores import _Grid
from helion._compiler.cute.staged_stores import _Symbol
from helion._hardware import HardwareInfo
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import cpu_bind
from helion.autotuner import LFBOTreeSearch
from helion.autotuner.aot_cache import AOTAutotuneCache
import helion.language as hl

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any

    from helion.runtime.kernel import BoundKernel
    from helion.runtime.kernel import Kernel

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


# A warp along 32 x and two along y, whose threads hold 16 neighbouring y each.
_STRIPS = {
    "block_sizes": [1, 32, 32],
    "num_threads": [1, 2, 32],
    "cute_lane_layouts": ["blocked"] * 3,
    "cute_staged_load": True,
}


@pytest.mark.parametrize(
    "dtype", [torch.bfloat16, torch.int16, torch.float32, torch.int32]
)
def test_a_thread_reads_its_strip_of_the_image_in_packets(dtype: torch.dtype) -> None:
    # The last tile of y and of x is cut: the masks stay on the elements.
    args = _transposed(y=56, x=67, dtype=dtype)
    code = _code(copy3d, args, _STRIPS)
    body = code[code.index("sync_threads()") :]
    # 16 values are two packets of 16 bits, or four of 32.
    assert body.count("cute.arch.load(_cta_image +") == dtype.itemsize
    # Four packets a row for 16 bits, eight for 32: eight rows, or four, of a warp's
    # packets are on different banks.
    assert (" >> 1 & 3) * 8)" in body) is (dtype.itemsize == 2)
    assert (" >> 0 & 7) * 4)" in body) is (dtype.itemsize == 4)
    assert "x.iterator" not in body
    assert "(_cta_image + (" not in body.partition("_cta_strip[")[2]
    # The 16 y of a thread are every second one: no strip, one load an element.
    strided = {**_STRIPS, "cute_lane_layouts": ["blocked", "strided", "blocked"]}
    code = _code(copy3d, args, strided)
    assert "_cta_image" in code
    assert "_cta_strip" not in code


# A warp of 4 threads along x, which store 8 neighbouring values each, by 8 along y.
_TURNED = {
    "block_sizes": [1, 64, 32],
    "num_threads": [1, 16, 4],
    "cute_vector_widths": [1, 1, 8],
    "cute_lane_layouts": ["blocked", "strided", "blocked"],
    "cute_staged_load": True,
}


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.int16])
def test_the_hardware_transposes_the_blocks_that_a_warp_reads(
    dtype: torch.dtype,
) -> None:
    # The last tile of y and of x is cut: the masks stay on the stores.
    args = _transposed(y=120, x=88, dtype=dtype)
    code = _code(copy3d, args, _TURNED)
    body = code[code.index("sync_threads()") :]
    assert body.count("_cute_ldsm_x4_trans_b16(_cta_image +") == 1
    assert "= (_cta_image + (" not in body
    # The eight rows that are read at once are on different banks: ``c * 8 + 2 * t + b``
    # for c < 4 and b < 2, each on another packet of the eight in a row.
    (read,) = re.findall(r"_trans_b16\((.*)\)\)\)", body)
    assert " // 8 % 4 | " in read and " << 2) & 7)" in read
    # 16 values a thread are two blocks.
    wide = {
        "block_sizes": [1, 64, 64],
        "cute_vector_widths": [1, 1, 16],
    }
    code = _code(copy3d, _transposed(y=120, x=96, dtype=dtype), {**_TURNED, **wide})
    assert code.count("_cute_ldsm_x4_trans_b16(_cta_image +") == 2
    assert " // 16 % 4 | " in code


@pytest.mark.parametrize(("rows", "width"), [(56, 8), (60, 4), (58, 2)])
def test_the_hardware_reads_an_image_that_narrower_packets_fill(
    rows: int, width: int
) -> None:
    """Rows of 60 bf16 values take packets of 8 bytes and rows of 58 of 4.  They fill the
    image so that 16 bytes of a row stay together, and a thread gets its 8 values."""
    code = _code(copy3d, _transposed(y=rows, x=96), _TURNED)
    fill, body = code.split("cute.arch.sync_threads()")[:2]
    assert "= (_cta_image + (" not in body
    stores = re.findall(r"arch\.store\(_cta_image \+ \((.*)\), _cta_image_packet", fill)
    loads = re.findall(r"_if\(x\.iterator \+ \((.*)\), .* < \d+, ir\.", fill)
    (read,) = re.findall(r"_trans_b16\(_cta_image \+ \((.*)\)\)\)", body)
    assert len(stores) == len(loads) == 8 // width

    def at(text: str, thread: int, **names: object) -> int:
        names |= {"cutlass": SimpleNamespace(Int32=int), "_cta_image_thread": thread}
        return eval(text, names)

    # The row and the column of ``x`` whose value each element of the image holds, in
    # the first of the tile's four passes along y.
    image: dict[int, tuple[int, int]] = {}
    for thread, (store, load) in itertools.product(
        range(64), zip(stores, loads, strict=True)
    ):
        place, source = at(store, thread), at(load, thread, _cta_image_base=0)
        for value in range(width):
            assert place + value not in image
            image[place + value] = divmod(source + value, rows)
    assert sorted(image) == list(range(32 * 16))
    for warp in range(2):
        lanes = range(32 * warp, 32 * warp + 32)
        # Threads of one packet of x are 4 apart: thread ``t`` has column ``t // 4``.
        places = [
            at(read, thread, indices_1=thread // 4, _cta_image_col=0)
            for thread in lanes
        ]
        # What ``ldsm_x4_trans_b16`` gives lane ``4 * g + c``.
        for g, c in itertools.product(range(8), range(4)):
            got = [
                image[places[8 * block + row] + g]
                for block in range(4)
                for row in (2 * c, 2 * c + 1)
            ]
            thread = lanes[4 * g + c]
            assert got == [(8 * (thread % 4) + i, thread // 4) for i in range(8)]


@pytest.mark.parametrize(
    ("config", "dtype"),
    [
        ({}, torch.float32),
        # 16 packets of x for each y: no four of them make a warp with 8 y.
        ({"block_sizes": [1, 64, 64], "num_threads": [1, 8, 8]}, torch.bfloat16),
        ({"cute_vector_widths": [1, 1, 4]}, torch.bfloat16),
        # Four neighbouring y a thread: the threads of a warp are not at 8 neighbours.
        ({"cute_lane_layouts": ["blocked"] * 3}, torch.bfloat16),
    ],
    ids=["fp32", "eight-packets", "8-byte-packets", "neighbouring-y"],
)
def test_other_warps_read_the_image_value_by_value(
    config: dict[str, object], dtype: torch.dtype
) -> None:
    code = _code(copy3d, _transposed(y=64, x=64, dtype=dtype), {**_TURNED, **config})
    assert "= (_cta_image + (" in code
    assert "_cute_ldsm_x4_trans_b16(" not in code


@pytest.mark.parametrize(
    ("loop", "row", "column", "turned"),
    [
        ("cutlass.range_constexpr(8)", "x_t * 8 + i", "y_t", True),
        # A loop that is not unrolled picks no register.
        ("range(8)", "x_t * 8 + i", "y_t", False),
        # From the last row up.
        ("cutlass.range_constexpr(8)", "x_t * 8 + 7 - i", "y_t", False),
        # Half a block, and a block and a half.
        ("cutlass.range_constexpr(4)", "x_t * 4 + i", "y_t", False),
        ("cutlass.range_constexpr(12)", "x_t * 12 + i", "y_t", False),
        # Columns 4 to 11 are no block, and neither is every other one of 16.
        ("cutlass.range_constexpr(8)", "x_t * 8 + i", "(y_t + 4) % 16", False),
        (
            "cutlass.range_constexpr(8)",
            "x_t * 8 + i",
            "y_t % 8 * 2 + y_t // 8",
            False,
        ),
        # The loop computes the column that the read ahead of it needs.
        ("cutlass.range_constexpr(8)", "x_t * 8 + i", "inner", False),
    ],
)
def test_a_block_is_eight_rows_by_eight_columns(
    loop: str, row: str, column: str, turned: bool
) -> None:
    """Four threads along x and 16 along y, each with the rows of one packet."""
    source = f"""
x_t = cutlass.Int32(cute.arch.thread_idx()[0])
y_t = cutlass.Int32(cute.arch.thread_idx()[1])
packet = []
for i in {loop}:
    inner = y_t
    row = {row}
    value = (x.iterator + row * 64 + ({column})).load()
    packet.append(value.bitcast(cutlass.Uint16))
_cute_store_u16_vec(out.iterator + y_t * 64 + x_t * 8, packet)
"""
    code = _staged_body(source, (4, 16, 1))
    assert ("_cute_ldsm_x4_trans_b16(" in code) is turned
    assert ("value = (_cta_image_" in code) is not turned


def _staged_body(source: str, threads: tuple[int, int, int], planes: int = 1) -> str:
    """``source``, a body that copies bf16 rows 64 elements apart from ``x``
    to ``out``, as ``stage_cta_loads`` leaves it."""
    body = ast.parse(source).body
    names = itertools.count()
    tensors = {
        name: torch.empty(planes * 64, 64, dtype=torch.bfloat16)
        for name in ("x", "out")
    }
    assert staged_loads.stage_cta_loads(
        body,
        tensors=tensors,
        parameters=set(tensors),
        base_aligned=lambda tensor: True,
        addresses_are_traced=True,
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
    )
    return ast.unparse(ast.Module(body=body, type_ignores=[]))


@pytest.mark.parametrize(
    ("nest", "col", "threads", "strip"),
    [
        ("pass", "i", 2, True),
        # i is 1 at every load, and the counter k takes the address on.
        ("for i in range(2):\n        pass", "k", 2, False),
        # Six packets a row: no power of two for the image's XOR.
        ("pass", "i", 3, False),
    ],
    ids=["own-trip", "bound-again", "six-packets"],
)
def test_a_strip_lane_is_the_one_its_loop_variable_picks(
    nest: str, col: str, threads: int, strip: bool
) -> None:
    """32 threads along x copy 16 columns each for every thread along y, which are
    the lanes of two 16-byte packets."""
    source = f"""
x_t = cutlass.Int32(cute.arch.thread_idx()[0])
y_t = cutlass.Int32(cute.arch.thread_idx()[1])
k = 0
for i in range(16):
    {nest}
    col = y_t * 16 + {col}
    value = (x.iterator + x_t * 64 + col).load()
    (out.iterator + col * 64 + x_t).store(value)
    k = k + 1
"""
    code = _staged_body(source, (32, threads, 1))
    assert ("_cta_strip_" in code) is strip
    assert ("value = (_cta_image_" in code) is not strip


def test_a_strip_has_no_packet_beyond_the_image() -> None:
    # Eight of the 16 trips load, one packet of the image's eight columns: the other
    # packet of the last thread would lie behind the allocation.
    code = _staged_body(
        """
x_t = cutlass.Int32(cute.arch.thread_idx()[0])
for i in range(16):
    if i < 8:
        value = (x.iterator + x_t * 64 + i).load()
        (out.iterator + i * 64 + x_t).store(value)
""",
        (32, 1, 1),
    )
    assert "cute.arch.alloc_smem(cutlass.BFloat16, 256," in code
    assert "_cta_strip_" not in code


@pytest.mark.parametrize("stride", [60, 64])
def test_the_hardware_reads_no_block_in_a_trip_without_loads(stride: int) -> None:
    """32 rows of 8 columns, which only the first of two trips loads: the loads are below
    a branch in the packet's loop, or this loop has no trips.  The hardware's read stands
    ahead of the loop, where the second trip would read behind the image."""
    index = f"(8 * x_t + i) * {stride} + col"
    ahead = """
x_t = cutlass.Int32(cute.arch.thread_idx()[0])
y_t = cutlass.Int32(cute.arch.thread_idx()[1])
for j in cutlass.range(2):
    col = y_t + 8 * j
    packet = []"""
    store = "_cute_store_u16_vec(out.iterator + col * 64 + x_t * 8, packet)"
    in_the_loop = f"""{ahead}
    for i in cutlass.range_constexpr(8):
        if j < 1:
            value = (x.iterator + {index}).load()
        else:
            value = cutlass.BFloat16(0)
        packet.append(value.bitcast(cutlass.Uint16))
    {store}
"""
    around_the_loop = f"""{ahead}
    if j < 1:
        for i in cutlass.range_constexpr(8):
            value = (x.iterator + {index}).load()
            packet.append(value.bitcast(cutlass.Uint16))
        {store}
"""
    no_trips = f"""
x_t = cutlass.Int32(cute.arch.thread_idx()[0])
y_t = cutlass.Int32(cute.arch.thread_idx()[1])
packet = []
for j in cutlass.range_constexpr(2):
    col = y_t + 8 * j
    for i in cutlass.range_constexpr(8 * (1 - j)):
        value = (x.iterator + {index}).load()
        packet.append(value.bitcast(cutlass.Uint16))
_cute_store_u16_vec(out.iterator + y_t * 64 + x_t * 8, packet)
"""
    for source, turned in (
        (in_the_loop, False),
        (around_the_loop, True),
        (no_trips, False),
    ):
        code = _staged_body(source, (4, 8, 1))
        assert "cute.arch.alloc_smem(cutlass.BFloat16, 256," in code
        assert ("_cute_ldsm_x4_trans_b16(" in code) is turned


@pytest.mark.parametrize("stride", [60, 64])
def test_a_load_behind_a_packet_leaves_the_image_to_scalar_reads(stride: int) -> None:
    """The image is filled again in each trip over z, and the second load stands directly
    in this loop, which has no trips of its own for a packet."""
    code = _staged_body(
        f"""
x_t = cutlass.Int32(cute.arch.thread_idx()[0])
y_t = cutlass.Int32(cute.arch.thread_idx()[1])
for z in cutlass.range_constexpr(2):
    packet = []
    for i in cutlass.range_constexpr(8):
        value = (x.iterator + z * 4096 + (x_t * 8 + i) * {stride} + y_t).load()
        packet.append(value.bitcast(cutlass.Uint16))
    first = (x.iterator + z * 4096 + x_t * 8 * {stride} + y_t).load()
    _cute_store_u16_vec(out.iterator + z * 4096 + y_t * 64 + x_t * 8, packet)
""",
        (4, 8, 1),
        planes=2,
    )
    assert "value = (_cta_image" in code and "first = (_cta_image" in code
    assert "_cute_ldsm_x4_trans_b16(" not in code


@pytest.mark.parametrize("stride", ["cutlass.Int32(8)", "operator.neg(8)"])
def test_only_a_cast_around_a_stride_leaves_its_value(stride: str) -> None:
    # Eight threads read 32 rows of 8 values, from the first row up or, with a
    # negated stride, from the last one down, which no proof here follows.
    source = f"""
i = cutlass.Int32(cute.arch.thread_idx()[0])
t = cutlass.Int32(cute.arch.thread_idx()[1])
value = (x.iterator + 256 + t * {stride} + i).load()
(out.iterator + i * 64 + t).store(value)
"""
    code = _staged_body(source, (8, 32, 1))
    # (the pass stages the store of the other)
    assert ("value = (_cta_image_" in code) is stride.startswith("cutlass")


@pytest.mark.parametrize(
    ("blocks", "threads"),
    [
        # Half a packet of y a thread.
        ([1, 8, 32], [1, 2, 32]),
        # 64 y a thread, which would hold 32 registers behind the barrier.
        ([1, 64, 32], [1, 1, 32]),
        # Sixteen z a thread, staged a z at a time: the outer loop is not y's.
        ([16, 32, 32], [1, 2, 32]),
    ],
    ids=["half-a-packet", "64-values", "z-loop"],
)
def test_other_tiles_read_the_image_value_by_value(
    blocks: list[int], threads: list[int]
) -> None:
    config = {**_STRIPS, "block_sizes": blocks, "num_threads": threads}
    code = _code(copy3d, _transposed(z=16, y=64, x=64), config)
    assert "_cta_image" in code
    assert "_cta_strip" not in code


def test_a_tile_of_whole_rows_is_an_image_of_rows() -> None:
    # The tile takes y whole, which is one run of memory: still 32 rows of 64, a
    # strip of one for each thread.
    config = {**_STRIPS, "block_sizes": [1, 64, 32], "num_threads": [1, 4, 32]}
    code = _code(copy3d, _transposed(y=64, x=64), config)
    assert "cute.arch.alloc_smem(cutlass.BFloat16, 2048, alignment=16)" in code
    assert code.count("cute.arch.load(_cta_image +") == 2


@pytest.mark.parametrize(
    ("y", "x", "blocks", "threads", "vector", "staged"),
    [
        (64, 110, [1, 64, 64], [1, 8, 32], 2, True),
        # Rows of 32 bytes, which a warp loads whole: 1 KB in one piece.
        (16, 110, [1, 16, 64], [1, 8, 32], 2, False),
        # A loop over 16 z.
        (64, 110, [16, 64, 32], [1, 4, 32], 1, False),
        # A warp reads along y already: 16 of its threads share a cache line.
        (64, 110, [1, 64, 64], [1, 16, 2], 2, False),
    ],
    ids=["one-batch", "rows-of-a-sector", "loop-over-batches", "along-the-rows"],
)
@pytest.mark.parametrize("order", [[0, 1, 2], [0, 2, 1]])
def test_a_cut_tile_of_whole_rows_is_staged_where_that_pays(
    y: int,
    x: int,
    blocks: list[int],
    threads: list[int],
    vector: int,
    staged: bool,
    order: list[int],
) -> None:
    config = {
        "block_sizes": blocks,
        "num_threads": threads,
        "cute_vector_widths": [1, 1, vector],
        "loop_orders": [order],
        "cute_staged_load": True,
    }
    code = _code(copy3d, _transposed(z=64, y=y, x=x), config)
    assert ("_cta_image" in code) is staged


def test_a_row_length_is_tried_once() -> None:
    # A thread runs 512 loads, all with the stride 64: the one row length to try.
    source = """
x_t = cutlass.Int32(cute.arch.thread_idx()[0])
for k in range(8):
    for i in range(64):
        value = (x.iterator + x_t * 64 + i).load()
        (out.iterator + i * 64 + x_t).store(value)
"""
    holds_rows = staged_loads._holds_rows
    with patch.object(staged_loads, "_holds_rows", wraps=holds_rows) as tried:
        assert "_cta_image" in _staged_body(source, (32, 1, 1))
    assert tried.call_count == 1


def test_a_run_whose_mask_never_cuts_it_keeps_its_image() -> None:
    # The mask of the flat loop is ``True``.  A block of it reads 16 values of b.
    x, out = _transposed(z=2, y=64, x=64)
    config = {
        "block_sizes": [2, 32, 32],
        "loop_orders": [[2, 1, 0]],
        "flatten_loops": [True],
        "num_threads": [1, 8, 16],
        "cute_proven_bounds": True,
        "cute_staged_load": True,
    }
    code = _code(scaled_copy3d, (x, torch.empty(64), out), config)
    assert "cute.arch.alloc_smem(cutlass.Float32, 16, alignment=16)" in code


def test_a_tile_of_rows_of_two_values_keeps_its_wide_packets() -> None:
    # 32 w by 2 c for each of 64 h: rows of 64 values, not 2,048 rows of two, which
    # would be filled in packets of 4 bytes.
    x = torch.empty(8, 3136, 32, 2, dtype=torch.bfloat16)
    out = torch.empty(8, 2, 32, 3136, dtype=torch.bfloat16).permute(0, 3, 2, 1)
    config = {
        "block_sizes": [1, 64, 32, 2],
        "num_threads": [1, 8, 16, 1],
        "cute_vector_widths": [1, 8, 1, 1],
        "loop_orders": [[0, 2, 3, 1]],
        "cute_staged_load": True,
    }
    code = _code(copy4d, (x, out), config)
    fills = re.findall(r"load\(x\.iterator .*VectorType\.get\(\[(\d+)\]", code)
    # (4,096 values on 128 threads)
    assert fills == ["8"] * 4


def test_a_tile_of_overlapping_rows_is_one_run() -> None:
    # 32 rows of 64 values, one every 32: 1,056 values, and no box of rows of 32.
    x = torch.empty(4095 * 32 + 64, dtype=torch.bfloat16).unfold(0, 64, 32)
    out = torch.empty(64, 4096, dtype=torch.bfloat16).t()
    config = {"block_sizes": [32, 64], "num_threads": [32, 4], "cute_staged_load": True}
    code = _code(copy2d, (x, out), config)
    assert "cute.arch.alloc_smem(cutlass.BFloat16, 1056, alignment=16)" in code


def test_a_tile_of_rows_of_no_whole_packets_is_one_run() -> None:
    # Rows of 20 bf16, that is 40 bytes: 32 of them are filled as one run in packets of
    # 16 bytes, and as rows it would be 8.
    source = """
x_t = cutlass.Int32(cute.arch.thread_idx()[0])
for i in range(20):
    value = (x.iterator + x_t * 20 + i).load()
    (out.iterator + i * 64 + x_t).store(value)
"""
    code = _staged_body(source, (32, 1, 1))
    assert "cute.arch.alloc_smem(cutlass.BFloat16, 640," in code
    fills = re.findall(r"load\(x\.iterator .*VectorType\.get\(\[(\d+)\]", code)
    assert set(fills) == {"8"}


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add2d(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y, tile_x in hl.tile(out.size()):
        out[tile_y, tile_x] = x[tile_y, tile_x] + y[tile_y, tile_x]


@pytest.mark.parametrize(
    ("lies", "threads", "images"),
    [
        # Rows of y are rows of the output: 8 or 16 threads read from one cache line.
        ("yx", [16, 8], 1),
        ("yx", [2, 16], 1),
        # Both inputs lie across the output.  A warp reads 32, 16 or 8 lines of y.
        ("xx", [4, 32], 2),
        ("xx", [8, 16], 2),
        ("xx", [16, 8], 1),
        # The first input may be the one that lies like the output.
        ("xy", [8, 16], 2),
    ],
)
def test_a_second_input_is_staged_where_two_threads_share_a_line_at_most(
    lies: str, threads: list[int], images: int
) -> None:
    def tensor(across: bool) -> torch.Tensor:
        t = torch.empty(64, 64, dtype=torch.bfloat16)
        return t.t() if across else t

    # "yx": x lies across the output, y like it.
    across = {"yx": (True, False), "xx": (True, True), "xy": (False, True)}[lies]
    config = {"block_sizes": [64, 64], "num_threads": threads, "cute_staged_load": True}
    code = _code(_add2d, (*map(tensor, across), tensor(False)), config)
    assert len(re.findall(r"_cta_image\w* = cute\.arch\.alloc_smem", code)) == images
    assert ("= (y.iterator +" in code) is (images == 1)
    assert "= (x.iterator +" not in code


def test_no_second_image_of_one_row() -> None:
    # Rows of 16 bf16 are 32 bytes, so y's tile stays one row of 1,024 values.  A thread
    # loads two x, 64 bytes apart: two threads of a warp share a line.
    x = torch.empty(4096, 32, dtype=torch.bfloat16)[:, :16].t()
    y = torch.empty(4096, 16, dtype=torch.bfloat16).t()
    out = torch.empty(16, 4096, dtype=torch.bfloat16)
    config = {
        "block_sizes": [16, 64],
        "num_threads": [4, 32],
        "cute_vector_widths": [1, 2],
        "cute_staged_load": True,
    }
    code = _code(_add2d, (x, y, out), config)
    assert "_cta_image = cute.arch.alloc_smem(cutlass.BFloat16, 1024," in code
    assert "= (y.iterator +" in code


def test_two_cut_tiles_share_the_budget() -> None:
    # Images of 64 y by 64 x of fp32 take 16 KB each, and of 128 x 32 KB: of these the
    # budget of 48 KB holds one.
    a, out = _transposed(y=64, x=200, dtype=torch.float32)
    b = torch.empty(2, 200, 64).transpose(1, 2)
    for block, images in ((64, 2), (128, 1)):
        config = {
            "block_sizes": [1, 64, block],
            "num_threads": [1, 8, 16],
            "cute_vector_widths": [1, 1, 4],
            "cute_staged_load": True,
        }
        code = _code(_add3d, (a, b, out), config)
        assert code.count("cute.arch.alloc_smem(") == images


def test_a_cut_tile_read_in_packets_is_staged_beside_staged_stores() -> None:
    # 196 x, no multiple of the block's 32.
    config = {**_STRIPS, "block_sizes": [1, 64, 32], "num_threads": [1, 2, 32]}
    code = _code(copy3d, _transposed(z=64, y=64, x=196), config)
    assert "_cta_store = cute.arch.alloc_smem(" in code
    assert "_cta_image = cute.arch.alloc_smem(" in code
    assert "_cta_strip" in code


def test_a_cut_tile_beside_staged_stores_loads_directly() -> None:
    config = {
        "block_sizes": [1, 32, 64],
        "num_threads": [1, 8, 32],
        "cute_vector_widths": [1, 1, 2],
        "loop_orders": [[0, 2, 1]],
        "cute_staged_load": True,
    }
    args = _transposed(z=64, y=32, x=110, dtype=torch.float32)
    code = _code(copy3d, args, config)
    assert "_cta_store = cute.arch.alloc_smem(" in code
    assert "_cta_image = " not in code


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def _copy_of_a_view(buf: torch.Tensor, pitch: hl.constexpr, y: hl.constexpr) -> Any:
    a = buf.as_strided((3, y, 67), (pitch, 1, 64), 5)
    out = torch.empty(a.shape, dtype=a.dtype, device=a.device)
    for tile_z, tile_y, tile_x in hl.tile(a.shape):
        out[tile_z, tile_y, tile_x] = a[tile_z, tile_y, tile_x]
    return out


@pytest.mark.parametrize(
    ("pitch", "y", "tile"),
    [
        # A tile whose y are cut off, and whose next batch starts inside a row.
        (67 * 64 + 8, 56, 32),
        # One that takes the rows whole.
        (67 * 64, 64, 64),
    ],
    ids=["gap", "whole-rows"],
)
def test_a_view_that_the_wrapper_places_loads_as_before(
    pitch: int, y: int, tile: int
) -> None:
    """``buf`` starts 3 values into its storage and the view 5 into the same one,
    which is 10 bytes, where the trace has 16: a load of 16 bytes would stop the GPU."""
    config = {**_STRIPS, "block_sizes": [1, tile, 32]}
    whole = torch.empty(3 * pitch, dtype=torch.bfloat16)
    x = whole.as_strided((3, y, 67), (pitch, 1, 64))
    out = torch.empty(3, y, 67, dtype=torch.bfloat16)
    assert "_cta_image" in _code(copy3d, (x, out), config)
    buf = torch.empty(3 * pitch + 8, dtype=torch.bfloat16)[3:]
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(_copy_of_a_view, (buf, pitch, y))
        spec = bound.config_spec
        assert not any(
            "blocked" in seed.config.get("cute_lane_layouts", ())
            and seed.config.get("cute_staged_load")
            for seed in spec.compiler_seed_configs
        )
        code = bound.to_code(spec.normalized_config(helion.Config.from_dict(config)))
    assert "_cta_image" not in code


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def _add_a_view(a: torch.Tensor, buf: torch.Tensor) -> torch.Tensor:
    b = buf.as_strided((2, 64, 33), (2112, 1, 64), 5)
    out = torch.empty(2, 64, 33, dtype=a.dtype, device=a.device)
    for z, y, x in hl.tile(out.shape):
        out[z, y, x] = a[z, y, x] + b[z, y, x]
    return out


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def _copy_a_moved_input(a: torch.Tensor) -> torch.Tensor:
    a.as_strided_(a.shape, a.stride(), a.storage_offset() // 4)
    out = torch.empty(a.shape, dtype=a.dtype, device=a.device)
    for z, y, x in hl.tile(out.shape):
        out[z, y, x] = a[z, y, x]
    return out


def _staged_seeds(bound: BoundKernel[Any]) -> list[helion.Config]:
    seeds = bound.config_spec.compiler_seed_configs
    return [seed for seed in seeds if seed.config.get("cute_staged_load")]


def _rendered(bound: BoundKernel[Any], config: dict[str, object]) -> str:
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        return bound.to_code(
            bound.config_spec.normalized_config(helion.Config.from_dict(config))
        )


def test_no_tile_of_an_input_that_a_launch_may_have_elsewhere() -> None:
    # a starts at byte 16, and the wrapper moves it to byte 4.  The trace has it at
    # byte 0 before and after.  Main loads this tile, whose x are cut off, directly.
    a = torch.empty(2 * 33 * 32 + 4, dtype=torch.int32)[4:]
    a = a.view(2, 33, 32).transpose(1, 2)
    moved = _bound(_copy_a_moved_input, (a,))
    assert not _staged_seeds(moved)
    assert "_cta_image" not in _rendered(moved, _STRIPS)
    copied = _bound(copy3d, (a, torch.empty(2, 32, 33, dtype=torch.int32)))
    assert "_cta_image" in _rendered(copied, _STRIPS)
    # An unversioned AOT bundle launches the code for inputs at any address.
    copied.config_spec.unversioned_aot_owner = True
    held = _rendered(copied, _STRIPS)
    assert "_cta_image" not in held
    # So does a stage of that kernel, a binding of its own that is rendered
    # while the kernel's environment waits: its code is part of the kernel's.
    stage = _bound(copy3d, (a, torch.empty(2, 32, 33, dtype=torch.int32)))
    assert not stage.config_spec.unversioned_aot_code
    with copied.env, copied.env.suspend():
        assert _rendered(stage, _STRIPS) == held
        # Nor is a seed of the stage planted on the addresses of the trace.
        with stage.env, stage.host_function:
            assert not addresses_are_traced(stage.env, stage.host_function.device_ir)
    with stage.env, stage.host_function:
        assert addresses_are_traced(stage.env, stage.host_function.device_ir)


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def _copy_both_ways(
    a: torch.Tensor, buf: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty(a.shape, dtype=a.dtype, device=a.device)
    same = buf.as_strided(a.shape, (3752, 1, 56), 5)
    for z, y, x in hl.tile(a.shape):
        value = a[z, y, x]
        out[z, y, x] = value
        same[z, y, x] = value
    return out, same


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _copy_into_both(a: torch.Tensor, out: torch.Tensor, same: torch.Tensor) -> None:
    for z, y, x in hl.tile(a.shape):
        value = a[z, y, x]
        out[z, y, x] = value
        same[z, y, x] = value


def test_no_image_of_an_input_beside_a_view_that_the_wrapper_places() -> None:
    # The next batch of a starts inside a row, which main loads directly.  An image of
    # a would order the threads by the stores alone, and same would then be flushed in
    # packets: from byte 10 on, where the trace has byte 16.
    a = torch.empty(3 * 4296, dtype=torch.bfloat16)
    a = a.as_strided((3, 56, 67), (4296, 1, 64))
    buf = torch.empty(3 * 3752 + 8, dtype=torch.bfloat16)
    config = {"block_sizes": [1, 32, 8], "num_threads": [1, 8, 8]}
    config = {**config, "cute_staged_load": True}
    code = _code(_copy_both_ways, (a, buf[3:]), config)
    assert "_cta_image" not in code
    assert "_cta_store" not in code
    # An argument is where the trace has it.
    same = buf.as_strided(a.shape, (3752, 1, 56), 8)
    out = torch.empty(a.shape, dtype=a.dtype)
    code = _code(_copy_into_both, (a, out, same), config)
    assert "_cta_image" in code
    assert "_cta_store" in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _maximum_past_a_tile(a: torch.Tensor, out: torch.Tensor) -> None:
    for z, y, x in hl.tile(out.shape):
        value = a[z, y, x].to(torch.float32)
        out[z, y, x] = torch.maximum(value, value - z.begin)


@pytest.mark.parametrize("kernel", [copy3d, _maximum_past_a_tile])
def test_no_seed_of_a_tile_for_an_aot_bundle(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, kernel: Kernel[Any]
) -> None:
    # Half a row of a, which main stages in a bundle too where a config asks for it.
    a = torch.empty(2, 33, 64, dtype=torch.int32).transpose(1, 2)
    dtype = torch.int32 if kernel is copy3d else torch.float32
    args = (a, torch.empty(2, 64, 33, dtype=dtype))
    bound = _bound(kernel, args)
    assert _staged_seeds(bound)
    fields = bound.config_spec.structural_fingerprint()
    # A cache that takes the binding after its seeds were ranked has them ranked again.
    monkeypatch.setenv("HELION_AOT_DATA_DIR", str(tmp_path / "aot"))
    hardware = HardwareInfo("cuda", "NVIDIA B200", "13.0", "sm100")
    with patch("helion.autotuner.aot_cache.get_hardware_info", return_value=hardware):
        AOTAutotuneCache(LFBOTreeSearch(bound, args))
    assert bound.config_spec.unversioned_aot_owner
    assert bound.config_spec.structural_fingerprint() == fields
    # The kernel's own cache is known when they are ranked.
    monkeypatch.setattr(kernel.settings, "autotune_cache", "AOTAutotuneCache")
    bundled = _bound(kernel, args)
    late, early = bound.config_spec, bundled.config_spec
    assert early.unversioned_aot_bundle
    assert early.structural_fingerprint() == fields
    assert not _staged_seeds(bundled)
    groups = early.compiler_coverage_groups
    witnesses = [witness for group in groups for witness in group.witnesses]
    assert not any(w.carrier.config.get("cute_staged_load") for w in witnesses)
    # Main's one seed of the second kernel, which the tiles replace.
    assert bool(early.autotuner_lead_seeds) is (kernel is not copy3d)
    assert late.compiler_seed_configs == early.compiler_seed_configs
    assert late.autotuner_lead_seeds == early.autotuner_lead_seeds
    assert late.compiler_coverage_groups == groups


def test_no_tile_beside_a_view_that_the_wrapper_places() -> None:
    # b starts 5 values into the storage, at byte 20, and the trace has it at byte 32.
    # The pass would fill an image of it as well, in packets of 16 bytes.
    a = torch.empty(2, 33, 64, dtype=torch.int32).transpose(1, 2)
    buf = torch.empty(2 * 2112 + 8, dtype=torch.int32)
    seeds = _bound(_add_a_view, (a, buf[3:])).config_spec.compiler_seed_configs
    assert not any(seed.config.get("cute_staged_load") for seed in seeds)
    b = torch.empty(2, 33, 64, dtype=torch.int32).transpose(1, 2)
    out = torch.empty(2, 64, 33, dtype=torch.int32)
    seeds = _bound(_add3d, (a, b, out)).config_spec.compiler_seed_configs
    assert any(seed.config.get("cute_staged_load") for seed in seeds)


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def _copy_into_a_view(a: torch.Tensor, buf: torch.Tensor) -> torch.Tensor:
    out = buf.as_strided((2, 64, 64), (4096, 64, 1), 5)
    for z, y, x in hl.tile(out.shape):
        out[z, y, x] = a[z, y, x]
    return out


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def _copy_into_a_view_of_a_clone(a: torch.Tensor, buf: torch.Tensor) -> torch.Tensor:
    out = buf.clone().as_strided((2, 64, 64), (4096, 64, 1), buf.storage_offset())
    for z, y, x in hl.tile(out.shape):
        out[z, y, x] = a[z, y, x]
    return out


@pytest.mark.parametrize("kernel", [_copy_into_a_view, _copy_into_a_view_of_a_clone])
@pytest.mark.parametrize("mode", [torch.no_grad, torch.inference_mode])
def test_no_tile_into_a_view_that_the_wrapper_places(kernel: Any, mode: Any) -> None:
    # As above, for the output: the pass would flush an image of the stores to it.  A
    # view that is made in inference mode does not say that it is one.
    with mode():
        a = torch.empty(2, 64, 64, dtype=torch.int32).transpose(1, 2)
        buf = torch.empty(2 * 4096 + 8, dtype=torch.int32)
        seeds = _bound(kernel, (a, buf[3:])).config_spec.compiler_seed_configs
        assert not any(seed.config.get("cute_staged_load") for seed in seeds)
        out = torch.empty(2, 64, 64, dtype=torch.int32)
        seeds = _bound(copy3d, (a, out)).config_spec.compiler_seed_configs
        assert any(seed.config.get("cute_staged_load") for seed in seeds)


def test_a_cut_tile_is_staged_where_the_next_batch_starts_inside_a_row() -> None:
    # z starts every 67 rows of 64 and 8 values: z's stride is no multiple of x's.
    pitch = 67 * 64 + 8
    x = torch.empty(3 * pitch, dtype=torch.bfloat16).as_strided(
        (3, 56, 67), (pitch, 1, 64)
    )
    out = torch.empty(3, 56, 67, dtype=torch.bfloat16)
    code = _code(copy3d, (x, out), _STRIPS)
    assert code.count("cute.arch.load(_cta_image +") == 2
    assert "_cute_load_v16b_if(x.iterator +" in code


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


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_as_fp32(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    for tile_z, tile_y, tile_x in hl.tile(out.size()):
        total = x[tile_z, tile_y, tile_x].float() + y[tile_z, tile_y, tile_x].float()
        out[tile_z, tile_y, tile_x] = total.to(out.dtype)


def test_the_images_of_a_kernel_are_read_alike(monkeypatch: pytest.MonkeyPatch) -> None:
    """The hardware reads all images of a kernel or none, and none where threads store
    single values.  Else each image stays, and the code is that without its read."""
    bf16, fp32 = torch.bfloat16, torch.float32
    config = {**_TURNED, "block_sizes": [1, 64, 32], "num_threads": [1, 8, 4]}
    wide = {**config, "block_sizes": [1, 64, 64], "cute_vector_widths": [1, 1, 16]}
    cases = [
        ((bf16, bf16, bf16), config, 2, 2),
        # The values of fp32 are too long for the read.  It takes another order of the
        # threads than the one as written, and the images of a kernel share one.
        ((bf16, fp32, bf16), config, 2, 0),
        ((fp32, bf16, bf16), config, 2, 0),
        # 16 fp32 are no packet: they are stored one by one, into an image as well.
        ((bf16, bf16, fp32), wide, 3, 0),
    ]
    codes = []
    for (x_dtype, y_dtype, dtype), config, images, reads in cases:
        x, _ = _transposed(y=128, x=64, dtype=x_dtype)
        y, _ = _transposed(y=128, x=64, dtype=y_dtype)
        args = (x, y, torch.empty(2, 128, 64, dtype=dtype))
        code = _code(_add_as_fp32, args, config)
        assert code.count("alloc_smem(") == images
        assert code.count("_cute_ldsm_x4_trans_b16(_cta_image") == reads
        codes.append((args, config, code))
    monkeypatch.setattr(staged_loads, "_turned_reads", lambda *args: None)
    for args, config, code in codes[1:]:
        assert _code(_add_as_fp32, args, config) == code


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
        # (behind it the tiles of a cache line)
        assert dict(staged[0].config) == {
            "block_sizes": [1, 64, 64],
            "num_threads": [1, 16, 8],
            "cute_vector_widths": [1, 1, 8],
            "cute_staged_load": True,
        }
        code = bound.to_code(bound.config_spec.normalized_config(staged[0]))
    assert "_cta_image" in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _flat_from(a: torch.Tensor, start: hl.constexpr, out: torch.Tensor) -> None:
    n, h, w = a.shape
    for z, y, x in hl.tile([n, h, w]):
        rows = z.index.reshape([z, 1, 1]) * (h * w) + y.index.reshape([y, 1]) * w
        out[rows + x.index + start] = a[z, y, x]


@pytest.mark.parametrize(("start", "packet"), [(16, 16), (8, 8), (1, 1)])
def test_a_flat_output_gets_the_packets_that_its_rows_start_on(
    start: int, packet: int
) -> None:
    a = torch.empty(128, 784, 64, dtype=torch.bfloat16).transpose(1, 2)
    out = torch.empty(a.numel() + start, dtype=torch.bfloat16)
    spec = _bound(_flat_from, (a, start, out)).config_spec
    seeds = [
        seed.config
        for seed in spec.compiler_seed_configs
        if seed.config.get("cute_staged_load")
        and "loop_orders" not in seed.config
        and "blocked" in seed.config.get("cute_lane_layouts", ())
    ]
    assert [seed["cute_vector_widths"][-1] for seed in seeds] == [packet] * 3


@pytest.mark.parametrize(
    ("dtype", "y", "x", "tiles", "rendered"),
    [
        # Rows of whole packets: 32-byte stores.  The y of a thread are as far apart as
        # there are threads along y.
        (
            torch.bfloat16,
            256,
            192,
            [([64, 32], [32, 2]), ([64, 32], [64, 2]), ([16, 64], [16, 4])],
            0,
        ),
        (
            torch.float32,
            256,
            192,
            [([32, 32], [16, 4]), ([32, 32], [32, 4]), ([8, 64], [8, 8])],
            2,
        ),
        # An odd row takes none: single values, a warp along x.
        (
            torch.bfloat16,
            256,
            517,
            [([64, 32], [2, 32]), ([64, 32], [4, 32]), ([16, 64], [1, 64])],
            1,
        ),
        (
            torch.int32,
            256,
            517,
            [([32, 32], [2, 32]), ([32, 32], [4, 32]), ([8, 64], [1, 64])],
            2,
        ),
        # Fewer than a warp of threads in every tile.
        (torch.bfloat16, 2, 8, [], None),
        # Never more y than lie between two x of the source, 13 here.  Its image is
        # filled value by value and has no packets to read.
        (
            torch.bfloat16,
            13,
            517,
            [([8, 32], [2, 32]), ([8, 32], [4, 32]), ([8, 64], [1, 64])],
            0,
        ),
    ],
    ids=["bf16", "fp32", "odd-bf16", "odd-int32", "few", "short"],
)
def test_the_tiles_of_a_layout_change_follow_from_the_item_size(
    dtype: torch.dtype,
    y: int,
    x: int,
    tiles: list[tuple[list[int], list[int]]],
    rendered: int | None,
) -> None:
    bound = _bound(copy3d, _transposed(2048, y, x, dtype))
    spec = bound.config_spec
    seeds = [
        seed.config
        for seed in spec.compiler_seed_configs
        if seed.config.get("cute_staged_load")
        and "blocked" in seed.config.get("cute_lane_layouts", ())
    ]
    assert [(seed["block_sizes"], seed["num_threads"]) for seed in seeds] == [
        ([1, *blocks], [1, *threads]) for blocks, threads in tiles
    ]
    if rendered is None:
        return
    seed = seeds[rendered]
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        code = bound.to_code(
            spec.normalized_config(helion.Config.from_dict(dict(seed)))
        )
    assert "_cta_image" in code
    # The threads that store single values read their strip in packets.
    single = seed["cute_vector_widths"][-1] == 1
    assert (seed["cute_lane_layouts"][1] == "blocked") is single
    assert ("_cta_strip" in code) is (single and y % 8 == 0)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add3d(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for z, y, x in hl.tile(out.size()):
        out[z, y, x] = a[z, y, x] + b[z, y, x]


@pytest.mark.parametrize("overlap", [False, True])
def test_no_tile_runs_the_y_of_a_store_that_another_load_reads(overlap: bool) -> None:
    # A thread has 16 y in a row.  With ``b = buf[:, :-1]`` and ``out = buf[:, 1:]``
    # each would add up what the one before has stored.
    a = torch.empty(2, 31, 33, dtype=torch.int32)[:, :, :32].transpose(1, 2)
    buf = torch.empty(2, 33, 31, dtype=torch.int32)
    b = buf[:, :-1] if overlap else torch.empty(2, 32, 31, dtype=torch.int32)
    seeds = _bound(_add3d, (a, b, buf[:, 1:])).config_spec.compiler_seed_configs
    staged = [seed for seed in seeds if seed.config.get("cute_staged_load")]
    assert bool(staged) is not overlap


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


def test_a_store_ahead_of_the_loop_that_fills_the_image_stays() -> None:
    """The image of ``x`` holds one trip of the loop at a time. The stores in front
    of the loop are in none of its trips, and cannot go through an image that each
    trip writes back."""
    source = """
r = cutlass.Int32(cute.arch.thread_idx()[0])
c = cutlass.Int32(cute.arch.thread_idx()[1])
(out.iterator + r * 32 + c).store(cutlass.BFloat16(0))
for i in range(2):
    value = (x.iterator + i * 512 + r * 32 + c).load()
"""
    code = _staged_body(source, (8, 4, 1))
    assert "value = (_cta_image_" in code
    assert "(out.iterator + r * 32 + c).store(cutlass.BFloat16(0))" in code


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
        *((f"p, p_b = {helper}{lanes}",) for helper in _LIBRARY_PAIRS.values()),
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
        if s.config.get("cute_staged_load") and "cute_lane_layouts" not in s.config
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
            if s.config.get("cute_staged_load") and "cute_lane_layouts" not in s.config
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
            if s.config.get("cute_staged_load") and "cute_lane_layouts" not in s.config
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
            if s.config.get("cute_staged_load") and "cute_lane_layouts" not in s.config
        ]
        assert floor0 > 1 and len(staged6) == 1
        assert staged6[0]["block_sizes"][0] == floor0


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
            if s.config.get("cute_staged_load") and "cute_lane_layouts" not in s.config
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
