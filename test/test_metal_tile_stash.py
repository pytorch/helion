"""``metal_tile_stash``: a later tile loop over an earlier one's tiles reads
the earlier loop's loads from registers (``tile_stash``).  The pass on the
loops as codegen writes them, the MSL it renders, the seeds that ask for it
and the search field that exposes it."""

from __future__ import annotations

import ast
import re
import textwrap

import pytest
import torch

import helion
from helion._compiler.metal.tile_stash import MAX_TRIPS
from helion._compiler.metal.tile_stash import element_bytes
from helion._compiler.metal.tile_stash import stash_tile_loads
from helion._testing import import_example
from helion._testing import skipUnlessBackends
from helion._testing.metal import render_msl
from helion._testing.metal import subtract_row_max
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]

#: Two loops over one row's tiles as codegen writes them for
#: ``softmax_two_pass``, shortened: the first reduces the row, the second
#: writes it.  Each negative case below edits one line.
LOOPS = """
indices_0 = offset_0 + tid[1]
mi = float(float('-inf'))
for offset_2 in tl.range(0, 2176, _BLOCK_SIZE_1):
    values_lanes = _metal_lane_array('half', 4)
    part = float(float('-inf'))
    for lane_2 in range(4):
        indices_2 = offset_2 + tid[0] * 4 + lane_2
        mask_1 = indices_2 < 2176
        values = tl.load(x + (indices_0 * 2176 + indices_2 * 1), mask_1, other=0)
        _metal_lane_put(values_lanes, lane_2, values)
        part = c10.metal.max(part, static_cast(float, values))
    mi = c10.metal.max(mi, part)
for offset_2 in tl.range(0, 2176, _BLOCK_SIZE_1):
    for lane_2 in range(4):
        indices_2 = offset_2 + tid[0] * 4 + lane_2
        mask_2 = indices_2 < 2176
        mi_copy = mi
        values_1 = tl.load(x + (indices_0 * 2176 + indices_2 * 1), mask_2, other=0)
        v = static_cast(half, static_cast(float, values_1) - mi_copy)
        tl.store(out + (indices_0 * 2176 + indices_2 * 1), v, mask_2)
"""

TYPES = {"x": ("half", 2), "out": ("half", 2), "y": ("half", 2)}


def _stash(
    src: str,
    *,
    block: int = 128,
    stashable: frozenset[str] = frozenset({"x", "out"}),
    types: dict[str, tuple[str, int]] | None = None,
) -> tuple[str, bool]:
    stmts = ast.parse(textwrap.dedent(src)).body
    out, changed = stash_tile_loads(
        stmts,
        constants={"_BLOCK_SIZE_1": block},
        stashable=stashable,
        element_types=TYPES if types is None else types,
        taken=(),
    )
    return ast.unparse(ast.Module(body=out, type_ignores=[])), changed


def test_second_loop_reads_the_first_loops_registers() -> None:
    code, changed = _stash(LOOPS)
    assert changed
    # 17 trips of 4 lanes, put after the first loop's load at the trip's and
    # lane's index, and read there in place of the second loop's load.
    assert "values_stash = _metal_lane_array('half', 68)" in code
    index = "offset_2 // _BLOCK_SIZE_1 * 4 + lane_2"
    assert f"_metal_lane_put(values_stash, {index}, values)" in code
    assert f"values_1 = _metal_lane_get(values_stash, {index})" in code
    assert code.count("tl.load(") == 1
    assert code.count("unroll='full'") == 2


def test_top_level_load_stashes_one_element_a_trip() -> None:
    src = """
    for offset_2 in tl.range(0, 1024, _BLOCK_SIZE_1):
        indices_2 = offset_2 + tid[0]
        values = tl.load(x + indices_2, None)
        acc = acc + values
    for offset_2 in tl.range(0, 1024, _BLOCK_SIZE_1):
        indices_2 = offset_2 + tid[0]
        values_1 = tl.load(x + indices_2, None)
        tl.store(out + indices_2, values_1 - acc, None)
    """
    code, changed = _stash(src, block=64)
    assert changed
    assert "values_stash = _metal_lane_array('half', 16)" in code
    assert "values_1 = _metal_lane_get(values_stash, offset_2 // _BLOCK_SIZE_1)" in (
        code
    )


def test_loops_inside_an_outer_loop_stash() -> None:
    src = "for offset_0 in tl.range(0, 64, 8):\n" + textwrap.indent(LOOPS, "    ")
    code, changed = _stash(src)
    assert changed
    assert "_metal_lane_get(values_stash" in code


@pytest.mark.parametrize(
    "old,new",
    [
        # The second loop reads another element.
        (
            "values_1 = tl.load(x + (indices_0 * 2176 + indices_2 * 1)",
            "values_1 = tl.load(x + (indices_0 * 2176 + indices_2 * 1 + 1)",
        ),
        # Under another mask, or with another fill.
        ("mask_2 = indices_2 < 2176", "mask_2 = indices_2 < 2048"),
        ("mask_2, other=0)", "mask_2, other=1)"),
        # A row index that changes between the loops.
        (
            "for offset_2 in tl.range(0, 2176, _BLOCK_SIZE_1):\n    for",
            "indices_0 = indices_0 + 1\nfor offset_2 in tl.range(0, 2176, _BLOCK_SIZE_1):\n    for",
        ),
        # The tensor is written between the loops, or in the second loop.
        (
            "for offset_2 in tl.range(0, 2176, _BLOCK_SIZE_1):\n    for",
            "tl.store(x + indices_0, mi, None)\nfor offset_2 in tl.range(0, 2176, _BLOCK_SIZE_1):\n    for",
        ),
        ("tl.store(out + ", "tl.store(x + "),
        # Lane loops of other extents.
        (
            "    for lane_2 in range(4):\n        indices_2 = offset_2 + tid[0] * 4 + lane_2\n        mask_2",
            "    for lane_2 in range(2):\n        indices_2 = offset_2 + tid[0] * 4 + lane_2\n        mask_2",
        ),
        # Loops over other ranges.
        (
            "for offset_2 in tl.range(0, 2176, _BLOCK_SIZE_1):\n    for",
            "for offset_2 in tl.range(128, 2176, _BLOCK_SIZE_1):\n    for",
        ),
        # A load under control flow may not run once per trip.
        (
            "        values = tl.load(x + (indices_0 * 2176 + indices_2 * 1), mask_1, other=0)\n",
            "        if mask_1:\n            values = tl.load(x + (indices_0 * 2176 + indices_2 * 1), mask_1, other=0)\n",
        ),
    ],
)
def test_loads_that_differ_stay(old: str, new: str) -> None:
    assert old in LOOPS
    code, changed = _stash(LOOPS.replace(old, new, 1))
    assert not changed, code


#: A gather: both loops read ``x`` at an index loaded from ``idx``, which
#: the statement between them writes.
GATHER = """
for offset_2 in tl.range(0, 1024, _BLOCK_SIZE_1):
    j = tl.load(idx + (offset_2 + tid[0]), None)
    values = tl.load(x + j, None)
    acc = acc + values
tl.store(idx + tid[0], 0, None)
for offset_2 in tl.range(0, 1024, _BLOCK_SIZE_1):
    j_1 = tl.load(idx + (offset_2 + tid[0]), None)
    values_1 = tl.load(x + j_1, None)
    tl.store(out + (offset_2 + tid[0]), values_1 - acc, None)
"""


def test_loads_spelled_with_memory_stay() -> None:
    """An address or a mask that reads memory may read another value in the
    second loop: a gather's index, a mask from a load, a subscripted
    array."""
    assert not _stash(GATHER, block=64)[1]
    masked = (
        GATHER.replace("tl.store(idx + tid[0], 0, None)\n", "")
        .replace(
            "values = tl.load(x + j, None)",
            "values = tl.load(x + offset_2, j > 0, other=0)",
        )
        .replace(
            "values_1 = tl.load(x + j_1, None)",
            "values_1 = tl.load(x + offset_2, j_1 > 0, other=0)",
        )
    )
    assert not _stash(masked, block=64)[1]
    # A lane array set before both loops and written between them: neither
    # loop assigns its name, but its element differs between them.
    lanes = (
        "lut = _metal_lane_array('int', 1)\n_metal_lane_put(lut, 0, 2176)\n"
        + LOOPS.replace(
            "mask_1 = indices_2 < 2176", "mask_1 = _metal_lane_get(lut, 0) < 2176"
        )
        .replace("mask_2 = indices_2 < 2176", "mask_2 = _metal_lane_get(lut, 0) < 2176")
        .replace(
            "    mi = c10.metal.max(mi, part)\n",
            "    mi = c10.metal.max(mi, part)\n_metal_lane_put(lut, 0, 0)\n",
        )
    )
    assert not _stash(lanes)[1]
    subscripted = LOOPS.replace(
        "mask_1 = indices_2 < 2176", "mask_1 = indices_2 < sizes[0]"
    ).replace("mask_2 = indices_2 < 2176", "mask_2 = indices_2 < sizes[0]")
    assert not _stash(subscripted)[1]


def test_one_stash_live_at_a_time() -> None:
    """Pairs whose loops interleave (``a``, ``b``, ``a``, ``b`` over two
    bounds), or a pair inside a stashed loop: one stash, the first, each
    time; its array would be live beside the other's."""
    a1, a2 = ("for offset_2" + part for part in LOOPS.split("for offset_2")[1:])
    other = LOOPS.replace("2176", "1024").replace("values", "w").replace("x +", "y +")
    b1, b2 = ("for offset_2" + part for part in other.split("for offset_2")[1:])
    head = "indices_0 = offset_0 + tid[1]\n"
    stashable = frozenset({"x", "y", "out"})
    code, changed = _stash(head + a1 + b1 + a2 + b2, stashable=stashable)
    assert changed
    assert "values_stash" in code
    assert "w_stash" not in code
    # The b pair alone stashes.
    assert "w_stash" in _stash(head + b1 + b2, stashable=stashable)[0]
    inner = textwrap.indent((b1 + b2).replace("offset_2", "offset_3"), "    ")
    code, changed = _stash(head + a1 + inner + a2, stashable=stashable)
    assert changed
    assert "values_stash" in code
    assert "w_stash" not in code


def test_name_a_lane_loop_reassigns_stays() -> None:
    """``idx`` steps per lane in the first loop: its value at a lane is not
    the trip's, though both loops spell the load ``x + idx``."""
    src = """
    for offset_2 in tl.range(0, 1024, _BLOCK_SIZE_1):
        idx = offset_2 + tid[0] * 4
        for lane_2 in range(4):
            values = tl.load(x + idx, None)
            idx = idx + 1
            acc = acc + values
    for offset_2 in tl.range(0, 1024, _BLOCK_SIZE_1):
        idx_1 = offset_2 + tid[0] * 4
        for lane_2 in range(4):
            values_1 = tl.load(x + idx_1, None)
            tl.store(out + (idx_1 + lane_2), values_1 - acc, None)
    """
    assert not _stash(src)[1]


def test_spelling_stays_bounded() -> None:
    """A chain that doubles its tree at each statement spells no load past
    the node bound, and the pass ends at once."""
    chain = "    v = v + v\n" * 60
    src = (
        "for offset_2 in tl.range(0, 1024, _BLOCK_SIZE_1):\n    v = offset_2\n"
        + chain
        + "    values = tl.load(x + v, None)\n    acc = acc + values\n"
        "for offset_2 in tl.range(0, 1024, _BLOCK_SIZE_1):\n    v_1 = offset_2\n"
        + chain.replace("v = v + v", "v_1 = v_1 + v_1")
        + "    values_1 = tl.load(x + v_1, None)\n"
        "    tl.store(out + v_1, values_1, None)\n"
    )
    assert not _stash(src)[1]


def test_tensor_another_argument_may_share_stays() -> None:
    assert not _stash(LOOPS, stashable=frozenset({"out"}))[1]


def test_too_many_trips_or_bytes_stay() -> None:
    # 2176 / 64 = 34 trips.
    assert MAX_TRIPS < -(-2176 // 64)
    assert not _stash(LOOPS, block=64)[1]
    # 17 trips of 4 fp16 lanes are 136 bytes, of 4 fp32 lanes 272: over 256.
    # A bfloat array is kept as float: four bytes an element.
    assert _stash(LOOPS)[1]
    assert not _stash(LOOPS, types={**TYPES, "x": ("float", 4)})[1]
    assert element_bytes(torch.bfloat16) == 4
    assert element_bytes(torch.float16) == 2
    bf16 = {**TYPES, "x": ("bfloat", element_bytes(torch.bfloat16))}
    assert not _stash(LOOPS, types=bf16)[1]
    assert _stash(LOOPS, block=256, types=bf16)[1]


def test_unknown_bounds_stay() -> None:
    src = LOOPS.replace(
        "tl.range(0, 2176, _BLOCK_SIZE_1)", "tl.range(0, n, _BLOCK_SIZE_1)"
    )
    assert not _stash(src)[1]


def _softmax_msl(config: helion.Config, cols: int = 2176) -> str:
    kernel = import_example("softmax").softmax_two_pass
    return render_msl(kernel, (torch.randn(64, cols, dtype=torch.float16),), config)


STASHED = helion.Config(
    block_sizes=[4, 128], num_threads=[0, 32], num_warps=4, metal_tile_stash=True
)


def test_softmax_two_pass_reads_its_row_once() -> None:
    msl = _softmax_msl(STASHED)
    assert re.search(r"half values_stash\[68\];", msl)
    assert len(re.findall(r"= x\[", msl)) == 1
    # Both tile loops and the lane loops inside them unrolled whole.
    loops = re.findall(r"#pragma clang loop unroll\(full\)\n\s*for \(int (\w+)", msl)
    assert loops == ["offset_2", "lane_2", "lane_2", "offset_2", "lane_2"]
    reloaded = _softmax_msl(
        helion.Config(block_sizes=[4, 128], num_threads=[0, 32], num_warps=4)
    )
    assert "stash" not in reloaded
    assert "unroll(full)" not in reloaded
    assert len(re.findall(r"= x\[", reloaded)) == 2


def test_softmax_two_pass_masked_tail_stashes() -> None:
    """2000 columns: the last trip's lanes are masked in both loops."""
    msl = _softmax_msl(STASHED, cols=2000)
    assert re.search(r"half values_stash\[64\];", msl)
    assert "values_1_run" not in msl


def test_argument_sharing_the_tensors_memory_reloads() -> None:
    """Written in place (``y`` is ``x``), the second loop's loads stay."""
    # The two loops tile n on blocks of their own, at one size.
    config = helion.Config(
        block_sizes=[1, 128, 128],
        num_threads=[0, 32, 32],
        num_warps=1,
        metal_tile_stash=True,
    )
    x = torch.randn(8, 1024, dtype=torch.float16)
    apart = render_msl(subtract_row_max, (x, torch.empty_like(x)), config)
    assert "_stash[" in apart
    inplace = render_msl(
        subtract_row_max, (x, torch.empty_like(x)), config, run_args=(x, x)
    )
    assert "_stash[" not in inplace


@helion.kernel(backend="metal", static_shapes=True)
def two_slice_dot(x: torch.Tensor) -> torch.Tensor:
    """Two slices of one tensor, each loaded in both passes."""
    _, m, n = x.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            pair = x[0, tile_m, tile_n].float() * x[1, tile_m, tile_n].float()
            acc += torch.sum(pair, dim=1)
        for tile_n in hl.tile(n):
            out[tile_m, tile_n] = (
                x[0, tile_m, tile_n].float() * acc[:, None] - x[1, tile_m, tile_n]
            ).to(out.dtype)
    return out


def test_seeds_and_field() -> None:
    from helion._compiler.metal.row_reduction_heuristic import (
        MetalRowReductionHeuristic,
    )
    from helion._compiler.metal.search_surface import METAL_TILE_STASH

    kernel = import_example("softmax").softmax_two_pass
    bound = kernel.bind((torch.randn(4096, 2176, dtype=torch.float16),))
    assert METAL_TILE_STASH in bound.config_spec._flat_fields()
    with bound.env:
        seeds = MetalRowReductionHeuristic.row_seed_configs(
            bound.env, bound.host_function.device_ir
        )
    # The seed of a row on four SIMD groups gives way to the stash seed: as
    # many seeds as without it, the stash seed last.
    stashed = [s for s in seeds if s.config.get(METAL_TILE_STASH)]
    assert [
        (s.config["block_sizes"], s.config["num_threads"], s.config["num_warps"])
        for s in stashed
    ] == [([4, 128], [0, 32], 4)]
    assert seeds[-1] == stashed[0]
    assert not any(s.config["num_threads"] == [0, 128] for s in seeds)
    # bf16 arrays are kept as float: 2176 columns take 272 bytes a thread,
    # 2048 take 256.
    for cols, seeded in ((2176, False), (2048, True)):
        bf16 = kernel.bind((torch.randn(4096, cols, dtype=torch.bfloat16),))
        with bf16.env:
            assert seeded == any(
                s.config.get(METAL_TILE_STASH)
                for s in MetalRowReductionHeuristic.row_seed_configs(
                    bf16.env, bf16.host_function.device_ir
                )
            )
    # 8192 fp16 columns are 64 trips of 128: too wide to stash.
    wide = kernel.bind((torch.randn(64, 8192, dtype=torch.float16),))
    with wide.env:
        assert not any(
            s.config.get(METAL_TILE_STASH)
            for s in MetalRowReductionHeuristic.row_seed_configs(
                wide.env, wide.host_function.device_ir
            )
        )
    # Nor with its sizes known only at run time.
    dynamic = helion.kernel(kernel.fn, backend="metal", static_shapes=False)
    bound = dynamic.bind((torch.randn(4096, 2176, dtype=torch.float16),))
    assert METAL_TILE_STASH not in bound.config_spec._flat_fields()
    # softmax_bwd's passes both load two tensors: two arrays, 272 bytes a
    # thread at 2176 fp16 columns, 256 at 2048.
    bwd = import_example("softmax").softmax_bwd
    for cols, seeded in ((2176, False), (2048, True)):
        two = torch.randn(4096, cols, dtype=torch.float16)
        pair = bwd.bind((two, two.clone()))
        with pair.env:
            assert seeded == any(
                s.config.get(METAL_TILE_STASH)
                for s in MetalRowReductionHeuristic.row_seed_configs(
                    pair.env, pair.host_function.device_ir
                )
            )
    # two_slice_dot loads one tensor twice in each pass: two arrays.
    for cols, seeded in ((2176, False), (2048, True)):
        sliced = two_slice_dot.bind((torch.randn(2, 4096, cols, dtype=torch.float16),))
        with sliced.env:
            assert seeded == any(
                s.config.get(METAL_TILE_STASH)
                for s in MetalRowReductionHeuristic.row_seed_configs(
                    sliced.env, sliced.host_function.device_ir
                )
            )
    # A kernel without sibling tile loops has no field.
    rms = import_example("rms_norm").rms_norm_fwd
    plain = rms.bind((torch.randn(64, 1024), torch.randn(1024)))
    assert METAL_TILE_STASH not in plain.config_spec._flat_fields()
