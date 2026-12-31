"""A rolled max and the exp-sum that subtracts it fold into one loop
(``online_softmax``), rendered on CPU without a Metal device."""

from __future__ import annotations

import ast
import functools
import textwrap
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.metal.online_softmax import defer_online_softmax
from helion._compiler.metal.online_softmax import fuse_online_softmax
from helion._testing import import_example
from helion._testing import skipUnlessBackends
from helion._testing.metal import render_msl
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]

#: A rolled reduction, chunks of 256, whose config asks for the fold.
ROLLED = helion.Config(
    block_sizes=[1], num_warps=8, reduction_loops=[256], reduction_fusion=True
)


@helion.kernel(backend="metal", static_shapes=True)
def scaled_logsumexp(x: torch.Tensor) -> torch.Tensor:
    """exp((x - max) / 2): the term does not rescale by exp(old - new)."""
    n, v = x.shape
    out = torch.empty([n], dtype=torch.float32, device=x.device)
    for tile_n in hl.tile(n):
        row = x[tile_n, :]
        m = torch.amax(row, dim=-1, keepdim=True)
        s = torch.sum(torch.exp((row - m) * 0.5), dim=-1, keepdim=True)
        out[tile_n] = (m + torch.log(s)).squeeze(-1)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def other_rows_logsumexp(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """The max of x, the exp-sum of y: the max does not bound y's terms."""
    n, v = x.shape
    out = torch.empty([n], dtype=torch.float32, device=x.device)
    for tile_n in hl.tile(n):
        m = torch.amax(x[tile_n, :], dim=-1, keepdim=True)
        s = torch.sum(torch.exp(y[tile_n, :] - m), dim=-1, keepdim=True)
        out[tile_n] = (m + torch.log(s)).squeeze(-1)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def logsumexp_plus_draw(x: torch.Tensor, seed: torch.Tensor) -> torch.Tensor:
    """logsumexp plus a uniform draw counted from the row's max: the draw sits
    between the max and the exp-sum, which still fold."""
    n, v = x.shape
    out = torch.empty([n], dtype=torch.float32, device=x.device)
    for tile_n in hl.tile(n):
        row = x[tile_n, :]
        m = torch.amax(row, dim=-1, keepdim=True)
        draw = hl.rand([], seed=seed[()], offsets=m.to(torch.int64))
        s = torch.sum(torch.exp(row - m), dim=-1, keepdim=True)
        out[tile_n] = (m + torch.log(s) + draw).squeeze(-1)
    return out


def _reduction_loops(msl: str) -> int:
    return msl.count("for (int roffset_1 ")


@functools.cache
def _cross_entropy_msl(v: int, config: helion.Config) -> str:
    """cross_entropy's MSL over 16 rows of ``v``, rendered once per module."""
    kernel = import_example("cross_entropy").cross_entropy
    return render_msl(kernel, (torch.randn(16, v), torch.randint(v, (16,))), config)


@pytest.mark.parametrize(
    "shape,config",
    [
        # V a multiple of the chunk, and not (the masked tail).
        ((16, 4096), ROLLED),
        ((16, 5000), ROLLED),
        # A persistent grid walks the rows in a loop of its own.
        (
            (16, 4096),
            helion.Config(
                block_sizes=[1],
                num_warps=8,
                reduction_loops=[256],
                reduction_fusion=True,
                pid_type="persistent_blocked",
            ),
        ),
    ],
)
def test_cross_entropy_reads_row_once(shape, config):
    msl = _cross_entropy_msl(shape[1], config)
    assert _reduction_loops(msl) == 1
    # The rescale of the running sum, and of each thread's sum to the
    # group's max before the sum across threads.
    assert msl.count("== (-INFINITY))") == 2
    assert msl.index("group_max(") < msl.index("group_sum(")


@pytest.mark.parametrize(
    "v,lanes",
    [
        # 16 and 20 trips of 256 (the last one masked): four per trip.
        (4096, 4),
        (5000, 4),
        # 6 trips: two; 3 trips: one.
        (1536, 2),
        (768, 1),
    ],
)
def test_folded_loop_takes_trips_in_lanes(v, lanes):
    msl = _cross_entropy_msl(v, ROLLED)
    step = "_REDUCTION_BLOCK_1" if lanes == 1 else f"(_REDUCTION_BLOCK_1 * {lanes})"
    assert f"roffset_1 += {step})" in msl
    assert msl.count("metal::fast::exp(") == lanes + 2


def test_cross_entropy_without_fusion_keeps_two_loops():
    config = helion.Config(**{**ROLLED.config, "reduction_fusion": False})
    assert _reduction_loops(_cross_entropy_msl(4096, config)) == 2


@pytest.mark.parametrize(
    "v,dtype,loops",
    [
        # Rows past 64 KiB fold without the config asking: 32768 fp32 is
        # 128 KiB; 16400 fp32 is just past it, with a masked last trip.
        (32768, torch.float32, 1),
        (16400, torch.float32, 1),
        # At 64 KiB the two loops stay: 16384 fp32, 32768 bf16.
        (16384, torch.float32, 2),
        (32768, torch.bfloat16, 2),
    ],
)
def test_long_rows_fold_without_fusion(v, dtype, loops):
    config = helion.Config(**{**ROLLED.config, "reduction_fusion": False})
    kernel = import_example("cross_entropy").cross_entropy
    msl = render_msl(
        kernel, (torch.randn(4, v).to(dtype), torch.randint(v, (4,))), config
    )
    assert _reduction_loops(msl) == loops


def test_a_draw_between_the_loops_keeps_the_fold():
    config = helion.Config(**{**ROLLED.config, "reduction_fusion": False})
    args = (torch.randn(16, 32768), torch.tensor(7))
    msl = render_msl(logsumexp_plus_draw, args, config)
    assert "helion_philox_uniform(" in msl
    assert _reduction_loops(msl) == 1


def test_dynamic_rows_need_fusion():
    """A row whose length is a run-time value folds only when asked."""
    kernel = import_example("cross_entropy").cross_entropy
    args = (torch.randn(4, 32768), torch.randint(32768, (4,)))
    config = helion.Config(**{**ROLLED.config, "reduction_fusion": False})
    with patch.object(kernel.settings, "static_shapes", False):
        kernel.reset()
        try:
            # A capture lacks the native plan's guard on the by-value
            # stop. Both loops must handle a full-width row length.
            loop = "for (long roffset_1 = 0; roffset_1 < "
            assert render_msl(kernel, args, config).count(loop) == 2
            assert render_msl(kernel, args, ROLLED).count(loop) == 1
        finally:
            kernel.reset()


def test_softmax_folds_max_and_sum():
    """torch.softmax's max and sum fold; its third loop writes the output."""
    kernel = import_example("softmax").softmax
    msl = render_msl(kernel, (torch.randn(16, 4096),), ROLLED)
    assert _reduction_loops(msl) == 2


@pytest.mark.parametrize(
    "kernel,args",
    [
        (scaled_logsumexp, (torch.randn(16, 4096),)),
        (other_rows_logsumexp, (torch.randn(16, 4096), torch.randn(16, 4096))),
    ],
)
def test_other_terms_keep_two_loops(kernel, args):
    assert _reduction_loops(render_msl(kernel, args, ROLLED)) == 2


#: The two loops as codegen writes them; each case below edits one line.
PAIR = """
m_acc = float(float('-inf'))
for roffset in tl.range(0, 64, BLOCK):
    rindex = roffset + tid[0]
    row = tl.load(x + (base + rindex), mask, other=0)
    masked = row if mask else static_cast(float, float('-inf'))
    m_acc = c10.metal.max(m_acc, static_cast(float, masked))
m = static_cast(float, helion_red.group_max(site, scratch, static_cast(float, m_acc)))
s_acc = float(0)
for roffset in tl.range(0, 64, BLOCK):
    rindex = roffset + tid[0]
    m_copy = m
    row_1 = tl.load(x + (base + rindex), mask, other=0)
    e = metal.fast.exp(row_1 - m_copy)
    term = e if mask else static_cast(float, 0)
    s_acc = s_acc + static_cast(float, term)
s = static_cast(float, helion_red.group_sum(site, scratch_1, static_cast(float, s_acc)))
out = m + metal.precise.log(s)
"""


def _fused(src: str, constants: dict[str, int] | None = None) -> int:
    """The reduction loops left after the rewrite."""
    return len(_loops(src, constants))


def _loops(src: str, constants: dict[str, int] | None = None) -> list[ast.For]:
    body = fuse_online_softmax(
        ast.parse(textwrap.dedent(src)).body, ["x", "base"], constants or {}
    )
    return [s for s in ast.walk(ast.Module(body, [])) if isinstance(s, ast.For)]


@pytest.mark.parametrize(
    "src,lanes",
    [
        # 64 / 16: four trips, one trip of four lanes.
        (PAIR, 4),
        # A name the first body carries from one trip to the next, or one
        # read after the loops: one lane.
        (PAIR.replace("    masked = row if", "    k = k + 1\n    masked = row if"), 1),
        (PAIR + "after = row\n", 1),
    ],
)
def test_pair_lanes(src, lanes):
    (loop,) = _loops(src, {"BLOCK": 16})
    assert ast.unparse(loop.iter) == (
        "tl.range(0, 64, BLOCK)" if lanes == 1 else f"tl.range(0, 64, BLOCK * {lanes})"
    )


def test_pair_folds():
    assert _fused(PAIR) == 1


@pytest.mark.parametrize("requested", [False, True])
def test_lane_loops_kept(requested):
    """A tile's passes over its lanes (``for lane in range(lanes)``) are not
    rolled loops: they stay as codegen wrote them, with or without the knob."""
    src = textwrap.dedent(PAIR.replace("tl.range(0, 64, BLOCK)", "range(4)"))
    body = fuse_online_softmax(
        ast.parse(src).body, ["x", "base"], {}, requested=requested
    )
    assert sum(isinstance(s, ast.For) for s in ast.walk(ast.Module(body, []))) == 2


def test_pair_folds_in_outer_loop():
    nested = "for tile in tl.range(0, 4):\n" + textwrap.indent(PAIR, "    ")
    assert _fused(nested) == 2  # the outer loop and the folded one


def test_pair_with_reused_intermediates_kept():
    """Squaring a value 30 times doubles its inlined tree each time: the
    match gives up past its size cap instead of building 2**30 nodes."""
    chain = "".join(f"    sq{k + 1} = sq{k} * sq{k}\n" for k in range(30))
    src = PAIR.replace(
        "    masked = row if mask",
        "    sq0 = row\n" + chain + "    masked = sq30 if mask",
    ).replace(
        "    e = metal.fast.exp(row_1 - m_copy)",
        "    sq0 = row_1\n" + chain + "    e = metal.fast.exp(sq30 - m_copy)",
    )
    assert _fused(src) == 2


@pytest.mark.parametrize(
    "old,new",
    [
        # The term's mask is not the max's.
        ("term = e if mask else", "term = e if mask2 else"),
        # The first body assigns a name its select reads again after it.
        (
            "    masked = row if mask else static_cast(float, float('-inf'))\n",
            (
                "    masked = row if mask else static_cast(float, float('-inf'))\n"
                "    row = float(0)\n"
            ),
        ),
        # The term reads another buffer.
        ("row_1 = tl.load(x +", "row_1 = tl.load(y +"),
        # The term is exp(m - t), not exp(t - m).
        ("metal.fast.exp(row_1 - m_copy)", "metal.fast.exp(m_copy - row_1)"),
        # A statement between the loops moves what the term reads.
        ("s_acc = float(0)", "s_acc = float(0)\nbase = base + 1"),
        # The second loop writes memory.
        (
            "e = metal.fast.exp",
            "tl.store(z + rindex, row_1, mask)\n    e = metal.fast.exp",
        ),
        # The sum's accumulator is read again.
        ("out = m +", "out = s_acc + m +"),
        # The max's accumulator does not start at -inf.
        ("m_acc = float(float('-inf'))", "m_acc = float(0)"),
        # The loops' ranges differ.
        (
            "tl.range(0, 64, BLOCK):\n    rindex = roffset + tid[0]\n    m_copy",
            "tl.range(0, 32, BLOCK):\n    rindex = roffset + tid[0]\n    m_copy",
        ),
    ],
)
def test_pair_kept(old, new):
    assert old in PAIR
    assert _fused(PAIR.replace(old, new, 1)) == 2


#: A tile loop's own online softmax, as codegen writes it for
#: ``softmax_two_pass``: two collectives per trip, which the deferral moves
#: after the loop.  Each case below edits one line.
TILES = """
mi = float(float('-inf'))
di = float(0.0)
for offset_2 in tl.range(0, 2176, BLOCK):
    mi_copy = mi
    di_copy = di
    mi_copy_0 = mi_copy
    di_copy_0 = di_copy
    lane_max_part = float(float('-inf'))
    for lane_2 in range(16):
        indices_2 = offset_2 + tid[0] * 16 + lane_2
        mask_1 = indices_2 < 2176
        values = tl.load(x + indices_2, mask_1, other=0)
        _mask_to = values if mask_1 else static_cast(half, float('-inf'))
        lane_max_part = c10.metal.max(lane_max_part, static_cast(float, _mask_to))
    lane_max = helion_red.group_max(site, scratch, static_cast(float, lane_max_part), tid, 0, 32)
    local_amax = static_cast(half, lane_max)
    v_0 = static_cast(float, local_amax)
    v_1 = c10.metal.max(static_cast(decltype(mi_copy_0 + v_0), mi_copy_0), static_cast(decltype(mi_copy_0 + v_0), v_0))
    v_2 = mi_copy_0 - v_1
    v_3 = metal.fast.exp(v_2)
    v_4 = di_copy_0 * v_3
    subscript = v_1[:, None]
    mi = v_1
    lane_sum_part = float(0)
    for lane_2 in range(16):
        indices_2 = offset_2 + tid[0] * 16 + lane_2
        mask_1 = indices_2 < 2176
        values = tl.load(x + indices_2, mask_1, other=0)
        v_5 = static_cast(float, values)
        v_6 = v_5 - subscript
        v_7 = metal.fast.exp(v_6)
        _mask_to_1 = v_7 if mask_1 else static_cast(float, 0)
        lane_sum_part = lane_sum_part + static_cast(float, _mask_to_1)
    lane_sum = helion_red.group_sum(site_1, scratch_1, static_cast(float, lane_sum_part), tid, 0, 32)
    sum_1 = static_cast(float, lane_sum)
    di = v_4 + sum_1
out = metal.fast.exp(y0 - mi) / di
"""


def _deferred(
    src: str, x_type: str = "half", constants: dict[str, int] | None = None
) -> ast.Module:
    return ast.Module(
        defer_online_softmax(
            ast.parse(textwrap.dedent(src)).body,
            ["x"],
            {"x": x_type, "y": "half", "bias": "float"},
            constants or {},
        ),
        [],
    )


def _collectives_in_loop(tree: ast.Module) -> int:
    """The collectives inside the tile loop: the innermost ``tl.range``."""

    def tile_loop(s: ast.AST) -> bool:
        return isinstance(s, ast.For) and ast.unparse(s.iter).startswith("tl.range")

    loops = [
        s
        for s in ast.walk(tree)
        if tile_loop(s) and not any(tile_loop(n) for n in ast.walk(s) if n is not s)
    ]
    return sum(
        ast.unparse(n.func).startswith("helion_red.")
        for loop in loops
        for n in ast.walk(loop)
        if isinstance(n, ast.Call)
    )


def test_tile_softmax_deferred():
    tree = _deferred(TILES)
    assert _collectives_in_loop(tree) == 0
    code = ast.unparse(tree)
    # After the loop, guarded by nothing (the loop's bounds are constants it
    # runs between): the group max of the threads' maxes and of their first
    # trip's tile maxes, and one group sum, then the combine.
    assert code.count("helion_red.group_max(") == 2
    assert code.count("helion_red.group_sum(") == 1
    assert "group_max(site, scratch, static_cast(float, mi_thread)" in code
    assert "group_max(site, scratch, static_cast(float, mi_first)" in code
    assert "group_sum(site_1, scratch_1, static_cast(float, di_thread)" in code
    # The first trip's tile max, per thread; from a -inf max, a first tile of
    # -inf leaves the sum NaN, as the trips do.
    assert "mi_first = mi_part if offset_2 == 0 else mi_first" in code
    assert (
        "di = static_cast(float, float('nan')) if mi == float('-inf') and "
        "mi_first_group == float('-inf') else"
    ) in code
    # The thread's max takes the tile max's casts; its sum the rescale.
    assert (
        "mi_part = static_cast(float, static_cast(half, "
        "static_cast(float, lane_max_part)))"
    ) in code
    assert "v_1 = c10.metal.max(mi_thread, mi_part)" in code
    assert "mi_thread == float('-inf')" in code
    # The copies of mi and di the loop read are gone.
    assert "mi_copy" not in code and "di_copy" not in code


def test_tile_softmax_deferred_in_outer_loop_and_guarded():
    nested = "for tile in tl.range(0, rows):\n" + textwrap.indent(
        TILES.replace("tl.range(0, 2176, BLOCK)", "tl.range(begin, end, BLOCK)"),
        "    ",
    )
    tree = _deferred(nested)
    assert _collectives_in_loop(tree) == 0
    (guard,) = [s for s in ast.walk(tree) if isinstance(s, ast.If)]
    assert ast.unparse(guard.test) == "begin < end"


def test_one_element_per_thread_deferred():
    """A tile of one element per thread reduces the element itself."""
    src = """
mi = float(float('-inf'))
di = float(0.0)
for offset_2 in tl.range(0, 2176, 32):
    mi_copy = mi
    di_copy = di
    values = tl.load(x + (offset_2 + tid[0]), None)
    local_amax = static_cast(half, helion_red.group_max(site, scratch, static_cast(float, values), tid, 0, 32))
    v_0 = static_cast(float, local_amax)
    v_1 = c10.metal.max(static_cast(decltype(mi_copy + v_0), mi_copy), static_cast(decltype(mi_copy + v_0), v_0))
    v_2 = mi_copy - v_1
    v_3 = metal.fast.exp(v_2)
    subscript = v_1[:, None]
    mi = v_1
    v_5 = static_cast(float, values)
    v_6 = v_5 - subscript
    v_7 = metal.fast.exp(v_6)
    sum_1 = static_cast(float, helion_red.group_sum(site_1, scratch_1, static_cast(float, v_7), tid, 0, 32))
    v_4 = di_copy * v_3
    di = v_4 + sum_1
out = metal.fast.exp(y0 - mi) / di
"""
    assert _collectives_in_loop(_deferred(src)) == 0


@pytest.mark.parametrize(
    "old,new",
    [
        # The grown max is stored (an attention's rescale reads it too).
        ("    mi = v_1\n", "    mi = v_1\n    tl.store(y + offset_2, v_1, None)\n"),
        # The term is not exp(t - max).
        ("v_6 = v_5 - subscript", "v_6 = subscript - v_5"),
        ("v_7 = metal.fast.exp(v_6)", "v_7 = metal.fast.log(v_6)"),
        # The broadcast max reaches the sum through another use too.
        (
            "lane_sum_part = lane_sum_part + static_cast(float, _mask_to_1)",
            "lane_sum_part = lane_sum_part + static_cast(float, _mask_to_1 + v_6)",
        ),
        # The rescale is not exp(old - new).
        ("v_2 = mi_copy_0 - v_1", "v_2 = v_1 - mi_copy_0"),
        # The running sum is not rescaled before the add.
        ("di = v_4 + sum_1", "di = di_copy_0 + sum_1"),
        # A copy of the running max is read elsewhere in the loop.
        ("    v_4 = di_copy_0 * v_3", "    v_4 = di_copy_0 * v_3 + mi_copy"),
        # The tile max takes an integer cast (not monotone into float).
        (
            "local_amax = static_cast(half, lane_max)",
            "local_amax = static_cast(int, lane_max)",
        ),
        # The tile sum is rounded to half before the add.
        ("sum_1 = static_cast(float, lane_sum)", "sum_1 = static_cast(half, lane_sum)"),
        # The lane partial of the sum is read after the loop.
        (
            "out = metal.fast.exp(y0 - mi) / di",
            "out = metal.fast.exp(y0 - mi) / di + lane_sum_part",
        ),
        # The tile sum's operand is not a partial of the terms.
        ("lane_sum_part = float(0)", "lane_sum_part = float(1)"),
    ],
)
def test_tile_softmax_kept(old, new):
    assert old in TILES
    assert _collectives_in_loop(_deferred(TILES.replace(old, new, 1))) == 2


def _second(src: str, old: str, new: str) -> str:
    """``src`` with the second occurrence of ``old`` (the sum's lane loop's)
    replaced."""
    first, rest = src.split(old, 1)
    assert old in rest
    return first + old + rest.replace(old, new, 1)


RELOAD = "values = tl.load(x + indices_2, mask_1, other=0)"


@pytest.mark.parametrize(
    "src",
    [
        # The terms are of another tensor's elements than the max's.
        _second(TILES, RELOAD, RELOAD.replace("x +", "y +")),
        # Of other elements of x.
        _second(TILES, RELOAD, RELOAD.replace("x +", "x + 1 +")),
        # Under another mask.
        TILES.replace(
            "_mask_to_1 = v_7 if mask_1 else",
            "_mask_to_1 = v_7 if indices_2 < 100 else",
        ),
        # The sum adds the elements themselves: no exp terms.
        TILES.replace(
            "lane_sum_part = lane_sum_part + static_cast(float, _mask_to_1)",
            "lane_sum_part = lane_sum_part + static_cast(float, values)",
        ),
        # The body stores, so the sum's loads may read other values.
        TILES.replace(
            "    lane_max_part = float(float('-inf'))\n",
            "    tl.store(y + offset_2, offset_2, None)\n"
            "    lane_max_part = float(float('-inf'))\n",
            1,
        ),
        # Another loop of the body reads the broadcast max.
        TILES.replace(
            "    lane_sum_part = float(0)\n",
            "    for k in range(4):\n        w = subscript\n    lane_sum_part = float(0)\n",
            1,
        ),
        # The max is stored after the loop: the sign of a tied zero shows.
        TILES.replace("out = metal.fast.exp(y0 - mi) / di", "tl.store(y, mi, None)"),
    ],
)
def test_tile_softmax_kept_unless_the_terms_are_the_maxs(src):
    """The sum's terms must be exp(t - max) of the very elements the max
    takes, under its mask, and nothing may see the max's zero sign."""
    assert _collectives_in_loop(_deferred(src)) == 2


def test_tile_softmax_kept_when_its_half_cast_rounds_the_elements():
    """A float tensor's max rounded to half: a thread's own rounded max
    could fall below its elements and overflow its terms."""
    assert _collectives_in_loop(_deferred(TILES, x_type="float")) == 2


def test_tile_softmax_kept_when_the_collectives_differ():
    """The max and the sum reduce over different threads."""
    src = TILES.replace(
        "static_cast(float, lane_sum_part), tid, 0, 32)",
        "static_cast(float, lane_sum_part), tid, 0, 16)",
    )
    assert src != TILES
    assert _collectives_in_loop(_deferred(src)) == 2


def test_tile_softmax_kept_when_a_store_follows_a_nested_load():
    """A load inside an expression is a value of its own when the body
    stores: the sum's reload may read what the store wrote."""
    load = "        values = tl.load(x + indices_2, mask_1, other=0)\n"
    nested = (
        "        values = static_cast(half, tl.load(x + indices_2, mask_1, other=0))\n"
    )
    src = TILES.replace(load, nested)
    assert src.count(nested) == 2
    assert _collectives_in_loop(_deferred(src)) == 0
    stored = _second(
        src, nested, "        tl.store(x + indices_2, values, mask_1)\n" + nested
    )
    assert _collectives_in_loop(_deferred(stored)) == 2


def test_long_chains_have_no_spelling():
    """A chain of assignments longer than the spelling follows keeps the
    collectives, without recursing past Python's limit."""
    chain = "".join(f"        values_{k + 1} = values_{k}\n" for k in range(400))
    src = TILES.replace(
        "        _mask_to = values if",
        "        values_0 = values\n" + chain + "        _mask_to = values_400 if",
        1,
    )
    assert src != TILES
    assert _collectives_in_loop(_deferred(src)) == 2


def test_short_loops_keep_their_collectives():
    """A loop known to run fewer than MIN_DEFERRED_TRIPS trips keeps its
    collectives; one known to run more, or not known, defers them."""
    assert _collectives_in_loop(_deferred(TILES, constants={"BLOCK": 1024})) == 2
    assert _collectives_in_loop(_deferred(TILES, constants={"BLOCK": 512})) == 0
    assert _collectives_in_loop(_deferred(TILES)) == 0


SCALAR = """
mi = float(float('-inf'))
di = float(0.0)
for offset_2 in tl.range(0, 2176, 32):
    mi_copy = mi
    di_copy = di
    values = tl.load(x + (offset_2 + tid[0]), None)
    w = static_cast(float, values) + bias[0]
    lane_max = helion_red.group_max(site, scratch, w, tid, 0, 32)
    v_0 = static_cast(float, lane_max)
    v_1 = c10.metal.max(mi_copy, v_0)
    v_2 = mi_copy - v_1
    v_3 = metal.fast.exp(v_2)
    subscript = v_1[:, None]
    mi = v_1
    STORE
    v_5 = static_cast(float, values) + bias[0]
    v_6 = v_5 - subscript
    v_7 = metal.fast.exp(v_6)
    sum_1 = static_cast(float, helion_red.group_sum(site_1, scratch_1, static_cast(float, v_7), tid, 0, 32))
    v_4 = di_copy * v_3
    di = v_4 + sum_1
out = metal.fast.exp(y0 - mi) / di
"""


def test_scalar_tensor_reads_across_a_store_are_not_the_same():
    """A scalar tensor's ``bias[0]`` read before and after a store to it
    reads two values: the sum's terms are not of the max's elements."""
    plain = SCALAR.replace("    STORE\n", "")
    assert _collectives_in_loop(_deferred(plain)) == 0
    stored = SCALAR.replace("STORE", "tl.store(bias + 0, w, None)")
    assert _collectives_in_loop(_deferred(stored)) == 2


def test_one_argument_range_starts_at_zero():
    tree = _deferred(TILES.replace("tl.range(0, 2176, BLOCK)", "tl.range(17)"))
    assert _collectives_in_loop(tree) == 0
    assert "mi_first = mi_part if offset_2 == 0 else mi_first" in ast.unparse(tree)


def test_only_the_guarded_pair_can_drop_the_first_max():
    guarded = TILES.replace(
        "    v_2 = mi_copy_0 - v_1",
        """    floor = -HUGE_VALF
    zero = float(0.0)
    empty = v_1 == floor
    center = zero if empty else v_1
    v_2 = mi_copy_0 - center""",
    ).replace("subscript = v_1[:, None]", "subscript = center[:, None]")
    tree = _deferred(guarded)
    assert _collectives_in_loop(tree) == 0
    code = ast.unparse(tree)
    assert "mi_first" not in code
    assert "center = zero if empty else v_1" in code
    assert "di = sum_1" in code
    assert "else di_thread * metal.fast.exp(mi_thread -" in code
    assert "if mi_thread == float('-inf')" not in code
    for before, after in [
        ("di = float(0.0)", "di = float(1.0)"),
        ("floor = -HUGE_VALF", "floor = HUGE_VALF"),
        ("zero = float(0.0)", "zero = float(1.0)"),
        ("v_1 == floor", "v_1 != floor"),
        ("mi_copy_0 - center", "mi_copy_0 - v_1"),
        ("center[:, None]", "v_1[:, None]"),
        ("mi = v_1", "mi = center"),
        ("out = ", "seen = center\nout = "),
    ]:
        assert _collectives_in_loop(_deferred(guarded.replace(before, after))) == 2


def test_softmax_two_pass_defers_its_collectives():
    """softmax_two_pass's stats loop keeps no collective: each runs once,
    after the per-thread updates."""
    kernel = import_example("softmax").softmax_two_pass
    for config in (
        helion.Config(block_sizes=[8, 512], num_threads=[0, 32], num_warps=4),
        helion.Config(block_sizes=[1, 128], num_threads=[1, 32], num_warps=1),
        helion.Config(
            block_sizes=[8, 32],
            num_warps=8,
            num_sm_multiplier=8,
            pid_type="persistent_interleaved",
        ),
    ):
        msl = render_msl(kernel, (torch.randn(64, 2176).to(torch.float16),), config)
        assert msl.count("helion_red::group_max(") == 1, config
        assert msl.count("helion_red::group_sum(") == 1, config
        assert msl.index("mi_thread = v_1;") < msl.index("helion_red::group_max(")
