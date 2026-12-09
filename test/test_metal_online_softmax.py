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
            assert _reduction_loops(render_msl(kernel, args, config)) == 2
            assert _reduction_loops(render_msl(kernel, args, ROLLED)) == 1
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
