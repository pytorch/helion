"""What follows a cross-warp fold on the fold's owner lanes
(``cute_owner_epilogue``).

``helion/_compiler/cute/owner_epilogue.py`` (the pass and the argument).

CPU: the pass on AST snippets (the epilogue and the section it takes, what
it hands over, what it leaves), the knob on the search surface with its
witnesses, and renders of two statistics kernels.  GPU (``cuda``): those
kernels with the knob on against the knob off, bit for bit (the payloads of
NaNs aside), on thread groups of 64 and 128 threads with 1 to 32 results a
group.
"""

from __future__ import annotations

import ast
import textwrap

import pytest
import torch

import helion
from helion._compiler.cute import owner_epilogue
from helion._compiler.cute.share_sincos import share_sincos
from helion._testing import DEVICE
from helion._testing import skipIfNotCUDA
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_native_compile
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.cute_element_load_hints import assert_same_bits
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]

_PARAMETERS = {"x", "out", "other"}


def _run(source: str, dims: tuple[int, int, int] | None) -> str:
    body = ast.parse(textwrap.dedent(source)).body
    body = owner_epilogue.owner_epilogue(
        body, parameters=_PARAMETERS, thread_block_dims=dims
    )
    return ast.unparse(ast.Module(body=body, type_ignores=[]))


def _same(source: str) -> str:
    return ast.unparse(ast.parse(textwrap.dedent(source)))


# --------------------------------------------------------------------------
# The pass on AST snippets
# --------------------------------------------------------------------------

# 16 channels on thread axis 0 and 8 threads a channel on axis 1: a fold of
# 16 classes over the 128 threads of the CTA.
_SWEEP = """\
channel = cutlass.Int32(cute.arch.thread_idx()[0])
pivot = cutlass.Float64((x.iterator + channel).load())
acc = cutlass.Float64(0)
for offset in range(cutlass.Int32(0), cutlass.Int32(64), cutlass.Int32(8)):
    acc = acc + cutlass.Float64((x.iterator + channel + offset + cutlass.Int32(cute.arch.thread_idx()[1])).load())
lane = cutlass.Int32(cute.arch.thread_idx()[0]) + cutlass.Int32(cute.arch.thread_idx()[1]) * cutlass.Int32(16)
lane_in_group = lane % 128
lane_mod_pre = lane_in_group % 16
"""
_FOLD = (
    "sums = _cute_grouped_reduce_shared_two_stage(acc, 'sum', cutlass.Float64(0), "
    "lane, lane_in_group, lane_mod_pre, pre=16, group_span=128, group_count=1)\n"
)
_EPILOGUE = """\
total = cutlass.Float64(sums)
mean = total / 64
shifted = pivot + mean
(out.iterator + channel).store(cutlass.Float64(shifted))
if channel < 12:
    (other.iterator + channel).store(cutlass.Float32(mean))
else:
    pass
"""
_DIMS = (16, 8, 1)


def test_the_epilogue_runs_on_the_folds_owner_lanes() -> None:
    assert _run(_SWEEP + _FOLD + _EPILOGUE, _DIMS) == _same(
        _SWEEP + _FOLD + "if lane < 16:\n" + textwrap.indent(_EPILOGUE, "    ")
    )


def test_a_sine_and_a_cosine_are_shared_under_the_owner_test() -> None:
    """``share_sincos`` runs behind this pass.  An epilogue with the sine and
    the cosine of one value goes under the owner test as two calls, and the
    pair is shared there.  In the other order this pass declines the tuple
    assignment that ``share_sincos`` writes, and every thread computes the
    pair."""
    epilogue = """\
total = cutlass.Float32(sums)
s = cute.math.sin(total)
c = cute.math.cos(total)
(out.iterator + channel).store(cutlass.Float32(s))
(other.iterator + channel).store(cutlass.Float32(c))
"""
    body = ast.parse(_SWEEP + _FOLD + epilogue).body
    body = owner_epilogue.owner_epilogue(
        body, parameters=_PARAMETERS, thread_block_dims=_DIMS
    )
    share_sincos(body)
    section = body[-1]
    assert isinstance(section, ast.If) and ast.unparse(section.test) == "lane < 16"
    assert ast.unparse(section).count("s, c = cute.math.sincos(total)") == 1

    shared = ast.parse(_SWEEP + _FOLD + epilogue).body
    share_sincos(shared)
    source = ast.unparse(ast.Module(body=shared, type_ignores=[]))
    assert _run(source, _DIMS) == source


def test_a_sweep_that_the_row_lookahead_staged_stays_as_it_is() -> None:
    """The statements of ``cute_row_lookahead_stages=1`` ahead of the fold
    (its pass runs ahead of this one): the buffer, the first trip's copy and
    the trip's wait, slot load, guarded copy and commit stay where they
    are, on every thread; the epilogue alone goes under the owner test."""
    sweep = _SWEEP.replace(
        "for offset in range(",
        "smem = cute.arch.alloc_smem(cutlass.Uint8, 2048, alignment=16)\n"
        "slots = cutlass.Int32(smem.toint()) + channel * cutlass.Int32(16)\n"
        "_cute_row_slot_copy16(slots + cutlass.Int32(0), x.iterator + channel)\n"
        "cute.arch.cp_async_commit_group()\n"
        "for offset in range(",
    ).replace(
        "    acc = acc + ",
        "    cute.arch.cp_async_wait_group(0)\n"
        "    packet = _cute_row_slot_load16(slots + cutlass.Int32(0), kind)\n"
        "    if cutlass.Int32(offset) + cutlass.Int32(8) < cutlass.Int32(64):\n"
        "        _cute_row_slot_copy16(slots + cutlass.Int32(0), x.iterator + channel + offset + 8)\n"
        "    cute.arch.cp_async_commit_group()\n"
        "    acc = acc + ",
    )
    assert sweep.count("_cute_row_slot_copy16(") == 2
    assert _run(sweep + _FOLD + _EPILOGUE, _DIMS) == _same(
        sweep + _FOLD + "if lane < 16:\n" + textwrap.indent(_EPILOGUE, "    ")
    )


def test_a_fold_of_one_class_has_one_owner() -> None:
    sweep = textwrap.dedent(
        """\
        acc = cutlass.Float64((x.iterator + cutlass.Int32(cute.arch.thread_idx()[0])).load())
        lane = cutlass.Int32(cute.arch.thread_idx()[0])
        lane_in_group = lane % 128
        lane_mod_pre = lane_in_group % 1
        sums = _cute_grouped_reduce_shared_two_stage(acc, 'sum', cutlass.Float64(0), lane, lane_in_group, lane_mod_pre, pre=1, group_span=128, group_count=1)
        """
    )
    epilogue = textwrap.dedent(
        """\
        mean = sums / 128
        (out.iterator + cutlass.Int32(cute.arch.block_idx()[0])).store(cutlass.Float64(mean))
        """
    )
    # One class over four warps is the helper's serial form, in which every
    # thread folds the warps' partials: only the owner reads the result, so
    # its warp folds.
    assert _run(sweep + epilogue, (128, 1, 1)) == _same(
        sweep.replace("group_count=1)", "group_count=1, owner_fold=True)")
        + "if lane < 1:\n"
        + textwrap.indent(epilogue, "    ")
    )


def test_two_folds_of_one_shape_share_the_epilogue() -> None:
    # The statements between the folds stay; the result of the first fold is
    # known to vary along the channels alone.
    first = _FOLD.replace("sums =", "first =") + "first_sum = cutlass.Float64(first)\n"
    epilogue = _EPILOGUE.replace("total / 64", "(total + first_sum) / 64")
    assert _run(_SWEEP + first + _FOLD + epilogue, _DIMS) == _same(
        _SWEEP + first + _FOLD + "if lane < 16:\n" + textwrap.indent(epilogue, "    ")
    )


def test_three_thread_axes_reduce_the_last() -> None:
    # 2 blocks x 16 channels below the fold's 32 classes, 4 threads a class
    # on axis 2.
    source = textwrap.dedent(
        """\
        block = cutlass.Int32(cute.arch.thread_idx()[0])
        channel = cutlass.Int32(cute.arch.thread_idx()[1])
        acc = cutlass.Float64((x.iterator + block + channel + cutlass.Int32(cute.arch.thread_idx()[2])).load())
        lane = cutlass.Int32(cute.arch.thread_idx()[0]) + cutlass.Int32(cute.arch.thread_idx()[1]) * cutlass.Int32(2) + cutlass.Int32(cute.arch.thread_idx()[2]) * cutlass.Int32(32)
        lane_in_group = lane % 128
        lane_mod_pre = lane_in_group % 32
        sums = _cute_grouped_reduce_shared_two_stage(acc, 'sum', cutlass.Float64(0), lane, lane_in_group, lane_mod_pre, pre=32, group_span=128, group_count=1)
        """
    )
    epilogue = "(out.iterator + block * 16 + channel).store(cutlass.Float64(sums))\n"
    assert _run(source + epilogue, (2, 16, 4)) == _same(
        source + "if lane < 32:\n    " + epilogue
    )


# What keeps a kernel as it is: the block, the fold or a statement behind it.
_LEFT = {
    # The launch block is not proven.
    "unproven_block": (_SWEEP + _FOLD + _EPILOGUE, None),
    # Another block than the lane flattens: 8 channels, not 16.
    "other_block": (_SWEEP + _FOLD + _EPILOGUE, (8, 16, 1)),
    # A group that is not the whole CTA.
    "part_of_the_cta": (
        _SWEEP + _FOLD.replace("group_span=128", "group_span=64") + _EPILOGUE,
        _DIMS,
    ),
    # One warp: no warp without an owner lane.
    "one_warp": (
        _SWEEP.replace("% 128", "% 32")
        + _FOLD.replace("group_span=128", "group_span=32")
        + _EPILOGUE,
        (16, 2, 1),
    ),
    # Every lane its own class: nothing is reduced.
    "no_reduced_axis": (
        _SWEEP.replace("% 16", "% 128")
        + _FOLD.replace("pre=16", "pre=128")
        + _EPILOGUE,
        _DIMS,
    ),
    # A lane that is not the flattened thread index.
    "other_lane": (
        _SWEEP.replace("cutlass.Int32(16)\n", "cutlass.Int32(32)\n")
        + _FOLD
        + _EPILOGUE,
        _DIMS,
    ),
    # The fold in a loop: not the kernel's own statement list.
    "fold_in_a_loop": (
        _SWEEP
        + "for trip in range(2):\n"
        + textwrap.indent(_FOLD, "    ")
        + "    total = cutlass.Float64(sums)\n"
        + "(out.iterator + channel).store(cutlass.Float64(total))\n",
        _DIMS,
    ),
    # A store along the reduced axis: every thread's own.
    "store_along_the_reduced_axis": (
        _SWEEP
        + _FOLD
        + "(out.iterator + channel + cutlass.Int32(cute.arch.thread_idx()[1])).store(cutlass.Float64(sums))\n",
        _DIMS,
    ),
    # A value a loop bound: each thread's own sum.
    "a_thread_s_own_sum": (
        _SWEEP + _FOLD + "(out.iterator + channel).store(cutlass.Float64(acc))\n",
        _DIMS,
    ),
    # A thread intrinsic the proof does not follow.
    "lane_idx": (
        _SWEEP
        + _FOLD
        + "(out.iterator + cutlass.Int32(cute.arch.lane_idx())).store(cutlass.Float64(sums))\n",
        _DIMS,
    ),
    # A helper of unknown effect ahead of the stores.
    "a_helper": (
        _SWEEP
        + _FOLD
        + "total = _cute_some_helper(sums)\n"
        + "(out.iterator + channel).store(cutlass.Float64(total))\n",
        _DIMS,
    ),
    # A barrier between 16 owners, ahead of everything.
    "a_barrier_between_owners": (
        _SWEEP + _FOLD + "cute.arch.sync_threads()\n" + _EPILOGUE,
        _DIMS,
    ),
    # Nothing stored and nothing read later.
    "no_store": (_SWEEP + _FOLD + "total = cutlass.Float64(sums)\n", _DIMS),
    # A trace-time list that a statement appends each thread's own value to.
    "a_list_appended_to": (
        "places = []\n"
        + _SWEEP
        + "places.append(cutlass.Int32(cute.arch.thread_idx()[1]))\n"
        + _FOLD
        + "(out.iterator + channel + places[0]).store(cutlass.Float64(sums))\n",
        _DIMS,
    ),
    # ... or built inside a larger expression, read through another name.
    "a_list_under_another_name": (
        "places = [None] * 1\nalias = places\n"
        + _SWEEP
        + "places[0] = cutlass.Int32(cute.arch.thread_idx()[1])\n"
        + _FOLD
        + "(out.iterator + channel + alias[0]).store(cutlass.Float64(sums))\n",
        _DIMS,
    ),
    # A parameter that a loop binds again, each thread to its own value.
    "a_parameter_bound_again": (
        _SWEEP.replace(
            "    acc = acc +",
            "    other = cutlass.Int32(cute.arch.thread_idx()[1])\n    acc = acc +",
        )
        + _FOLD
        + "(out.iterator + channel + other).store(cutlass.Float64(sums))\n",
        _DIMS,
    ),
}


@pytest.mark.parametrize("name", list(_LEFT))
def test_other_kernels_stay_as_they_are(name: str) -> None:
    source, dims = _LEFT[name]
    assert _run(source, dims) == _same(source), name


def test_a_binding_without_store_context_is_a_binding() -> None:
    # Generated code binds through targets that carry no Store context
    # (``ast_read_writes.binding_names``): a loop that binds ``channel``
    # again, each thread to its own value, leaves it unknown.
    source = (
        _SWEEP
        + "for trip in range(2):\n    channel = cutlass.Int32(cute.arch.thread_idx()[1])\n"
        + _FOLD
        + _EPILOGUE
    )
    body = ast.parse(source).body
    loop = body[-len(ast.parse(_FOLD + _EPILOGUE).body) - 1]
    assert isinstance(loop, ast.For)
    rebinding = loop.body[0]
    assert isinstance(rebinding, ast.Assign)
    target = rebinding.targets[0]
    assert isinstance(target, ast.Name)
    target.ctx = ast.Load()
    result = owner_epilogue.owner_epilogue(
        body, parameters=_PARAMETERS, thread_block_dims=_DIMS
    )
    text = ast.unparse(ast.Module(body=result, type_ignores=[]))
    assert text == _same(source)


# A row's statistics, then a sweep that reads them: one class a CTA.
_ROW = """\
acc = cutlass.Float64((x.iterator + cutlass.Int32(cute.arch.thread_idx()[0])).load())
lane = cutlass.Int32(cute.arch.thread_idx()[0])
lane_in_group = lane % 64
lane_mod_pre = lane_in_group % 1
sums = _cute_grouped_reduce_shared_two_stage(acc, 'sum', cutlass.Float64(0), lane, lane_in_group, lane_mod_pre, pre=1, group_span=64, group_count=1)
"""
_STATISTICS = """\
total = cutlass.Float64(sums)
mean64 = total / 64
mean = cutlass.Float32(mean64)
(out.iterator + cutlass.Int32(cute.arch.block_idx()[0])).store(cutlass.Float32(mean))
cute.arch.sync_threads()
scale = cutlass.Float32(cute.math.rsqrt(mean64))
half = 2
ratio = scale / half
"""
_LATER = """\
for offset in range(cutlass.Int32(0), cutlass.Int32(64), cutlass.Int32(64)):
    value = (x.iterator + offset + cutlass.Int32(cute.arch.thread_idx()[0])).load()
    (other.iterator + offset + cutlass.Int32(cute.arch.thread_idx()[0])).store((value - mean) * ratio)
"""


def test_a_section_hands_over_what_later_statements_read() -> None:
    # ``mean`` and ``scale`` are typed by their casts and go through shared
    # memory; ``ratio`` is bound again from ``scale`` and a number; the
    # section's barrier is the one behind the handover.
    owned = _STATISTICS.replace("cute.arch.sync_threads()\n", "")
    assert _run(_ROW + _STATISTICS + _LATER, (64, 1, 1)) == _same(
        _ROW.replace("group_count=1)", "group_count=1, owner_fold=True)")
        + "_cute_owner_0 = cute.make_tensor(cute.arch.alloc_smem(cutlass.Float32, 1), (1,))\n"
        + "_cute_owner_1 = cute.make_tensor(cute.arch.alloc_smem(cutlass.Float32, 1), (1,))\n"
        + "if lane < 1:\n"
        + textwrap.indent(owned, "    ")
        + "    _cute_owner_0[lane] = mean\n"
        + "    _cute_owner_1[lane] = scale\n"
        + "cute.arch.sync_threads()\n"
        + "mean = cutlass.Float32(_cute_owner_0[lane % 1])\n"
        + "scale = cutlass.Float32(_cute_owner_1[lane % 1])\n"
        + "half = 2\n"
        + "ratio = scale / half\n"
        + _LATER
    )


def test_a_section_ends_ahead_of_the_bindings_that_owe_it_nothing() -> None:
    # A load behind the section's last store that reads nothing the section
    # binds (the weight the later sweep scales by) stays every thread's,
    # where it was: behind the handover.
    gain = "gain = cutlass.Float32((x.iterator + cutlass.Int32(cute.arch.block_idx()[0])).load())\n"
    later = _LATER.replace("(value - mean) * ratio", "(value - mean) * ratio * gain")
    result = _run(_ROW + _STATISTICS + gain + later, (64, 1, 1))
    owned = _STATISTICS.replace("cute.arch.sync_threads()\n", "")
    assert result == _same(
        _ROW.replace("group_count=1)", "group_count=1, owner_fold=True)")
        + "_cute_owner_0 = cute.make_tensor(cute.arch.alloc_smem(cutlass.Float32, 1), (1,))\n"
        + "_cute_owner_1 = cute.make_tensor(cute.arch.alloc_smem(cutlass.Float32, 1), (1,))\n"
        + "if lane < 1:\n"
        + textwrap.indent(owned, "    ")
        + "    _cute_owner_0[lane] = mean\n"
        + "    _cute_owner_1[lane] = scale\n"
        + "cute.arch.sync_threads()\n"
        + "mean = cutlass.Float32(_cute_owner_0[lane % 1])\n"
        + "scale = cutlass.Float32(_cute_owner_1[lane % 1])\n"
        + "half = 2\n"
        + "ratio = scale / half\n"
        + gain
        + later
    )
    # Ahead of the section's barrier it is the section's: typed by its cast
    # it is handed over like the statistics ...
    barrier = "cute.arch.sync_threads()\n"
    source = _ROW + _STATISTICS.replace(barrier, gain + barrier) + later
    result = _run(source, (64, 1, 1))
    assert "    _cute_owner_1[lane] = gain\n" in result
    assert "gain = cutlass.Float32(_cute_owner_1[lane % 1])\n" in result
    # ... and a plain load there is no value to hand over: the kernel stays
    # as it is.
    plain = "gain = (x.iterator + cutlass.Int32(cute.arch.block_idx()[0])).load()\n"
    source = _ROW + _STATISTICS.replace(barrier, plain + barrier) + later
    assert _run(source, (64, 1, 1)) == _same(source)
    # At the section's end the plain load is every thread's again.
    result = _run(_ROW + _STATISTICS + plain + later, (64, 1, 1))
    assert "if lane < 1:" in result and ("\n" + plain + "for offset") in result


def test_a_fold_that_later_statements_read_folds_on_every_thread() -> None:
    # The sweep behind the section reads the fold's own sum: every thread
    # needs it, so the fold is not the owner's alone.
    later = _LATER.replace("(value - mean) * ratio", "(value - mean) * ratio + sums")
    result = _run(_ROW + _STATISTICS + later, (64, 1, 1))
    assert "owner_fold" not in result
    assert "if lane < 1:" in result and "_cute_owner_1[lane] = scale" in result
    # ... and so does a sweep that reads a name bound from it ahead of the
    # last fold.
    head, fold = _ROW.rsplit("sums = ", 1)
    first = "first = " + fold + "first_sum = cutlass.Float64(first)\n"
    later = _LATER.replace("(value - mean) * ratio", "(value - mean) * first_sum")
    result = _run(head + first + "sums = " + fold + _STATISTICS + later, (64, 1, 1))
    assert result.count("owner_fold=True") == 1
    assert (
        "first = _cute_grouped_reduce_shared_two_stage(acc, 'sum', cutlass.Float64(0), lane, lane_in_group, lane_mod_pre, pre=1, group_span=64, group_count=1)\n"
        in result
    )


def test_a_fold_read_by_a_load_ahead_of_the_test_folds_on_every_thread() -> None:
    # A binding ahead of the owner test that loads at an address made of an
    # earlier fold's result needs the result on every thread; one that is
    # arithmetic on it does not (the other warps bind it from the identity).
    head, fold = _ROW.rsplit("sums = ", 1)
    statistics = _STATISTICS.replace("total / 64", "(total + extra) / 64")
    for binding, marked in (
        ("extra = cutlass.Float64((x.iterator + cutlass.Int32(first)).load())\n", 1),
        # A tensor's subscript is a read as well.
        ("extra = cutlass.Float64(x[64 - cutlass.Int32(first)])\n", 1),
        ("extra = cutlass.Float64(first) * 2.0\n", 2),
    ):
        source = head + "first = " + fold + binding + "sums = " + fold
        result = _run(source + statistics + _LATER, (64, 1, 1))
        assert "if lane < 1:" in result
        assert result.count("owner_fold=True") == marked, binding


def test_a_section_of_several_classes_hands_over_a_word_a_class() -> None:
    later = textwrap.dedent(
        """\
        for offset in range(cutlass.Int32(0), cutlass.Int32(8), cutlass.Int32(8)):
            (other.iterator + channel + offset + cutlass.Int32(cute.arch.thread_idx()[1])).store(cutlass.Float64(shifted))
        """
    )
    statistics = "mean = sums / 64\nshifted = cutlass.Float64(pivot + mean)\n"
    assert _run(_SWEEP + _FOLD + statistics + later, _DIMS) == _same(
        _SWEEP
        + _FOLD
        + "_cute_owner_0 = cute.make_tensor(cute.arch.alloc_smem(cutlass.Float64, 16), (16,))\n"
        + "if lane < 16:\n"
        + textwrap.indent(statistics, "    ")
        + "    _cute_owner_0[lane] = shifted\n"
        + "cute.arch.sync_threads()\n"
        + "shifted = cutlass.Float64(_cute_owner_0[lane % 16])\n"
        + later
    )


# Sections whose values cannot be handed over.
_KEPT = {
    # ``ratio`` is no cast, and what it is made of is an fp64 value of the
    # section: a thread that bound it again would repeat fp64 arithmetic.
    "made_of_fp64": _STATISTICS.replace("ratio = scale / half", "ratio = total / half"),
    # ... or a value that the section does not bind.
    "made_of_an_earlier_value": _STATISTICS.replace(
        "ratio = scale / half", "ratio = first / half"
    ),
    # Bound twice: a reader's binding is its place.
    "bound_twice": _STATISTICS + "mean = cutlass.Float32(mean64 + 1.0)\n",
    # ``ratio`` reads its own earlier value: bound again behind the
    # handover, the owners would add ``scale`` twice.
    "made_of_itself": "ratio = cutlass.Float32(1)\n"
    + _STATISTICS.replace("ratio = scale / half", "ratio = ratio + scale"),
    # A type the handover does not carry.
    "other_type": _STATISTICS.replace(
        "mean = cutlass.Float32(mean64)", "mean = cutlass.BFloat16(mean64)"
    ),
    # A buffer's name is taken.
    "name_taken": "_cute_owner_0 = cutlass.Int32(0)\n" + _STATISTICS,
}


@pytest.mark.parametrize("name", list(_KEPT))
def test_a_section_that_cannot_hand_over_stays(name: str) -> None:
    first = "first = cutlass.Float32(cute.arch.block_idx()[0])\n"
    source = first + _ROW + _KEPT[name] + _LATER
    if name in ("name_taken", "made_of_itself"):
        # The first line goes ahead of the fold.
        ahead, statistics = _KEPT[name].split("\n", 1)
        source = ahead + "\n" + _ROW + statistics + _LATER
    assert _run(source, (64, 1, 1)) == _same(source), name


# --------------------------------------------------------------------------
# The knob and the renders
# --------------------------------------------------------------------------


@helion.kernel(static_shapes=True)
def _block_statistics(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per (block, channel): the fp64 mean of the block's rows and the sum
    of their squares about it (the first statistics level of the
    better-benchmark BatchNorm ports)."""
    blocks, rows, channels = x.shape
    mean = torch.empty([blocks, channels], dtype=torch.float64, device=x.device)
    m2 = torch.empty([blocks, channels], dtype=torch.float64, device=x.device)
    for tile_b, tile_c in hl.tile([blocks, channels]):
        total = hl.zeros([tile_b, tile_c], dtype=torch.float64)
        squares = hl.zeros([tile_b, tile_c], dtype=torch.float64)
        for tile_r in hl.tile(rows):
            values = x[tile_b, tile_r, tile_c].to(torch.float64)
            total = total + torch.sum(values, dim=1)
            squares = squares + torch.sum(values * values, dim=1)
        offset = total / rows
        mean[tile_b, tile_c] = offset
        m2[tile_b, tile_c] = squares - total * offset
    return mean, m2


@helion.kernel(static_shapes=True)
def _row_normalize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per row: fp64 statistics, then the normalized row (a LayerNorm)."""
    rows, columns = x.shape
    out = torch.empty_like(x)
    rstd_out = torch.empty([rows], dtype=torch.float32, device=x.device)
    for tile_r in hl.tile(rows):
        values = x[tile_r, :].to(torch.float64)
        mean = torch.sum(values, dim=1) / columns
        var = torch.sum(values * values, dim=1) / columns - mean * mean
        rstd = torch.rsqrt(var + 1e-5).to(torch.float32)
        rstd_out[tile_r] = rstd
        out[tile_r, :] = (x[tile_r, :] - mean.to(torch.float32)[:, None]) * rstd[
            :, None
        ]
    return out, rstd_out


@helion.kernel(static_shapes=True)
def _fp32_row_mean(x: torch.Tensor) -> torch.Tensor:
    rows, columns = x.shape
    out = torch.empty([rows], dtype=torch.float32, device=x.device)
    for tile_r in hl.tile(rows):
        out[tile_r] = torch.sum(x[tile_r, :], dim=1) / columns
    return out


# Layouts of the block statistics: (classes a group, threads a group).
_BLOCK_LAYOUTS = {
    "16_of_64": {"block_sizes": [1, 16, 32], "num_threads": [1, 16, 4]},
    "16_of_128": {"block_sizes": [1, 16, 32], "num_threads": [1, 16, 8]},
    "32_of_64": {"block_sizes": [2, 16, 16], "num_threads": [2, 16, 2]},
    "32_of_128": {"block_sizes": [4, 8, 32], "num_threads": [4, 8, 4]},
    "1_of_64": {"block_sizes": [1, 1, 128], "num_threads": [1, 1, 64]},
}
_BLOCKS, _ROWS, _CHANNELS = 8, 96, 32
# Layouts of the row normalization: one row a CTA of 64 or 128 threads.
_ROW_LAYOUTS = {
    64: {"block_sizes": [1], "num_threads": [1, 64], "reduction_loops": [64]},
    128: {"block_sizes": [1], "num_threads": [1, 128], "reduction_loops": [128]},
}
_NORM_ROWS, _NORM_COLUMNS = 48, 512


def _block_config(layout: str, on: bool = True) -> helion.Config:
    return helion.Config(
        **_BLOCK_LAYOUTS[layout], cute_defer_tile_reduce=True, cute_owner_epilogue=on
    )


def _row_config(threads: int, on: bool = True) -> helion.Config:
    return helion.Config(**_ROW_LAYOUTS[threads], cute_owner_epilogue=on)


def _block_args(device: torch.device | str = "cpu") -> tuple[torch.Tensor]:
    return (torch.empty(_BLOCKS, _ROWS, _CHANNELS, dtype=torch.float32, device=device),)


def _row_args(device: torch.device | str = "cpu") -> tuple[torch.Tensor]:
    return (torch.empty(_NORM_ROWS, _NORM_COLUMNS, dtype=torch.float32, device=device),)


def _kernel_body(code: str) -> list[ast.stmt]:
    return next(
        node
        for node in ast.parse(code).body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    ).body


def test_the_knob_is_offered_where_a_kernel_folds_in_fp64() -> None:
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(_row_normalize, _row_args())
        spec = bound.config_spec
        assert spec.cute_owner_epilogue_sites
        assert "cute_owner_epilogue" in spec._flat_fields()
        assert spec.default_config().config["cute_owner_epilogue"] is False
        groups = [
            group
            for group in spec.compiler_coverage_groups
            if group.key == "cute_owner_epilogue"
        ]
        assert len(groups) == 1 and groups[0].witnesses
        # Each carrier is a compiler seed whose block may span several
        # warps; a witness whose fold stays within a warp renders as its
        # carrier, and one of them puts the statistics under the owner test.
        guarded = []
        for witness in groups[0].witnesses:
            carrier = witness.carrier.config
            threads = [count for count in carrier["num_threads"] if count]
            assert 0 in carrier["num_threads"] or torch.tensor(threads).prod() > 32
            on = helion.Config.from_dict(carrier | {"cute_owner_epilogue": True})
            guarded.append("_cute_owner_0" in bound.to_code(on))
        assert any(guarded)
        # No fp64 fold: not offered, and rejected.
        other = cpu_bind(_fp32_row_mean, _row_args()).config_spec
        assert not other.cute_owner_epilogue_sites
        assert "cute_owner_epilogue" not in other._flat_fields()
        with pytest.raises(
            helion.exc.InvalidConfig, match="requires an fp64 sum or mean"
        ):
            other.normalize(_row_config(64).config)


@pytest.mark.parametrize("layout", list(_BLOCK_LAYOUTS))
def test_the_block_statistics_end_under_the_owner_test(layout: str) -> None:
    classes = int(layout.split("_")[0])
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(_block_statistics, _block_args())
        code = bound.to_code(_block_config(layout))
        plain = bound.to_code(_block_config(layout, on=False))
    body = _kernel_body(code)
    guard = body[-1]
    assert isinstance(guard, ast.If) and not guard.orelse, code
    test = ast.unparse(guard.test)
    assert test.endswith(f"_lane < {classes}"), test
    # Everything behind the fold: both stores, and no fold or barrier.
    inner = ast.unparse(ast.Module(body=guard.body, type_ignores=[]))
    assert inner.count(".store(") == 2
    assert "sync_threads" not in inner and "_cute_grouped_reduce" not in inner
    assert isinstance(
        body[-2], ast.Assign
    ) and "_cute_grouped_reduce_shared_two_stage" in (ast.unparse(body[-2]))
    # The knob off: the same statements, on every thread.
    plain_body = _kernel_body(plain)
    assert (
        ast.unparse(ast.Module(body=plain_body[len(body) - 1 :], type_ignores=[]))
        == inner
    )
    # ... behind the same sweep and folds; a fold of one class (the serial
    # form) folds on the owner's warp.
    head = ast.unparse(ast.Module(body=body[:-1], type_ignores=[]))
    assert head.count(", owner_fold=True") == (2 if classes == 1 else 0)
    assert ast.unparse(
        ast.Module(body=plain_body[: len(body) - 1], type_ignores=[])
    ) == head.replace(", owner_fold=True", "")


@pytest.mark.parametrize("threads", list(_ROW_LAYOUTS))
def test_the_row_statistics_are_handed_over(threads: int) -> None:
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(_row_normalize, _row_args())
        code = bound.to_code(_row_config(threads))
        plain = bound.to_code(_row_config(threads, on=False))
    body = _kernel_body(code)
    (position,) = [
        index for index, statement in enumerate(body) if isinstance(statement, ast.If)
    ]
    guard = body[position]
    assert isinstance(guard, ast.If)
    assert ast.unparse(guard.test).endswith("< 1")
    inner = ast.unparse(ast.Module(body=guard.body, type_ignores=[]))
    # The statistics behind the second fold (a division and the root) and
    # the store of rstd run under the test.
    assert " / " in inner and "rsqrt" in inner and inner.count(".store(") == 1
    assert inner.count("_cute_owner_0[") == 1 and "_cute_owner_1" not in code
    behind = ast.unparse(ast.Module(body=body[position + 1 :], type_ignores=[]))
    assert behind.startswith("cute.arch.sync_threads()\n")
    # rstd goes through its word; the fp32 mean is a cast of a value bound
    # ahead of the fold, which every thread takes itself behind the handover.
    assert behind.count("cutlass.Float32(_cute_owner_0[") == 1
    assert " / " not in behind and "rsqrt" not in behind
    assert "_cute_owner_0" not in plain


# --------------------------------------------------------------------------
# GPU
# --------------------------------------------------------------------------


def _inputs(shape: tuple[int, ...]) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(11)
    x = torch.randn(shape, dtype=torch.float32, generator=generator)
    special = x.clone()
    # A group with an infinity, one with a NaN, one of equal values (a zero
    # variance) and one of large values.
    flat = special.view(-1, shape[-1]) if len(shape) == 2 else special
    flat[0, ..., 3] = float("inf")
    flat[1, ..., 5] = float("nan")
    flat[2] = 1.5
    flat[3] *= 1e18
    return {"randn": x, "special": special}


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("layout", list(_BLOCK_LAYOUTS))
def test_cuda_the_owners_store_the_kernels_statistics(layout: str) -> None:
    bound = _block_statistics._bind_isolated(_block_args(DEVICE))
    owned = bound.compile_config(_block_config(layout))
    plain = bound.compile_config(_block_config(layout, on=False))
    for name, x in _inputs((_BLOCKS, _ROWS, _CHANNELS)).items():
        got = owned(x.to(DEVICE))
        reference = plain(x.to(DEVICE))
        for value, ref in zip(got, reference, strict=True):
            assert_same_bits(value.cpu(), ref.cpu())
        if name == "randn":
            values = x.double()
            mean = values.mean(dim=1)
            torch.testing.assert_close(got[0].cpu(), mean, rtol=1e-12, atol=1e-15)
            torch.testing.assert_close(
                got[1].cpu(),
                ((values - mean[:, None, :]) ** 2).sum(dim=1),
                rtol=1e-9,
                atol=1e-12,
            )


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("threads", list(_ROW_LAYOUTS))
def test_cuda_every_thread_reads_the_owners_statistics(threads: int) -> None:
    bound = _row_normalize._bind_isolated(_row_args(DEVICE))
    owned = bound.compile_config(_row_config(threads))
    plain = bound.compile_config(_row_config(threads, on=False))
    for name, x in _inputs((_NORM_ROWS, _NORM_COLUMNS)).items():
        got = owned(x.to(DEVICE))
        reference = plain(x.to(DEVICE))
        for value, ref in zip(got, reference, strict=True):
            assert_same_bits(value.cpu(), ref.cpu())
        if name == "randn":
            values = x.double()
            mean = values.mean(dim=1, keepdim=True)
            var = (values * values).mean(dim=1, keepdim=True) - mean * mean
            torch.testing.assert_close(
                got[0].cpu(),
                ((values - mean) * torch.rsqrt(var + 1e-5)).float(),
                rtol=1e-4,
                atol=1e-5,
            )
