"""A reduction over a vectorized lane loop's block that no lane feeds.

``hoist_warp_reduce`` runs a vector lane loop's cross-thread reduce once
per tile on a fold of the lanes' values.  A reduce of a value computed from
a reduce's result and from no value of a lane (``sum(amax(v).expand_as(v))``)
has no fold loop: hoisted, it would reduce its identity; left in the loop,
a lane's partial.  A reduce of a value that reads no lane at all
(``sum(ones_like(v))``, a row operand expanded over the tile) takes the value
of its lane (``lane_value.py``).  Moved out of the lane loop by the lane-loop
split it would combine one value a thread: a reduce that is found there is
refused.  A reduce the pass does not fold (a combine that is none of
``reduce_call.DIRECT_COMBINES``) stays in a loop and gives a lane's partial,
which a lane value computed from it in a hoisted reduce's fold loop reads
for the block's: it is refused, too.  A maximum, a minimum or an ``any``
outside the loop is the value itself and stays."""

from __future__ import annotations

import ast
import textwrap

import pytest
import torch

import helion
from helion import exc
from helion._compiler.ast_read_writes import HELION_VEC_LANE_OF_ATTR
from helion._compiler.cute.fold_lane_reductions import fold_site_identity
from helion._compiler.cute.fold_lane_reductions import (
    refuse_reductions_outside_their_lanes,
)
from helion._compiler.cute.hoist_warp_reduce import hoist_warp_reduce_from_vloop
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import mock_cuda_unavailable
import helion.language as hl

pytestmark = pytest.mark.cpu_only


def _hoist(src: str) -> str:
    body = hoist_warp_reduce_from_vloop(ast.parse(textwrap.dedent(src)).body)
    return ast.unparse(ast.Module(body=body, type_ignores=[]))


# A reduce whose input is computed from a reduce's result and from no value
# of a lane: the result itself, its conversion (how a grouped reduce's result
# reaches the next statement), a value computed from it, the result under the
# name of the lane value it reduced; the same with each reduce that has no
# function in CuTe (a minimum, a product, an ``any``), and with a reduce
# that the pass does not fold (``_combine``, which is no emitted combine) on
# either side.
_REDUCE_OF_A_RESULT = """
for {lane} in cutlass.range_constexpr(4):
    v = cutlass.Float32(_v0[{lane}])
    {first}
    {between}
    s = cutlass.Float32({second})
    acc = acc + s
"""
_MAX = "cutlass.Float32(cute.arch.warp_reduction_max(v, threads_in_group=4))"
_MIN = "cutlass.Float32(cute.arch.warp_reduction(v, _cute_nan_min, threads_in_group=4))"
_SUM = "cute.arch.warp_reduction_sum({}, threads_in_group=4)"
_PRODUCT = "cute.arch.warp_reduction({}, lambda a, b: a * b, threads_in_group=4)"
_MIN_OF = "cute.arch.warp_reduction({}, _cute_nan_min, threads_in_group=4)"
_ANY_OF = "cute.arch.warp_reduction({}, lambda a, b: a | b, threads_in_group=4)"
_OTHER_OF = "cute.arch.warp_reduction({}, _combine, threads_in_group=4)"
_OTHER = f"cutlass.Float32({_OTHER_OF.format('v')})"
_RESULTS_REDUCED = {
    "direct": (f"top = {_MAX}", "pass", _SUM.format("top")),
    "converted": (f"top = {_MAX}", "e = cutlass.Float32(top)", _SUM.format("e")),
    "computed": (f"top = {_MAX}", "e = top * scale", _SUM.format("e")),
    "expression": (f"top = {_MAX}", "pass", _SUM.format("top * scale")),
    "rebound": (f"v = {_MAX}", "e = cutlass.Float32(v)", _SUM.format("e")),
    "bound_anew": (f"top = {_MAX}", "v = cutlass.Float32(top)", _SUM.format("v")),
    "updated": (f"top = {_MAX}", "top *= 2.0", _SUM.format("top")),
    "of_a_minimum": (f"top = {_MIN}", "pass", _SUM.format("top")),
    "product": (f"top = {_MAX}", "pass", _PRODUCT.format("top")),
    "minimum": (f"top = {_MAX}", "pass", _MIN_OF.format("top")),
    "any": (f"top = {_MAX}", "pass", _ANY_OF.format("top")),
    "minimum_of_a_minimum": (f"top = {_MIN}", "pass", _MIN_OF.format("top")),
    "of_an_unfolded": (f"top = {_OTHER}", "pass", _SUM.format("top")),
    "unfolded": (f"top = {_MAX}", "pass", _OTHER_OF.format("top")),
}


def _reduce_of_a_result(form: str, lane: str) -> str:
    first, between, second = _RESULTS_REDUCED[form]
    return _REDUCE_OF_A_RESULT.format(
        lane=lane, first=first, between=between, second=second
    )


# Each form is a way a result reaches a reduce, or another reduce on one
# side.
@pytest.mark.parametrize("form", [*_RESULTS_REDUCED])
def test_a_reduce_of_a_reduce_result_alone_is_refused(form: str) -> None:
    """``sum(amax(v).expand_as(v))``: no statement of a lane binds the sum's
    input, so the fold loops would add nothing to its accumulator (the
    device returned 0), and in the loop it would run once per lane on that
    lane's maximum; so with a statement of the lane behind the reduces,
    which keeps the loop, and in a loop the walk does not enter."""
    src = textwrap.dedent(_reduce_of_a_result(form, "vec_lane_1"))
    with pytest.raises(exc.BackendUnsupported, match="another reduction's result"):
        _hoist(src)
    with pytest.raises(exc.BackendUnsupported, match="another reduction's result"):
        _hoist(src + "    vals.append(_v0[vec_lane_1])\n")
    with pytest.raises(exc.BackendUnsupported, match="another reduction's result"):
        _hoist(f"while flag:\n{textwrap.indent(src, '    ')}")


def test_an_unfolded_reduce_of_a_lane_value_that_reads_a_result_is_refused() -> None:
    """A reduce the pass does not fold, of ``v - amax(v)``, added into a
    carry: it depends on the lane and stands behind the last reduce the
    pass folds, so the loop stays, and each lane would be measured against
    its own maximum.  The check of a loop left in place takes its result
    for a value of the lane and refuses its carry, as it did."""
    src = _REDUCE_OF_A_RESULT.format(
        lane="vec_lane_1",
        first=f"top = {_MAX}",
        between="d = cutlass.Float32(v - top)",
        second=_OTHER_OF.format("d"),
    )
    with pytest.raises(exc.BackendUnsupported, match="one V lane's partial"):
        _hoist(src)


@pytest.mark.parametrize("first", [_MAX, _MIN], ids=["maximum", "minimum"])
@pytest.mark.parametrize(
    "second", [_SUM, _MIN_OF, _PRODUCT, _ANY_OF], ids=["sum", "min", "prod", "any"]
)
def test_a_reduce_of_a_lane_value_that_reads_a_reduce_result_hoists(
    first: str, second: str
) -> None:
    """``sum(v - amax(v))``, ``amin(v - amax(v))``: a statement of the lane
    binds the second reduce's input, and its fold loop reads the block's
    extremum."""
    src = _REDUCE_OF_A_RESULT.format(
        lane="vec_lane_1",
        first=f"top = {first}",
        between="d = cutlass.Float32(v - top)",
        second=second.format("d"),
    )
    hoisted = _hoist(src)
    assert "top = " + first.replace("(v,", "(_helion_vfold_acc_0,") in hoisted
    assert second.format("_helion_vfold_acc_1") in hoisted
    assert "(v - top)" in hoisted[hoisted.index("top = ") :]


def test_a_lane_value_that_reads_a_reduce_the_pass_does_not_fold_is_refused() -> None:
    """The sum of ``v`` less a reduce of ``v`` that the pass does not fold:
    that reduce would run once per lane in the sum's fold loop, and each
    element would lose its lane's share.  One that a carry of its own
    combines is in no reduce's input: that loop stays as written, as it
    did."""
    src = _REDUCE_OF_A_RESULT.format(
        lane="vec_lane_1",
        first=f"top = {_OTHER}",
        between="d = cutlass.Float32(v - top)",
        second=_SUM.format("d"),
    )
    with pytest.raises(exc.BackendUnsupported, match="cannot be hoisted"):
        _hoist(src)
    carried = _REDUCE_OF_A_RESULT.format(
        lane="vec_lane_1",
        first=f"top = {_OTHER}",
        between="low = low if low < top else top",
        second=_SUM.format("v"),
    )
    assert _hoist(carried) == ast.unparse(ast.parse(textwrap.dedent(carried)))


@pytest.mark.parametrize(
    "store", ["vals.append(d)", "(out.iterator + vec_lane_1).store(d)"]
)
def test_a_partial_of_a_reduce_the_pass_does_not_fold_stored_per_element_is_refused(
    store: str,
) -> None:
    """``v`` less a reduce of ``v`` that the pass does not fold, stored: in
    a loop left in place that reduce's result is a lane's share, which each
    element would lose.  One that only a carry combines stays, also under a
    branch and stored to one address from every lane (the last lane stores
    the tile's).  The reduce of a value bound anew from none of the lane is
    a lane's share all the same, and the entry computed from it is refused
    (``_stores_a_partial``)."""
    src = f"""
    for vec_lane_1 in cutlass.range_constexpr(4):
        v = cutlass.Float32(_v0[vec_lane_1])
        top = {_OTHER}
        d = v - top
        {store}
    """
    with pytest.raises(exc.BackendUnsupported, match="cannot be hoisted"):
        _hoist(src)
    carried = f"""
    for vec_lane_1 in cutlass.range_constexpr(4):
        v = cutlass.Float32(_v0[vec_lane_1])
        if flag:
            top = {_OTHER}
            low = low if low < top else top
        vals.append(v)
    """
    assert _hoist(carried) == ast.unparse(ast.parse(textwrap.dedent(carried)))
    one_address = f"""
    for vec_lane_1 in cutlass.range_constexpr(4):
        v = cutlass.Float32(_v0[vec_lane_1])
        top = {_OTHER}
        low = low if low < top else top
        (out1.iterator + row).store(low)
    """
    assert _hoist(one_address) == ast.unparse(ast.parse(textwrap.dedent(one_address)))
    bound_anew = f"""
    for vec_lane_1 in cutlass.range_constexpr(4):
        v = cutlass.Float32(_v0[vec_lane_1])
        x = v
        v = gain
        top = cutlass.Float32({_OTHER_OF.format("v")})
        d = x - top
        vals.append(d)
    """
    with pytest.raises(exc.BackendUnsupported, match="one V lane's partial"):
        _hoist(bound_anew)


def test_a_reduce_the_pass_does_not_fold_of_a_carried_partial_is_refused() -> None:
    """A reduce the pass does not fold, of ``v`` less the maximum of the
    lanes before: the maximum reaches it through a value the loop carries,
    and the statement of the lane behind the folded reduce keeps the loop.
    A minimum, which the pass folds, hoists with the maximum: the carry is
    read once, ahead of both."""
    src = f"""
    for vec_lane_1 in cutlass.range_constexpr(4):
        previous = top
        v = cutlass.Float32(_v0[vec_lane_1])
        m = {_MAX}
        d = cutlass.Float32(v - previous)
        s = cutlass.Float32({_OTHER_OF.format("d")})
        low = low if low < s else s
        top = top if top > m else m
    """
    with pytest.raises(exc.BackendUnsupported, match="reads a lane's partial"):
        _hoist(src)
    hoisted = _hoist(src.replace(_OTHER_OF.format("d"), _MIN_OF.format("d")))
    assert hoisted.startswith("previous = top\n")
    assert _MIN_OF.format("_helion_vfold_acc_1") in hoisted
    # The reduce of a value of the lane and its own carry reads no folded
    # reduce's result: as before.
    own = src.replace("cutlass.Float32(v - previous)", "v if v < low else low")
    assert _hoist(own) == ast.unparse(ast.parse(textwrap.dedent(own)))


@pytest.mark.parametrize("form", [*_RESULTS_REDUCED])
def test_another_constexpr_loop_keeps_a_reduce_of_a_reduce_result(form: str) -> None:
    """A constexpr loop that is no vector lane loop reduces once per
    iteration by design: it stays as written, with no fold of nothing."""
    src = _reduce_of_a_result(form, "chunk")
    assert _hoist(src) == ast.unparse(ast.parse(textwrap.dedent(src)))


# A tile loop around a lane loop and its V-loop.  ``head`` stands at the
# tile's head, where the lane-loop split leaves a statement that reads no
# lane value; ``lane`` in the lane loop, ``vector`` in its V-loop.
_TILE = """
for tile_offset_1 in range(0, 1024, 256):
    {head}
    for lane_1 in range(2):
        {lane}
        for vec_lane_1 in cutlass.range_constexpr(8):
            v = cutlass.Float32(_v0[vec_lane_1])
            {vector}
"""
_GROUPED = (
    "_cute_grouped_reduce_shared_two_stage({value}, '{op}', cutlass.Float32(0.0), "
    "strided_lane, strided_lane_in_group, strided_lane_mod_pre, pre=1, "
    "group_span=64, group_count=1)"
)
_REDUCES_OF_FULL = {
    "sum": "cute.arch.warp_reduction_sum(full, threads_in_group=32)",
    "grouped_sum": _GROUPED.format(value="full", op="sum"),
    "product": "cute.arch.warp_reduction(full, lambda a, b: a * b, threads_in_group=32)",
    "max": "cute.arch.warp_reduction_max(full, threads_in_group=32)",
    "min": "cute.arch.warp_reduction_min(full, threads_in_group=32)",
    "grouped_max": _GROUPED.format(value="full", op="max"),
    "nan_min": "cute.arch.warp_reduction(full, _cute_nan_min, threads_in_group=32)",
    "any": "cute.arch.warp_reduction(full, lambda a, b: a | b, threads_in_group=32)",
    "grouped_any": _GROUPED.format(value="full", op="any"),
}
# The reductions that are the same over one copy a thread as over the block.
_IDEMPOTENT = ("max", "min", "grouped_max", "nan_min", "any", "grouped_any")


def _refuse_outside(
    place: str,
    reduce: str,
    recorded: dict[str, list[str]],
    vloop_of: str | None = None,
) -> None:
    """``refuse_reductions_outside_their_lanes`` of ``_TILE`` with ``n =
    <reduce>`` at ``place`` and the calls of ``recorded`` as the fold sites
    of their lane variables; the V-loop is marked as walking ``vloop_of``."""
    places = dict.fromkeys(("head", "lane", "vector"), "pass")
    places[place] = f"n = cutlass.Float32({reduce})"
    body = ast.parse(textwrap.dedent(_TILE.format(**places))).body
    for node in ast.walk(ast.Module(body=body, type_ignores=[])):
        if isinstance(node, ast.For) and vloop_of is not None:
            if isinstance(node.target, ast.Name) and node.target.id == "vec_lane_1":
                setattr(node, HELION_VEC_LANE_OF_ATTR, vloop_of)
    refuse_reductions_outside_their_lanes(
        body,
        {
            lane: {fold_site_identity(call) for call in calls}
            for lane, calls in recorded.items()
        },
    )


@pytest.mark.parametrize("kind", [*_REDUCES_OF_FULL])
def test_a_reduction_of_a_lane_loops_block_outside_the_loop_is_refused(
    kind: str,
) -> None:
    """``torch.sum(torch.ones_like(v), dim=-1)``: the reduce reads no lane
    value, the lane-loop split leaves it at the tile's head, and there it
    combines one value a thread where the block has one for every element
    (the device returned 512 for 4096).  A maximum, a minimum or an
    ``any`` of such a value is the value."""
    reduce = _REDUCES_OF_FULL[kind]
    recorded = {"lane_1": [reduce]}
    if kind in _IDEMPOTENT:
        _refuse_outside("head", reduce, recorded)
    else:
        with pytest.raises(exc.BackendUnsupported, match="left outside the loop"):
            _refuse_outside("head", reduce, recorded)
    # In its lane loop's V-loop the lanes feed it.
    _refuse_outside("vector", reduce, recorded)


def test_a_reduction_outside_its_lanes_is_told_by_its_lane_and_its_input() -> None:
    reduce = _REDUCES_OF_FULL["sum"]
    # Another lane loop's reduction: lane_1's loop is not its own.
    with pytest.raises(exc.BackendUnsupported, match="left outside the loop"):
        _refuse_outside("vector", reduce, {"lane_2": [reduce]})
    # A V-loop marked as walking that lane is its own, with no lane loop
    # of that name around it.
    _refuse_outside("vector", reduce, {"lane_2": [reduce]}, vloop_of="lane_2")
    # A reduce of that shape over another value is a reduction of another
    # block, which the record does not hold.
    other = reduce.replace("full", "row_total")
    _refuse_outside("head", other, {"lane_1": [reduce]})
    _refuse_outside("head", reduce, {})


def _count_rows(
    x: torch.Tensor, gain: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = x.shape
    total = torch.empty([m], dtype=torch.float32, device=x.device)
    other = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        more = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            more = more + torch.sum(torch.ones_like(v), dim=-1)
            acc = acc + torch.sum(v, dim=-1)
        total[tile_m] = acc
        other[tile_m] = more
    return total, other


def _gain_rows(
    x: torch.Tensor, gain: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = x.shape
    total = torch.empty([m], dtype=torch.float32, device=x.device)
    other = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        more = hl.zeros([tile_m], dtype=torch.float32)
        g = gain[tile_m]
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            more = more + torch.sum(g[:, None].expand_as(v), dim=-1)
            acc = acc + torch.sum(v, dim=-1)
        total[tile_m] = acc
        other[tile_m] = more
    return total, other


def _top_gain_rows(
    x: torch.Tensor, gain: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = x.shape
    total = torch.empty([m], dtype=torch.float32, device=x.device)
    other = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        more = hl.zeros([tile_m], dtype=torch.float32)
        g = gain[tile_m]
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            more = more + torch.amax(g[:, None].expand_as(v), dim=-1)
            acc = acc + torch.sum(v, dim=-1)
        total[tile_m] = acc
        other[tile_m] = more
    return total, other


def _any_gain_rows(
    x: torch.Tensor, gain: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = x.shape
    total = torch.empty([m], dtype=torch.float32, device=x.device)
    other = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        more = hl.zeros([tile_m], dtype=torch.float32)
        g = gain[tile_m]
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            more = more + torch.any(g[:, None].expand_as(v) > 0, dim=-1).to(
                torch.float32
            )
            acc = acc + torch.sum(v, dim=-1)
        total[tile_m] = acc
        other[tile_m] = more
    return total, other


def _sum_of_max_rows(
    x: torch.Tensor, gain: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = x.shape
    total = torch.empty([m], dtype=torch.float32, device=x.device)
    other = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        more = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            more = more + torch.sum(torch.amax(v, dim=-1)[:, None].expand_as(v), dim=-1)
            acc = acc + torch.sum(v, dim=-1)
        total[tile_m] = acc
        other[tile_m] = more
    return total, other


def _sum_of_min_rows(
    x: torch.Tensor, gain: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = x.shape
    total = torch.empty([m], dtype=torch.float32, device=x.device)
    other = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        more = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            more = more + torch.sum(torch.amin(v, dim=-1)[:, None].expand_as(v), dim=-1)
            acc = acc + torch.sum(v, dim=-1)
        total[tile_m] = acc
        other[tile_m] = more
    return total, other


def _prod_of_max_rows(
    x: torch.Tensor, gain: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = x.shape
    total = torch.empty([m], dtype=torch.float32, device=x.device)
    other = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        more = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            more = more + torch.prod(
                torch.amax(v, dim=-1)[:, None].expand_as(v), dim=-1
            )
            acc = acc + torch.sum(v, dim=-1)
        total[tile_m] = acc
        other[tile_m] = more
    return total, other


def _min_of_max_rows(
    x: torch.Tensor, gain: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = x.shape
    total = torch.empty([m], dtype=torch.float32, device=x.device)
    other = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        more = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            more = more + torch.amin(
                torch.amax(v, dim=-1)[:, None].expand_as(v), dim=-1
            )
            acc = acc + torch.sum(v, dim=-1)
        total[tile_m] = acc
        other[tile_m] = more
    return total, other


def _any_of_max_rows(
    x: torch.Tensor, gain: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = x.shape
    total = torch.empty([m], dtype=torch.float32, device=x.device)
    other = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        more = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            more = more + torch.any(
                (torch.amax(v, dim=-1) > 0)[:, None].expand_as(v), dim=-1
            ).to(torch.float32)
            acc = acc + torch.sum(v, dim=-1)
        total[tile_m] = acc
        other[tile_m] = more
    return total, other


def _sum_below_min_rows(
    x: torch.Tensor, gain: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = x.shape
    total = torch.empty([m], dtype=torch.float32, device=x.device)
    other = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        more = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            more = more + torch.sum(v - torch.amin(v, dim=-1)[:, None], dim=-1)
            acc = acc + torch.sum(v, dim=-1)
        total[tile_m] = acc
        other[tile_m] = more
    return total, other


def _any_below_max_rows(
    x: torch.Tensor, gain: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = x.shape
    total = torch.empty([m], dtype=torch.float32, device=x.device)
    other = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        more = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            more = more + torch.any(v < torch.amax(v, dim=-1)[:, None], dim=-1).to(
                torch.float32
            )
            acc = acc + torch.sum(v, dim=-1)
        total[tile_m] = acc
        other[tile_m] = more
    return total, other


# One warp a row with eight vector lanes a thread (the direct warp reduce),
# the same on two warps (the grouped reduce, whose result reaches the next
# reduce through a conversion), and the scalar lanes that every kernel keeps.
_LANE_LAYOUTS = {
    "v8": (8, 32, 256),
    "v8_two_warps": (8, 64, 512),
    "scalar": (1, 32, 256),
}
_OF_A_RESULT = "another reduction's result"
# Each kernel at a layout, with the refusal it gets or the reduce it keeps
# where it compiles.  The kernels: a sum, a maximum and an ``any`` of a value
# that no lane reads, and a count; reduces of the
# tile's extremum that no lane feeds (a sum, a sum of the minimum, a
# product, a minimum and an ``any``); a sum of a lane value that reads the
# minimum, and an ``any`` of a lane value that reads the maximum, whose
# fold loops read the hoisted extremum.  The layouts: one warp and two for
# each, since the reduces of one warp and the grouped ones are told apart,
# and the scalar lanes of the two forms that a device returned wrong values
# for.
_LANE_FREE_REDUCTIONS = [
    (_count_rows, "v8", "warp_reduction_sum(_helion_vfold_acc_0,"),
    (_count_rows, "v8_two_warps", "(_helion_vfold_acc_0, 'sum'"),
    (_count_rows, "scalar", ""),
    (_gain_rows, "v8", "warp_reduction_sum(_helion_vfold_acc_0,"),
    (_gain_rows, "v8_two_warps", "(_helion_vfold_acc_0, 'sum'"),
    (_top_gain_rows, "v8", "warp_reduction_max(_helion_vfold_acc_0,"),
    (_top_gain_rows, "v8_two_warps", "(_helion_vfold_acc_0, 'max'"),
    (_any_gain_rows, "v8", "lambda a, b: a | b"),
    (_any_gain_rows, "v8_two_warps", "'any'"),
    (_sum_of_max_rows, "v8", _OF_A_RESULT),
    (_sum_of_max_rows, "v8_two_warps", _OF_A_RESULT),
    (_sum_of_max_rows, "scalar", ""),
    (_sum_of_min_rows, "v8", _OF_A_RESULT),
    (_sum_of_min_rows, "v8_two_warps", _OF_A_RESULT),
    (_prod_of_max_rows, "v8", _OF_A_RESULT),
    (_prod_of_max_rows, "v8_two_warps", _OF_A_RESULT),
    (_min_of_max_rows, "v8", _OF_A_RESULT),
    (_min_of_max_rows, "v8_two_warps", _OF_A_RESULT),
    (_any_of_max_rows, "v8", _OF_A_RESULT),
    (_any_of_max_rows, "v8_two_warps", _OF_A_RESULT),
    (_sum_below_min_rows, "v8", "warp_reduction(_helion_vfold_acc_0, _cute_nan_min"),
    (_sum_below_min_rows, "v8_two_warps", "(_helion_vfold_acc_0, 'min'"),
    (_any_below_max_rows, "v8", "(_helion_vfold_acc_1, lambda a, b: a | b"),
    (_any_below_max_rows, "v8_two_warps", "'any'"),
]


def _render(
    function: object,
    layout: str,
    dtype: torch.dtype = torch.float32,
    columns: int = 1024,
) -> str:
    vector, threads, block = _LANE_LAYOUTS[layout]
    x = torch.empty(4, columns, dtype=dtype)
    gain = torch.empty(4, dtype=torch.float32)
    config = helion.Config(
        block_sizes=[1, block],
        num_threads=[0, threads],
        cute_vector_widths=[1, vector],
    )
    kernel = helion.kernel(
        function, backend="cute", static_shapes=True, autotune_effort="none"
    )
    with (
        mock_cuda_unavailable(),
        cpu_render_target(reduction_smem_budget_bytes=232448),
    ):
        bound = cpu_bind(kernel, (x, gain))
        return bound.to_code(bound.config_spec.normalized_config(config))


@pytest.mark.parametrize(
    ("function", "layout", "outcome"),
    _LANE_FREE_REDUCTIONS,
    ids=[f"{f.__name__[1:-5]}-{layout}" for f, layout, _ in _LANE_FREE_REDUCTIONS],
)
def test_a_reduction_that_no_lane_feeds_at_vector_lanes(
    function: object, layout: str, outcome: str
) -> None:
    """A reduction over the tile of a value that is the same in every lane:
    a count of the tile's elements or a row operand expanded over the tile
    folds one value a lane; the tile's extremum expanded over it is
    refused, where it would fold nothing.  A reduce of a lane value that
    reads the tile's extremum compiles, and so does each kernel at scalar
    lanes."""
    if outcome == _OF_A_RESULT:
        with pytest.raises(exc.BackendUnsupported, match=outcome):
            _render(function, layout)
    else:
        assert outcome in _render(function, layout)


@pytest.mark.parametrize("function", [_gain_rows, _top_gain_rows, _any_gain_rows])
@pytest.mark.parametrize("layout", ["v8", "v8_two_warps"])
def test_a_reduction_that_no_lane_feeds_over_a_partial_tile(
    function: object, layout: str
) -> None:
    """The last tile of 1000 columns ends past them, and each lane tells
    whether its element is one.  Without a value of the lane the maximum of a
    row operand had no loop to stand in: it was refused here."""
    assert "_cute_lane_value(" in _render(function, layout, columns=1000)


def test_an_integer_sum_of_the_tiles_maximum_is_refused_on_two_warps() -> None:
    """The grouped sum of an int32 value reduces a conversion of it
    (``cutlass.Int64(amax)``), which is no name: the check reads the
    expression."""
    with pytest.raises(exc.BackendUnsupported, match=_OF_A_RESULT):
        _render(_sum_of_max_rows, "v8_two_warps", torch.int32)


@helion.kernel(backend="cute", static_shapes=True)
def _rows_above_their_minimum(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    bn = hl.register_block_size(n)
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n, block_size=bn):
            v = x[tile_m, tile_n]
            out[tile_m, tile_n] = v - torch.amin(v, dim=-1, keepdim=True)
    return out


def test_a_tile_minimum_read_per_element_is_not_split_by_vector_lanes() -> None:
    """Four threads hold a 16-column tile as four vector lanes: the minimum
    folds the lanes and runs once a tile, and the store behind it runs in
    a lane loop of its own, each element less the tile's minimum."""
    x = torch.empty(64, 64, dtype=torch.float32)
    config = helion.Config(
        block_sizes=[16, 1], num_threads=[4, 1], cute_vector_widths=[4, 1]
    )
    with mock_cuda_unavailable(), cpu_render_target():
        bound = cpu_bind(_rows_above_their_minimum, (x,))
        code = bound.to_code(bound.config_spec.normalized_config(config))
    assert "warp_reduction(v" not in code
    # The reduce, then the lane loop behind it, whose body holds every store.
    lines = code.splitlines()
    fold = "warp_reduction(_helion_vfold_acc_0, _cute_nan_min"
    reduce = next(i for i, line in enumerate(lines) if fold in line)
    loop = next(
        i for i in range(reduce, len(lines)) if "cutlass.range_constexpr(" in lines[i]
    )
    appends = [
        i for i, line in enumerate(lines) if "_tile_store_vals_0_0.append(" in line
    ]
    assert appends and appends[0] > loop
    depth = len(lines[loop]) - len(lines[loop].lstrip())
    body = [line for line in lines[loop + 1 : appends[-1] + 1] if line.strip()]
    assert all(len(line) - len(line.lstrip()) > depth for line in body)
