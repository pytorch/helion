"""One lane of a vectorized tile taken for the whole of it.

A value that is the same in every lane, stored over the tile beside a
reduction of the tile (``out[tile] = amax(v).expand_as(v)``), reaches its
packet store through an append that reads no lane value.
``hoist_warp_reduce`` runs such a statement once behind the hoisted loop,
so the store took a list of one lane: the config is refused.  In a loop
that stays in place the append runs once a lane, and is refused where its
value is computed from a lane's partial; so is a write to memory at an
address of the lane: the element that a tensor which takes no packet store
gets, and the element an atomic adds to.  A store at an address that is the
same in every lane (a row output written inside the sweep) keeps the last
lane's value: it is refused for a partial too, but for the carry as the
lane ends, which the last lane stores as the statement behind the loop
would.  An ``hl.atomic_add`` whose
value spans the lane's axis adds once for each element wherever it goes:
beside a reduction over the lane's own block it is refused where the hoist
would run it once, and where it would add a lane's partial.

The bounded reduction sequences' variant walks a cached lane under a counter
of the cache, where the lane fold finds no loop of the lane, and a reduce
that the lane-reduce collapse left in the loop stays once a lane.  The
variant is declined for it; the kernel keeps the code it has without the
sequence."""

from __future__ import annotations

import ast
import functools
import textwrap
import types

import pytest
import torch

import helion
from helion import exc
from helion._compiler.ast_read_writes import HELION_ATOMIC_ADD_VALUE_LANES_ATTR
from helion._compiler.cute.bounded_cache_codegen import BoundedCacheRequest
from helion._compiler.cute.fold_lane_reductions import fold_site_identity
from helion._compiler.cute.hoist_warp_reduce import _count_name_reads
from helion._compiler.cute.hoist_warp_reduce import hoist_warp_reduce_from_vloop
from helion._compiler.cute.hoist_warp_reduce import names_read
from helion._compiler.cute.hoist_warp_reduce import reduce_left_once_a_lane
from helion._compiler.cute.passes.pipeline import DEVICE_BODY_PASSES
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import mock_cuda_unavailable
import helion.language as hl

pytestmark = pytest.mark.cpu_only

_COLLECTED_ONCE = "appends a lane's entry to a list"
_PARTIAL_COLLECTED = "appended to a list from one V lane's partial"
_PARTIAL_STORED = "stored at an address of the lane from one V lane's partial"
_PARTIAL_LEFT = "is stored at an address that is the same in every lane"
_PARTIAL_ADDED = "an atomic adds a value computed from one V lane's partial"
# The check ahead of these (``_per_lane_reduce_escape``), which answers
# first for a reduce the pass folds whose result a compound statement or a
# store reads, where it reads the loop's targets.
_PARTIAL_READ = "a statement other than an assignment reads one V lane's partial"
_ADDED_ONCE = "adds a value for each element of the lane"


def _hoist(
    src: str,
    renames: dict[str, str] | None = None,
    *,
    loads: bool = False,
    adds_over: str | None = None,
    own_block: str | None = None,
    running: str | None = None,
) -> str:
    """``loads`` gives every name a Load context, which a generated target
    may carry.  ``adds_over`` names the lane loop that the atomic adds are
    recorded for, as the lowering records an ``hl.atomic_add`` whose update
    value spans that loop's tile axis.  ``own_block`` is the reduce call
    recorded as a reduction over the block of the loop ``vec_lane_1``, and
    ``running`` the name recorded as a matmul fallback's running sum."""
    body = ast.parse(textwrap.dedent(src)).body
    for node in ast.walk(ast.Module(body=body, type_ignores=[])):
        if loads and isinstance(node, (ast.Name, ast.Subscript, ast.Attribute)):
            node.ctx = ast.Load()
        if (
            adds_over is not None
            and isinstance(node, ast.Call)
            and ast.unparse(node.func) == "cute.arch.atomic_add"
        ):
            setattr(node, HELION_ATOMIC_ADD_VALUE_LANES_ATTR, frozenset({adds_over}))
    sites = {"vec_lane_1": {fold_site_identity(own_block)}} if own_block else {}
    body = hoist_warp_reduce_from_vloop(
        body,
        rename_groups=renames,
        own_block_sites=sites,
        running_sum_accumulators={running} if running else None,
    )
    return ast.unparse(ast.Module(body=body, type_ignores=[]))


# A lane loop whose reduce hoists, with a packet store's list filled by a
# statement ahead of the reduce or behind it.
_STORED_BESIDE_A_REDUCE = """
vals = []
for {lane} in cutlass.range_constexpr(4):
    v = cutlass.Float32(_v0[{lane}])
    {ahead}
    top = cutlass.Float32(cute.arch.warp_reduction_max(v, threads_in_group=4))
    acc = acc + top
    {behind}
_cute_store_u32_vec(out.iterator, vals)
"""
_BITS = "cutlass.Float32({}).bitcast(cutlass.Uint32)"
# The appends that read no value of a lane: the reduce's result, a value
# computed from it, the carry, a constant ahead of the reduce, the result
# under a branch and under a loop.
_LANE_FREE_APPENDS = {
    "result": ("pass", f"vals.append({_BITS.format('top')})"),
    "computed": ("pass", f"gap = top - bias\n    vals.append({_BITS.format('gap')})"),
    "carry": ("pass", f"vals.append({_BITS.format('acc')})"),
    "constant": (f"vals.append({_BITS.format('3.0')})", "pass"),
    "branch": ("pass", "if flag:\n        vals.append(top)"),
    "loop": ("pass", "for step in range(1):\n        vals.append(top)"),
}


@pytest.mark.parametrize("form", [*_LANE_FREE_APPENDS])
def test_an_append_that_reads_no_lane_is_refused_behind_a_hoisted_loop(
    form: str,
) -> None:
    """The hoist would run it once for the four lanes, and the packet store
    behind the loop would take a list of one."""
    ahead, behind = _LANE_FREE_APPENDS[form]
    src = _STORED_BESIDE_A_REDUCE.format(lane="vec_lane_1", ahead=ahead, behind=behind)
    with pytest.raises(exc.BackendUnsupported, match=_COLLECTED_ONCE):
        _hoist(src)


def test_an_append_of_a_lane_value_runs_in_the_fold_loop() -> None:
    """The twins: a lane's own value is appended once a lane in the fold
    loop, and the loop without a store hoists as it did."""
    lane_value = f"vals.append({_BITS.format('v')})"
    for ahead in (lane_value, "pass"):
        src = _STORED_BESIDE_A_REDUCE.format(
            lane="vec_lane_1", ahead=ahead, behind="pass"
        )
        body = ast.parse(_hoist(src)).body
        (at,) = [i for i, stmt in enumerate(body) if isinstance(stmt, ast.For)]
        assert ("vals.append" in ast.unparse(body[at])) == (ahead != "pass")
        assert "warp_reduction_max(_helion_vfold_acc_0" in ast.unparse(body[at + 1])


def test_a_loop_that_stays_keeps_an_append_that_reads_no_lane() -> None:
    """Only a loop the hoist would replace runs the append once: another
    constexpr loop keeps its reduce with it, and a vector lane loop under a
    ``while``, which the hoist does not replace, stays as written."""
    ahead, behind = _LANE_FREE_APPENDS["constant"]
    token = _STORED_BESIDE_A_REDUCE.format(lane="token", ahead=ahead, behind=behind)
    assert _hoist(token) == ast.unparse(ast.parse(textwrap.dedent(token)))
    looped = "while flag:" + textwrap.indent(
        _STORED_BESIDE_A_REDUCE.format(lane="vec_lane_1", ahead=ahead, behind=behind),
        "    ",
    )
    assert _hoist(looped) == ast.unparse(ast.parse(looped))


_MAX_OF_V = "cute.arch.warp_reduction_max(v, threads_in_group=4)"
# A loop whose sum hoists, or stays for the statement ahead of it.
_ADDED_BESIDE_A_SUM = """
for vec_lane_1 in cutlass.range_constexpr(4):
    v = cutlass.Float32(_v0[vec_lane_1])
    {ahead}
    part = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=4))
    acc = acc + part
    {behind}
"""


def _added_once_behind_the_fold_loop(hoisted: str) -> bool:
    body = ast.parse(hoisted).body
    (at,) = [i for i, stmt in enumerate(body) if isinstance(stmt, ast.For)]
    behind = ast.unparse(ast.Module(body=body[at + 1 :], type_ignores=[]))
    return (
        "atomic_add" not in ast.unparse(body[at])
        and behind.count("atomic_add") == 1
        and "_helion_vfold_acc_0" in behind
    )


def test_an_add_for_each_element_that_reads_no_lane_is_refused_behind_a_hoisted_loop() -> (
    None
):
    """An atomic add of the reduce's result that the lowering records for
    the loop's lane, beside a reduction over the loop's own block: the
    program adds it for each element of the lane, and the hoist would run
    it once, alone or under a branch.  The twins hoist as they did and run
    the add once behind the fold loop.  The add of the maximum recorded
    for another lane loop or for none is no add for each element of this
    lane.  The add of a sum in a loop that holds no reduction over its own
    block, or another one than its reduce, is of a reduction over another
    block, which the fold adds up across the lanes where the hoist gets
    the loop without the lowering's record of another block's lanes
    (``unfoldable_vec_lanes``); a matmul's sum over K carries that record
    and stays in its lanes."""
    once = _ATOMIC.format("count.iterator + row", "top")
    src = _STORED_BESIDE_A_REDUCE.format(lane="vec_lane_1", ahead="pass", behind=once)
    guarded = _STORED_BESIDE_A_REDUCE.format(
        lane="vec_lane_1", ahead="pass", behind=f"if flag:\n        {once}"
    )
    for refused in (src, guarded):
        with pytest.raises(exc.BackendUnsupported, match=_ADDED_ONCE):
            _hoist(refused, adds_over="vec_lane_1", own_block=_MAX_OF_V)
    for lane in ("lane_0", None):
        assert _added_once_behind_the_fold_loop(
            _hoist(src, adds_over=lane, own_block=_MAX_OF_V)
        )
    summed = _ADDED_BESIDE_A_SUM.format(
        ahead="pass", behind=_ATOMIC.format("count.iterator + row", "part")
    )
    for own_block in (None, _SUM_OF.format("w")):
        assert _added_once_behind_the_fold_loop(
            _hoist(summed, adds_over="vec_lane_1", own_block=own_block)
        )
    with pytest.raises(exc.BackendUnsupported, match=_ADDED_ONCE):
        _hoist(summed, adds_over="vec_lane_1", own_block=_SUM_OF.format("v"))


def test_an_add_of_a_lanes_own_value_keeps_its_loop() -> None:
    """The twin with a value of the lane: the add ahead of the sum keeps
    the loop as written, the sum in it, once a lane into its carry."""
    own = _ADDED_BESIDE_A_SUM.format(
        ahead=_ATOMIC.format("count.iterator + row", "v"), behind="pass"
    )
    hoisted = _hoist(own, adds_over="vec_lane_1", own_block=_SUM_OF.format("v"))
    assert hoisted == ast.unparse(ast.parse(own))


# A lane loop that a statement of the lane behind its reduce keeps in place
# (the store of ``v * 2``), with a second packet store's list filled ahead
# of the reduce or behind it.  ``total`` is carried: read through its copy,
# bound as ``total_1``, which the final rename merges with it (as it does
# ``index_1`` with ``index``).
_STORED_IN_A_LOOP_THAT_STAYS = """
vals = []
kept = []
for vec_lane_1 in cutlass.range_constexpr(4):
    total_copy = total
    v = cutlass.Float32(_v0[vec_lane_1])
    {ahead}
    part = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=4))
    total_1 = total_copy + part
    kept.append(cutlass.Float32(v * 2.0).bitcast(cutlass.Uint32))
    {behind}
_cute_store_u32_vec(aux.iterator, kept)
_cute_store_u32_vec(out.iterator, vals)
"""
_CARRIED = {"total_1": "total", "index_1": "index", "other_1": "other"}
# The spellings a list of a loop that stays is read in: as written, with the
# final rename giving the loop's lane variable another name, and with every
# target in a Load context.  The names are read by their places and as the
# final rename leaves them, so the verdict is the same in each.
_SPELLINGS = (({}, False), ({"vec_lane_1": "vec_lane_alias"}, False), ({}, True))
_MIN_OF = "cute.arch.warp_reduction({}, _cute_nan_min, threads_in_group=4)"
_SUM_OF = "cute.arch.warp_reduction_sum({}, threads_in_group=4)"
_PROD_OF = "cute.arch.warp_reduction({}, lambda a, b: a * b, threads_in_group=4)"
# A reduce the pass does not fold: ``_combine`` is no emitted combine.
_UNFOLDED_OF = "cute.arch.warp_reduction({}, _combine, threads_in_group=4)"
_AT_THE_LANE = "(out.iterator + vec_lane_1).store({})"
_ATOMIC = "cute.arch.atomic_add(({}).llvm_ptr, val={}, sem='relaxed')"


def _lines(*lines: str) -> str:
    """Statements of the lane body, one a line."""
    return "\n    ".join(lines)


def _refused(
    src: str,
    renames: dict[str, str],
    reason: str,
    adds_over: str | None = None,
    own_block: str | None = None,
    ahead: bool = False,
) -> None:
    """``ahead``: the check ahead answers (``_PARTIAL_READ``) in the
    spellings whose targets it reads."""
    for lane, loads in _SPELLINGS:
        expected = _PARTIAL_READ if ahead and not loads else reason
        with pytest.raises(exc.BackendUnsupported, match=expected):
            _hoist(
                src,
                {**renames, **lane},
                loads=loads,
                adds_over=adds_over,
                own_block=own_block,
            )


def _stays(
    src: str,
    renames: dict[str, str],
    adds_over: str | None = None,
    own_block: str | None = None,
) -> None:
    for lane, loads in _SPELLINGS:
        assert _hoist(
            src,
            {**renames, **lane},
            loads=loads,
            adds_over=adds_over,
            own_block=own_block,
        ) == ast.unparse(ast.parse(src))


# The appends computed from a lane's partial, one a rule of the reading.
# Ahead of the reduce or behind it:
_PARTIAL_APPENDS = {
    # the reduce's result, a value computed from it, the carry behind its
    # update
    "result": ("pass", f"vals.append({_BITS.format('part')})"),
    "computed": ("pass", _lines("gap = part - bias", "vals.append(gap)")),
    "carry": ("pass", f"vals.append({_BITS.format('total_1')})"),
    # a reduce in the append itself and in an augmented assignment
    "inlined": ("pass", f"vals.append({_BITS.format(_SUM_OF.format('v'))})"),
    "augmented": (
        _lines("gap = bias", f"gap += {_PROD_OF.format('bias')}", "vals.append(gap)"),
        "pass",
    ),
    # a partial that an augmented assignment updates
    "augmented_behind": (
        "pass",
        _lines("gap = part", "gap += bias", "vals.append(gap)"),
    ),
    # a reduce of a fragment filled at the lane's index
    "element_at_the_lanes_index": (
        _lines(
            "frag[vec_lane_1] = bias",
            f"low = {_MIN_OF.format('frag[0]')}",
            "vals.append(low)",
        ),
        "pass",
    ),
    # through an element of a fragment, and a reduce of a fragment that
    # holds the lane's value
    "element": ("pass", _lines("frag[0] = part", "vals.append(frag[0])")),
    "reduced_element": (
        _lines("frag[0] = v", f"low = {_MIN_OF.format('frag[0]')}", "vals.append(low)"),
        "pass",
    ),
    # a sum of a value that no lane feeds: short by the thread's lanes
    "sum_of_no_lane": (
        _lines(f"low = {_SUM_OF.format('bias')}", "vals.append(low)"),
        "pass",
    ),
    # through the carry, the partials of the lanes before: the carry ahead
    # of its update, an element less that carry
    "carry_of_the_lanes_before": (f"vals.append({_BITS.format('total_copy')})", "pass"),
    "element_less_that_carry": ("vals.append(v - total_copy)", "pass"),
    # of a reduce that reads a name a loop's header binds to the lane's
    # value, and of the names a ``case`` captures of a partial
    "bound_by_a_loop_header": (
        _lines(
            "for t in (v,):", f"    low = {_MIN_OF.format('t')}", "    vals.append(low)"
        ),
        "pass",
    ),
    "captured": (
        "pass",
        _lines("match part:", "    case seen:", "        pass", "vals.append(seen)"),
    ),
    "captured_rest": (
        "pass",
        _lines("match part:", "    case [*seen]:", "        pass", "vals.append(seen)"),
    ),
    "captured_keys": (
        "pass",
        _lines(
            "match part:", "    case {**seen}:", "        pass", "vals.append(seen)"
        ),
    ),
    # of a partial whose name a comprehension binds in a scope of its own
    "behind_a_comprehension": (
        "pass",
        _lines("skip = [0 for part in (bias,)]", "vals.append(part)"),
    ),
    # in a compound statement: under a branch and in its condition; of a
    # reduce that reads a name the branch binds to the lane's value; of a
    # name that one arm of an ``if`` binds, behind it, and of a partial
    # that an ``if`` without an ``else`` binds anew; of a name the ``try``
    # binds, in its ``finally``, and in an ``except`` clause behind one
    # that binds it anew; of a name a loop's body binds behind the append
    "branch": ("pass", _lines("if flag:", "    vals.append(part)")),
    "condition": ("pass", _lines("if vals.append(part) is None:", "    pass")),
    "bound_in_the_branch": (
        _lines(
            "t = bias",
            "if flag:",
            "    t = v",
            f"    low = {_MIN_OF.format('t')}",
            "    vals.append(low)",
            "else:",
            "    vals.append(t)",
        ),
        "pass",
    ),
    "behind_the_branch": (
        "pass",
        _lines("gap = bias", "if flag:", "    gap = part", "vals.append(gap)"),
    ),
    "bound_anew_in_one_arm": (
        "pass",
        _lines("if flag:", "    part = bias", "vals.append(part)"),
    ),
    "in_a_finally": (
        "pass",
        _lines(
            "gap = bias",
            "try:",
            "    gap = part",
            "finally:",
            "    vals.append(gap)",
        ),
    ),
    "in_a_second_except": (
        "pass",
        _lines(
            "gap = part",
            "try:",
            "    pass",
            "except ValueError:",
            "    gap = bias",
            "except TypeError:",
            "    vals.append(gap)",
        ),
    ),
    "in_a_loop": (
        "pass",
        _lines(
            "seen = bias",
            "for step in range(2):",
            "    vals.append(seen)",
            "    seen = part",
        ),
    ),
    # under a condition on a partial, and on a reduce; of the maximum of a
    # name bound under a condition on the lane's value, and of a minimum
    # taken under such a condition
    "condition_on_a_partial": (
        "pass",
        _lines("if part > bias:", "    vals.append(bias)"),
    ),
    "condition_that_reduces": (
        _lines(f"if {_SUM_OF.format('v')} > bias:", "    vals.append(bias)"),
        "pass",
    ),
    "reduced_under_the_lanes_condition": (
        _lines(
            "if v > bias:",
            f"    low = {_MIN_OF.format('scale')}",
            "    vals.append(low)",
        ),
        "pass",
    ),
    "bound_under_the_lanes_condition": (
        _lines(
            "t = bias",
            "if v > bias:",
            "    t = scale",
            "low = cute.arch.warp_reduction_max(t, threads_in_group=4)",
            "vals.append(low)",
        ),
        "pass",
    ),
}
# What is the same in every lane: a constant, a value from ahead of the
# loop, the minimum of such a value, a name bound anew behind the reduce,
# the carry where a plain assignment binds it anew under its final name;
# and what a branch holds beside a partial: a lane's own value appended in
# both arms beside a reduce the pass does not fold that only a carry takes,
# a name that the
# other arm binds to a partial, a partial that both arms bind anew.
_LANE_FREE_VALUES = (
    (f"vals.append({_BITS.format('3.0')})", "pass"),
    ("vals.append(bias)", "pass"),
    (_lines(f"low = {_MIN_OF.format('bias')}", "vals.append(low)"), "pass"),
    ("pass", _lines("part = cutlass.Float32(0.0)", "vals.append(part)")),
    (f"vals.append({_BITS.format('total_copy')})", "total_1 = total_copy"),
    (
        _lines(
            "if flag:",
            f"    top = {_UNFOLDED_OF.format('v')}",
            "    low = low if low < top else top",
            "    vals.append(v)",
            "else:",
            "    vals.append(v)",
        ),
        "pass",
    ),
    (
        "pass",
        _lines(
            "gap = bias",
            "if flag:",
            "    gap = part",
            "else:",
            "    vals.append(gap)",
        ),
    ),
    (
        "pass",
        _lines(
            "if flag:",
            "    part = bias",
            "else:",
            "    part = scale",
            "vals.append(part)",
        ),
    ),
)


# The forms with a minimum inside a compound statement: the pass folds a
# minimum, and the check ahead refuses such a statement for it.
_FOLDED_IN_A_BLOCK = (
    "bound_by_a_loop_header",
    "bound_in_the_branch",
    "reduced_under_the_lanes_condition",
)


@pytest.mark.parametrize("form", [*_PARTIAL_APPENDS])
def test_an_append_of_a_partial_is_refused_in_a_loop_that_stays(form: str) -> None:
    """Each lane would append its own partial, or the partials of the lanes
    before it, where the program stores one value over the tile."""
    ahead, behind = _PARTIAL_APPENDS[form]
    src = _STORED_IN_A_LOOP_THAT_STAYS.format(ahead=ahead, behind=behind)
    _refused(src, _CARRIED, _PARTIAL_COLLECTED, ahead=form in _FOLDED_IN_A_BLOCK)


def test_an_append_of_no_partial_stays_in_a_loop_that_stays() -> None:
    """The twins: what is the same in every lane is appended once a lane,
    and so is the carry while no final rename says that the loop updates
    it.  A vector lane loop under a ``while`` is judged as one that a
    statement keeps, and another constexpr loop reduces once per iteration
    by design."""
    for ahead, behind in _LANE_FREE_VALUES:
        _stays(
            _STORED_IN_A_LOOP_THAT_STAYS.format(ahead=ahead, behind=behind), _CARRIED
        )
    ahead, behind = _PARTIAL_APPENDS["carry_of_the_lanes_before"]
    _stays(_STORED_IN_A_LOOP_THAT_STAYS.format(ahead=ahead, behind=behind), {})
    ahead, behind = _PARTIAL_APPENDS["result"]
    src = _STORED_IN_A_LOOP_THAT_STAYS.format(ahead=ahead, behind=behind)
    looped = "while flag:" + textwrap.indent(src, "    ")
    with pytest.raises(exc.BackendUnsupported, match=_PARTIAL_COLLECTED):
        _hoist(looped, _CARRIED)
    token = src.replace("vec_lane_1", "token")
    assert _hoist(token, _CARRIED) == ast.unparse(ast.parse(token))


# The elements stored at an address of the lane from a partial: the carry
# of the lanes before and an element less it, the carry under the store's
# mask and at an address whose name the final rename changes, a product of
# a value that no lane feeds, a minimum in one arm of a branch.
_PARTIAL_ELEMENTS = {
    "carry_of_the_lanes_before": _AT_THE_LANE.format("cutlass.Float32(total_copy)"),
    "element_less_that_carry": _AT_THE_LANE.format("v - total_copy"),
    "under_its_mask": _lines(
        "index = at + vec_lane_1",
        "if cutlass.Boolean(index < limit):",
        "    (out.iterator + index).store(cutlass.Float32(total_copy))",
    ),
    "renamed_address": _lines(
        "index_1 = at + vec_lane_1",
        "(out.iterator + index_1).store(cutlass.Float32(total_copy))",
    ),
    "product_of_no_lane": _lines(
        f"low = {_PROD_OF.format('bias')}", _AT_THE_LANE.format("low")
    ),
    "one_arm": _lines(
        f"low = {_MIN_OF.format('v')}",
        "if flag:",
        f"    {_AT_THE_LANE.format('low')}",
        "else:",
        f"    {_AT_THE_LANE.format('v')}",
    ),
    # by the other writes the emitters have: an atomic, a store by the free
    # function, an element set by its index, and a write that names its
    # destination in no one operand
    "atomic": _ATOMIC.format("out.iterator + vec_lane_1", "total_copy"),
    "free_function": "cute.arch.store(out.iterator + vec_lane_1, total_copy)",
    "set_by_its_index": "out.__setitem__((row, vec_lane_1), total_copy)",
    "copied": "cute.copy(atom, total_copy, out_lanes[vec_lane_1])",
    # and by the writes that are spelled as a helper's name: an atomic of
    # another operation than an add, a vector reduction into memory
    "helper": "_cute_atomic_max_float32(out.iterator + vec_lane_1, total_copy)",
    "vector_reduction": "_cute_red_add_f32_vec(out.iterator + vec_lane_1, [total_copy])",
}
# What stays: a lane's own value and a value from ahead of the loop, at the
# lane's address and at an address that is the same in every lane, by a
# store and by an atomic.
_OTHER_ELEMENTS = (
    _AT_THE_LANE.format("v * 3.0"),
    _AT_THE_LANE.format("bias"),
    _ATOMIC.format("out.iterator + vec_lane_1", "v * 3.0"),
    "(out.iterator + row).store(v * 3.0)",
    "cute.arch.store(out.iterator + row, bias)",
)
# An atomic at an address that is the same in every lane counts every
# lane's value, a partial among them: an add of the lane's own sum by the
# call and by the helper, a maximum of the lane's own maximum by its helper.
_ADDS_AT_ONE_ADDRESS = (
    _ATOMIC.format("out.iterator + row", "part"),
    "_cute_red_add_f32_vec(out.iterator + row, [part])",
)
_MAXIMUM_AT_ONE_ADDRESS = "_cute_atomic_max_float32(out.iterator + row, part)"


@pytest.mark.parametrize("form", [*_PARTIAL_ELEMENTS])
def test_an_element_stored_from_a_partial_is_refused_in_a_loop_that_stays(
    form: str,
) -> None:
    """A tensor that takes no packet store gets its lane's element in the
    loop, from the same partial an append would take, and so does the
    element an atomic adds to."""
    src = _STORED_IN_A_LOOP_THAT_STAYS.format(
        ahead=_PARTIAL_ELEMENTS[form], behind="pass"
    )
    # A store of a folded reduce's result is the check's ahead.
    folded = form in ("product_of_no_lane", "one_arm")
    _refused(src, _CARRIED, _PARTIAL_STORED, ahead=folded)


def test_an_element_stored_from_no_partial_stays_in_a_loop_that_stays() -> None:
    """The twins, and the carry while no final rename says that the loop
    updates it."""
    for ahead in _OTHER_ELEMENTS:
        _stays(
            _STORED_IN_A_LOOP_THAT_STAYS.format(ahead=ahead, behind="pass"), _CARRIED
        )
    # Each lane's own sum added to one address, as the scalar matmul
    # fallback adds a split K: the sums add up to the block's.  So do the
    # lanes' own maxima under an atomic maximum.
    for own in _ADDS_AT_ONE_ADDRESS:
        _stays(_STORED_IN_A_LOOP_THAT_STAYS.format(ahead="pass", behind=own), _CARRIED)
    maxima = _STORED_AT_ONE_ADDRESS.format(
        reduce=_MAX_OF.format("v"),
        update="total_1 = cute.math.max(total_copy, part)",
        ahead="pass",
        behind=_MAXIMUM_AT_ONE_ADDRESS,
    )
    _stays(maxima, _CARRIED)
    src = _STORED_IN_A_LOOP_THAT_STAYS.format(
        ahead=_PARTIAL_ELEMENTS["carry_of_the_lanes_before"], behind="pass"
    )
    _stays(src, {})


# A loop that the append of ``v * 2`` keeps, with a store at an address that
# is the same in every lane, ahead of the reduce or behind the carry's
# update: every lane stores there and the last lane's value stands.
_STORED_AT_ONE_ADDRESS = """
kept = []
for vec_lane_1 in cutlass.range_constexpr(4):
    total_copy = total
    v = cutlass.Float32(_v0[vec_lane_1])
    {ahead}
    part = cutlass.Float32({reduce})
    {update}
    kept.append(cutlass.Float32(v * 2.0).bitcast(cutlass.Uint32))
    {behind}
_cute_store_u32_vec(aux.iterator, kept)
"""
_MAX_OF = "cute.arch.warp_reduction_max({}, threads_in_group=4)"
_AT_ONE_ADDRESS = "(out.iterator + row).store(cutlass.Float32({}))"
_SUMMED = (_SUM_OF.format("v"), "total_1 = total_copy + part")
_UNFOLDED = (_UNFOLDED_OF.format("v"), "total_1 = _combine(total_copy, part)")
_CARRY_AT_ONE_ADDRESS = _AT_ONE_ADDRESS.format("total_1")
_TWICE = "twice = total_1 * 2.0"
# The cast that ends a loop's body for a carry whose type the body may
# change: the carry takes ``fresh``.
_JOINED = "total_1 = _cute_join_cast(fresh, total_before)"
_ANY_OF = "cute.arch.warp_reduction({}, lambda a, b: a | b, threads_in_group=4)"
# The stores at one address of a value that carries a lane's partial, one a
# rule of the reading (so more than eight): the reduce, the carry's update,
# the store ahead of the reduce or behind the update.
_PARTIALS_AT_ONE_ADDRESS = {
    # the reduce's result, a value computed from it, a reduce in the store
    "result": (*_SUMMED, "pass", _AT_ONE_ADDRESS.format("part")),
    "computed": (
        *_SUMMED,
        "pass",
        _lines("gap = part - bias", _AT_ONE_ADDRESS.format("gap")),
    ),
    "inlined": (*_SUMMED, "pass", _AT_ONE_ADDRESS.format(_SUM_OF.format("v"))),
    # the carry ahead of its update, which lacks its lane's share: by a
    # store, also under the lane's mask, by the free function, by an index
    "carry_of_the_lanes_before": (
        *_SUMMED,
        _AT_ONE_ADDRESS.format("total_copy"),
        "pass",
    ),
    "under_the_lanes_mask": (
        *_SUMMED,
        _lines(
            "if cutlass.Boolean(vec_lane_1 < limit):",
            f"    {_AT_ONE_ADDRESS.format('total_copy')}",
        ),
        "pass",
    ),
    "free_function": (
        *_SUMMED,
        "cute.arch.store(out.iterator + row, v - total_copy)",
        "pass",
    ),
    "set_by_its_index": (
        *_SUMMED,
        "out.__setitem__((row, col), v - total_copy)",
        "pass",
    ),
    # a value that takes the result and nothing of the carry, under the
    # carry's name; the carry between two updates
    "combined_with_another_value": (
        _SUM_OF.format("v"),
        "total_1 = bias + part",
        "pass",
        _CARRY_AT_ONE_ADDRESS,
    ),
    "between_two_updates": (
        *_SUMMED,
        "pass",
        _lines(_CARRY_AT_ONE_ADDRESS, "total_1 = total_1 * 2.0"),
    ),
    # the carry as the lane ends under a condition on a value of the lane,
    # which the last lane need not meet: on the lane, on its element (of a
    # reduce the pass does not fold, whose loop the check ahead of this one
    # lets through)
    "under_a_condition_on_the_lane": (
        *_UNFOLDED,
        "pass",
        _lines("if vec_lane_1 < 2:", f"    {_CARRY_AT_ONE_ADDRESS}"),
    ),
    "under_a_condition_on_an_element": (
        *_UNFOLDED,
        "pass",
        _lines("hit = v > bias", "if hit:", f"    {_CARRY_AT_ONE_ADDRESS}"),
    ),
    # a value that the carry takes by a cast under a branch, ahead of
    # its own binding, or ahead of another statement that binds the carry
    "cast_into_the_carry_under_a_branch": (
        _SUM_OF.format("v"),
        "fresh = total_copy + part",
        "pass",
        _lines(_AT_ONE_ADDRESS.format("fresh"), "if flag:", f"    {_JOINED}"),
    ),
    "cast_into_the_carry_ahead_of_the_combine": (
        _SUM_OF.format("v"),
        _lines(_JOINED, "fresh = total_copy + part"),
        "pass",
        _AT_ONE_ADDRESS.format("fresh"),
    ),
    "cast_into_a_carry_bound_again": (
        _SUM_OF.format("v"),
        "fresh = total_copy + part",
        "pass",
        _lines(_AT_ONE_ADDRESS.format("fresh"), _JOINED, "total_1 = total_1 * 2.0"),
    ),
    # a carry that a statement behind the store binds again under a branch
    "carry_bound_again_under_a_branch": (
        *_SUMMED,
        "pass",
        _lines(_CARRY_AT_ONE_ADDRESS, "if flag:", "    total_1 = bias"),
    ),
    # a carry computed from a name that a branch may have bound to the
    # result, or to the carry on one path alone, or that a statement other
    # than a plain assignment binds
    "carry_from_a_value_bound_under_a_branch": (
        _SUM_OF.format("v"),
        _lines("if flag:", "    total_copy = part", "total_1 = total_copy + part"),
        "pass",
        _CARRY_AT_ONE_ADDRESS,
    ),
    "carry_from_a_value_that_one_path_takes_from_it": (
        _SUM_OF.format("v"),
        _lines(
            "gap = part",
            "if flag:",
            "    gap = total_copy",
            "total_1 = gap + part",
        ),
        "pass",
        _CARRY_AT_ONE_ADDRESS,
    ),
    "carry_from_a_value_that_an_annotated_assignment_binds": (
        _SUM_OF.format("v"),
        _lines("total_copy: float = part", "total_1 = total_copy + part"),
        "pass",
        _CARRY_AT_ONE_ADDRESS,
    ),
    # a name that held the carry, bound anew from the result
    "bound_anew": (
        *_SUMMED,
        "pass",
        _lines(_TWICE, "twice = part - bias", _AT_ONE_ADDRESS.format("twice")),
    ),
    # a value computed from the carry and a reduce
    "reduce_beside_the_carry": (
        *_SUMMED,
        "pass",
        _lines(
            f"twice = total_1 + {_SUM_OF.format('bias')}",
            _AT_ONE_ADDRESS.format("twice"),
        ),
    ),
    # in a compound statement: under a condition on the carry, also of a
    # sum that no lane feeds (no value of the lane); of a name
    # that one arm of an ``if`` binds anew, and of one that holds the
    # carry at the end of one arm alone; in a loop whose body binds the
    # name behind the store
    "condition_on_the_carry": (
        *_SUMMED,
        "pass",
        _lines("if total_1 > bias:", f"    {_AT_ONE_ADDRESS.format('bias')}"),
    ),
    "condition_on_a_carry_that_no_lane_feeds": (
        _SUM_OF.format("bias"),
        "total_1 = total_copy + part",
        "pass",
        _lines("if total_1 > bias:", f"    {_AT_ONE_ADDRESS.format('bias')}"),
    ),
    "bound_anew_in_one_arm": (
        *_SUMMED,
        "pass",
        _lines(_TWICE, "if flag:", "    twice = part", _AT_ONE_ADDRESS.format("twice")),
    ),
    "whole_in_one_arm": (
        *_SUMMED,
        "pass",
        _lines(
            "if flag:",
            "    twice = part",
            "else:",
            f"    {_TWICE}",
            _AT_ONE_ADDRESS.format("twice"),
        ),
    ),
    "in_a_loop": (
        *_SUMMED,
        "pass",
        _lines(
            _TWICE,
            "for step in range(2):",
            f"    {_AT_ONE_ADDRESS.format('twice')}",
            "    twice = part",
        ),
    ),
    "in_a_loop_that_adds_the_result": (
        *_SUMMED,
        "pass",
        _lines(
            _TWICE,
            "for step in range(2):",
            f"    {_AT_ONE_ADDRESS.format('twice')}",
            "    twice = twice + part",
        ),
    ),
    # and in a loop whose next trip updates the carry again
    "in_a_loop_that_updates_the_carry": (
        _SUM_OF.format("v"),
        _lines(
            "total_1 = total_copy",
            "for step in range(2):",
            "    total_1 = total_1 + part",
            "    if step == 0:",
            f"        {_CARRY_AT_ONE_ADDRESS}",
        ),
        "pass",
        "pass",
    ),
    # the carry ahead of its update in the arm that updates it
    "carry_ahead_of_its_update_in_an_arm": (
        _SUM_OF.format("v"),
        _lines(
            "total_1 = total_copy",
            "if flag:",
            f"    {_CARRY_AT_ONE_ADDRESS}",
            "    total_1 = total_1 + part",
        ),
        "pass",
        "pass",
    ),
    # behind a compound statement, a name that is the result on one path:
    # in one arm of an ``if``, by the cast that joins the arms, in a trip
    # of a loop, and in the second trip alone
    "result_in_one_arm": (
        _SUM_OF.format("v"),
        _lines(
            "if flag:",
            "    total_1 = part",
            "else:",
            "    total_1 = total_copy + part",
        ),
        "pass",
        _CARRY_AT_ONE_ADDRESS,
    ),
    "result_cast_into_the_carry_in_one_arm": (
        _SUM_OF.format("v"),
        _lines(
            "before_if = total_copy",
            "if flag:",
            "    total_1 = _cute_join_cast(part, before_if)",
        ),
        "pass",
        _CARRY_AT_ONE_ADDRESS,
    ),
    "result_in_a_trip": (
        _SUM_OF.format("v"),
        _lines("total_1 = total_copy", "for step in range(2):", "    total_1 = part"),
        "pass",
        _CARRY_AT_ONE_ADDRESS,
    ),
    "result_in_the_second_trip": (
        _SUM_OF.format("v"),
        _lines(
            "gap = total_copy",
            "for step in range(2):",
            "    total_1 = gap + part",
            "    gap = part",
        ),
        "pass",
        _CARRY_AT_ONE_ADDRESS,
    ),
    "result_in_the_first_trip_alone": (
        _SUM_OF.format("v"),
        _lines(
            "gap = part",
            "for step in range(flag):",
            "    total_1 = gap + part",
            "    gap = total_copy",
        ),
        "pass",
        _CARRY_AT_ONE_ADDRESS,
    ),
    "result_in_the_second_trip_of_names_bound_ahead": (
        _SUM_OF.format("v"),
        _lines(
            "total_1 = total_copy + part",
            "gap = total_1",
            "for step in range(2):",
            "    total_1 = gap + part",
            "    gap = part",
        ),
        "pass",
        _CARRY_AT_ONE_ADDRESS,
    ),
    "result_ahead_of_a_loop_that_may_not_run": (
        _SUM_OF.format("v"),
        _lines(
            "total_1 = part",
            "for step in range(flag):",
            "    total_1 = total_copy + part",
        ),
        "pass",
        _CARRY_AT_ONE_ADDRESS,
    ),
    # a carry computed from a name that another compound statement binds
    "carry_from_a_value_bound_under_a_with": (
        _SUM_OF.format("v"),
        _lines("with flag:", "    total_copy = part", "total_1 = total_copy + part"),
        "pass",
        _CARRY_AT_ONE_ADDRESS,
    ),
    # a snapshot of the carry taken under a condition on a value of the
    # lane, which the last lane need not meet
    "snapshot_under_a_condition_on_the_lane": (
        *_UNFOLDED,
        "pass",
        _lines(
            "if vec_lane_1 < 2:",
            "    saved = total_1",
            _AT_ONE_ADDRESS.format("saved"),
        ),
    ),
    "snapshot_under_a_condition_on_an_element": (
        *_UNFOLDED,
        "pass",
        _lines(
            "hit = v > bias",
            "if hit:",
            "    saved = total_1",
            _AT_ONE_ADDRESS.format("saved"),
        ),
    ),
    # also where the condition reads the carry beside the lane, and where
    # it reads a name that was bound under a condition on the lane
    "snapshot_under_a_condition_on_the_lane_and_the_carry": (
        *_UNFOLDED,
        "pass",
        _lines(
            "hit = (vec_lane_1 < 2) & (total_1 < 10.0)",
            "if hit:",
            "    saved = total_1",
            _AT_ONE_ADDRESS.format("saved"),
        ),
    ),
    "snapshot_under_a_condition_bound_under_the_lane": (
        *_UNFOLDED,
        "pass",
        _lines(
            "gate = 0.0",
            "if vec_lane_1 < 2:",
            "    gate = bias",
            "if gate > 0.0:",
            "    saved = total_1",
            _AT_ONE_ADDRESS.format("saved"),
        ),
    ),
    # the result under the carry's name where a condition on another
    # value holds
    "result_where_a_flag_holds": (
        _SUM_OF.format("v"),
        _lines("total_1 = total_copy", "if flag:", "    total_1 = part"),
        "pass",
        _CARRY_AT_ONE_ADDRESS,
    ),
    # a value computed from the carry under a condition on the result
    "computed_under_a_condition_on_the_result": (
        *_SUMMED,
        "pass",
        _lines(
            "if part > bias:",
            f"    {_TWICE}",
            "else:",
            "    twice = total_1 * 3.0",
            _AT_ONE_ADDRESS.format("twice"),
        ),
    ),
    # the emitted arm whose carry a statement behind the ``if`` binds again
    "cast_in_an_arm_into_a_carry_bound_again": (
        _SUM_OF.format("v"),
        _lines(
            "before_if = total_copy",
            "if flag:",
            "    fresh = total_copy + part",
            f"    {_AT_ONE_ADDRESS.format('fresh')}",
            "    total_1 = _cute_join_cast(fresh, before_if)",
            "total_1 = total_1 * 2.0",
        ),
        "pass",
        "pass",
    ),
    # the result beside the carry in one unpacking assignment
    "result_beside_the_carry_in_a_tuple": (
        _SUM_OF.format("v"),
        "total_1, saved = part, total_copy",
        "pass",
        _CARRY_AT_ONE_ADDRESS,
    ),
    # a partial that an augmented assignment updates from no partial stays
    # one lane's (only a plain assignment can give a name the carry as the
    # lane ends)
    "augmented_behind": (
        *_SUMMED,
        "pass",
        _lines("gap = part", "gap += bias", _AT_ONE_ADDRESS.format("gap")),
    ),
    # a list that held a value computed from the carry, one element of
    # which takes the result
    "element_of_a_name_computed_from_the_carry": (
        *_SUMMED,
        "pass",
        _lines(
            "cells = [total_1 * 2.0]",
            "cells[0] = part",
            _AT_ONE_ADDRESS.format("cells[0]"),
        ),
    ),
    # an idempotent reduce of the carry of the lanes before, where no lane
    # feeds the carry's sum: the name that the reduce alone reads is a
    # value read of the store
    "idempotent_reduce_of_a_carry_that_no_lane_feeds": (
        _SUM_OF.format("bias"),
        "total_1 = total_copy + part",
        _AT_ONE_ADDRESS.format(_MAX_OF.format("total_copy")),
        "pass",
    ),
    # the result of a reduce whose combiner the emitter spells as a lambda
    # (``lambda a, b: a * b``, ``lambda a, b: a | b``), or a value computed
    # from it, bound to a name of the kernel that is spelled as one of the
    # lambda's parameters: the lambda's body reads its own ``a`` and ``b``,
    # so the name is no carry
    "result_under_the_combiners_first_parameter": (
        _PROD_OF.format("v"),
        "a = part",
        "pass",
        _AT_ONE_ADDRESS.format("a"),
    ),
    "result_under_the_combiners_second_parameter": (
        _PROD_OF.format("v"),
        "b = part",
        "pass",
        _AT_ONE_ADDRESS.format("b"),
    ),
    "any_under_the_combiners_first_parameter": (
        _ANY_OF.format("v > bias"),
        "a = part",
        "pass",
        _AT_ONE_ADDRESS.format("a"),
    ),
    "any_under_the_combiners_second_parameter": (
        _ANY_OF.format("v > bias"),
        "b = part",
        "pass",
        _AT_ONE_ADDRESS.format("b"),
    ),
    "computed_under_the_combiners_parameter": (
        _PROD_OF.format("v"),
        "a = bias + part",
        "pass",
        _AT_ONE_ADDRESS.format("a"),
    ),
    # the name for its type alone, in the cast of a value into the type of
    # a carry: the combiner's ``a`` is no second read of the kernel's
    "cast_to_the_type_of_the_combiners_parameter": (
        _PROD_OF.format("v"),
        f"a = _cute_join_cast({_PROD_OF.format('v')}, a)",
        "pass",
        _AT_ONE_ADDRESS.format("a"),
    ),
    # the result beside casts that name it for a type alone, one inside the
    # other: read where it is an operand, however often it stands in such
    # an argument
    "beside_two_casts_that_name_it_for_a_type": (
        *_SUMMED,
        "pass",
        _AT_ONE_ADDRESS.format(
            "part + _cute_join_cast(0.0, _cute_join_cast(0.0, part))"
        ),
    ),
    # a lambda's own parameter, bound again in its body, is no binding of
    # the kernel's name: the partial passed in is read
    "doubled_under_a_lambdas_parameter": (
        *_SUMMED,
        "pass",
        _AT_ONE_ADDRESS.format("(lambda part: (part := part * 2.0))(part)"),
    ),
    # a partial read in a lambda's body under a name that only a lambda in
    # one of its defaults takes as a parameter: the kernel's value
    "read_under_the_parameter_of_a_default": (
        *_SUMMED,
        "pass",
        _AT_ONE_ADDRESS.format("(lambda scale=(lambda part: part): part)()"),
    ),
    # right code that the rule refuses: the carry's new value spelled
    # inline ahead of its update, which no name holds as the lane ends,
    # and a flag (a value that reads no partial) stored where a lane's
    # maximum is above a bound, which the check does not tell from the
    # same store under a sum
    "carrys_new_value_spelled_inline": (
        _SUM_OF.format("v"),
        _lines(_AT_ONE_ADDRESS.format("total_copy + part"), _SUMMED[1]),
        "pass",
        "pass",
    ),
    "flag_under_a_condition_on_a_maximum": (
        _MAX_OF.format("v"),
        "pass",
        "pass",
        _lines("if part > bias:", f"    {_AT_ONE_ADDRESS.format('1.0')}"),
    ),
}
# The carry as the lane ends, which the last lane stores as the statement
# behind the loop would: of a sum, also read without a copy and from a
# converted result (a grouped reduce's); of a maximum by the call and by the
# conditional; of a minimum by the conditional; of a product; of an ``any``;
# linear in a sum another way than by ``+`` (less the sum, a multiple of
# it), and of two reductions; a value computed from the carry; the carry
# combined and stored under a branch; the value that the carry takes by a
# cast at the end of the body; the carry updated in one arm of an ``if``,
# in both, by the cast that joins the arms, again behind the ``if``, and in
# every trip of a loop, stored behind the statement; the carry beside
# another value in one unpacking assignment; a value computed from the
# carry in both arms of an ``if``; and the forms the entries below name.
_CARRIES_AT_ONE_ADDRESS = (
    (*_SUMMED, _CARRY_AT_ONE_ADDRESS),
    # a partial that only says a type, in a cast inside a lambda's body
    (*_SUMMED, _AT_ONE_ADDRESS.format("(lambda: _cute_join_cast(bias, part))()")),
    # the carry's new value under a name that the carry then takes
    (
        _SUM_OF.format("v"),
        _lines(
            "fresh = total_copy + part",
            _AT_ONE_ADDRESS.format("fresh"),
            "total_1 = fresh",
        ),
        "pass",
    ),
    (_SUM_OF.format("v"), "total_1 = part + total", _CARRY_AT_ONE_ADDRESS),
    (
        _SUM_OF.format("v"),
        _lines("gap = cutlass.Float32(part)", "total_1 = total_copy + gap"),
        _CARRY_AT_ONE_ADDRESS,
    ),
    (
        _MAX_OF.format("v"),
        "total_1 = cute.math.max(cutlass.Float32(total_copy), cutlass.Float32(part), propagate_nan=True)",
        _CARRY_AT_ONE_ADDRESS,
    ),
    (
        _MAX_OF.format("v"),
        "total_1 = total_copy if total_copy > part else part",
        _CARRY_AT_ONE_ADDRESS,
    ),
    (
        _MIN_OF.format("v"),
        "total_1 = total_copy if total_copy < part else part",
        _CARRY_AT_ONE_ADDRESS,
    ),
    (_PROD_OF.format("v"), "total_1 = total_copy * part", _CARRY_AT_ONE_ADDRESS),
    (_ANY_OF.format("v > bias"), "total_1 = total_copy | part", _CARRY_AT_ONE_ADDRESS),
    (_SUM_OF.format("v"), "total_1 = total_copy - part", _CARRY_AT_ONE_ADDRESS),
    (
        _SUM_OF.format("v"),
        _lines("gap = part * 2.0", "total_1 = total_copy + gap"),
        _CARRY_AT_ONE_ADDRESS,
    ),
    (
        _SUM_OF.format("v"),
        _lines(
            "first = total_copy + part",
            f"rest = {_SUM_OF.format('v * v')}",
            "total_1 = first + rest",
        ),
        _CARRY_AT_ONE_ADDRESS,
    ),
    (
        _SUM_OF.format("v"),
        "fresh = total_copy + part",
        _lines(_AT_ONE_ADDRESS.format("fresh"), _JOINED),
    ),
    (*_SUMMED, _lines(_TWICE, _AT_ONE_ADDRESS.format("twice"))),
    (
        _SUM_OF.format("v"),
        _lines(
            "if flag:",
            "    total_1 = total_copy + part",
            f"    {_CARRY_AT_ONE_ADDRESS}",
        ),
        "pass",
    ),
    (
        _SUM_OF.format("v"),
        _lines("if flag:", "    total_1 = total_copy + part"),
        _CARRY_AT_ONE_ADDRESS,
    ),
    (
        _SUM_OF.format("v"),
        _lines(
            "if flag:",
            "    total_1 = total_copy + part",
            "else:",
            "    total_1 = total_copy - part",
        ),
        _CARRY_AT_ONE_ADDRESS,
    ),
    (
        _SUM_OF.format("v"),
        _lines(
            "before_if = total_copy",
            "if flag:",
            "    fresh = total_copy + part",
            "    total_1 = _cute_join_cast(fresh, before_if)",
        ),
        _CARRY_AT_ONE_ADDRESS,
    ),
    (
        _SUM_OF.format("v"),
        _lines(
            "total_1 = total_copy",
            "if flag:",
            "    total_1 = total_1 + part",
            "total_1 = total_1 + part",
        ),
        _CARRY_AT_ONE_ADDRESS,
    ),
    (
        _SUM_OF.format("v"),
        _lines(
            "total_1 = total_copy",
            "for step in range(2):",
            "    total_1 = total_1 + part",
        ),
        _CARRY_AT_ONE_ADDRESS,
    ),
    (
        _SUM_OF.format("v"),
        "total_1, saved = total_copy + part, part",
        _CARRY_AT_ONE_ADDRESS,
    ),
    (
        *_SUMMED,
        _lines(
            "if flag:",
            f"    {_TWICE}",
            "else:",
            "    twice = total_1 * 3.0",
            _AT_ONE_ADDRESS.format("twice"),
        ),
    ),
    # also where the name held the result ahead of the ``if``
    (
        *_SUMMED,
        _lines(
            "twice = part",
            "if flag:",
            f"    {_TWICE}",
            "else:",
            "    twice = total_1 * 3.0",
            _AT_ONE_ADDRESS.format("twice"),
        ),
    ),
    # the emitted arm: the store ahead of the cast that joins the paths
    (
        _SUM_OF.format("v"),
        _lines(
            "before_if = total_copy",
            "if flag:",
            "    fresh = total_copy + part",
            f"    {_AT_ONE_ADDRESS.format('fresh')}",
            "    total_1 = _cute_join_cast(fresh, before_if)",
        ),
        "pass",
    ),
    # a value bound in an arm that a cast behind the ``if`` gives the carry
    (
        _SUM_OF.format("v"),
        _lines(
            "fresh = total_copy",
            "if flag:",
            "    fresh = total_copy + part",
            f"    {_AT_ONE_ADDRESS.format('fresh')}",
            _JOINED,
        ),
        "pass",
    ),
    # a name that is right on each path for another reason: the carry
    # reset on one path, by an assignment and by the cast that joins the
    # paths; a snapshot of the carry taken on one path, also where the
    # other path resets the carry
    (*_SUMMED, _lines("if flag:", "    total_1 = bias", _CARRY_AT_ONE_ADDRESS)),
    (
        *_SUMMED,
        _lines(
            "before_if = total_1",
            "if flag:",
            "    total_1 = _cute_join_cast(bias, before_if)",
            _CARRY_AT_ONE_ADDRESS,
        ),
    ),
    (
        *_SUMMED,
        _lines("if flag:", "    saved = total_1", _AT_ONE_ADDRESS.format("saved")),
    ),
    (
        *_SUMMED,
        _lines(
            "if flag:",
            "    saved = total_1",
            "else:",
            "    total_1 = bias",
            _AT_ONE_ADDRESS.format("saved"),
        ),
    ),
    # a value computed from the carry in every trip of a loop, and under a
    # condition on the carry
    (
        *_SUMMED,
        _lines(
            "gap = total_1",
            "for step in range(2):",
            "    gap = gap * 0.5",
            _AT_ONE_ADDRESS.format("gap"),
        ),
    ),
    (
        *_SUMMED,
        _lines(
            "if total_1 > bias:",
            f"    {_TWICE}",
            "else:",
            "    twice = total_1 * 3.0",
            _AT_ONE_ADDRESS.format("twice"),
        ),
    ),
    # a maximum written as an ``if``: the carry takes the result where the
    # result is above it
    (
        _MAX_OF.format("v"),
        _lines("if part > total_copy:", "    total_1 = part"),
        _CARRY_AT_ONE_ADDRESS,
    ),
    # a value that every trip of a loop computes from the carry, and that
    # the lane began with where the loop makes no trip
    (
        *_SUMMED,
        _lines(
            "for step in range(flag):",
            "    saved = total_1 * 2.0",
            _AT_ONE_ADDRESS.format("saved"),
        ),
    ),
    # a snapshot under a condition whose name held a value of the lane and
    # was bound anew
    (
        *_UNFOLDED,
        _lines(
            "hit = vec_lane_1 < 2",
            "hit = flag",
            "if hit:",
            "    saved = total_1",
            _AT_ONE_ADDRESS.format("saved"),
        ),
    ),
    # the cast of a value into the type of the name it binds
    (
        *_SUMMED,
        _lines(
            "if flag:",
            "    total_1 = _cute_join_cast(bias, total_1)",
            _CARRY_AT_ONE_ADDRESS,
        ),
    ),
)
# A split matmul's running sum: each thread adds up its products of every
# K lane so far, and the sum of it across the threads is in the last lane
# the sum that the hoisted form reduces once behind the loop.
_RUNNING_SUM_STORED = """
kept = []
for vec_lane_1 in cutlass.range_constexpr(4):
    v = cutlass.Float32(_v0[vec_lane_1])
    {ahead}
    dot_acc = dot_acc + v * weight
    {behind}
    kept.append(cutlass.Float32(v * 2.0).bitcast(cutlass.Uint32))
_cute_store_u32_vec(aux.iterator, kept)
"""
_SUM_OF_THE_RUNNING_SUM = _SUM_OF.format("dot_acc")


@pytest.mark.parametrize("form", [*_PARTIALS_AT_ONE_ADDRESS])
def test_a_partial_stored_at_one_address_is_refused_in_a_loop_that_stays(
    form: str,
) -> None:
    """A row output written inside the sweep: the last lane's store stands,
    with that lane's partial, or with the carry short of its lane's
    share."""
    reduce, update, ahead, behind = _PARTIALS_AT_ONE_ADDRESS[form]
    src = _STORED_AT_ONE_ADDRESS.format(
        reduce=reduce, update=update, ahead=ahead, behind=behind
    )
    _refused(src, _CARRIED, _PARTIAL_LEFT)


def test_the_carry_as_the_lane_ends_stays_at_one_address() -> None:
    """The twins: the last lane stores what the statement would store
    behind the loop, the reduction over every lane.  The carry is the name
    the final rename gives it, read under another spelling or through a
    copy of one.  The sum that no final rename says the loop carries is
    one lane's, and at the lane's address the carry is the sum of the
    lanes so far in every lane but the last (the check ahead of this one
    refuses that store as written; with the targets in a Load context it
    is this check's)."""
    for reduce, update, behind in _CARRIES_AT_ONE_ADDRESS:
        src = _STORED_AT_ONE_ADDRESS.format(
            reduce=reduce, update=update, ahead="pass", behind=behind
        )
        _stays(src, _CARRIED)
    # The combiner of a product names its parameters ``a`` and ``b``: a
    # carry of that name is no input of the reduce.
    named = _STORED_AT_ONE_ADDRESS.format(
        reduce=_PROD_OF.format("v"),
        update="total_1 = total_copy * part",
        ahead="pass",
        behind=_CARRY_AT_ONE_ADDRESS,
    ).replace("total", "a")
    _stays(named, {"a_1": "a"})
    renamed = {**_CARRIED, "total_in": "total"}
    for update in (
        "total_1 = total_in + part",
        _lines("saved = total_in", "total_1 = saved + part"),
    ):
        src = _STORED_AT_ONE_ADDRESS.format(
            reduce=_SUMMED[0], update=update, ahead="pass", behind=_CARRY_AT_ONE_ADDRESS
        )
        _stays(src, renamed)
    src = _STORED_AT_ONE_ADDRESS.format(
        reduce=_SUMMED[0], update=_SUMMED[1], ahead="pass", behind=_CARRY_AT_ONE_ADDRESS
    )
    _refused(src, {}, _PARTIAL_LEFT)
    at_the_lane = _STORED_AT_ONE_ADDRESS.format(
        reduce=_SUMMED[0],
        update=_SUMMED[1],
        ahead="pass",
        behind=_AT_THE_LANE.format("total_1"),
    )
    with pytest.raises(exc.BackendUnsupported, match=_PARTIAL_STORED):
        _hoist(at_the_lane, _CARRIED, loads=True)


@pytest.mark.parametrize("name", ["a", "b"])
def test_a_combiners_parameters_are_no_reads_of_the_kernels_names(name: str) -> None:
    """The combiner of an ``any`` on one warp is ``lambda a, b: a | b``.  A
    lane's partial that the kernel calls ``a`` or ``b`` is no input of it:
    the ``any`` of a value that no lane feeds stays the block's, and an
    entry computed from it is appended as before."""
    src = _STORED_AT_ONE_ADDRESS.format(
        reduce=_SUM_OF.format("v"),
        update=_lines(f"{name} = part", f"flag = {_ANY_OF.format('bias > 0.0')}"),
        ahead="pass",
        behind="kept.append(cutlass.Float32(flag).bitcast(cutlass.Uint32))",
    )
    _stays(src, _CARRIED)


# A lane loop of a sum and a product, each into its own carry.
_SUM_BESIDE_A_PRODUCT = """
for vec_lane_1 in cutlass.range_constexpr(4):
    total_copy = total
    scale_copy = scale
    v = cutlass.Float32(_v0[vec_lane_1])
    {name} = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=4))
    factor = cutlass.Float32({product})
    total_1 = total_copy + {name}
    scale_1 = scale_copy * factor
"""


@pytest.mark.parametrize("name", ["a", "b", "part"])
def test_a_partial_spelled_as_a_combiners_parameter_is_not_read_by_the_reduce(
    name: str,
) -> None:
    """The hoist's own checks read a statement's names without a lambda's
    reads of its parameters: the product's reduce does not read the sum's
    result where the kernel calls it ``a`` or ``b``, and the two hoist as
    under any other name."""
    src = _SUM_BESIDE_A_PRODUCT.format(name=name, product=_PROD_OF.format("v"))
    hoisted = _hoist(src, {"total_1": "total", "scale_1": "scale"})
    summed = _SUM_OF.format("_helion_vfold_acc_0")
    assert f"{name} = cutlass.Float32({summed})" in hoisted
    product = _PROD_OF.format("_helion_vfold_acc_1")
    assert f"factor = cutlass.Float32({product})" in hoisted


def test_the_collapse_counts_no_read_of_a_combiners_parameter() -> None:
    """The collapse moves a reduce behind its lane loop where its result
    and its carry are read once: the combiner of another reduce reads its
    own ``a`` and ``b``, not a result or a carry of that name."""
    reduce = ast.parse(f"factor = {_PROD_OF.format('a')}").body
    assert _count_name_reads(reduce).get("a") == 1
    assert "b" not in _count_name_reads(reduce)


def test_a_name_is_read_by_its_place_inside_a_combiner_and_outside_it() -> None:
    """One node may stand at several places of a tree.  As the reduce's
    input it reads the kernel's value, as an operand in the combiner's
    body the combiner's parameter: the readers of this module tell the two
    by the place, so the input is read and counted once; a default of the
    combiner stands outside it."""
    reduce = ast.parse(f"factor = {_PROD_OF.format('v')}").body[0]
    call = reduce.value
    shared = ast.Name(id="a", ctx=ast.Load())
    call.args[0] = shared
    call.args[1].body.left = shared
    assert "a" in names_read(reduce)
    assert _count_name_reads(reduce).get("a") == 1
    assert "b" not in names_read(reduce)
    # A default is evaluated outside the lambda: it reads the kernel's.
    default = ast.parse("factor = reduce(v, lambda a, b=a: a * b)").body[0]
    assert "a" in names_read(default)
    assert _count_name_reads(default).get("a") == 1


def test_a_name_that_is_a_target_and_an_operand_is_read_as_the_operand() -> None:
    """One node as the target of an assignment and as an operand of its
    value, as a template that names a placeholder twice gives it
    (``statement_from_string``): the partial doubled under its own name is
    computed from the partial, and its store at one address is refused."""
    src = _STORED_AT_ONE_ADDRESS.format(
        reduce=_SUMMED[0],
        update=_SUMMED[1],
        ahead="pass",
        behind=_lines("part = part * 2.0", _AT_ONE_ADDRESS.format("part")),
    )
    body = ast.parse(textwrap.dedent(src)).body
    (doubled,) = [
        node
        for node in ast.walk(ast.Module(body=body, type_ignores=[]))
        if isinstance(node, ast.Assign) and ast.unparse(node) == "part = part * 2.0"
    ]
    shared = ast.Name(id="part", ctx=ast.Load())
    doubled.targets[0] = shared
    doubled.value.left = shared
    with pytest.raises(exc.BackendUnsupported, match=_PARTIAL_LEFT):
        hoist_warp_reduce_from_vloop(body, rename_groups=_CARRIED, own_block_sites={})


def test_a_running_sum_stays_at_one_address() -> None:
    """The scalar matmul fallback's ``dot_acc`` adds up a thread's products
    of every K lane so far, so its sum across the threads is in the last
    lane the sum that the hoisted form reduces once behind the loop: stored
    at one address it stays, alone and added to the value from ahead of
    the loop.  The sum of a name that is not recorded as a running sum is
    one lane's, and so is the sum ahead of the lane's product, or under a
    maximum."""
    summed = f"mm = {_SUM_OF_THE_RUNNING_SUM}"
    stored = _AT_ONE_ADDRESS.format("mm")
    for behind in (
        _lines(summed, stored),
        _lines(f"mm = base + {_SUM_OF_THE_RUNNING_SUM}", stored),
        _AT_ONE_ADDRESS.format(_SUM_OF_THE_RUNNING_SUM),
    ):
        src = _RUNNING_SUM_STORED.format(ahead="pass", behind=behind)
        for lane, loads in _SPELLINGS:
            assert _hoist(src, lane, loads=loads, running="dot_acc") == ast.unparse(
                ast.parse(src)
            )
    src = _RUNNING_SUM_STORED.format(ahead="pass", behind=_lines(summed, stored))
    # The running sum is the name the final rename gives it, as recorded
    # and as read.
    for renamed, running in (
        (src.replace("dot_acc = dot_acc", "dot_acc_1 = dot_acc"), "dot_acc_1"),
        (src.replace("sum(dot_acc,", "sum(dot_acc_1,"), "dot_acc"),
    ):
        assert _hoist(renamed, {"dot_acc_1": "dot_acc"}, running=running) == (
            ast.unparse(ast.parse(renamed))
        )
    # A loop under a ``while``, which the walk does not visit, is judged
    # the same way.
    looped = "while flag:" + textwrap.indent(src, "    ")
    assert _hoist(looped, running="dot_acc") == ast.unparse(ast.parse(looped))
    with pytest.raises(exc.BackendUnsupported, match=_PARTIAL_LEFT):
        _hoist(looped)
    with pytest.raises(exc.BackendUnsupported, match=_PARTIAL_LEFT):
        _hoist(src)
    with pytest.raises(exc.BackendUnsupported, match=_PARTIAL_LEFT):
        _hoist(src, running="other_acc")
    for ahead, behind in (
        (_lines(summed, stored), "pass"),
        ("pass", _lines(f"mm = {_MAX_OF.format('dot_acc')}", stored)),
    ):
        src = _RUNNING_SUM_STORED.format(ahead=ahead, behind=behind)
        with pytest.raises(exc.BackendUnsupported, match=_PARTIAL_LEFT):
            _hoist(src, running="dot_acc")


@pytest.mark.parametrize(
    "value", ["v - total_copy", "part"], ids=["carry-of-the-lanes-before", "result"]
)
def test_an_add_of_a_partial_for_each_element_is_refused_at_any_address(
    value: str,
) -> None:
    """An atomic add to one address that the lowering records for the
    loop's lane, beside a reduction over the loop's own block: the program
    adds the value for each element of the lane, and each lane would add
    its own partial.  The twins stay: the same add recorded for another
    lane loop (each K lane's own partial sum of a split matmul is recorded
    for none), the add in a loop that holds no reduction over its own block
    (a matmul's sum over K in the lanes of N, whole in every lane), and
    the add for each element of a value that reads no partial.  A loop
    under a ``while``, which the walk does not visit, is judged the same
    way."""
    ahead, behind = (
        ("pass", _ATOMIC.format("count.iterator + row", value))
        if value == "part"
        else (_ATOMIC.format("count.iterator + row", value), "pass")
    )
    src = _STORED_IN_A_LOOP_THAT_STAYS.format(ahead=ahead, behind=behind)
    own_block = _SUM_OF.format("v")
    _refused(src, _CARRIED, _PARTIAL_ADDED, "vec_lane_1", own_block)
    _stays(src, _CARRIED, "lane_0", own_block)
    _stays(src, _CARRIED, "vec_lane_1")
    own = _ATOMIC.format("count.iterator + row", "v * 3.0")
    _stays(
        _STORED_IN_A_LOOP_THAT_STAYS.format(ahead=own, behind="pass"),
        _CARRIED,
        "vec_lane_1",
        own_block,
    )
    looped = "while flag:" + textwrap.indent(src, "    ")
    _refused(looped, _CARRIED, _PARTIAL_ADDED, "vec_lane_1", own_block)
    _stays(looped, _CARRIED, "vec_lane_1")


# A loop that stays for a reduce the hoist does not fold, with no second
# store: the carry of its result is read ahead of its update.
_UNFOLDED_CARRY = """
vals = []
for vec_lane_1 in cutlass.range_constexpr(4):
    best_copy = best
    v = cutlass.Float32(_v0[vec_lane_1])
    {entry}
    low = cute.arch.warp_reduction(v, _combine, threads_in_group=4)
    best_1 = _combine(best_copy, low)
_cute_store_u32_vec(out.iterator, vals)
"""


@pytest.mark.parametrize(
    ("entry", "reason"),
    [
        (f"vals.append({_BITS.format('best_copy')})", _PARTIAL_COLLECTED),
        (
            _lines(
                "if cutlass.Boolean(vec_lane_1 < limit):",
                f"    {_AT_THE_LANE.format('best_copy')}",
            ),
            _PARTIAL_STORED,
        ),
    ],
    ids=["appended", "stored-under-its-mask"],
)
def test_the_carry_of_a_reduce_the_pass_does_not_fold_is_a_partial(
    entry: str, reason: str
) -> None:
    """The carry stored over the tile ahead of its update by a reduce the
    hoist does not fold: each lane would store the carry of the lanes
    before, in a loop that holds no reduce the hoist folds, and with the
    element store no append."""
    src = _UNFOLDED_CARRY.format(entry=entry)
    _refused(src, {"best_1": "best"}, reason)
    _stays(src, {})


def _tile_maximum_stored(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    total = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            top = torch.amax(v, dim=-1)
            acc = acc + top
            out[tile_m, tile_n] = top[:, None].expand_as(v)
        total[tile_m] = acc
    return total


def _constant_stored(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    total = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            acc = acc + torch.sum(v, dim=-1)
            out[tile_m, tile_n] = torch.full_like(v, 3.0)
        total[tile_m] = acc
    return total


def _tile_maximum(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    total = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            acc = acc + torch.amax(x[tile_m, tile_n], dim=-1)
        total[tile_m] = acc
    return total


def _maximum_stored_beside_the_elements(
    x: torch.Tensor, out: torch.Tensor, aux: torch.Tensor
) -> torch.Tensor:
    m, n = x.shape
    total = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            top = torch.amax(v, dim=-1)
            acc = acc + top
            aux[tile_m, tile_n] = v * 2.0
            out[tile_m, tile_n] = top[:, None].expand_as(v)
        total[tile_m] = acc
    return total


def _carry_stored_ahead_of_its_update(
    x: torch.Tensor, out: torch.Tensor, aux: torch.Tensor
) -> torch.Tensor:
    m, n = x.shape
    total = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            out[tile_m, tile_n] = acc[:, None].expand_as(v)
            acc = acc + torch.sum(v, dim=-1)
            aux[tile_m, tile_n] = v * 2.0
        total[tile_m] = acc
    return total


def _carry_added_ahead_of_its_update(
    x: torch.Tensor, out: torch.Tensor, aux: torch.Tensor
) -> torch.Tensor:
    m, n = x.shape
    total = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            hl.atomic_add(out, [tile_m, tile_n], acc[:, None].expand_as(v))
            acc = acc + torch.sum(v, dim=-1)
            aux[tile_m, tile_n] = v * 2.0
        total[tile_m] = acc
    return total


def _elements_added_beside_a_reduce(
    x: torch.Tensor, out: torch.Tensor, count: torch.Tensor
) -> torch.Tensor:
    m, n = x.shape
    total = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            hl.atomic_add(out, [tile_m, tile_n], v * 3.0)
            hl.atomic_add(count, [0], v)
            acc = acc + torch.sum(v, dim=-1)
        total[tile_m] = acc
    return total


def _element_less_carry_added_to_one_address(
    x: torch.Tensor, count: torch.Tensor
) -> torch.Tensor:
    m, n = x.shape
    total = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            hl.atomic_add(count, [0], v - acc[:, None])
            acc = acc + torch.sum(v, dim=-1)
        total[tile_m] = acc
    return total


def _maximum_added_for_each_element_beside_a_store(
    x: torch.Tensor, count: torch.Tensor, aux: torch.Tensor
) -> torch.Tensor:
    m, n = x.shape
    total = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            top = torch.amax(v, dim=-1)
            acc = acc + top
            aux[tile_m, tile_n] = v * 2.0
            hl.atomic_add(count, [0], top[:, None].expand_as(v))
        total[tile_m] = acc
    return total


def _maximum_added_for_each_element(
    x: torch.Tensor, count: torch.Tensor
) -> torch.Tensor:
    m, n = x.shape
    total = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            top = torch.amax(v, dim=-1)
            acc = acc + top
            hl.atomic_add(count, [0], top[:, None].expand_as(v))
        total[tile_m] = acc
    return total


def _maximum_of_the_maxima_beside_a_store(
    x: torch.Tensor, count: torch.Tensor, aux: torch.Tensor
) -> torch.Tensor:
    m, n = x.shape
    total = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.full([tile_m], float("-inf"), dtype=torch.float32)
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            top = torch.amax(v, dim=-1)
            acc = torch.maximum(acc, top)
            aux[tile_m, tile_n] = v * 2.0
            hl.atomic_max(count, [0], top[:, None].expand_as(v))
        total[tile_m] = acc
    return total


def _maximum_of_the_maxima(x: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    total = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            top = torch.amax(v, dim=-1)
            acc = acc + top
            hl.atomic_max(count, [0], top[:, None].expand_as(v))
        total[tile_m] = acc
    return total


def _products_added_over_a_split_k(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor, aux: torch.Tensor
) -> torch.Tensor:
    m, k = x.shape
    n = y.shape[1]
    for tile_m, tile_n in hl.tile([m, n]):
        for tile_k in hl.tile(k):
            hl.atomic_add(out, [tile_m, tile_n], x[tile_m, tile_k] @ y[tile_k, tile_n])
            aux[tile_m, tile_k] = x[tile_m, tile_k] * 2
    return out


def _products_stored_over_a_split_k(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor, aux: torch.Tensor
) -> torch.Tensor:
    m, k = x.shape
    n = y.shape[1]
    for tile_m, tile_n in hl.tile([m, n]):
        for tile_k in hl.tile(k):
            out[tile_m, tile_n] = x[tile_m, tile_k] @ y[tile_k, tile_n]
            aux[tile_m, tile_k] = x[tile_m, tile_k] * 2
    return out


def _products_summed_over_a_split_k(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor, aux: torch.Tensor
) -> torch.Tensor:
    m, k = x.shape
    n = y.shape[1]
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = acc + x[tile_m, tile_k] @ y[tile_k, tile_n]
            out[tile_m, tile_n] = acc
            aux[tile_m, tile_k] = x[tile_m, tile_k] * 2
    return out


def _products_added_for_each_element_of_n(
    x: torch.Tensor, y: torch.Tensor, count: torch.Tensor
) -> torch.Tensor:
    m, k = x.shape
    n = y.shape[1]
    for tile_m in hl.tile(m):
        for tile_n, tile_k in hl.tile([n, k]):
            hl.atomic_add(count, [0], x[tile_m, tile_k] @ y[tile_k, tile_n])
    return count


def _minimum_stored_ahead_of_its_update(
    x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    m, n = x.shape
    low = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        best = hl.full([tile_m], float("inf"), dtype=torch.float32)
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            out[tile_m, tile_n] = best[:, None].expand_as(v)
            best = torch.minimum(best, torch.amin(v, dim=-1))
        low[tile_m] = best
    return low


def _carry_stored_ahead_of_its_update_alone(
    x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    m, n = x.shape
    total = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            out[tile_m, tile_n] = acc[:, None].expand_as(v)
            acc = acc + torch.sum(v, dim=-1)
        total[tile_m] = acc
    return total


def _tile_count_stored(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            count = torch.sum(torch.ones_like(v), dim=-1)
            out[tile_m, tile_n] = count[:, None].expand_as(v)
    return out


def _constant_stored_beside_the_elements(
    x: torch.Tensor, out: torch.Tensor, aux: torch.Tensor
) -> torch.Tensor:
    m, n = x.shape
    total = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            acc = acc + torch.sum(v, dim=-1)
            aux[tile_m, tile_n] = v * 2.0
            out[tile_m, tile_n] = torch.full_like(v, 3.0)
        total[tile_m] = acc
    return total


def _tile_sum_stored_in_a_row(
    x: torch.Tensor, out: torch.Tensor, row: torch.Tensor
) -> torch.Tensor:
    m, n = x.shape
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            part = torch.sum(v, dim=-1)
            out[tile_m, tile_n] = v * 2.0
            row[tile_m] = part
    return row


def _tile_count_stored_in_a_row(
    x: torch.Tensor, out: torch.Tensor, row: torch.Tensor
) -> torch.Tensor:
    m, n = x.shape
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            out[tile_m, tile_n] = v * 2.0
            row[tile_m] = torch.sum(torch.ones_like(v), dim=-1)
    return row


def _tile_maximum_stored_in_a_row(
    x: torch.Tensor, out: torch.Tensor, row: torch.Tensor
) -> torch.Tensor:
    m, n = x.shape
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            top = torch.amax(v, dim=-1)
            out[tile_m, tile_n] = v * 2.0
            row[tile_m] = top
    return row


def _tile_product_stored_in_a_row(
    x: torch.Tensor, out: torch.Tensor, row: torch.Tensor
) -> torch.Tensor:
    # ``a``: a parameter of the combiner the product's reduce is emitted
    # with, ``lambda a, b: a * b``.
    m, n = x.shape
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            a = torch.prod(v, dim=-1)
            row[tile_m] = a
    return row


def _scaled_tile_product_stored_in_a_row(
    x: torch.Tensor, out: torch.Tensor, row: torch.Tensor
) -> torch.Tensor:
    m, n = x.shape
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            b = torch.prod(v, dim=-1)
            out[tile_m, tile_n] = v * 2.0
            row[tile_m] = b * 2.0
    return row


def _tile_any_stored_in_a_row(
    x: torch.Tensor, out: torch.Tensor, row: torch.Tensor
) -> torch.Tensor:
    # ``b``: the other parameter, of ``lambda a, b: a | b``.
    m, n = x.shape
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            b = torch.any(v > 250.0, dim=-1)
            out[tile_m, tile_n] = v * 2.0
            row[tile_m] = b.to(torch.float32)
    return row


def _carry_stored_in_a_row_ahead_of_its_update(
    x: torch.Tensor, out: torch.Tensor, row: torch.Tensor
) -> torch.Tensor:
    m, n = x.shape
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            row[tile_m] = acc
            acc = acc + torch.sum(v, dim=-1)
            out[tile_m, tile_n] = v * 2.0
    return row


def _carries_stored_in_rows_behind_their_updates(
    x: torch.Tensor,
    out: torch.Tensor,
    row: torch.Tensor,
    row_top: torch.Tensor,
    row_any: torch.Tensor,
) -> torch.Tensor:
    m, n = x.shape
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        top = hl.full([tile_m], float("-inf"), dtype=torch.float32)
        hit = hl.zeros([tile_m], dtype=torch.bool)
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            acc = acc + torch.sum(v, dim=-1)
            top = torch.maximum(top, torch.amax(v, dim=-1))
            hit = hit | torch.any(v > 3.0, dim=-1)
            out[tile_m, tile_n] = v * 2.0
            row[tile_m] = acc
            row_top[tile_m] = top
            row_any[tile_m] = hit.to(torch.float32)
    return row


def _linear_carries_stored_in_rows(
    x: torch.Tensor,
    out: torch.Tensor,
    row: torch.Tensor,
    row_less: torch.Tensor,
    row_both: torch.Tensor,
) -> torch.Tensor:
    m, n = x.shape
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        less = hl.zeros([tile_m], dtype=torch.float32)
        both = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            acc = acc + 2.0 * torch.sum(v, dim=-1)
            less = less - torch.sum(v, dim=-1)
            both = both + torch.sum(v, dim=-1)
            both = both + torch.sum(v * v, dim=-1)
            out[tile_m, tile_n] = v * 2.0
            row[tile_m] = acc
            row_less[tile_m] = less
            row_both[tile_m] = both
    return row


def _carry_updated_for_some_tiles_stored_in_a_row(
    x: torch.Tensor, out: torch.Tensor, row: torch.Tensor
) -> torch.Tensor:
    m, n = x.shape
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            part = torch.sum(v, dim=-1)
            if tile_n.begin < 512:
                acc = acc + part
            out[tile_m, tile_n] = v * 2.0
            row[tile_m] = acc
    return row


def _carries_changed_for_some_tiles_stored_in_rows(
    x: torch.Tensor,
    out: torch.Tensor,
    row: torch.Tensor,
    row_reset: torch.Tensor,
    row_head: torch.Tensor,
) -> torch.Tensor:
    m, n = x.shape
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        total = hl.zeros([tile_m], dtype=torch.float32)
        head = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            part = torch.sum(v, dim=-1)
            if tile_n.begin < 512:
                acc = acc + part
                row[tile_m] = acc
            total = total + part
            if tile_n.begin < 512:
                head = total
            else:
                total = hl.zeros([tile_m], dtype=torch.float32)
            out[tile_m, tile_n] = v * 2.0
            row_reset[tile_m] = total
            row_head[tile_m] = head
    return row


def _maximum_written_as_an_if_stored_in_a_row(
    x: torch.Tensor, out: torch.Tensor, row: torch.Tensor
) -> torch.Tensor:
    m, n = x.shape
    for tile_m in hl.tile(m):
        best = hl.full([tile_m], float("-inf"), dtype=torch.float32)
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            part = torch.amax(v, dim=-1)
            if part > best:
                best = part
            out[tile_m, tile_n] = v * 2.0
            row[tile_m] = best
    return row


def _minimum_kept_for_some_lanes_stored_in_a_row(
    x: torch.Tensor, out: torch.Tensor, row: torch.Tensor
) -> torch.Tensor:
    m, n = x.shape
    for tile_m in hl.tile(m):
        low = hl.full([tile_m], float("inf"), dtype=torch.float32)
        head = hl.full([tile_m], float("inf"), dtype=torch.float32)
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            low = torch.minimum(low, torch.amin(v, dim=-1))
            out[tile_m, tile_n] = v * 2.0
            if tile_n.index < 4:
                head = low
            row[tile_m] = head
    return row


def _minimum_kept_below_a_bound_for_some_lanes_stored_in_a_row(
    x: torch.Tensor, out: torch.Tensor, row: torch.Tensor
) -> torch.Tensor:
    m, n = x.shape
    for tile_m in hl.tile(m):
        low = hl.full([tile_m], float("inf"), dtype=torch.float32)
        head = hl.full([tile_m], float("inf"), dtype=torch.float32)
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            low = torch.minimum(low, torch.amin(v, dim=-1))
            out[tile_m, tile_n] = v * 2.0
            if (tile_n.index < 4) & (low < 10.0):
                head = low
            row[tile_m] = head
    return row


def _minimum_stored_in_a_row_for_some_lanes(
    x: torch.Tensor, out: torch.Tensor, row: torch.Tensor
) -> torch.Tensor:
    m, n = x.shape
    for tile_m in hl.tile(m):
        low = hl.full([tile_m], float("inf"), dtype=torch.float32)
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            low = torch.minimum(low, torch.amin(v, dim=-1))
            out[tile_m, tile_n] = v * 2.0
            if tile_n.index < 4:
                row[tile_m] = low
    return row


def _minimum_stored_in_a_row_for_some_tiles(
    x: torch.Tensor, out: torch.Tensor, row: torch.Tensor
) -> torch.Tensor:
    m, n = x.shape
    for tile_m in hl.tile(m):
        low = hl.full([tile_m], float("inf"), dtype=torch.float32)
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            low = torch.minimum(low, torch.amin(v, dim=-1))
            out[tile_m, tile_n] = v * 2.0
            if tile_n.begin < 512:
                row[tile_m] = low
    return row


@functools.cache
def _render_stored(
    function: types.FunctionType,
    vector: int,
    packets: int,
    strided: bool = False,
    static: bool = True,
    threads: int = 32,
) -> str:
    """``strided`` makes ``out`` a view of column stride 2, which takes no
    packet store: each lane stores its element in the loop.  An argument
    named ``count`` is one element, and one named ``row...`` one value a
    row.  ``threads`` above 32 reduce across warps, by a grouped helper."""
    x = torch.empty(4, 1024, dtype=torch.float32)
    names = function.__code__.co_varnames[1 : function.__code__.co_argcount]
    outputs = [
        torch.empty(
            (1,) if name == "count" else (4,) if name.startswith("row") else x.shape
        )
        for name in names
    ]
    if strided:
        outputs[0] = torch.empty(4, 2048, dtype=torch.float32)[:, ::2]
    config = helion.Config(
        block_sizes=[1, threads * vector * packets],
        num_threads=[0, threads],
        cute_vector_widths=[1, vector],
    )
    kernel = helion.kernel(
        function, backend="cute", static_shapes=static, autotune_effort="none"
    )
    with (
        mock_cuda_unavailable(),
        cpu_render_target(reduction_smem_budget_bytes=232448),
    ):
        bound = cpu_bind(kernel, (x, *outputs))
        return bound.to_code(bound.config_spec.normalized_config(config))


@pytest.mark.parametrize(
    ("function", "packets"),
    [
        (_tile_maximum_stored, 1),
        (_tile_count_stored, 1),
        (_constant_stored, 1),
        (_constant_stored, 2),
        (_minimum_stored_ahead_of_its_update, 1),
    ],
    ids=["maximum", "count", "constant", "constant-two-packets", "carry-of-a-minimum"],
)
def test_a_lane_free_value_stored_over_the_tile_is_refused_at_vector_lanes(
    function: types.FunctionType, packets: int
) -> None:
    """Eight lanes a thread: one element in eight of the output was
    stored, the tile's maximum and a constant alike, the constant also at
    two packets a thread; and so would the carry of a minimum be, stored
    ahead of its update, which hoists."""
    with pytest.raises(exc.BackendUnsupported, match=_COLLECTED_ONCE):
        _render_stored(function, 8, packets)


def test_the_twins_of_a_lane_free_store_compile() -> None:
    """The same kernel at scalar lanes stores each element, and the kernel
    without the store keeps its hoisted maximum at eight lanes."""
    scalar = _render_stored(_tile_maximum_stored, 1, 8)
    assert "vec_lane" not in scalar and ".store(" in scalar
    hoisted = _render_stored(_tile_maximum, 8, 1)
    assert "warp_reduction_max(_helion_vfold_acc_0" in hoisted


@pytest.mark.parametrize(
    "function",
    [_maximum_stored_beside_the_elements, _carry_stored_ahead_of_its_update],
    ids=["maximum", "carry-of-the-lanes-before"],
)
def test_a_partial_stored_over_the_tile_is_refused_in_a_loop_that_stays(
    function: types.FunctionType,
) -> None:
    """The store of ``v * 2`` behind the reduce keeps the vector lane loop,
    and each of its eight lanes would store its own maximum, or the sum of
    the lanes before it, over its elements."""
    with pytest.raises(exc.BackendUnsupported, match=_PARTIAL_COLLECTED):
        _render_stored(function, 8, 1)


@pytest.mark.parametrize(
    ("strided", "static"), [(True, True), (False, False)], ids=["view", "dynamic"]
)
def test_a_partial_stored_by_the_element_is_refused_in_a_loop_that_stays(
    strided: bool, static: bool
) -> None:
    """The carry stored ahead of its update into a view of column stride
    2, or under dynamic shapes, whose stores stand under a mask: no packet
    takes the store, and each lane would store its element from the sums
    of the lanes before it."""
    with pytest.raises(exc.BackendUnsupported, match=_PARTIAL_STORED):
        _render_stored(_carry_stored_ahead_of_its_update, 8, 1, strided, static)


def test_an_atomic_of_a_partial_is_refused_in_a_loop_that_stays() -> None:
    """``hl.atomic_add(out, [tile_m, tile_n], total[:, None].expand_as(v))``
    ahead of the carry's update is one atomic a lane at the lane's address,
    which keeps the loop in place: each lane would add the sums of the
    lanes before it.  The twin adds the lane's own elements, to the lane's
    address and to one address, in the loop that keeps its sum."""
    with pytest.raises(exc.BackendUnsupported, match=_PARTIAL_STORED):
        _render_stored(_carry_added_ahead_of_its_update, 8, 1)
    code = _render_stored(_elements_added_beside_a_reduce, 8, 1)
    (loop,) = [
        node
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.For) and ast.unparse(node.target) == "vec_lane_1"
    ]
    kept = ast.unparse(loop)
    assert kept.count("cute.arch.atomic_add(") == 2 and "warp_reduction_sum(v" in kept


@pytest.mark.parametrize(
    "function",
    [
        _tile_sum_stored_in_a_row,
        _tile_maximum_stored_in_a_row,
        _scaled_tile_product_stored_in_a_row,
        _tile_any_stored_in_a_row,
        _carry_stored_in_a_row_ahead_of_its_update,
    ],
    ids=[
        "sum",
        "maximum",
        "scaled-product-named-b",
        "any-named-b",
        "carry-of-the-lanes-before",
    ],
)
def test_a_partial_stored_in_a_row_is_refused_in_a_loop_that_stays(
    function: types.FunctionType,
) -> None:
    """``row[tile_m] = torch.sum(v, dim=-1)`` beside the store of ``v * 2``
    that keeps the vector lane loop: each of the eight lanes would store
    its own sum at the row's one address, and the last lane's would stand
    for the tile's.  So would its own maximum, and the carry short of the
    last lane's sum; and its own product or ``any``, also in a variable
    that is spelled as a parameter of the reduce's combiner
    (``lambda a, b: a * b``)."""
    with pytest.raises(exc.BackendUnsupported, match=_PARTIAL_LEFT):
        _render_stored(function, 8, 1)


def test_a_count_stored_in_a_row_adds_each_lane() -> None:
    """``row[tile_m] = torch.sum(torch.ones_like(v), dim=-1)`` beside the store
    of ``v * 2``: each lane adds its one, and the row is stored once."""
    code = _render_stored(_tile_count_stored_in_a_row, 8, 1)
    (loop,) = _lane_loops(code, "vec_lane_1")
    assert "_cute_lane_value(full, lane_1, vec_lane_1)" in loop
    assert "warp_reduction_sum" not in loop and "(row.iterator" not in loop


def test_a_product_stored_in_a_row_alone_hoists() -> None:
    """``row[tile_m] = torch.prod(v, dim=-1)`` with no store that keeps the
    loop, in a variable named as the combiner's parameter ``a``: the
    product hoists, and the row is stored once behind it."""
    code = _render_stored(_tile_product_stored_in_a_row, 8, 1)
    assert "warp_reduction(_helion_vfold_acc_0, lambda a, b: a * b" in code
    assert not any("(row.iterator" in loop for loop in _lane_loops(code, "vec_lane_1"))


def test_the_carries_stored_in_rows_behind_their_updates_compile() -> None:
    """The twins, ``acc = acc + torch.sum(v, dim=-1)``, ``top =
    torch.maximum(top, torch.amax(v, dim=-1))`` and ``hit = hit |
    torch.any(v > 3.0, dim=-1)`` stored into rows behind their updates: the
    last lane stores the sum, the maximum and the ``any`` over the tile, in
    the loop that keeps the three reductions.  The boolean carry takes its
    new value by a cast at the end of the body."""
    code = _render_stored(_carries_stored_in_rows_behind_their_updates, 8, 1)
    (kept,) = _lane_loops(code, "vec_lane_1")
    assert "warp_reduction_sum(v" in kept and "warp_reduction_max(v" in kept
    assert "lambda a, b: a | b" in kept and "_cute_join_cast(" in kept
    for row in ("row", "row_top", "row_any"):
        assert f"({row}.iterator" in kept


def test_the_carries_that_are_linear_in_a_sum_compile_stored_in_rows() -> None:
    """A carry that takes the tile's sum another way than by ``+`` is the
    carry as the lane ends all the same, and the last lane stores what the
    statement stores behind the loop: ``acc = acc + 2.0 * torch.sum(v,
    dim=-1)``, ``less = less - torch.sum(v, dim=-1)`` and a carry of two
    sums compile as they did, each lane adding its share."""
    code = _render_stored(_linear_carries_stored_in_rows, 8, 1)
    (kept,) = _lane_loops(code, "vec_lane_1")
    assert kept.count("warp_reduction_sum(") >= 2
    for row in ("row", "row_less", "row_both"):
        assert f"({row}.iterator" in kept


def test_a_carry_updated_under_a_condition_compiles_stored_in_a_row() -> None:
    """``if tile_n.begin < 512: acc = acc + part`` ahead of ``row[tile_m] =
    acc``: on either path the carry is computed from the value it had when
    the lane began, and behind the ``if`` it is the carry as the lane ends.
    The arm takes its new value by the cast that joins the two paths."""
    code = _render_stored(_carry_updated_for_some_tiles_stored_in_a_row, 8, 1)
    (kept,) = _lane_loops(code, "vec_lane_1")
    assert "warp_reduction_sum(v" in kept and "_cute_join_cast(" in kept
    assert "(row.iterator" in kept


def test_carries_changed_under_a_condition_compile_stored_in_rows() -> None:
    """A name that is right on each path of an ``if`` for another reason:
    the carry updated and stored in one arm, where the store reads the
    value that the arm's cast gives the carry; the carry reset on one path
    and left as it ends the lane on the other; a snapshot of the carry
    taken on one path and left as it was on the other."""
    code = _render_stored(_carries_changed_for_some_tiles_stored_in_rows, 8, 1)
    (kept,) = _lane_loops(code, "vec_lane_1")
    assert "warp_reduction_sum(v" in kept and kept.count("_cute_join_cast(") >= 3
    for row in ("row", "row_reset", "row_head"):
        assert f"({row}.iterator" in kept


def test_a_maximum_written_as_an_if_compiles_stored_in_a_row() -> None:
    """``if part > best: best = part``: the carry takes the lane's maximum
    where it is above the carry, which reads the carry in the condition,
    and behind the ``if`` it is the carry as the lane ends."""
    code = _render_stored(_maximum_written_as_an_if_stored_in_a_row, 8, 1)
    (kept,) = _lane_loops(code, "vec_lane_1")
    assert "warp_reduction_max(v" in kept and "(row.iterator" in kept


def test_a_carry_stored_in_a_row_for_some_lanes_is_refused() -> None:
    """``if tile_n.index < 4: row[tile_m] = low`` behind the minimum's
    update: each thread stores the carry in the lanes whose element meets
    the condition, and the row keeps the minimum of the lanes up to the
    last one that stored.  Under a condition that is the same in every
    lane (``tile_n.begin < 512``) the last lane stores the tile's.  The
    check ahead of the stores' refuses the ``if`` on the lane, which reads
    the carry of a minimum the pass folds."""
    with pytest.raises(exc.BackendUnsupported, match=_PARTIAL_READ):
        _render_stored(_minimum_stored_in_a_row_for_some_lanes, 8, 1)
    # So does a snapshot of the carry taken in those lanes and stored
    # behind the ``if``, also where the condition reads the carry as well.
    for kept_for_some_lanes in (
        _minimum_kept_for_some_lanes_stored_in_a_row,
        _minimum_kept_below_a_bound_for_some_lanes_stored_in_a_row,
    ):
        with pytest.raises(exc.BackendUnsupported, match=_PARTIAL_READ):
            _render_stored(kept_for_some_lanes, 8, 1)
    code = _render_stored(_minimum_stored_in_a_row_for_some_tiles, 8, 1)
    (kept,) = _lane_loops(code, "vec_lane_1")
    assert "_cute_nan_min" in kept and "(row.iterator" in kept


def _render_products(
    function: types.FunctionType, args: tuple[torch.Tensor, ...], **config: list[int]
) -> str:
    kernel = helion.kernel(
        function, backend="cute", static_shapes=True, autotune_effort="none"
    )
    with (
        mock_cuda_unavailable(),
        cpu_render_target(reduction_smem_budget_bytes=232448),
    ):
        bound = cpu_bind(kernel, args)
        return bound.to_code(
            bound.config_spec.normalized_config(helion.Config(**config))
        )


def _lane_loops(code: str, target: str) -> list[str]:
    return [
        ast.unparse(node)
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.For) and ast.unparse(node.target) == target
    ]


def test_an_atomic_of_each_lanes_own_sum_stays_at_one_address() -> None:
    """The scalar matmul fallback splits K across eight lanes and adds each
    lane's partial sum of products to ``out[tile_m, tile_n]``, in the loop
    that the store of ``x * 2`` keeps.  The sums add up to the contraction
    and the address reads no value of the lane: the config compiles as it
    did."""
    args = (
        torch.empty(2, 256),
        torch.empty(256, 1),
        torch.empty(2, 1),
        torch.empty(2, 256),
    )
    code = _render_products(
        _products_added_over_a_split_k,
        args,
        block_sizes=[1, 1, 256],
        num_threads=[1, 1, 32],
        cute_vector_widths=[1, 1, 8],
    )
    (kept,) = _lane_loops(code, "vec_lane_2")
    assert "cute.arch.atomic_add(" in kept and "warp_reduction_sum(" in kept


@pytest.mark.parametrize(
    ("function", "stored"),
    [
        (_products_stored_over_a_split_k, "mm"),
        (_products_summed_over_a_split_k, "acc"),
    ],
    ids=["product", "accumulated"],
)
def test_a_split_matmuls_running_sum_stays_at_one_address(
    function: types.FunctionType, stored: str
) -> None:
    """The same split K with the contraction stored into ``out[tile_m,
    tile_n]``, alone and added to a value from ahead of the K loop: every
    lane stores the sum across the threads of their running sums, and the
    last lane's is the contraction.  The config compiles as it did."""
    args = (
        torch.empty(2, 256),
        torch.empty(256, 1),
        torch.empty(2, 1),
        torch.empty(2, 256),
    )
    code = _render_products(
        function,
        args,
        block_sizes=[1, 1, 256],
        num_threads=[1, 1, 32],
        cute_vector_widths=[1, 1, 8],
    )
    (kept,) = _lane_loops(code, "vec_lane_2")
    assert "warp_reduction_sum(dot_acc" in kept
    assert f".store(cutlass.Float32({stored}))" in kept


def test_a_sum_over_another_block_is_added_by_each_lane_of_n() -> None:
    """The scalar matmul fallback reduces over K in a loop over eight lanes
    of N, where each lane's sum is whole.  The reduction lowering keeps the
    lanes of N apart in the sum over K, so the loop stays and each lane
    adds its own sum: the lanes' sums at one address.  The loop holds no
    reduction over its own block, and the config compiles as it did."""
    args = (torch.empty(2, 64), torch.empty(64, 16), torch.empty(1))
    code = _render_products(
        _products_added_for_each_element_of_n,
        args,
        block_sizes=[1, 8, 32],
        num_threads=[1, 1, 32],
        cute_vector_widths=[1, 8, 1],
    )
    assert "_helion_vfold_acc" not in code
    assert code.count("cute.arch.atomic_add(") == 1
    (lane_body,) = _lane_loops(code, "vec_lane_1")
    assert "warp_reduction_sum(dot_product_0" in lane_body
    assert "cute.arch.atomic_add(" in lane_body


@pytest.mark.parametrize(
    ("function", "threads"),
    [
        (_element_less_carry_added_to_one_address, 32),
        (_maximum_added_for_each_element_beside_a_store, 32),
        (_maximum_added_for_each_element_beside_a_store, 64),
    ],
    ids=["carry-of-the-lanes-before", "maximum", "maximum-across-warps"],
)
def test_an_add_of_a_partial_for_each_element_is_refused_in_a_loop_that_stays(
    function: types.FunctionType, threads: int
) -> None:
    """``hl.atomic_add(count, [0], v - total[:, None])`` ahead of the
    carry's update, and ``hl.atomic_add(count, [0], top[:, None].expand_as(v))``
    beside the store that keeps the loop: the value spans the lane's axis,
    so the program adds it for each element, and each of the eight lanes
    would add from the sums of the lanes before it, or its own maximum.
    The maximum of 64 threads is a grouped helper's across two warps, the
    loop's reduction over its own block as the direct call of one warp
    is."""
    with pytest.raises(exc.BackendUnsupported, match=_PARTIAL_ADDED):
        _render_stored(function, 8, 1, threads=threads)


@pytest.mark.parametrize("threads", [32, 64], ids=["one-warp", "across-warps"])
def test_an_add_of_the_maximum_for_each_element_is_refused_behind_hoisted_reductions(
    threads: int,
) -> None:
    """Without the store the maximum hoists, and the add of it, which reads
    no value of a lane, would run once a thread where the program adds once
    an element."""
    with pytest.raises(exc.BackendUnsupported, match=_ADDED_ONCE):
        _render_stored(_maximum_added_for_each_element, 8, 1, threads=threads)


def test_a_maximum_of_each_lanes_own_maximum_compiles() -> None:
    """The twins take ``hl.atomic_max``: the maximum of the lanes' maxima is
    the tile's, once a lane in the loop that the store keeps and once
    behind the hoisted reduce."""
    kept = _render_stored(_maximum_of_the_maxima_beside_a_store, 8, 1)
    (lane_body,) = _lane_loops(kept, "vec_lane_1")
    assert "_cute_atomic_max_float32(" in lane_body and "reduction_max(v" in lane_body
    hoisted = _render_stored(_maximum_of_the_maxima, 8, 1)
    assert "warp_reduction_max(_helion_vfold_acc_0" in hoisted
    assert hoisted.count("_cute_atomic_max_float32(") == 1
    assert not any(
        "_cute_atomic_max_float32(" in loop
        for loop in _lane_loops(hoisted, "vec_lane_1")
    )


def test_an_element_store_of_the_carry_runs_in_the_fold_loop() -> None:
    """The twin, without the store that keeps the loop: the sum hoists,
    and each lane stores the carry from ahead of the tile in the fold
    loop."""
    code = _render_stored(_carry_stored_ahead_of_its_update_alone, 8, 1, True)
    (loop,) = [
        node
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.For) and ast.unparse(node.target) == "vec_lane_1"
    ]
    assert ".store(" in ast.unparse(loop) and "reduc" not in ast.unparse(loop)
    assert "warp_reduction_sum(_helion_vfold_acc_0" in code


def test_a_constant_stored_over_the_tile_stays_in_a_loop_that_stays() -> None:
    """The twin: the loop keeps its reduce and both appends, each once a
    lane, and the constant is the same in every lane."""
    code = _render_stored(_constant_stored_beside_the_elements, 8, 1)
    (loop,) = [
        node
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.For) and ast.unparse(node.target) == "vec_lane_1"
    ]
    kept = ast.unparse(loop)
    assert kept.count(".append(") == 2 and "warp_reduction_sum(v" in kept


# A lane loop as the bounded cache leaves it, with a reduce the collapse
# did not take.
_CACHED_LANES = """
for _helion_cache_lane in cutlass.range_constexpr({trips}):
    lane_1 = cutlass.Int32(_helion_cache_lane)
    top_copy = top
    acc = cutlass.Float32(float('-inf'))
    for vec_lane_1 in cutlass.range_constexpr(4):
        acc = cute.arch.fmax(acc, cache[lane_1 * 4 + vec_lane_1], nan=True)
    {reduce}
    {use}
"""
_OWN_LANES = _CACHED_LANES.replace(
    "for _helion_cache_lane in cutlass.range_constexpr({trips}):\n"
    "    lane_1 = cutlass.Int32(_helion_cache_lane)",
    "for lane_1 in range({trips}):",
)
_MAX = "part = cutlass.Float32(cute.arch.warp_reduction_max(acc, threads_in_group=32))"
_GROUPED = "part = cutlass.Float32(_cute_grouped_reduce_shared_two_stage(acc, 'max', cutlass.Float32(float('-inf')), lane, lane_in_group, lane_mod_pre, pre=1, group_span=64, group_count=1))"
_MIN = "part = cute.arch.warp_reduction(acc, _cute_nan_min, threads_in_group=32)"
_OWN_MAX = "top_1 = cute.math.max(cutlass.Float32(top_copy), cutlass.Float32(part), propagate_nan=True)"
_SITES = {"lane_1": {"<a recorded reduce>"}}
# A reduce left in the loop, whatever takes its result: a carry of another
# kind, the reduce's own carry (which the collapse moves behind the loop
# where it can), a grouped reduce, a minimum by its combiner, one under a
# branch.
_LEFT = {
    "assigned": (_MAX, "top_1 = part"),
    "own_carry": (_MAX, _OWN_MAX),
    "grouped": (_GROUPED, "top_1 = part"),
    "minimum": (_MIN, "top_1 = cute.math.min(top_copy, part)"),
    "under_a_branch": (f"if flag:\n        {_MAX}", _OWN_MAX),
}


def _left(template: str, reduce: str, use: str, trips: int = 4) -> ast.Call | None:
    source = template.format(trips=trips, reduce=reduce, use=use)
    return reduce_left_once_a_lane(ast.parse(source).body, _SITES)


@pytest.mark.parametrize("form", [*_LEFT])
def test_a_reduce_left_once_a_lane_is_found(form: str) -> None:
    found = _left(_CACHED_LANES, *_LEFT[form])
    assert found is not None and "reduc" in ast.unparse(found.func)


def test_a_reduce_is_one_lanes_in_a_loop_of_several_trips_over_its_lane() -> None:
    """In the lane's own loop as in the cached one; one trip covers the
    block, a loop over a lane without recorded reductions reduces another
    block, and a reduce behind the loop has every lane in its input."""
    reduce, use = _LEFT["assigned"]
    assert _left(_OWN_LANES, reduce, use) is not None
    assert _left(_CACHED_LANES, reduce, use, trips=1) is None
    assert _left(_CACHED_LANES, reduce, use, trips=2) is not None
    source = _CACHED_LANES.format(trips=4, reduce=reduce, use=use)
    other = {"lane_2": {"<a recorded reduce>"}}
    assert reduce_left_once_a_lane(ast.parse(source).body, other) is None
    behind = _CACHED_LANES.format(trips=4, reduce="pass", use="pass")
    body = ast.parse(f"{behind}{reduce}\n{use}").body
    assert reduce_left_once_a_lane(body, _SITES) is None
    # A loop that binds the lane to another value than its own counter
    # does not walk it.
    first = source.replace("Int32(_helion_cache_lane)", "Int32(0)")
    assert reduce_left_once_a_lane(ast.parse(first).body, _SITES) is None
    # The loop is found wherever it stands: under a branch, in its
    # ``else``, behind a cached loop that keeps no reduce.
    nested = "if flag:" + textwrap.indent(source, "    ")
    assert reduce_left_once_a_lane(ast.parse(nested).body, _SITES) is not None
    in_else = "if flag:\n    pass\nelse:" + textwrap.indent(source, "    ")
    assert reduce_left_once_a_lane(ast.parse(in_else).body, _SITES) is not None
    assert reduce_left_once_a_lane(ast.parse(behind + source).body, _SITES) is not None
    # A loop whose extent is no literal may run several trips, and the
    # lane's binding need not be the loop's first statement nor name a
    # dtype.
    unknown = source.replace("range_constexpr(4)", "range_constexpr(0, 4)", 1)
    assert reduce_left_once_a_lane(ast.parse(unknown).body, _SITES) is not None
    later = source.replace("    lane_1 =", "    base = tile_offset_1\n    lane_1 =")
    assert reduce_left_once_a_lane(ast.parse(later).body, _SITES) is not None
    bare = source.replace("cutlass.Int32(_helion_cache_lane)", "_helion_cache_lane")
    assert reduce_left_once_a_lane(ast.parse(bare).body, _SITES) is not None


def test_the_request_declines_for_a_lanes_partial() -> None:
    reduce, use = _LEFT["assigned"]
    source = _CACHED_LANES.format(trips=4, reduce=reduce, use=use)
    request = BoundedCacheRequest(use_layout_relations=False, completed=True)
    request.decline_lane_partials(ast.parse(source).body, {})
    assert request.completed
    request.decline_lane_partials(ast.parse(source).body, _SITES)
    assert not request.completed
    # A variant that did not complete stays so where no reduce is left.
    kept_none = _CACHED_LANES.format(trips=4, reduce="pass", use="pass")
    request.decline_lane_partials(ast.parse(kept_none).body, _SITES)
    assert not request.completed


def test_the_last_device_body_pass_asks_with_the_recorded_lanes() -> None:
    def run(reduce: str, use: str, lanes: dict[str, set[str]]) -> bool:
        source = _CACHED_LANES.format(trips=4, reduce=reduce, use=use)
        request = BoundedCacheRequest(use_layout_relations=False, completed=True)
        state = types.SimpleNamespace(
            bounded_cache_request=request,
            kernel_body=ast.parse(source).body,
            fn=types.SimpleNamespace(
                cute_state=types.SimpleNamespace(
                    lanes=types.SimpleNamespace(lane_fold_reduce_sites=lanes)
                )
            ),
        )
        entry = DEVICE_BODY_PASSES[-1]
        assert entry.name == "bounded_cache_decline_lane_partials"
        assert entry.gate(state)
        entry.run(state)
        return request.completed

    assert not run(*_LEFT["assigned"], _SITES)
    assert run(*_LEFT["assigned"], {})
    assert run("pass", "pass", _SITES)


def _last_tile_maximum(x: torch.Tensor, top_out: torch.Tensor, gap_out: torch.Tensor):
    m, n = x.shape
    for tile_m in hl.tile(m):
        top = hl.zeros([tile_m], dtype=torch.float32)
        gap = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            top = torch.amax(x[tile_m, tile_n], dim=-1)
        for tile_k in hl.tile(n):
            gap = gap + torch.sum(x[tile_m, tile_k] - top[:, None], dim=-1)
        top_out[tile_m] = top
        gap_out[tile_m] = gap
    return top_out, gap_out


def _running_maximum(x: torch.Tensor, top_out: torch.Tensor, gap_out: torch.Tensor):
    m, n = x.shape
    for tile_m in hl.tile(m):
        top = hl.zeros([tile_m], dtype=torch.float32)
        gap = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            top = torch.maximum(top, torch.amax(x[tile_m, tile_n], dim=-1))
        for tile_k in hl.tile(n):
            gap = gap + torch.sum(x[tile_m, tile_k] - top[:, None], dim=-1)
        top_out[tile_m] = top
        gap_out[tile_m] = gap
    return top_out, gap_out


@functools.cache
def _render_two_sweeps(function: object, sequence: str) -> str:
    """Two column sweeps of a row at four packets of four lanes a thread,
    with dynamic shapes, as the bounded sequences take them."""
    config = helion.Config(
        block_sizes=[1, 1024, 1024],
        num_threads=[0, 64, 64],
        pid_type="flat",
        cute_vector_widths=[1, 4, 4],
        cute_lane_layouts=["blocked", "strided", "strided"],
        cute_reduction_sequence=sequence,
        cute_cluster_n=1,
    )
    kernel = helion.kernel(
        function, backend="cute", static_shapes=False, autotune_effort="none"
    )
    args = (torch.empty(3, 768), torch.empty(3), torch.empty(3))
    with (
        mock_cuda_unavailable(),
        cpu_render_target(reduction_smem_budget_bytes=232448),
    ):
        bound = cpu_bind(kernel, args)
        return bound.to_code(bound.config_spec.normalized_config(config))


@pytest.mark.parametrize("sequence", ["bounded", "bounded_layout"])
def test_the_bounded_variant_is_declined_where_a_carry_takes_one_lanes_maximum(
    sequence: str,
) -> None:
    """``top = amax(v)`` in the first sweep: the variant kept the maximum
    of the last of a thread's four lanes.  The kernel compiles to the code
    it has without the sequence."""
    assert _render_two_sweeps(_last_tile_maximum, sequence) == _render_two_sweeps(
        _last_tile_maximum, "scalar"
    )


def test_the_bounded_variant_stays_where_the_reduces_own_carry_takes_it() -> None:
    """The twin, ``top = maximum(top, amax(v))``: the collapse runs the
    reduce once behind the cached lane loop, and the variant is attached."""
    functions = {
        node.name: node
        for node in ast.parse(_render_two_sweeps(_running_maximum, "bounded")).body
        if isinstance(node, ast.FunctionDef)
    }
    variant = functions["_helion__running_maximum_bounded"]
    cached = [
        node
        for node in ast.walk(variant)
        if isinstance(node, ast.For)
        and "_helion_cache_lane" in ast.unparse(node.target)
    ]
    assert len(cached) == 2
    assert not any("_cute_grouped_reduce" in ast.unparse(loop) for loop in cached)
    assert ast.unparse(variant).count("_cute_grouped_reduce") == 2
