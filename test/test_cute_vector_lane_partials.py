"""A cross-thread reduce that ``hoist_warp_reduce`` leaves in a constexpr
V-loop combines one V lane of every thread: a partial of the reduction over
the loop's block.  Values the same in every lane and later reduces may fold
the partials; per-element values computed from one may not, and such a
config is refused (``_per_lane_reduce_escape``).  Per-element statements
behind the last reduce run in a V-loop of their own behind the hoisted
reduces where that computes the program (``_trailing_vloop_members``).
Elsewhere a vector lane loop that only a statement of the lane keeps from
hoisting (ahead of its reduces, between two of them or behind them) is
refused where one of the reduces reads a reduce's result, of its own lane
or of the lane before through a carried value; where none does, the loop
is kept.  A loop the hoist does not walk (under a ``while``, a ``try`` or
a ``match``) stays as written and is refused for such a reduce, with the
statement or without, where every reduce of it would hoist."""

from __future__ import annotations

import ast
import itertools
import re
import textwrap

import pytest
import torch

import helion
from helion import exc
from helion._compiler.ast_read_writes import HELION_VEC_LANE_OF_ATTR
from helion._compiler.ast_read_writes import binding_targets
from helion._compiler.cute.fold_lane_reductions import fold_site_identity
from helion._compiler.cute.hoist_warp_reduce import (
    _trailing_vloop_members as trailing_vloop_members,
)
from helion._compiler.cute.hoist_warp_reduce import hoist_warp_reduce_from_vloop
from helion._compiler.cute.lane_memory_order import MemoryFacts
from helion._compiler.cute.lane_memory_order import register_names
from helion._testing import DEVICE
from helion._testing import cpu_render_target
from helion._testing import skipIfNotCUDA
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.cute_lane_fold import centered_rows
import helion.language as hl

pytestmark = pytest.mark.cpu_only


def _hoist(src: str, rename_groups: dict[str, str] | None = None) -> str:
    """The pass on a body of a kernel that stores through no tensor."""
    body = ast.parse(textwrap.dedent(src)).body
    body = hoist_warp_reduce_from_vloop(
        body,
        rename_groups=rename_groups,
        memory=MemoryFacts.of(body, written=frozenset()),
    )
    return ast.unparse(ast.Module(body=body, type_ignores=[]))


def test_elements_stored_behind_the_reduce_read_the_whole_reduction() -> None:
    """``v - v.sum()``: the reduce is hoisted and the per-element statements
    behind it run in a V-loop of their own, with the lane values they read
    recomputed, so every element is stored minus the whole sum."""
    src = """
    vals = []
    for vec_lane_1 in cutlass.range_constexpr(4):
        v = cutlass.Float32(_v0[vec_lane_1])
        s = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=4))
        d = v - s
        vals.append(cutlass.Float32(d))
    """
    expected = """
    vals = []
    _helion_vfold_acc_0 = cutlass.Float32(0)
    for vec_lane_1 in cutlass.range_constexpr(4):
        v = cutlass.Float32(_v0[vec_lane_1])
        _helion_vfold_acc_0 = _helion_vfold_acc_0 + cutlass.Float32(_v0[vec_lane_1])
    s = cutlass.Float32(cute.arch.warp_reduction_sum(_helion_vfold_acc_0, threads_in_group=4))
    for vec_lane_1 in cutlass.range_constexpr(4):
        v = cutlass.Float32(_v0[vec_lane_1])
        d = v - s
        vals.append(cutlass.Float32(d))
    """
    assert _hoist(src) == ast.unparse(ast.parse(textwrap.dedent(expected)))


@pytest.mark.parametrize(
    "tail",
    [
        # ``m`` is updated behind its reader: the trailing loop would read
        # the updated value.
        "d = v - s - m\n        vals.append(d)\n        m = s",
        # ``n`` is carried from one V lane to the next.
        "n = n + v\n        (ptr + vec_lane_1).store(n - s)",
        # A name bound under a branch: V-dependence follows assignments.
        "if v > s:\n            k = v\n        (ptr + vec_lane_1).store(k)",
        # ``d`` is rebound behind the per-element statement: the scalar
        # statements run ahead of the trailing loop.
        "d = v - s\n        vals.append(d)\n        d = s",
        # ``w`` is read by no reduce: its statement, ahead of the first
        # reduce, has no place in a reduce's fold.
        "(ptr + vec_lane_1).store(w - s)",
    ],
)
def test_a_partial_stored_per_element_is_refused(tail: str) -> None:
    """Per-element statements behind the reduce that a V-loop of their own
    would not compute as in place keep the loop, and the config is refused:
    each element would be stored with one lane's sum."""
    src = f"""
    for vec_lane_1 in cutlass.range_constexpr(4):
        w = cutlass.Float32(_w0[vec_lane_1])
        v = cutlass.Float32(_v0[vec_lane_1])
        s = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=4))
        {tail}
    """
    if "w - s" not in tail:
        src = src.replace("        w = cutlass.Float32(_w0[vec_lane_1])\n", "")
    with pytest.raises(exc.BackendUnsupported, match="other than an assignment reads"):
        _hoist(src)


def test_a_lane_value_only_the_store_reads_ahead_of_the_reduce_is_refused() -> None:
    """``w - v.sum()`` with ``w`` bound ahead of the reduce: no reduction
    reads it, so it has no place in a reduce's fold, and a loop with a
    trailing V-loop runs no other statements ahead of its first reduce.  The
    loop is left alone whatever is known of the store's memory, and the
    config is refused.  Bound behind the reduce, ``w`` is a statement of the
    trailing loop."""
    src = """
    _w0 = cute.arch.load(w_in.iterator + base, ir.VectorType.get([4], cutlass.Float32.mlir_type))
    _v0 = cute.arch.load(v_in.iterator + base, ir.VectorType.get([4], cutlass.Float32.mlir_type))
    for vec_lane_1 in cutlass.range_constexpr(4):
        w = cutlass.Float32(_w0[vec_lane_1])
        v = cutlass.Float32(_v0[vec_lane_1])
        s = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=4))
        (out.iterator + base + vec_lane_1).store(w - s)
    """

    def hoist(text: str) -> str:
        body = ast.parse(textwrap.dedent(text)).body
        tensors = frozenset({"out", "w_in", "v_in"})
        memory = MemoryFacts(
            tensors=tensors,
            disjoint=[frozenset({"out", "w_in"}), frozenset({"out", "v_in"})],
            registers=register_names(body, tensors),
            written=frozenset(),
        )
        result = hoist_warp_reduce_from_vloop(body, memory=memory)
        return ast.unparse(ast.Module(body=result, type_ignores=[]))

    with pytest.raises(exc.BackendUnsupported, match="other than an assignment reads"):
        hoist(src)
    bound = "        w = cutlass.Float32(_w0[vec_lane_1])\n"
    reduce = "threads_in_group=4))\n"
    assert src.count(bound) == src.count(reduce) == 1
    hoisted = hoist(src.replace(bound, "").replace(reduce, reduce + bound))
    assert "warp_reduction_sum(_helion_vfold_acc_0, threads_in_group=4)" in hoisted
    trailing = hoisted[hoisted.rindex("for vec_lane_1 in ") :]
    assert trailing.endswith(
        "    w = cutlass.Float32(_w0[vec_lane_1])\n"
        "    (out.iterator + base + vec_lane_1).store(w - s)"
    )


def test_a_statement_between_two_reduces_keeps_its_loop() -> None:
    """With a trailing V-loop every per-lane statement needs a place: the
    store between the reduces is in no reduce's fold and not behind the last
    one, so the loop is left alone (and refused: its stores read partials)."""
    src = """
    for vec_lane_1 in cutlass.range_constexpr(4):
        v = cutlass.Float32(_v0[vec_lane_1])
        m = cutlass.Float32(cute.arch.warp_reduction_max(v, threads_in_group=4))
        (ptr_a + vec_lane_1).store(v - m)
        s = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=4))
        (ptr_b + vec_lane_1).store(v - s)
    """
    with pytest.raises(exc.BackendUnsupported, match="other than an assignment reads"):
        _hoist(src)
    # Stores that read no partial stay in the loop, both of them.
    plain = src.replace("v - m", "v").replace("v - s", "v")
    assert _hoist(plain) == ast.unparse(ast.parse(textwrap.dedent(plain)))


def test_a_reduce_statement_that_is_more_than_its_reduce_keeps_its_loop() -> None:
    """A reduce statement is hoisted whole and runs once, so where a
    trailing loop would be formed everything of it beside the reduce call's
    input has to be the same in every lane by its form: ``reduce(v) + v``
    would add the last lane's ``v``, and the trailing loop would store what
    is computed from it for every element."""
    src = """
    vals = []
    for vec_lane_1 in cutlass.range_constexpr(4):
        v = cutlass.Float32(_v0[vec_lane_1])
        s = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=4)) + v
        d = v - s
        vals.append(cutlass.Float32(d))
    """
    beside = "threads_in_group=4)) + v"
    load = "        v = cutlass"
    reduce = "        s = cutlass"

    def kept(text: str) -> None:
        # The loop is left alone, and refused for the partial its stores read.
        with pytest.raises(exc.BackendUnsupported):
            _hoist(text)

    kept(src)
    # The lane's index.
    kept(src.replace(beside, "threads_in_group=4)) + vec_lane_1"))
    # A lane value under another name.
    kept(
        src.replace(reduce, f"        k = v * 2\n{reduce}").replace(
            beside, "threads_in_group=4)) + k"
        )
    )
    # A value the lane before left: ``saved`` is bound ahead of the load.
    kept(
        src.replace(load, f"        saved = v\n{load}").replace(
            beside, "threads_in_group=4)) + saved"
        )
    )
    # A binding that may not run.
    kept(
        src.replace(
            reduce,
            f"        for j in range(0):\n            v = cutlass.Float32(0)\n{reduce}",
        )
    )
    # An element of a cache, a call that is not the DSL's, and one of the
    # DSL's that does more than compute a value (it would run once).
    kept(src.replace(beside, "threads_in_group=4)) + cache[0]"))
    kept(src.replace(beside, "threads_in_group=4)) + len(vals)"))
    kept(
        src.replace(
            beside, "threads_in_group=4)) + cute.arch.atomic_add(ptr, cutlass.Int32(1))"
        )
    )
    # A lane value among the reduce call's own arguments.
    kept(
        src.replace(beside, "threads_in_group=k))").replace(
            reduce, f"        k = 4 + vec_lane_1\n{reduce}"
        )
    )
    # What is the same in every lane by its form is hoisted with the call: a
    # scalar the loop does not bind, one it binds to such a value, a
    # component of the thread's index.
    for scalar, bound in (
        ("threads_in_group=4)) + bias", ""),
        ("threads_in_group=groups)) * 2.0", ""),
        ("threads_in_group=4)) + bias", "        bias = cutlass.Float32(1) + shift\n"),
        ("threads_in_group=4)) + cutlass.Float32(cute.arch.thread_idx()[0])", ""),
    ):
        hoisted = _hoist(src.replace(beside, scalar).replace(load, bound + load))
        assert hoisted.count("for vec_lane_1 in") == 2
        assert (
            f"{scalar.replace('(v', '(_helion_vfold_acc_0')}\nfor vec_lane_1 in"
            in hoisted
        )


def test_a_recomputed_statement_with_effects_keeps_its_loop() -> None:
    """The trailing V-loop would run the atomic a second time."""
    src = textwrap.dedent(
        """
        for vec_lane_1 in cutlass.range_constexpr(4):
            old = cute.arch.atomic_add(ptr + vec_lane_1, one)
            v = cutlass.Float32(old)
            s = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=4))
            vals.append(old)
        """
    )
    assert _hoist(src) == ast.unparse(ast.parse(src))


@pytest.mark.parametrize(
    "body",
    [
        # An atomic in the folds of two reduces would run in both.
        """
        old = cute.arch.atomic_add(ptr + vec_lane_1, one)
        v = cutlass.Float32(old)
        s = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=4))
        m = cutlass.Float32(cute.arch.warp_reduction_max(v, threads_in_group=4))
        vals.append(_v1[vec_lane_1])
        """,
        # The trailing loop would load ``x`` again behind the scalar store.
        """
        v = cutlass.Float32((x_ptr + vec_lane_1).load())
        s = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=4))
        x_ptr.store(one)
        (y_ptr + vec_lane_1).store(v)
        """,
        # A lane's load would run again behind the store of the lane before
        # it, to memory that may be the same.
        """
        v = cutlass.Float32((p + vec_lane_1).load())
        s = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=4))
        (p + (vec_lane_1 ^ 1)).store(v)
        """,
        # A scalar load behind the trailing store would run ahead of it.
        """
        v = cutlass.Float32((q + vec_lane_1).load())
        s = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=4))
        vals.append(v)
        observed = p.load()
        """,
    ],
)
def test_memory_effects_beside_a_trailing_statement_keep_the_loop(body: str) -> None:
    """With a trailing V-loop the per-lane statements ahead of the last
    reduce run more than once and the scalar statements run between the
    loops, so all of them have to be pure register work."""
    src = "for vec_lane_1 in cutlass.range_constexpr(4):" + textwrap.indent(
        textwrap.dedent(body), "    "
    )
    assert _hoist(src) == ast.unparse(ast.parse(src))


def test_a_loop_that_walks_no_packet_keeps_its_per_iteration_reduce() -> None:
    """A constexpr loop other than a packet's lanes reduces once per
    iteration by design: a store behind its reduce does not hoist it."""
    src = textwrap.dedent(
        """
        for token in cutlass.range_constexpr(4):
            v = cutlass.Float32(_v0[token])
            s = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=4))
            (ptr + token).store(s)
        """
    )
    assert _hoist(src) == ast.unparse(ast.parse(src))


@pytest.mark.parametrize("place", ["ahead", "between", "behind"])
def test_a_barrier_among_the_lanes_statements_keeps_the_loop_as_it_is(
    place: str,
) -> None:
    """The accesses of one tensor name are ordered by the barriers that the
    barrier walk and the thread barriers placed before this pass ran.  Where
    a statement of the lane stands behind the reduction, a
    ``cute.arch.sync_threads()`` in the V-loop, wherever it stands, is no
    register work, and the loop keeps its reduction.  (With the store ahead of
    the reduction the lanes that need the barrier keep it: ``test_a_barrier_*``
    in ``test_cute_hoist_warp_reduce_unit.py``.)"""
    lines = [
        "    v = cutlass.Float32(_v0[vec_lane_1])",
        "    s = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=4))",
        "    (out.iterator + vec_lane_1).store(v * 2)",
    ]
    head = [
        "_v0 = cute.arch.load(x_ptr, ir.VectorType.get([4], cutlass.Float32.mlir_type))",
        "for vec_lane_1 in cutlass.range_constexpr(4):",
    ]

    def hoist(statements: list[str]) -> str:
        body = ast.parse("\n".join([*head, *statements])).body
        memory = MemoryFacts.of(body, frozenset({"out"}), written=frozenset({"out"}))
        hoisted = hoist_warp_reduce_from_vloop(body, memory=memory)
        return ast.unparse(ast.Module(body=hoisted, type_ignores=[]))

    assert "_helion_vfold_acc_0" in hoist(lines)
    index = {"ahead": 0, "between": 2, "behind": 3}[place]
    lines.insert(index, "    cute.arch.sync_threads()")
    assert hoist(lines) == ast.unparse(ast.parse("\n".join([*head, *lines])))


_PACKET_ROW = """
_v0 = {packet}
kept = []
for vec_lane_1 in cutlass.range_constexpr(4):
    v = cutlass.Float32({value})
    s = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=4))
    k = cutlass.Float32({scale})
    kept.append(cutlass.Float32(v * k))
_cute_store_u32_vec(out.iterator + lane_base_1, kept)
"""
_LANE_VALUE = "_v0[vec_lane_1]"
_OF_FOUR = "ir.VectorType.get([4], cutlass.Float32.mlir_type)"
_PLAIN_PACKET = f"cute.arch.load(x.iterator + lane_base_1, {_OF_FOUR})"


def _hoist_packet_row(
    value: str = _LANE_VALUE, scale: str = "2.0", packet: str = _PLAIN_PACKET
) -> bool:
    """Whether the pass gives the packet store of ``_PACKET_ROW`` a loop of
    its own, in a kernel whose tensors ``x``, ``out`` and ``res`` are all
    proven apart and that stores through ``out`` and ``res``."""
    text = _PACKET_ROW.format(value=value, scale=scale, packet=packet)
    body = ast.parse(text).body
    tensors = frozenset({"x", "out", "res"})
    pairs = [frozenset(pair) for pair in itertools.combinations(sorted(tensors), 2)]
    memory = MemoryFacts.of(body, tensors, pairs, frozenset({"out", "res"}))
    hoisted = hoist_warp_reduce_from_vloop(body, memory=memory)
    code = ast.unparse(ast.Module(body=hoisted, type_ignores=[]))
    if code == ast.unparse(ast.parse(text)):
        return False
    # The fold loop, the reduction, and the loop that fills the store's list.
    kinds = [
        "lanes" if isinstance(stmt, ast.For) else "reduction"
        for stmt in hoisted
        if isinstance(stmt, ast.For) or "warp_reduction" in ast.unparse(stmt)
    ]
    assert kinds == ["lanes", "reduction", "lanes"], code
    assert code.count("kept.append(") == 1, code
    assert "    kept.append(" in code.split("warp_reduction")[1], code
    return True


@pytest.mark.parametrize(
    "value",
    [
        "cute.arch.atomic_exch(res.iterator + lane_base_1 + vec_lane_1, _v0[vec_lane_1])",
        "next_value(_v0[vec_lane_1])",
    ],
)
def test_a_lane_value_with_an_effect_keeps_the_loop_as_it_is(value: str) -> None:
    """The loop of its own runs the per-lane statements its stores read a
    second time.  A lane value that an atomic returns, or a call that is no
    computation of the DSL, would have its effect twice: the loop stays as
    it is."""
    assert _hoist_packet_row()
    assert not _hoist_packet_row(value=value)


@pytest.mark.parametrize(
    "scale",
    ["(x.iterator + row).load()", "x[row]", "out[lane_base_1 + 1]", "p[row]"],
)
def test_a_statement_for_all_lanes_that_reads_memory_keeps_the_loop(scale: str) -> None:
    """A statement of the V-loop that is not per lane runs once, ahead of
    the trailing statements it may follow in place.  The pass moves it only
    as register work: one that loads, through any tensor and by either
    spelling, keeps the loop as it is."""
    assert _hoist_packet_row()
    assert not _hoist_packet_row(scale=scale)


@pytest.mark.parametrize(
    ("packet", "hoists"),
    [
        (f"_cute_load_l1_l2_evict_first(x.iterator + lane_base_1, {_OF_FOUR})", True),
        (f"_cute_load_v16b_if(x.iterator + lane_base_1, in_range, {_OF_FOUR})", True),
        ("out.iterator", False),
        ("cute.arch.load(x.iterator + lane_base_1, cutlass.Float32, cop='cs')", False),
    ],
    ids=["hinted", "masked", "pointer", "scalar"],
)
def test_the_loop_of_its_own_reads_a_packet_that_a_helper_loads(
    packet: str, hoists: bool
) -> None:
    """A packet loaded with a cache hint of the L2 or under a mask is registers
    like one of ``cute.arch.load``, and the loop of its own takes its elements
    again.  An element of a pointer, or of what a scalar load binds, is not."""
    assert _hoist_packet_row(packet=packet) == hoists


_CARRIED_ROW = """
_v0 = cute.arch.load(x.iterator + lane_base_1, ir.VectorType.get([4], cutlass.Float32.mlir_type))
kept = []
t = cutlass.Float32(0.0)
for {lane} in cutlass.range_constexpr(4):
    v = cutlass.Float32(_v0[{lane}])
    u = cutlass.Float32(v + {carried})
    s = cutlass.Float32(cute.arch.warp_reduction_sum(u, threads_in_group=4))
    t = cutlass.Float32(v * 2.0)
    kept.append(cutlass.Float32(t))
_cute_store_u32_vec(out.iterator + lane_base_1, kept)
"""  # noqa: B950


def _hoist_carried_row(lane: str = "vec_lane_1", carried: str = "1.0") -> bool:
    """Whether the pass gives the packet store of ``_CARRIED_ROW`` a loop
    of its own, in a kernel that stores through ``out``, proven apart
    from ``x``."""
    text = _CARRIED_ROW.format(lane=lane, carried=carried)
    body = ast.parse(text).body
    tensors = frozenset({"x", "out"})
    memory = MemoryFacts.of(body, tensors, [tensors], frozenset({"out"}))
    hoisted = hoist_warp_reduce_from_vloop(body, memory=memory)
    code = ast.unparse(ast.Module(body=hoisted, type_ignores=[]))
    return code != ast.unparse(ast.parse(text))


def test_a_value_a_trailing_statement_carries_into_the_next_reduce_keeps_the_loop() -> (
    None
):
    """A statement behind the reduce binds ``t``, which the next lane's
    reduce input reads: the fold loops of a loop of its own would read,
    for every lane, the value ``t`` had ahead of the loop."""
    assert _hoist_carried_row()
    assert not _hoist_carried_row(carried="t")


def test_a_constexpr_loop_that_is_no_packets_takes_no_trailing_loop() -> None:
    """A constexpr loop that walks no packet's lanes reduces once per
    iteration by design, also where its stored tensor is proven apart: no
    loop of its own folds its reductions into one."""
    assert _hoist_carried_row()
    assert not _hoist_carried_row(lane="sub_1")


_STORED_ROW = """
_v0 = cute.arch.load(x.iterator + lane_base_1, ir.VectorType.get([4], cutlass.Float32.mlir_type))
p = cutlass.Float32(0.5)
t = cutlass.Float32(0.0)
for vec_lane_1 in cutlass.range_constexpr(4):
{statements}
"""  # noqa: B950
_LANE = "v = cutlass.Float32(_v0[vec_lane_1])"
_ROW_SUM = "s = cutlass.Float32(cute.arch.warp_reduction_sum({}, threads_in_group=4))"
_ROW_STORE = "(out.iterator + lane_base_1 + vec_lane_1).store({})"
_KEPT_LOOP = "reduction left in a vector lane loop"


def _hoist_stored_row(*statements: str) -> str:
    """The hoisted form of a packet's V-loop of ``statements``, from its
    first hoisted reduce on, in a kernel that stores through ``out``,
    proven apart from ``x``.  A loop that stays as it is is refused where
    its store reads the reduce's result (``_KEPT_LOOP``)."""
    text = _STORED_ROW.format(statements=textwrap.indent("\n".join(statements), "    "))
    body = ast.parse(text).body
    tensors = frozenset({"x", "out"})
    memory = MemoryFacts.of(body, tensors, [tensors], frozenset({"out"}))
    hoisted = hoist_warp_reduce_from_vloop(body, memory=memory)
    code = ast.unparse(ast.Module(body=hoisted, type_ignores=[]))
    assert code != ast.unparse(ast.parse(text))
    return code[code.index("warp_reduction_sum") :]


def test_a_reader_of_a_lane_value_runs_in_the_loop_of_its_own() -> None:
    """``t`` is bound by a plain assignment behind the reduce, so its
    reader ``u`` is per lane and runs in the loop of its own, behind the
    binding."""
    trailing = _hoist_stored_row(
        _LANE,
        _ROW_SUM.format("v"),
        "t = cutlass.Float32(v * 2.0)",
        "u = cutlass.Float32(t + 1.0)",
        _ROW_STORE.format("v - s + u"),
    )
    loop = trailing[trailing.index("for vec_lane_1") :]
    assert loop.index("t = cutlass.Float32(v * 2.0)") < loop.index("u = cutlass")
    assert loop.index("u = cutlass.Float32(t + 1.0)") < loop.index(".store(")
    assert trailing.count("for vec_lane_1") == 1


@pytest.mark.parametrize(
    "statements",
    [
        # behind the reduce: a walrus in an assignment's value, a nested
        # target, a branch
        ("{sum_v}", "w = cutlass.Float32((t := v) * 2.0)", "{u}", "{store_u}"),
        ("{sum_v}", "a, (t, b) = v, (v, v)", "{u}", "{store_u}"),
        ("{sum_v}", "if v > 0.0:\n    t = v", "{u}", "{store_u}"),
        # ahead of the reduce, in a statement the reduce reads: the reader
        # is a statement for all lanes, or the store itself
        ("a = cutlass.Float32((t := v) * 2.0)", "{sum_a}", "{u}", "{store_u}"),
        ("a = cutlass.Float32((t := v) * 2.0)", "{sum_a}", "{store_t}"),
        ("a, (t, b) = v, (v, v)", "{sum_a}", "{u}", "{store_u}"),
    ],
)
def test_a_lane_value_bound_in_a_form_the_pass_does_not_follow_keeps_the_loop(
    statements: tuple[str, ...],
) -> None:
    """Which statements are per lane, and which of them a statement reads,
    follows the Name targets of assignments.  ``t`` is a lane value bound
    another way: its reader ``u = t + 1.0`` would count as a statement for
    all lanes and run once, between the fold and the loop of its own, with
    the ``t`` of the last lane or of before the loop, and the loop of its
    own would run a store that reads ``t`` without the statement that binds
    it.  Such a list keeps its loop, wherever the binding stands."""
    names = {
        "sum_v": _ROW_SUM.format("v"),
        "sum_a": _ROW_SUM.format("a"),
        "u": "u = cutlass.Float32(t + 1.0)",
        "store_u": _ROW_STORE.format("v - s + u"),
        "store_t": _ROW_STORE.format("v - s + t"),
    }
    with pytest.raises(exc.BackendUnsupported, match=_KEPT_LOOP):
        _hoist_stored_row(_LANE, *(text.format(**names) for text in statements))


def test_a_statement_for_all_lanes_that_reads_a_lane_value_keeps_the_loop() -> None:
    """``u = t + 1.0`` stands ahead of the per-lane ``t = v * 2.0``: lane by
    lane it reads the ``t`` of the lane before, and as a statement for all
    lanes it would run once.  So does an augmented assignment, which reads
    its target.  Where the reader's name is one that statements for all
    lanes alone bind, the form is taken."""
    row = (
        _LANE,
        "t = cutlass.Float32(v * 2.0)",
        _ROW_SUM.format("t"),
        _ROW_STORE.format("v - s + u"),
    )
    with pytest.raises(exc.BackendUnsupported, match=_KEPT_LOOP):
        _hoist_stored_row("u = cutlass.Float32(t + 1.0)", *row)
    with pytest.raises(exc.BackendUnsupported, match=_KEPT_LOOP):
        _hoist_stored_row("u = cutlass.Float32(p)", "t += p", *row)
    trailing = _hoist_stored_row(
        "k = cutlass.Float32(p * 2.0)", "u = cutlass.Float32(k + 1.0)", *row
    )
    assert trailing.count("for vec_lane_1") == 1
    assert "u = cutlass.Float32(k + 1.0)" not in trailing


@pytest.mark.parametrize(
    "statements",
    [
        # a statement for all lanes behind the reduce binds the reduce
        # input's name, and the store reads it
        ("b = cutlass.Float32(v * 0.5)", "{sum_b}", "{again}", "{store_b}"),
        # the same ahead of the per-lane statement
        ("{again}", "b = cutlass.Float32(v * 0.5)", "{sum_b}", "{store_v}"),
        # a second per-lane statement binds it, between two reduces
        (
            "b = cutlass.Float32(v * 0.5)",
            "{sum_b}",
            "b = cutlass.Float32(v + p)",
            "r = cutlass.Float32(cute.arch.warp_reduction_sum(b, threads_in_group=2))",
            "{store_v}",
        ),
        # a reduce binds the name of its own input
        (
            "b = cutlass.Float32(v * 0.5)",
            "b = cutlass.Float32(cute.arch.warp_reduction_sum(b, threads_in_group=4))",
            "s = cutlass.Float32(b)",
            "{store_v}",
        ),
    ],
)
def test_a_name_a_per_lane_statement_and_another_statement_bind_keeps_the_loop(
    statements: tuple[str, ...],
) -> None:
    """The loop of its own runs the per-lane statements its statements
    read, the ones a reduce's input reads among them, behind every
    statement for all lanes and every reduce.  ``b`` is bound per lane for
    the reduce and again by another statement: run again in the loop of
    its own, the per-lane statement would have the last word, and the
    store would read the lane's ``b`` for the tile's.  With another name
    for the second binding the form is taken."""
    names = {
        "sum_b": _ROW_SUM.format("b"),
        "again": "b = cutlass.Float32(p + p)",
        "store_b": _ROW_STORE.format("v - s + b"),
        "store_v": _ROW_STORE.format("v - s"),
    }
    with pytest.raises(exc.BackendUnsupported, match=_KEPT_LOOP):
        _hoist_stored_row(_LANE, *(text.format(**names) for text in statements))
    trailing = _hoist_stored_row(
        _LANE,
        "b = cutlass.Float32(v * 0.5)",
        _ROW_SUM.format("b"),
        "c = cutlass.Float32(p + p)",
        _ROW_STORE.format("v - s + c"),
    )
    assert trailing.count("for vec_lane_1") == 1


def test_a_loop_target_without_a_store_context_keeps_the_loop() -> None:
    """A ``for`` behind the reduce that stores per lane keeps the loop: a
    per-lane statement binds its names as an assignment's targets and no
    other way.  A tree that a pass builds can carry the target with a Load
    context; such a loop is outside what the emitters write and is left
    as it is all the same."""
    text = _STORED_ROW.format(
        statements=textwrap.indent(
            "\n".join(
                [
                    _LANE,
                    _ROW_SUM.format("v"),
                    "for k in cutlass.range_constexpr(2):",
                    "    (out.iterator + lane_base_1 + vec_lane_1 + k).store(v - s)",
                ]
            ),
            "    ",
        )
    )
    tensors = frozenset({"x", "out"})
    for context in (ast.Store(), ast.Load()):
        body = ast.parse(text).body
        inner = body[-1].body[-1]  # type: ignore[attr-defined]
        assert isinstance(inner, ast.For) and isinstance(inner.target, ast.Name)
        inner.target.ctx = context
        memory = MemoryFacts.of(body, tensors, [tensors], frozenset({"out"}))
        with pytest.raises(exc.BackendUnsupported, match=_KEPT_LOOP):
            hoist_warp_reduce_from_vloop(body, memory=memory)


def test_a_per_lane_for_that_binds_a_name_keeps_the_loop() -> None:
    """A per-lane statement binds exactly the names its assignment's
    targets spell.  A per-lane ``for`` that binds a name, without reading
    it or its own target, does not: which statements read ``t`` per lane
    is followed from an assignment that binds it.  The loop keeps its
    reduces; with the plain assignment the form is taken."""
    row = (_LANE, _ROW_SUM.format("v"))
    store = _ROW_STORE.format("v - s + t")
    loop = "for k in cutlass.range_constexpr(1):\n    t = cutlass.Float32(v * 2.0)"
    with pytest.raises(exc.BackendUnsupported, match=_KEPT_LOOP):
        _hoist_stored_row(*row, loop, store)
    trailing = _hoist_stored_row(*row, "t = cutlass.Float32(v * 2.0)", store)
    assert trailing.count("for vec_lane_1") == 1


def test_a_name_a_trailing_statement_and_a_statement_for_all_lanes_bind_keeps_the_loop() -> (
    None
):
    """``t = 0.0`` follows the lane's ``t = v * 2.0`` and has the last
    word in every lane; the statements for all lanes run ahead of the loop
    of its own, so behind the hoisted form ``t`` would be the last lane's
    ``v * 2.0``."""
    row = (_LANE, _ROW_SUM.format("v"), "t = cutlass.Float32(v * 2.0)")
    store = _ROW_STORE.format("v - s")
    assert _hoist_stored_row(*row, store).count("for vec_lane_1") == 1
    with pytest.raises(exc.BackendUnsupported, match=_KEPT_LOOP):
        _hoist_stored_row(*row, store, "t = cutlass.Float32(0.0)")


_ONCE = "for k in cutlass.range_constexpr(1):\n"


@pytest.mark.parametrize(
    "statements",
    [
        # a ``match`` capture rebinds a lane value that a trailing statement
        # binds, the lane's element, both elements of a sequence pattern
        (
            "{sum_v}",
            "t = cutlass.Float32(v * 2.0)",
            _ONCE + "    match p:\n        case t:\n            pass",
            "{store_t}",
        ),
        (
            "{sum_v}",
            _ONCE + "    match p:\n        case v:\n            pass",
            "{store_v}",
        ),
        (
            "{sum_v}",
            _ONCE + "    match (p, p):\n        case (v, _):\n            pass",
            "{store_v}",
        ),
        # an import's alias, also in the ``else`` of a loop
        (
            "{sum_v}",
            "t = cutlass.Float32(v * 2.0)",
            _ONCE + "    from math import pi as t",
            "{store_t}",
        ),
        (
            "{sum_v}",
            "t = cutlass.Float32(v * 2.0)",
            _ONCE
            + "    while False:\n        pass\n    else:\n        from math import e as t",
            "{store_t}",
        ),
        # ahead of the reduce: the name the reduce's input reads
        (
            "a = cutlass.Float32(v * 2.0)",
            _ONCE + "    match p:\n        case a:\n            pass",
            "b = cutlass.Float32(a + 1.0)",
            "{sum_b}",
            "{store_v}",
        ),
    ],
)
def test_a_lane_value_that_a_statement_for_all_lanes_binds_without_a_name_node_keeps_the_loop(
    statements: tuple[str, ...],
) -> None:
    """A ``match`` capture and an import's alias bind a name that no
    ``ast.Name`` spells.  Inside a ``for`` that runs for all lanes such a
    statement rebinds a lane value for every lane, and the loop of its own
    would run the per-lane statement again behind it: the store would read
    the lane's value where in place it reads the rebound one.  The emitters
    write neither (``lane_statements``): such a list keeps its loop."""
    names = {
        "sum_v": _ROW_SUM.format("v"),
        "sum_b": _ROW_SUM.format("b"),
        "store_v": _ROW_STORE.format("v - s"),
        "store_t": _ROW_STORE.format("v - s + t"),
    }
    with pytest.raises(exc.BackendUnsupported, match=_KEPT_LOOP):
        _hoist_stored_row(_LANE, *(text.format(**names) for text in statements))


def test_a_for_for_all_lanes_that_binds_a_name_of_its_own_runs_once() -> None:
    """The twin: the ``for`` binds, by assignment, a name that no per-lane
    statement binds.  It runs once, ahead of the loop of its own."""
    trailing = _hoist_stored_row(
        _LANE,
        _ROW_SUM.format("v"),
        "t = cutlass.Float32(v * 2.0)",
        _ONCE + "    c = cutlass.Float32(p)",
        _ROW_STORE.format("v - s + t"),
    )
    assert trailing.count("for vec_lane_1") == 1
    loop = trailing[trailing.index("for vec_lane_1") :]
    assert "c = cutlass.Float32(p)" not in loop
    assert loop.index("t = cutlass.Float32(v * 2.0)") < loop.index(".store(")


_ROW_SUM_2 = "r = cutlass.Float32(cute.arch.warp_reduction_sum({}, threads_in_group=2))"


def test_a_walrus_of_a_per_lane_statements_own_target_keeps_the_loop() -> None:
    """``u = cutlass.Float32((u := v) * 2.0)`` binds ``u`` twice, and the
    names it binds are, as a set, the names its target spells.  The fold of
    the reduce that reads ``u`` repeats the statement's value in its
    accumulation, behind the statement, so the walrus would have the last
    word: behind the loop ``u`` would be ``v`` where the statements leave
    ``v * 2.0``.  No emitter writes a walrus: such a list keeps its loop,
    and with a plain assignment the form is taken."""
    row = (_ROW_SUM.format("u"), _ROW_SUM_2.format("v"), _ROW_STORE.format("v - r"))
    with pytest.raises(exc.BackendUnsupported, match=_KEPT_LOOP):
        _hoist_stored_row(_LANE, "u = cutlass.Float32((u := v) * 2.0)", *row)
    trailing = _hoist_stored_row(_LANE, "u = cutlass.Float32(v * 2.0)", *row)
    assert trailing.count("for vec_lane_1") == 2


def _hoisted(*statements: str, bare: int | None = None) -> str | None:
    """``_hoist_stored_row``'s hoisted code, whole; None for a loop that
    the hoist leaves as it is without refusing it.  ``bare``: the statement
    of the loop whose assignment targets carry a Load context, as a tree
    that a pass builds may."""
    text = _STORED_ROW.format(statements=textwrap.indent("\n".join(statements), "    "))
    body = ast.parse(text).body
    if bare is not None:
        loop = body[-1]
        assert isinstance(loop, ast.For)
        for node in ast.walk(loop.body[bare]):
            if isinstance(node, ast.Assign):
                for part in ast.walk(node.targets[0]):
                    if isinstance(part, (ast.Name, ast.Tuple)):
                        part.ctx = ast.Load()
    tensors = frozenset({"x", "out"})
    memory = MemoryFacts.of(body, tensors, [tensors], frozenset({"out"}))
    hoisted = hoist_warp_reduce_from_vloop(body, memory=memory)
    code = ast.unparse(ast.Module(body=hoisted, type_ignores=[]))
    return None if code == ast.unparse(ast.parse(text)) else code


_ROW_MAX = "r = cutlass.Float32(cute.arch.warp_reduction_max(v, threads_in_group=4))"


@pytest.mark.parametrize("stored", ["v - s", "v"])
def test_a_reduce_of_a_value_that_is_the_same_in_every_lane_keeps_the_loop(
    stored: str,
) -> None:
    """``s`` sums the tile's maximum ``r``, another reduce's result: the
    same value in every lane.  The hoist adds a lane's value to a fold
    where the fold's loop meets the per-lane statement that binds the
    reduce's input, and ``r`` has none: the fold of ``s`` would stay at
    zero.  Without the store behind them the reduces keep their loop for
    any statement of the lane, and the loop is refused since ``s`` reads a
    lane's partial; the loop of its own does not give the store a place
    here, whether or not the store reads the sum.  A sum of a per-lane
    value takes the form."""
    with pytest.raises(exc.BackendUnsupported, match=_KEPT_LOOP):
        _hoisted(_LANE, _ROW_MAX, _ROW_SUM.format("r"), _ROW_STORE.format(stored))
    code = _hoisted(
        _LANE,
        _ROW_MAX,
        "d = cutlass.Float32(v - r)",
        _ROW_SUM.format("d"),
        _ROW_STORE.format(stored),
    )
    assert code is not None
    assert "_helion_vfold_acc_1 = _helion_vfold_acc_1 + cutlass.Float32(v - r)" in code
    assert code.count("for vec_lane_1") == 3


def test_the_loop_of_its_own_asks_that_a_per_lane_statement_binds_every_reduces_input() -> (
    None
):
    """The rule of the test above, asked of ``_trailing_vloop_members``
    itself: the hoist refuses such a loop before it asks for a loop of its
    own (``_reduces_a_result_alone``), so no list reaches the rule through
    the pass.  The sum's input is the maximum, which a reduce statement
    binds for all lanes; the twin sums the per-lane value."""
    row = (_LANE, _ROW_MAX, _ROW_SUM.format("{}"), _ROW_STORE.format("v - s"))
    body = ast.parse("\n".join(row).format("r")).body
    assert (
        trailing_vloop_members(body, {1: "v", 2: "r"}, {0, 1, 3}, "vec_lane_1", {})
        is None
    )
    twin = ast.parse("\n".join(row).format("v")).body
    members = trailing_vloop_members(
        twin, {1: "v", 2: "v"}, {0, 1, 2, 3}, "vec_lane_1", {}
    )
    assert members == [0, 3]


def test_a_reduce_statement_that_reads_a_for_target_keeps_its_loop() -> None:
    """A reduce statement is hoisted whole, so what stands around its call
    is the same in every lane by its form: a name is, where every statement
    that binds it is a plain assignment of such an expression.  A ``for``
    binds its target and is none.  The twin binds ``t`` by a plain
    assignment."""
    row = (
        _LANE,
        _ROW_SUM.format("v") + " + t",
        _ROW_STORE.format("v - s"),
    )
    with pytest.raises(exc.BackendUnsupported, match=_KEPT_LOOP):
        _hoisted("for t in cutlass.range_constexpr(2):\n    pass", *row)
    code = _hoisted("t = cutlass.Float32(2.0)", *row)
    assert code is not None and code.count("for vec_lane_1") == 2


def test_a_lane_value_that_reads_a_name_bound_behind_it_for_all_lanes_keeps_the_loop() -> (
    None
):
    """``b = v - t`` reads ``t`` ahead of ``t = p - 1.0``, a statement for
    all lanes: in place the first lane reads the ``t`` from ahead of the
    loop.  Hoisted, the statement for all lanes runs ahead of the fold, and
    every lane would read the new ``t``.  The loop is left as it is (no
    reduce reads a partial here, so it is not refused); with the statement
    for all lanes ahead of its reader the form is taken."""
    reader = "b = cutlass.Float32(v - t)"
    update = "t = cutlass.Float32(p - 1.0)"
    # (the store reads the name for all lanes alone: the reader is a
    # statement of the fold's loop and of no other)
    row = (_ROW_SUM.format("b"), _ROW_STORE.format("t"))
    assert _hoisted(_LANE, reader, update, *row) is None
    code = _hoisted(_LANE, update, reader, *row)
    assert code is not None and code.count("for vec_lane_1") == 2
    assert code.index(update) < code.index("for vec_lane_1")


def test_a_statement_for_all_lanes_that_updates_its_own_name_keeps_the_loop() -> None:
    """``t = t + 1.0`` among the statements for all lanes runs once in the
    hoisted form and for every lane in place.  The emitters write no such
    statement into a lane loop (a value the tile loop carries is read under
    the name of its copy), so a loop that holds one is left as it is, as it
    is without the loop of its own: kept, or refused where the store reads
    the reduce.  An augmented assignment is no statement the emitters write
    at all.  With the update under another name the form is taken."""
    row = (_LANE, _ROW_SUM.format("v"))
    for update in ("t = cutlass.Float32(t + 1.0)", "t += p"):
        assert _hoisted(*row, update, _ROW_STORE.format("v + t")) is None
        with pytest.raises(exc.BackendUnsupported, match=_KEPT_LOOP):
            _hoisted(*row, update, _ROW_STORE.format("v - s + t"))
    code = _hoisted(
        *row, "u = cutlass.Float32(t + 1.0)", _ROW_STORE.format("v - s + u")
    )
    assert code is not None and code.count("for vec_lane_1") == 2


_UPDATE = "t = cutlass.Float32(t + 1.0)"
# Each list is left as it is, or refused, with its contexts as parsed (the
# tests above): a statement for all lanes that reads a name it binds, with
# a store that does or does not read the reduce; a lane value that reads a
# name bound behind it for all lanes; a tuple target; a binding nested in a
# ``for`` that runs for all lanes.  The index is that of the statement
# that decides it.
_LISTS_BY_THEIR_BINDINGS = {
    "self-update": ((_LANE, _ROW_SUM.format("v"), _UPDATE, "{store_t}"), 2),
    "self-update, the store reads the reduce": (
        (_LANE, _ROW_SUM.format("v"), _UPDATE, "{store_s_t}"),
        2,
    ),
    "bound behind its reader": (
        (
            _LANE,
            "b = cutlass.Float32(v - t)",
            "t = cutlass.Float32(p - 1.0)",
            _ROW_SUM.format("b"),
            _ROW_STORE.format("t"),
        ),
        2,
    ),
    "tuple target": (
        (
            _LANE,
            _ROW_SUM.format("v"),
            "t, q = (cutlass.Float32(t + 1.0), p)",
            "{store_t}",
        ),
        2,
    ),
    "nested in a for": (
        (_LANE, _ROW_SUM.format("v"), _ONCE + "    " + _UPDATE, "{store_t}"),
        2,
    ),
}


@pytest.mark.parametrize("name", _LISTS_BY_THEIR_BINDINGS)
def test_an_assignment_target_without_a_store_context_keeps_the_loop(name: str) -> None:
    """The name rules read which names a statement binds by their
    contexts.  A tree that a pass builds can carry an assignment's target
    with a Load context, which prints as the same text and binds the name
    all the same: such a list is outside what the emitters write, and is
    judged as its text is, left as it is or refused."""
    statements, decides = _LISTS_BY_THEIR_BINDINGS[name]
    names = {
        "store_t": _ROW_STORE.format("v + t"),
        "store_s_t": _ROW_STORE.format("v - s + t"),
    }
    row = [text.format(**names) if "{store" in text else text for text in statements]
    outcomes = []
    for bare in (None, decides):
        try:
            outcomes.append(_hoisted(*row, bare=bare))
        except exc.BackendUnsupported as error:
            assert _KEPT_LOOP in str(error)
            outcomes.append("refused")
    assert outcomes[0] in (None, "refused")
    assert outcomes[1] == outcomes[0]


@pytest.mark.parametrize(
    "first",
    ["vec_lane_1 = 0", "for vec_lane_1 in cutlass.range_constexpr(1):\n    pass"],
)
def test_a_v_loop_whose_body_binds_its_own_target_keeps_its_reduces(first: str) -> None:
    """``vec_lane_1 = 0`` as a statement of the V-loop reads no lane value:
    as a statement for all lanes it would run once, ahead of the fold and
    of the loop of its own, which bind the target again lane by lane; in
    place every lane reads and stores element 0.  The loop keeps its
    reduces.  The twin binds another name."""
    row = (_LANE, _ROW_SUM.format("v"), _ROW_STORE.format("v - s"))
    with pytest.raises(exc.BackendUnsupported, match=_KEPT_LOOP):
        _hoisted(first, *row)
    code = _hoisted("k = 0", *row)
    assert code is not None and code.count("for vec_lane_1") == 2


_REBOUND_ROW = """
_v0 = cute.arch.load(x.iterator + lane_base_1, ir.VectorType.get([4], cutlass.Float32.mlir_type))
{rebinding}
for vec_lane_1 in cutlass.range_constexpr(4):
    v = cutlass.Float32(({name}.iterator + lane_base_1 + (vec_lane_1 + 3) % 4).load())
    s = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=4))
    (out.iterator + lane_base_1 + vec_lane_1).store(v - s)
"""  # noqa: B950


def _hoist_rebound_row(rebinding: str, name: str) -> str:
    body = ast.parse(_REBOUND_ROW.format(rebinding=rebinding, name=name)).body
    tensors = frozenset({"x", "out"})
    memory = MemoryFacts.of(body, tensors, [tensors], frozenset({"out"}))
    hoisted = hoist_warp_reduce_from_vloop(body, memory=memory)
    return ast.unparse(ast.Module(body=hoisted, type_ignores=[]))


@pytest.mark.parametrize(
    "rebinding",
    [
        "x = out",
        "for x in (out,):\n    pass",
        "x, n = (out, 0)",
        # a form outside the language, ahead of the loop that is asked
        "flag = cutlass.Float32((x := out) is None)",
    ],
)
def test_a_tensor_arguments_name_bound_again_names_no_tensor(rebinding: str) -> None:
    """Lane k loads the element that lane k - 1 stores.  Through ``out``
    the loop keeps its reduces (one tensor in place: the loop of its own
    would load the element again behind the store); through ``x`` it takes
    the loop of its own; through ``x`` behind a statement of the kernel
    that binds ``x`` to ``out`` it is the first case, whatever the name
    says."""
    with pytest.raises(exc.BackendUnsupported, match=_KEPT_LOOP):
        _hoist_rebound_row("pass", "out")
    assert _hoist_rebound_row("pass", "x").count("for vec_lane_1") == 2
    with pytest.raises(exc.BackendUnsupported, match=_KEPT_LOOP):
        _hoist_rebound_row(rebinding, "x")


def test_trailing_reads_compare_through_the_final_rename() -> None:
    """``next_m`` is the loop-output name of ``m``: once renamed, its write
    would run ahead of the trailing loop's read of ``m``."""
    src = """
    _v0 = cute.arch.load(x_ptr, ir.VectorType.get([4], cutlass.Float32.mlir_type))
    for vec_lane_1 in cutlass.range_constexpr(4):
        v = cutlass.Float32(_v0[vec_lane_1])
        s = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=4))
        (ptr + vec_lane_1).store(v - s - m)
        next_m = s
    """
    src = src.replace("(ptr + vec_lane_1)", "(out.iterator + vec_lane_1)")

    def hoist(text: str, rename_groups: dict[str, str] | None = None) -> list[ast.stmt]:
        body = ast.parse(textwrap.dedent(text)).body
        memory = MemoryFacts(
            tensors=frozenset({"out"}),
            registers=register_names(body),
            written=frozenset(),
        )
        return hoist_warp_reduce_from_vloop(
            body, rename_groups=rename_groups, memory=memory
        )

    assert ast.unparse(hoist(src)[-1]).startswith(
        "for vec_lane_1 in cutlass.range_constexpr(4):\n"
        "    v = cutlass.Float32(_v0[vec_lane_1])\n"
        "    (out.iterator + vec_lane_1).store(v - s - m)"
    )
    with pytest.raises(exc.BackendUnsupported, match="other than an assignment reads"):
        hoist(src, {"next_m": "m"})
    # A lane value under another name, read by the store or by a scalar the
    # store reads: which statements are per lane was decided on the names as
    # written.
    alias = src.replace("v - s - m", "v_alias - s").replace("next_m = s", "k = s")
    with pytest.raises(exc.BackendUnsupported, match="other than an assignment reads"):
        hoist(alias, {"v_alias": "v"})
    scalar = src.replace(
        "(out.iterator + vec_lane_1).store(v - s - m)",
        "t = v_alias + 1\n        (out.iterator + vec_lane_1).store(t)",
    ).replace("next_m = s", "k = s")
    kept = textwrap.dedent(scalar)
    assert ast.unparse(
        ast.Module(body=hoist(scalar, {"v_alias": "v"}), type_ignores=[])
    ) == ast.unparse(ast.parse(kept))
    assert len(hoist(scalar)) > len(ast.parse(kept).body)
    # A lane's load that would run again behind the store of the lane
    # before it, to the same tensor; and a scalar that reads the list the
    # trailing statements fill.
    overlap = src.replace(
        "cutlass.Float32(_v0[vec_lane_1])",
        "cutlass.Float32((x.iterator + vec_lane_1).load())",
    )
    overlap = overlap.replace("v - s - m", "v").replace("next_m = s", "k = s")
    for disjoint, hoisted in (((), False), ((frozenset({"x", "out"}),), True)):
        body = ast.parse(textwrap.dedent(overlap)).body
        memory = MemoryFacts(
            tensors=frozenset({"x", "out"}),
            disjoint=disjoint,
            registers=register_names(body),
            written=frozenset(),
        )
        result = hoist_warp_reduce_from_vloop(body, memory=memory)
        text = ast.unparse(ast.Module(body=result, type_ignores=[]))
        assert (text != ast.unparse(ast.parse(textwrap.dedent(overlap)))) is hoisted
    listed = src.replace(
        "(out.iterator + vec_lane_1).store(v - s - m)",
        "vals.append(cutlass.Float32(v))\n        first = vals[0]",
    ).replace("next_m = s", "k = s")
    listed = "\n    vals = []" + listed
    assert ast.unparse(ast.Module(body=hoist(listed), type_ignores=[])) == ast.unparse(
        ast.parse(textwrap.dedent(listed))
    )
    # So does a per-lane read, ahead of the reduce, of the list they fill.
    filled = src.replace("_v0[vec_lane_1]", "vals[vec_lane_1]").replace(
        "(out.iterator + vec_lane_1).store(v - s - m)",
        "vals.append(cutlass.Float32(v + 1))",
    )
    filled = "\n    vals = [one]" + filled.replace("next_m = s", "k = s")
    assert ast.unparse(ast.Module(body=hoist(filled), type_ignores=[])) == ast.unparse(
        ast.parse(textwrap.dedent(filled))
    )
    # And a list that may be read under another name is not known by its
    # uses: its appends stay where they are.
    renamed = "\n    vals = []\n    reader = vals" + src.replace(
        "_v0[vec_lane_1]", "reader[vec_lane_1]"
    ).replace(
        "(out.iterator + vec_lane_1).store(v - s - m)",
        "vals.append(cutlass.Float32(v + 1))",
    ).replace("next_m = s", "k = s")
    assert ast.unparse(ast.Module(body=hoist(renamed), type_ignores=[])) == ast.unparse(
        ast.parse(textwrap.dedent(renamed))
    )
    # A store to memory that is no tensor argument, an atomic and a
    # subscript store keep the loop (the first two are then refused for
    # the partial they read).
    for store in (
        "(ptr + vec_lane_1).store(v - s - m)",
        "cute.arch.atomic_add(out.iterator + vec_lane_1, v - s - m)",
    ):
        with pytest.raises(exc.BackendUnsupported, match="reads one V lane"):
            hoist(src.replace("(out.iterator + vec_lane_1).store(v - s - m)", store))
    subscript = textwrap.dedent(
        src.replace(
            "(out.iterator + vec_lane_1).store(v - s - m)", "out[vec_lane_1] = v"
        )
    )
    kept = ast.Module(body=hoist(subscript), type_ignores=[])
    assert ast.unparse(kept) == ast.unparse(ast.parse(subscript))


# Four packets of two lanes a thread and a grouped maximum of the lane value
# into a carried maximum.  The reduce's lane index (``strided_lane*``) is
# computed by statements for all lanes ahead of it, which the lane-reduce
# collapse moves behind the lane loop with the reduce.
_GROUPED_ROW = """
a = cutlass.Float32(float('-inf'))
for tile_offset_1 in range(cutlass.Int32(0), cutlass.Int32(1024), cutlass.Int32(1024)):
    for lane_1 in range(4):
        lane_base_1 = tile_offset_1 + cutlass.Int32(cute.arch.thread_idx()[0]) * 8 + cutlass.Int32(lane_1) * 2
        _packet = cute.arch.load(x.iterator + cutlass.Int32(lane_base_1), ir.VectorType.get([2], cutlass.Uint16.mlir_type))
        _vals = []
        for vec_lane_1 in cutlass.range_constexpr(2):
            a_copy = a
            v = cutlass.Float32(cutlass.Uint16(_packet[vec_lane_1]).bitcast(cutlass.Float16))
            strided_lane = cutlass.Int32(cute.arch.thread_idx()[0])
            strided_lane_in_group = strided_lane % 128
            strided_lane_mod_pre = strided_lane_in_group % 1
            strided_reduce_result = _cute_grouped_reduce_shared_two_stage(v, 'max', cutlass.Float32(float('-inf')), strided_lane, strided_lane_in_group, strided_lane_mod_pre, pre=1, group_span=128, group_count=1)
            r0 = cutlass.Float32(strided_reduce_result)
            d = v - {read}
            _vals.append(cutlass.Float16(d).bitcast(cutlass.Uint16))
            a_next = cute.math.max(cutlass.Float32(a_copy), cutlass.Float32(r0), propagate_nan=True)
        _cute_store_u16_vec(out.iterator + cutlass.Int32(lane_base_1), _vals)
(res.iterator + cutlass.Int32(0)).store(cutlass.Float32(a))
"""
_GROUPED_REDUCE = (
    "_cute_grouped_reduce_shared_two_stage(v, 'max', cutlass.Float32(float('-inf')), "
    "strided_lane, strided_lane_in_group, strided_lane_mod_pre, pre=1, group_span=128, "
    "group_count=1)"
)


def _hoist_grouped_row(source: str) -> list[str]:
    """The lines of the pass's output for ``source``, a ``_GROUPED_ROW``
    whose tensors are proven apart."""
    body = ast.parse(source).body
    tensors = ("x", "out", "res")
    memory = MemoryFacts.of(
        body,
        frozenset(tensors),
        [frozenset(pair) for pair in itertools.combinations(tensors, 2)],
        frozenset({"out", "res"}),
        {"a_next": "a"},
    )
    result = hoist_warp_reduce_from_vloop(
        body,
        rename_groups={"a_next": "a", "a": "a"},
        reduce_input_dtypes={"v": "cutlass.Float32"},
        own_block_sites={"lane_1": {fold_site_identity(_GROUPED_REDUCE)}},
        memory=memory,
    )
    text = ast.unparse(ast.Module(body=result, type_ignores=[]))
    return [line.strip() for line in text.splitlines()]


def _first(lines: list[str], start: str) -> int:
    return next(i for i, line in enumerate(lines) if line.startswith(start))


@pytest.mark.parametrize(
    "read", ["strided_lane_mod_pre", "cutlass.Float32(strided_lane)"]
)
def test_a_trailing_statement_that_reads_a_reduces_lane_index_keeps_the_reduce_in_the_lane_loop(
    read: str,
) -> None:
    """The loop of its own stays in the lane loop, and the lane-reduce
    collapse would take the reduce behind that loop together with the
    statements that compute its lane index: the trailing statement would
    read the index ahead of the statement that binds it (a NameError when
    traced, or an earlier binding's value).  So the reduce stays in the
    lane loop.  The twin stores a value of the lane alone, and collapses."""
    lines = _hoist_grouped_row(_GROUPED_ROW.format(read=read))
    assert sum(line.startswith("for vec_lane_1") for line in lines) == 2
    binder = _first(lines, "strided_lane_mod_pre = ")
    reduce = _first(lines, "strided_reduce_result = ")
    store = _first(lines, "_cute_store_u16_vec(")
    assert binder < reduce < _first(lines, "d = v - ") < store
    twin = _hoist_grouped_row(_GROUPED_ROW.format(read="cutlass.Float32(1.0)"))
    assert sum(line.startswith("for vec_lane_1") for line in twin) == 2
    assert _first(twin, "d = v - ") < _first(twin, "_cute_store_u16_vec(")
    assert _first(twin, "_cute_store_u16_vec(") < _first(twin, "strided_lane = ")
    assert _first(twin, "strided_lane = ") < _first(twin, "strided_reduce_result = ")


def test_a_statement_behind_the_carry_update_that_reads_a_reduces_lane_index_keeps_the_reduce_in_the_lane_loop() -> (
    None
):
    """No per-lane statement stands behind the reduce: the loop is the
    shape the lane-reduce collapse is for.  A statement for all lanes
    behind the carry update that reads the reduce's lane index stays in
    the lane loop, so the statements that bind the index stay ahead of it."""
    source = "\n".join(
        line
        for line in _GROUPED_ROW.splitlines()
        if "d = v - " not in line and "_vals.append(" not in line
    )
    for behind, collapsed in (("q = strided_lane_mod_pre + 1", False), ("", True)):
        lines = _hoist_grouped_row(
            source.replace(
                "propagate_nan=True)", f"propagate_nan=True)\n            {behind}"
            )
        )
        assert sum(line.startswith("for vec_lane_1") for line in lines) == 1
        store = _first(lines, "_cute_store_u16_vec(")
        assert (_first(lines, "strided_reduce_result = ") > store) is collapsed
        if behind:
            assert _first(lines, "strided_lane_mod_pre = ") < _first(lines, "q = ")


# A lane loop in the shape the hoist leaves: a V-loop folds the lanes into an
# accumulator, a grouped reduce of it follows the statements that compute its
# lane index, and the result goes into a carried maximum.  The lane-reduce
# collapse takes the accumulator's initial value ahead of the lane loop and
# the index, the reduce, the copy of the carry and the carry update behind it.
_FOLDED_ROW = """{top}
a = cutlass.Float32(float('-inf'))
for tile_offset_1 in range(cutlass.Int32(0), cutlass.Int32(1024), cutlass.Int32(1024)):
    for lane_1 in range(4):
        lane_base_1 = tile_offset_1 + cutlass.Int32(cute.arch.thread_idx()[0]) * 8 + cutlass.Int32(lane_1) * 2
        _packet = cute.arch.load(x.iterator + cutlass.Int32(lane_base_1), ir.VectorType.get([2], cutlass.Uint16.mlir_type))
        a_copy = a
        acc = cutlass.Float32(float('-inf'))
        for vec_lane_1 in cutlass.range_constexpr(2):
            v = cutlass.Float32(cutlass.Uint16(_packet[vec_lane_1]).bitcast(cutlass.Float16))
            {fold}
        {index}
        strided_lane_in_group = {group}
        strided_reduce_result = _cute_grouped_reduce_shared_two_stage(acc, 'max', cutlass.Float32(float('-inf')), strided_lane, strided_lane_in_group, {pre}, pre=1, group_span=128, group_count=1)
        r0 = cutlass.Float32(strided_reduce_result)
        a_next = cute.math.max(cutlass.Float32(a_copy), cutlass.Float32(r0), propagate_nan=True)
        {behind}
    {after}
(res.iterator + cutlass.Int32(0)).store(cutlass.Float32(a))
"""
_THREAD = "cutlass.Int32(cute.arch.thread_idx()[0])"
# A second reduce of the lane loop, into a carry ``b`` of its own; its lane
# index reads ``{seen}``.
_SECOND_CARRY = "b = cutlass.Float32(float('-inf'))"
_SECOND_REDUCE = """acc2 = cutlass.Float32(float('-inf'))
        for vec_lane_1 in cutlass.range_constexpr(2):
            w = cutlass.Float32(cutlass.Uint16(_packet[vec_lane_1]).bitcast(cutlass.Float16))
            acc2 = cute.arch.fmax(acc2, w, nan=True)
        lane2 = cutlass.Int32(cute.arch.thread_idx()[0]) + cutlass.Int32({seen})
        r2 = _cute_grouped_reduce_shared_two_stage(acc2, 'max', cutlass.Float32(float('-inf')), lane2, lane2 % 128, 0, pre=1, group_span=128, group_count=1)
        b_next = cute.math.max(cutlass.Float32(b), cutlass.Float32(r2), propagate_nan=True)"""
_FOLD = "acc = cute.arch.fmax(acc, v, nan=True)"
_SEEN_BEHIND = "(res.iterator + cutlass.Int32(1)).store(cutlass.Float32(seen))"
_FOLDED = {
    "fold": _FOLD,
    "index": f"strided_lane = {_THREAD}",
    "group": "strided_lane % 128",
    "pre": "0",
    "behind": "pass",
    "after": "pass",
    "top": "",
    # the name whose targets are given a Load context
    "load_targets": "",
    # the name whose assignment reads it by its target's node, and the name
    # that one node spells at every place that reads it
    "target_node": "",
    "one_read": "",
}
# One case for each way the collapse would change the binding that a
# statement reads (``_collapse_crosses_a_binding``): what the list changes of
# ``_FOLDED``, and the final rename's groups beside the carry's.  Among the
# statements taken out: a second binding behind the reduce, with the context
# of a target and without one (the collapse takes a statement by its
# target's place); a binding behind its reader in the loop alone (the reduce
# of the first lane reads the value from ahead of the loop); a statement
# that reads what it binds (a value carried from lane to lane), also where
# one node is the target and the operand (a name is read by its place, and
# one node may stand at several); a reader that
# would run ahead of its binding (the second reduce's index is computed ahead
# of the first reduce); and two bindings of one name whose order the
# collapse turns around (the carry's copy runs behind the reduce's cast).
# Of the statements that stay: a reader under another spelling of the final
# rename; a binding under a branch; a binding of a name that a statement
# taken out binds and none reads; a binding of a name that one reads, by an
# assignment and by a loop target without a Store context; the lane
# variable; and the accumulator bound behind its reduce, read in its V-loop
# beside its fold (the store would hold the lanes before as well), also by
# the node that the fold reads it by, bound in its V-loop beside its fold,
# folded by another combine than the reduce's, and folded with a value that
# reads it.  Behind the loop: a reader, under another spelling, of the
# accumulator and of the reduce's cast, which hold the last lane's value as
# written and the tile's when the reduce is taken out.  And the accumulator
# read by a statement taken out, under another spelling: by an index's
# statement, whose other name is read behind the loop, and by the reduce at
# a second place.  And what a statement taken out reads or fills that is no
# name of its own, where the object is changed or read under a second name,
# which no rule of names sees: a list's length (1 to 4 as written, 5 once
# the index's statement runs behind the loop), by ``len``, by a helper's
# name that the kernel binds and by a module's name that it binds (a call
# is spelled with those names only where the kernel leaves them alone); an
# element of one of two lists that the index's statement fills beside the
# index (the lists are names it reads); and an attribute of a module that
# it fills there (a module's name is none it is held to: what is taken out
# binds names alone).  And a name that the reduce takes whole as an operand
# and a statement that stays binds, by the target of a ``for`` and by a
# nested target.
_FIFO = "fifo = [cutlass.Int32(7)]\nalso = fifo"
# The reduce takes ``k`` whole, as an operand: no value of the statements
# taken out, so only the statements that stay decide (a binding of it there
# hands each lane's reduce what the lane before left).
_OPERAND = {"top": "k = cutlass.Int32(0)", "pre": "k"}
_CROSSED: dict[str, tuple[dict[str, str], dict[str, str]]] = {
    "an index bound again behind the reduce": (
        {"behind": "strided_lane = cutlass.Int32(1)"},
        {},
    ),
    "an index bound again by a target without a Store context": (
        {"behind": "strided_lane = cutlass.Int32(1)", "load_targets": "strided_lane"},
        {},
    ),
    "an index bound behind the reduce alone": (
        {
            "top": "strided_lane = cutlass.Int32(0)",
            "index": "pass",
            "group": "cutlass.Int32(0)",
            "behind": f"strided_lane = {_THREAD}",
        },
        {},
    ),
    "an index that reads itself": (
        {"index": "strided_lane = strided_lane + cutlass.Int32(1)"},
        {},
    ),
    "an index that reads itself, by the node that is its target": (
        {
            "index": "strided_lane = strided_lane + cutlass.Int32(1)",
            "target_node": "strided_lane",
        },
        {},
    ),
    "an index that reads another reduce's result": (
        {"top": _SECOND_CARRY, "behind": _SECOND_REDUCE.format(seen="seen")},
        {"b_next": "b", "seen": "r0"},
    ),
    "an index read in the loop under another spelling": (
        {
            "behind": "(out.iterator + cutlass.Int32(lane_base_1 + alias)).store(cutlass.Float32(0))"
        },
        {"alias": "strided_lane_in_group"},
    ),
    "an index bound in the loop under a branch": (
        {"behind": "if lane_1 == 0:\n            strided_lane = cutlass.Int32(1)"},
        {},
    ),
    "an index that reads a name bound in the loop": (
        {
            "index": f"strided_lane = {_THREAD} + k",
            "behind": "k_next = k + cutlass.Int32(1)",
        },
        {"k_next": "k"},
    ),
    "the reduce's result under the name of the carry's copy": ({}, {"r0": "a_copy"}),
    "a name bound beside the index and again in the loop": (
        {
            "index": f"strided_lane, spare = ({_THREAD}, cutlass.Int32(0))",
            "behind": "spare = cutlass.Int32(5)",
        },
        {},
    ),
    "the lane variable": ({"pre": "lane_1"}, {}),
    "an index that reads a loop target": (
        {
            "index": f"strided_lane = {_THREAD} + k",
            "behind": "for k in range(2):\n            pass",
            "load_targets": "k",
        },
        {},
    ),
    "the accumulator bound again": ({"behind": "acc = cutlass.Float32(5.0)"}, {}),
    "the accumulator read in its V-loop": (
        {
            "fold": _FOLD
            + "\n            (out.iterator + lane_base_1 + vec_lane_1).store(acc)"
        },
        {},
    ),
    "the accumulator read in its V-loop by the node of its fold": (
        {
            "fold": _FOLD
            + "\n            (out.iterator + lane_base_1 + vec_lane_1).store(acc)",
            "one_read": "acc",
        },
        {},
    ),
    "the accumulator bound in its V-loop beside its fold": (
        {"fold": _FOLD + "\n            acc = cutlass.Float32(5.0)"},
        {},
    ),
    "the accumulator folded by another combine": ({"fold": "acc = acc + v"}, {}),
    "the accumulator read behind the loop under another spelling": (
        {"after": _SEEN_BEHIND},
        {"seen": "acc"},
    ),
    "the reduce's cast read behind the loop under another spelling": (
        {"after": _SEEN_BEHIND},
        {"seen": "r0"},
    ),
    "the accumulator read beside the index under another spelling": (
        {
            "index": f"strided_lane, spare = ({_THREAD}, alias)",
            "after": _SEEN_BEHIND,
        },
        {"alias": "acc", "seen": "spare"},
    ),
    "the accumulator read by its reduce at a second place": (
        {"pre": "alias"},
        {"alias": "acc"},
    ),
    "the accumulator folded with a value that reads it": (
        {"fold": "acc = cute.arch.fmax(acc, v + acc, nan=True)"},
        {},
    ),
    "a list's length read beside the index, the list filled under another name": (
        {
            "top": _FIFO,
            "index": f"strided_lane, spare = ({_THREAD}, cutlass.Int32(len(fifo)))",
            "behind": "also.append(cutlass.Int32(0))",
            "after": _SEEN_BEHIND,
        },
        {"seen": "spare"},
    ),
    "a helper's name that the kernel binds to the list's method": (
        {
            "top": _FIFO + "\nabs = fifo.__len__",
            "index": f"strided_lane, spare = ({_THREAD}, cutlass.Int32(abs()))",
            "behind": "also.append(cutlass.Int32(0))",
            "after": _SEEN_BEHIND,
        },
        {"seen": "spare"},
    ),
    "a module's name that the kernel binds to the list": (
        {
            "top": _FIFO + "\nmath = fifo",
            "index": f"strided_lane, spare = ({_THREAD}, cutlass.Int32(math.count(0)))",
            "behind": "also.append(cutlass.Int32(0))",
            "after": _SEEN_BEHIND,
        },
        {"seen": "spare"},
    ),
    "an index bound beside an element of one of two lists": (
        {
            "top": _FIFO,
            "index": f"strided_lane = (fifo if True else also)[0] = {_THREAD}",
            "fold": _FOLD
            + "\n            (out.iterator + lane_base_1 + vec_lane_1).store(fifo[0])",
        },
        {},
    ),
    "an index bound beside an attribute of a module": (
        {
            "index": f"strided_lane = (math if True else math).pi = {_THREAD}",
            "fold": _FOLD
            + "\n            (out.iterator + lane_base_1 + vec_lane_1).store(math.pi)",
        },
        {},
    ),
    "an operand of the reduce bound by the target of a loop that stays": (
        {**_OPERAND, "behind": "for k in range(lane_1 + 1):\n            pass"},
        {},
    ),
    "an operand of the reduce bound by a nested target that stays": (
        {
            **_OPERAND,
            "behind": "spare, (k, other) = (0, (cutlass.Int32(lane_1), 0))",
        },
        {},
    ),
}


class _OneNode(ast.NodeTransformer):
    """Puts ``node`` at every place that reads its name."""

    def __init__(self, node: ast.Name) -> None:
        self.node = node

    def visit_Name(self, node: ast.Name) -> ast.Name:
        same = node.id == self.node.id and isinstance(node.ctx, ast.Load)
        return self.node if same else node


def _reduce_is_taken_out(fields: dict[str, str], renames: dict[str, str]) -> bool:
    """Whether the lane-reduce collapse takes the reduce of ``_FOLDED_ROW``
    with ``fields`` behind its lane loop."""
    fields = {**_FOLDED, **fields}
    body = ast.parse(_FOLDED_ROW.format(**fields)).body
    if fields["one_read"]:
        shared = _OneNode(ast.Name(id=fields["one_read"], ctx=ast.Load()))
        body = [shared.visit(stmt) for stmt in body]
    for node in ast.walk(ast.Module(body=body, type_ignores=[])):
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id == fields["target_node"]:
                node.value = _OneNode(node.targets[0]).visit(node.value)
        for target in binding_targets(node):
            if isinstance(target, ast.Name) and target.id == fields["load_targets"]:
                target.ctx = ast.Load()
    result = hoist_warp_reduce_from_vloop(
        body, rename_groups={"a_next": "a", "a": "a", **renames}
    )
    lines = ast.unparse(ast.Module(body=result, type_ignores=[])).splitlines()
    (reduce,) = (line for line in lines if "strided_reduce_result = " in line)
    indent = len(reduce) - len(reduce.lstrip())
    assert indent in (4, 8), lines
    return indent == 4


@pytest.mark.parametrize("form", _CROSSED)
def test_the_collapse_leaves_a_lane_loop_whose_bindings_it_would_cross(
    form: str,
) -> None:
    """The collapse runs the statements it takes out of a lane loop once
    where they ran once a lane, and the statements that stay ahead of those
    taken behind the loop.  Where that changes which binding of a name a
    statement reads, the reduce stays in its lane loop."""
    assert not _reduce_is_taken_out(*_CROSSED[form])


def test_a_collapse_reads_the_statements_that_an_earlier_one_took_out() -> None:
    """Two lane loops of one tile loop.  The first loop's reduce takes the
    second loop's reduce of the tile before as an operand, so the second
    reduce stays in its lane loop: taken out, it would hand the next tile
    the whole tile's reduction where the first reduce reads the last
    lane's.  The first reduce is taken behind its loop before the second is
    judged, and has to be among the kernel's statements then.  The twin's
    reduce takes a constant, and both loops collapse."""
    second = "for lane_1 in range(4):\n        " + _SECOND_REDUCE.format(seen="0")
    top = _SECOND_CARRY + "\nr2 = cutlass.Float32(0)"
    for operand, kept in (("r2", True), ("0", False)):
        fields = {**_FOLDED, "top": top, "pre": operand, "after": second}
        body = ast.parse(_FOLDED_ROW.format(**fields)).body
        result = hoist_warp_reduce_from_vloop(
            body, rename_groups={"a_next": "a", "a": "a", "b_next": "b"}
        )
        lines = ast.unparse(ast.Module(body=result, type_ignores=[])).splitlines()
        (first,) = (line for line in lines if "strided_reduce_result = " in line)
        (other,) = (line for line in lines if line.lstrip().startswith("r2 = _cute"))
        assert len(first) - len(first.lstrip()) == 4
        assert len(other) - len(other.lstrip()) == (8 if kept else 4)


def test_the_collapse_takes_a_reduce_whose_bindings_it_keeps() -> None:
    """The twins: the list as the emitters write it, with targets that
    carry no Store context, with one node at several places, and with a
    second reduce whose lane index is its own."""
    assert _reduce_is_taken_out({}, {})
    assert _reduce_is_taken_out({"load_targets": "strided_lane"}, {})
    assert _reduce_is_taken_out({"one_read": "strided_lane"}, {})
    assert _reduce_is_taken_out({"one_read": "acc"}, {})
    # the lane index and the carry hold behind the loop what they held
    assert _reduce_is_taken_out({"after": _SEEN_BEHIND}, {"seen": "strided_lane"})
    assert _reduce_is_taken_out({"after": _SEEN_BEHIND}, {"seen": "a"})
    second = {"top": _SECOND_CARRY, "behind": _SECOND_REDUCE.format(seen="0")}
    assert _reduce_is_taken_out(second, {"b_next": "b"})
    # an operand that nothing in the loop binds, and a loop target that stays
    # beside a reduce that takes a constant
    assert _reduce_is_taken_out(_OPERAND, {})
    stays = "for k in range(lane_1 + 1):\n            pass"
    assert _reduce_is_taken_out({"top": _OPERAND["top"], "behind": stays}, {})


def test_two_trailing_stores_that_may_overlap_keep_the_loop() -> None:
    """The trailing V-loop runs both stores of an element ahead of the next
    element's, where the program finishes the first store of a tile before
    it begins the second: an element that both write (two views of one
    buffer) would keep the later lane's value.  Each stored tensor has to
    be proven disjoint from every other tensor of the kernel, the other
    stored one among them, or the loop keeps its reduce (and is refused
    here for the partial the stores read); two stores through one tensor
    are the thread barriers' to compare."""
    src = """
    _v0 = cute.arch.load(x_ptr, ir.VectorType.get([4], cutlass.Float32.mlir_type))
    for vec_lane_1 in cutlass.range_constexpr(4):
        v = cutlass.Float32(_v0[vec_lane_1])
        s = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=4))
        (out.iterator + vec_lane_1).store(v - s)
        (negated.iterator + vec_lane_1).store(s - v)
    """
    apart = (frozenset({"out", "negated"}),)
    for second, disjoint, hoisted in (
        ("negated", (), False),
        ("negated", apart, True),
        ("out", (), True),
    ):
        body = ast.parse(textwrap.dedent(src.replace("negated", second))).body
        memory = MemoryFacts(
            tensors=frozenset({"out", second}),
            disjoint=disjoint,
            registers=register_names(body),
            written=frozenset(),
        )
        if not hoisted:
            with pytest.raises(exc.BackendUnsupported, match="reads one V lane"):
                hoist_warp_reduce_from_vloop(body, memory=memory)
            continue
        trailing = ast.unparse(hoist_warp_reduce_from_vloop(body, memory=memory)[-1])
        assert trailing == (
            "for vec_lane_1 in cutlass.range_constexpr(4):\n"
            "    v = cutlass.Float32(_v0[vec_lane_1])\n"
            "    (out.iterator + vec_lane_1).store(v - s)\n"
            f"    ({second}.iterator + vec_lane_1).store(s - v)"
        )


def test_two_packet_stores_that_may_overlap_keep_the_loop() -> None:
    """Where a tile is stored in packets the trailing V-loop only collects
    the lanes, and the packet stores stand behind it.  A thread runs them
    in the program's order, but nothing orders one thread's store against
    another's through a second tensor (``KNOWN_GAPS.md``,
    cute-lane-loop-runs-accesses-lane-by-lane), so the hoist forms the loop
    only where the tensors are proven disjoint: it makes no kernel compile
    whose packet stores may write one element.  A store in the loop is
    compared with a packet store behind it in the same way."""
    src = """
    _v0 = cute.arch.load(x_ptr, ir.VectorType.get([4], cutlass.Float32.mlir_type))
    kept = []
    flipped = []
    for vec_lane_1 in cutlass.range_constexpr(4):
        v = cutlass.Float32(_v0[vec_lane_1])
        s = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=4))
        kept.append(cutlass.Float32(v))
        flipped.append(cutlass.Float32(-v))
    if mask_1:
        _cute_store_u32_vec(out.iterator + lane_base_1, kept)
    if mask_1:
        _cute_store_u32_vec(negated.iterator + lane_base_1, flipped)
    """
    one_packet = src.replace(
        "flipped.append(cutlass.Float32(-v))",
        "(negated.iterator + lane_base_1 + vec_lane_1).store(-v)",
    ).replace("_cute_store_u32_vec(negated.iterator + lane_base_1, flipped)", "pass")
    apart = (frozenset({"out", "negated"}),)
    for source, second, disjoint, hoisted in (
        (src, "negated", (), False),
        (src, "negated", apart, True),
        (src, "out", (), True),
        (one_packet, "negated", (), False),
        (one_packet, "negated", apart, True),
        (one_packet, "out", (), True),
    ):
        text = textwrap.dedent(source.replace("negated", second))
        body = ast.parse(text).body
        memory = MemoryFacts(
            tensors=frozenset({"out", second}),
            disjoint=disjoint,
            registers=register_names(body),
            written=frozenset(),
        )
        result = hoist_warp_reduce_from_vloop(body, memory=memory)
        rendered = ast.unparse(ast.Module(body=result, type_ignores=[]))
        assert (rendered != ast.unparse(ast.parse(text))) is hoisted, (second, disjoint)
        if hoisted:
            loops = [stmt for stmt in result if isinstance(stmt, ast.For)]
            assert "warp_reduction_sum" not in ast.unparse(loops[-1])
            assert ast.unparse(loops[-1]).count("kept.append(") == 1


def test_a_load_that_a_packet_store_may_write_keeps_the_loop() -> None:
    """The trailing V-loop runs a lane's load again, or reads the packet
    that was loaded ahead of the reductions, and the packet store that takes
    the lanes stands behind it.  Behind the loop of its own the reductions
    no longer stand between a tile's loads and its store where the
    lane-reduce collapse moves them behind the lane loop, and on several
    warps a reduction is the barrier every thread's loads passed before a
    thread stored.  So the hoist forms the loop only where the store's
    tensor is proven disjoint from every other tensor of the kernel, the
    loaded one among them, or is the kernel's one tensor (a thread stores
    the elements of its own packet): it makes no kernel compile whose
    store may write, through a second argument, what another thread
    loads.  A packet from a shared-memory stage names no tensor argument,
    and the kernel's tensors are held against the store all the same."""
    in_loop = """
    kept = []
    for vec_lane_1 in cutlass.range_constexpr(4):
        v = cutlass.Float32((x.iterator + lane_base_1 + vec_lane_1).load())
        s = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=4))
        kept.append(cutlass.Float32(v))
    if mask_1:
        _cute_store_u32_vec(out.iterator + lane_base_1, kept)
    """
    packet = """
    _v0 = cute.arch.load(x.iterator + lane_base_1 if lane_base_1 < 64 else x.iterator, ir.VectorType.get([4], cutlass.Float32.mlir_type))
    kept = []
    for vec_lane_1 in cutlass.range_constexpr(4):
        v = cutlass.Float32(_v0[vec_lane_1])
        s = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=4))
        kept.append(cutlass.Float32(v))
    if mask_1:
        _cute_store_u32_vec(out.iterator + lane_base_1, kept)
    """  # noqa: B950
    listed = packet.replace(
        "_v0 = cute.arch.load(", "_loads = []\n    _loads.append(cute.arch.load("
    ).replace("mlir_type))", "mlir_type)))\n    _v0 = _loads[0]")
    staged = packet.replace("x.iterator + lane_base_1 if", "stage_ptr + lane_base_1 if")
    staged = staged.replace("else x.iterator,", "else stage_ptr,")
    apart = (frozenset({"x", "out"}),)
    for source, stored, disjoint, hoisted in (
        (in_loop, "out", (), False),
        (in_loop, "out", apart, True),
        (in_loop, "x", (), False),
        (packet, "out", (), False),
        (packet, "out", apart, True),
        (packet, "x", (), True),
        (listed, "out", (), False),
        (listed, "out", apart, True),
        (staged, "out", (), False),
        (staged, "out", apart, True),
    ):
        text = textwrap.dedent(source.replace("out.iterator", f"{stored}.iterator"))
        body = ast.parse(text).body
        memory = MemoryFacts.of(
            body, frozenset({"x", stored}), disjoint, written=frozenset()
        )
        result = hoist_warp_reduce_from_vloop(body, memory=memory)
        rendered = ast.unparse(ast.Module(body=result, type_ignores=[]))
        assert (rendered != ast.unparse(ast.parse(text))) is hoisted, (stored, disjoint)
        if hoisted:
            loops = [stmt for stmt in result if isinstance(stmt, ast.For)]
            assert "warp_reduction_sum" not in ast.unparse(loops[-1])
            assert ast.unparse(loops[-1]).count("kept.append(") == 1


def test_a_load_that_a_reduction_alone_reads_is_held_against_the_store() -> None:
    """The reductions read one input and the store behind them takes its
    values from another, so the trailing V-loop reads the second alone.
    The store is held against the first all the same: behind the loop of
    its own the reductions no longer stand between the first's loads and
    the store, and at two packets a thread the lane loop loads the second
    packet of the first after it stored the first packet.  The loop is
    formed where the output is proven disjoint from every other tensor of
    the kernel and not where it is proven disjoint from the stored input
    alone (the two inputs, which nothing stores through, may share a
    buffer), whether the reduction's input is a packet or loaded in the
    loop; nor where the reduction's input is loaded in the loop through
    the stored argument itself; nor where the packet store's pointer names
    no tensor argument, whatever the packets were loaded from.

    Nor where the store may write what a statement ahead of the loop
    loaded and bound to a plain name (a row's scale, read before the
    column loop), whether the lane statements read that value as a scalar,
    through a packet's element copied to a name, or not at all: no
    statement of the loop loads it and no register of the loop holds it,
    and the reductions stood between its load and the store as they stood
    between a packet's and the store.  The rule does not look for that
    load: the scale is a tensor of the kernel."""
    packets = """
    _v0 = cute.arch.load(x.iterator + lane_base_1 if lane_base_1 < 64 else x.iterator, ir.VectorType.get([4], cutlass.Float32.mlir_type))
    _w0 = cute.arch.load(y.iterator + lane_base_1 if lane_base_1 < 64 else y.iterator, ir.VectorType.get([4], cutlass.Float32.mlir_type))
    kept = []
    for vec_lane_1 in cutlass.range_constexpr(4):
        v = cutlass.Float32(_v0[vec_lane_1])
        s = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=4))
        w = cutlass.Float32(_w0[vec_lane_1])
        kept.append(cutlass.Float32(w))
    if mask_1:
        _cute_store_u32_vec(out.iterator + lane_base_1, kept)
    """  # noqa: B950
    in_loop = packets.replace(
        "cutlass.Float32(_v0[vec_lane_1])",
        "cutlass.Float32((x.iterator + lane_base_1 + vec_lane_1).load())",
    )
    in_place = in_loop.replace("Float32((x.iterator", "Float32((out.iterator")
    unknown = packets.replace(
        "out.iterator + lane_base_1, kept", "ptr + lane_base_1, kept"
    )
    staged = unknown.replace("x.iterator", "stage_x").replace("y.iterator", "stage_y")
    ahead = "\n    s0 = cutlass.Float32((scale.iterator + row).load())"
    scaled = ahead + packets.replace("Float32(w))", "Float32(w * s0))")
    copied = scaled.replace(
        "s0 = cutlass.Float32((scale.iterator + row).load())",
        "_s = cute.arch.load(scale.iterator + row, ir.VectorType.get([1], cutlass.Float32.mlir_type))\n"  # noqa: B950
        "    s0 = cutlass.Float32(_s[0])",
    )
    unread = ahead + packets
    x_out, y_out = frozenset({"x", "out"}), frozenset({"y", "out"})
    scale_out, x_y = frozenset({"scale", "out"}), frozenset({"x", "y"})
    everything = None
    # (source, the pairs of its tensors that are NOT proven disjoint)
    for source, unproven, hoisted in (
        (packets, everything, False),
        (packets, (x_out,), False),
        (packets, (y_out,), False),
        # The two inputs in one buffer, which nothing stores through: two
        # loads do not tell their order.
        (packets, (x_y,), True),
        (packets, (), True),
        (in_loop, (x_out,), False),
        (in_loop, (), True),
        (in_place, (), False),
        (unknown, (), False),
        (staged, (), False),
        (scaled, (scale_out,), False),
        (scaled, (), True),
        (copied, (scale_out,), False),
        (copied, (), True),
        (unread, (scale_out,), False),
        (unread, (frozenset({"x", "scale"}),), True),
        (unread, (), True),
    ):
        text = textwrap.dedent(source)
        body = ast.parse(text).body
        # The kernel's tensor arguments are the ones the device function
        # has, here those the source names.
        tensors = frozenset(re.findall(r"\b(x|y|scale|out)\.iterator", text))
        pairs = {frozenset(pair) for pair in itertools.combinations(tensors, 2)}
        disjoint = () if unproven is everything else pairs - set(unproven)
        memory = MemoryFacts.of(body, tensors, disjoint, written=frozenset())
        result = hoist_warp_reduce_from_vloop(body, memory=memory)
        rendered = ast.unparse(ast.Module(body=result, type_ignores=[]))
        assert (rendered != ast.unparse(ast.parse(text))) is hoisted, disjoint
        if hoisted:
            loops = [stmt for stmt in result if isinstance(stmt, ast.For)]
            assert "warp_reduction_sum" not in ast.unparse(loops[-1])
            assert ast.unparse(loops[-1]).count("kept.append(") == 1


def test_a_trailing_loop_is_formed_only_where_every_stored_tensor_is_apart() -> None:
    """The loop of its own is formed where every tensor the kernel may
    store through (a fact of its device IR, ``written``) is proven
    disjoint from every other tensor argument of the device function,
    whatever the kernel does with that one, and the rule does not look
    through the statements for what they load: a tensor named for its
    shape and layout alone, one that no statement names at all.  A tensor
    that another statement stores through is held like the output: a
    row's value stored through it ahead of the loop (the reduction stood
    between every thread's store through it and a thread's packet store),
    a second output stored behind the loop; and its pair with the INPUT
    counts as well, since the loop moves the loads too (every lane's
    ahead of the reduction, and again behind it), where a store through
    another name of the input may meet them.  Two tensors that nothing
    stores through need no proof of each other.  Nor is the loop formed
    where the kernel's stored tensors are not known (a stack tensor, whose
    members are no arguments)."""
    packets = """
    {ahead}
    _v0 = cute.arch.load(x.iterator + lane_base_1, ir.VectorType.get([4], cutlass.Float32.mlir_type))
    kept = []
    for vec_lane_1 in cutlass.range_constexpr(4):
        v = cutlass.Float32(_v0[vec_lane_1])
        s = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=4))
        kept.append(cutlass.Float32(v))
    if mask_1:
        _cute_store_u32_vec(out.iterator + lane_base_1, kept)
    {behind}
    """  # noqa: B950
    x_out, other_out = frozenset({"x", "out"}), frozenset({"other", "out"})
    x_other = frozenset({"x", "other"})
    for ahead, behind, stored in (
        ("(other.iterator + row * other.layout.stride[0]).store(first)", "pass", True),
        ("pass", "(other.iterator + row).store(s)", True),
        ("extent = other.shape[0] * other.layout.stride[0]", "pass", False),
        ("pass", "pass", False),
    ):
        text = textwrap.dedent(packets).format(ahead=ahead, behind=behind)
        written = frozenset({"out", "other"} if stored else {"out"})
        for disjoint, known, hoisted in (
            ((x_out, x_other), True, False),
            ((other_out, x_other), True, False),
            # (``x`` and ``other``: held where the kernel stores through
            # ``other``, not where it only reads both)
            ((x_out, other_out), True, not stored),
            ((x_out, other_out, x_other), True, True),
            ((x_out, other_out, x_other), False, False),
        ):
            body = ast.parse(text).body
            memory = MemoryFacts.of(
                body,
                frozenset({"x", "other", "out"}),
                disjoint,
                written if known else None,
            )
            result = hoist_warp_reduce_from_vloop(body, memory=memory)
            rendered = ast.unparse(ast.Module(body=result, type_ignores=[]))
            assert (rendered != ast.unparse(ast.parse(text))) is hoisted, (
                ahead,
                behind,
                disjoint,
                known,
            )
            if hoisted:
                loops = [stmt for stmt in result if isinstance(stmt, ast.For)]
                assert "warp_reduction_sum" not in ast.unparse(loops[-1])
                assert ast.unparse(loops[-1]).count("kept.append(") == 1


def test_a_partial_carried_across_the_lanes_is_refused() -> None:
    """A carry updated in every lane with one lane's sum adds the partials
    where the program adds the whole sum once per element."""
    src = """
    for vec_lane_1 in cutlass.range_constexpr(4):
        v = cutlass.Float32(_v0[vec_lane_1])
        s = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=4))
        acc = acc + cute.math.exp(v) + s
    """
    with pytest.raises(exc.BackendUnsupported, match="acc carries one V lane"):
        _hoist(src)


def test_a_reduce_in_a_branch_of_the_lane_body_is_refused() -> None:
    """A branch around a reduce of the lane's element writes values that mix
    the two; the check does not look into it and refuses the loop."""
    src = """
    for vec_lane_1 in cutlass.range_constexpr(4):
        acc_copy = acc
        v = cutlass.Float32(_v0[vec_lane_1])
        if beta:
            acc = acc_copy + cute.math.exp(v)
        else:
            s = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=4))
            acc = acc_copy + s
    """
    with pytest.raises(exc.BackendUnsupported, match="other than an assignment reads"):
        _hoist(src)


def test_partials_folded_by_later_reduces_and_lane_uniform_merges_stay() -> None:
    """Welford over a chunk per V lane: the centered squares fold into the
    second reduce and the merge reads values the same in every lane, so the
    loop stays as it is (the count's Int64 reduce input keeps the hoist out,
    as in the emitted Welford of test_cute_sibling_layout_safety.py)."""
    src = textwrap.dedent(
        """
        for vec_lane_1 in cutlass.range_constexpr(4):
            chunk = cutlass.Float32(_v0[vec_lane_1])
            valid = cutlass.Int32(lane_base + vec_lane_1 < n)
            n_c = cutlass.Int64(cute.arch.warp_reduction_sum(cutlass.Int64(valid), threads_in_group=4))
            total = cutlass.Float32(cute.arch.warp_reduction_sum(chunk, threads_in_group=4))
            mean_c = total / cutlass.Float32(n_c)
            centered = chunk - mean_c
            square = centered * centered
            m2_c = cutlass.Float32(cute.arch.warp_reduction_sum(square, threads_in_group=4))
            delta = mean_c - mean
            count = cnt + cutlass.Float32(n_c)
            mean = mean + delta * cutlass.Float32(n_c) / count
            m2 = m2 + m2_c + delta * delta * cnt * cutlass.Float32(n_c) / count
            cnt = count
        """
    )
    assert _hoist(src) == ast.unparse(ast.parse(src))


# One step of an online softmax fold in a constexpr loop over ``{lane}``: the
# block's max, the sum of the elements rescaled to that max, and the merge
# into the carried max and sum, with a statement ``{ahead}`` of the two
# reduces, ``{between}`` them or ``{behind}`` them.
_ONLINE_STEP = """
for {lane} in cutlass.range_constexpr(4):
    v = cutlass.Float32(_v0[{lane}])
    {ahead}
    m = cutlass.Float32(cute.arch.warp_reduction_max(v, threads_in_group=4))
    {between}
    e = cutlass.Float32(cute.math.exp(v - m))
    s = cutlass.Float32(cute.arch.warp_reduction_sum(e, threads_in_group=4))
    peak = cute.math.max(top, m)
    acc = acc * cute.math.exp(top - peak) + s * cute.math.exp(m - peak)
    top = peak
    {behind}
"""


def _step(template: str, place: str, statement: str, lane: str = "vec_lane_1") -> str:
    """``template`` with ``statement`` at ``place`` and nothing at the other
    two places."""
    places = dict.fromkeys(("ahead", "between", "behind"), "pass")
    places[place] = statement
    return textwrap.dedent(template).format(lane=lane, **places)


# Statements of the lane that no reduce reads.
_STORE = "(out.iterator + base + vec_lane_1).store(cutlass.BFloat16(v))"
_BETWEEN = [
    # A store of the lane's element, and a branch around one.
    _STORE,
    "if base + vec_lane_1 < n: (out.iterator + base + vec_lane_1).store(v)",
    # The element of a packet that is stored after the loop.
    "vals.append(cutlass.BFloat16(v))",
    # A value of the lane bound to a name, which a statement after the loop
    # or the next lane may read: the pass does not look.
    "w = cutlass.BFloat16(v)",
]
# Values bound by calls that are not known to be without an effect: an
# atomic update, and inline asm that is not declared pure.
_ATOMIC = "old = cute.arch.atomic_add(out.iterator + base + vec_lane_1, v)"
_ASM = (
    "inline_asm_result = _cute_inline_asm_elementwise((v,), "
    "asm='mov.b32 $0, $2; mov.b32 $1, $2;', constraints='=r,=r,f', "
    "dtype=(cutlass.Int32, cutlass.Int32), is_pure=False)"
)
# Where a statement keeps the reduces, with the statements each place tells
# apart; not their product.  Between two reduces any statement that no
# reduce reads does.  Behind the last one any statement of the lane does.
# Ahead of the first it is one the first fold loop cannot take: a call that
# may have an effect, and beside two reduces a store whose tensor nothing
# proves apart from the tensors the loop reads (the pass is run without
# the kernel's tensors here).
_KEPT_BY = [
    *(("between", statement) for statement in _BETWEEN),
    ("between", _ATOMIC),
    ("between", _ASM),
    ("behind", _STORE),
    ("behind", "vals.append(cutlass.BFloat16(v))"),
    ("ahead", _ATOMIC),
    ("ahead", _STORE),
]


@pytest.mark.parametrize(("place", "statement"), _KEPT_BY)
def test_a_statement_that_keeps_two_reduces_one_of_which_reads_the_other_is_refused(
    place: str, statement: str
) -> None:
    """A lane's statement that the hoisted form has no place for keeps the
    max and the sum that reads it in the loop, where each lane's sum would
    read that lane's max: the config is refused."""
    with pytest.raises(exc.BackendUnsupported, match="feeds no reduction"):
        _hoist(_step(_ONLINE_STEP, place, statement))


# A statement behind the last reduce that no V-loop of its own can run, by
# each rule that declines such a loop ahead of its memory proofs: the
# statement binds a name that the body binds elsewhere; a reduce statement
# holds a value of the lane beside its call; a statement of the lane ahead
# of the first reduce feeds no reduction.
_NO_TRAILING_LOOP = {
    "rebinds": _step(_ONLINE_STEP, "behind", "v = cutlass.Float32(v + 1.0)"),
    "reduce_not_plain": _step(_ONLINE_STEP, "behind", _STORE).replace(
        "s = cutlass.Float32(cute.arch.warp_reduction_sum(e, threads_in_group=4))",
        "s = cutlass.Float32(cute.arch.warp_reduction_sum(e, threads_in_group=4)) + v",
    ),
    "beside_a_side_statement": textwrap.dedent(_ONLINE_STEP).format(
        lane="vec_lane_1",
        ahead="w = cutlass.BFloat16(v)",
        between="pass",
        behind=_STORE,
    ),
}


@pytest.mark.parametrize("case", sorted(_NO_TRAILING_LOOP))
def test_a_statement_behind_the_reduces_that_no_loop_of_its_own_runs_is_refused(
    case: str,
) -> None:
    """Where the statements behind the last reduce get no V-loop of their
    own, they keep the reduces in the loop as before that loop existed, and
    the config is refused where the sum reads the lane's max."""
    src = _NO_TRAILING_LOOP[case]
    assert "(e, threads_in_group=4))" in src and src.count("vec_lane_1 in") == 1
    with pytest.raises(exc.BackendUnsupported, match="feeds no reduction"):
        _hoist(src)


def test_a_loop_that_does_not_hoist_keeps_a_store_between_its_reduces() -> None:
    """Only a hoist that would go through is refused: a max whose dtype
    nothing states keeps the loop, with its store, as before."""
    src = _step(_ONLINE_STEP, "between", _STORE).replace(
        "cutlass.Float32(_v0[vec_lane_1])", "_v0[vec_lane_1]"
    )
    assert "v = _v0[vec_lane_1]" in src
    assert _hoist(src) == ast.unparse(ast.parse(src))


def test_another_constexpr_loop_keeps_a_store_between_its_reduces() -> None:
    """A constexpr loop that is no vector lane loop reduces once per
    iteration by design: it stays as it is, with its store."""
    src = _step(
        _ONLINE_STEP,
        "between",
        "(out.iterator + base + step_1).store(cutlass.BFloat16(v))",
        lane="step_1",
    )
    assert _hoist(src) == ast.unparse(ast.parse(src))


# A step whose two reduces do not read each other: the block's max and its
# sum, each folded into a carried value.
_UNRELATED_STEP = """
for {lane} in cutlass.range_constexpr(4):
    v = cutlass.Float32(_v0[{lane}])
    {ahead}
    m = cutlass.Float32(cute.arch.warp_reduction_max(v, threads_in_group=4))
    {between}
    s = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=4))
    top = cute.math.max(top, m)
    acc = acc + s
    {behind}
"""


@pytest.mark.parametrize(
    ("place", "statement"),
    [
        *(("between", statement) for statement in _BETWEEN),
        ("behind", _STORE),
        ("ahead", _STORE),
    ],
)
def test_reduces_that_do_not_read_each_other_keep_the_loop_around_a_statement(
    place: str, statement: str
) -> None:
    """Neither reduce reads the other's result, so each lane's partials go
    into folds that combine them into the block's: the loop is kept as it
    is, with the statement, and not refused."""
    src = _step(_UNRELATED_STEP, place, statement)
    assert _hoist(src) == ast.unparse(ast.parse(src))


# A step whose sum reads the max only through the carried max: each element
# is taken against the max of the blocks before, which the step raises after
# its two reduces.  Until the final rename the carried values are read as
# ``top`` and ``acc`` and bound as ``top_next`` and ``acc_next``.
_LAGGED_STEP = """
for {lane} in cutlass.range_constexpr(4):
    top_copy = top
    acc_copy = acc
    v = cutlass.Float32(_v0[{lane}])
    d = cutlass.Float32(v - top_copy)
    {ahead}
    m = cutlass.Float32(cute.arch.warp_reduction_max(v, threads_in_group=4))
    {between}
    s = cutlass.Float32(cute.arch.warp_reduction_sum(d, threads_in_group=4))
    acc_next = acc_copy + s
    top_next = cute.math.max(top_copy, m)
    {behind}
"""
_LAGGED_RENAMES = {"top_next": "top", "acc_next": "acc"}


@pytest.mark.parametrize(
    ("place", "statement"),
    [*(("between", statement) for statement in _BETWEEN), ("behind", _STORE)],
)
def test_a_reduce_that_reads_a_carried_partial_is_refused_around_a_statement(
    place: str, statement: str
) -> None:
    """The sum reads the max that the lanes before raised: kept in the loop,
    a lane's elements would be taken against the maxima of the lanes ahead
    of it, where the program takes the whole block against the carried max.
    The read is found through the final rename, which merges the name the
    carried max is bound under with the name it is read under."""
    src = _step(_LAGGED_STEP, place, statement)
    with pytest.raises(exc.BackendUnsupported, match="feeds no reduction"):
        _hoist(src, rename_groups=_LAGGED_RENAMES)
    # Without the merge ``top`` is a value from outside the loop.
    assert _hoist(src) == ast.unparse(ast.parse(src))


@pytest.mark.parametrize(
    "tail",
    [
        "",
        # A branch that may bind the carried name anew leaves the max in it
        # where it is not taken, and an update of it reads it.
        "if reset: top_next = cutlass.Float32(0)",
        "top_next += cutlass.Float32(1)",
    ],
)
def test_a_reduce_that_reads_a_carried_reduce_result_is_refused(tail: str) -> None:
    """The carried value is the max itself, bound by its reduce under the
    name the final rename merges with the one the next lane reads: the read
    is found one lane later, with no statement between the reduce and the
    carried name."""
    src = f"""
    for vec_lane_1 in cutlass.range_constexpr(4):
        top_copy = top
        v = cutlass.Float32(_v0[vec_lane_1])
        d = cutlass.Float32(v - top_copy)
        top_next = cutlass.Float32(cute.arch.warp_reduction_max(v, threads_in_group=4))
        vals.append(cutlass.BFloat16(v))
        s = cutlass.Float32(cute.arch.warp_reduction_sum(d, threads_in_group=4))
        {tail}
    """
    with pytest.raises(exc.BackendUnsupported, match="feeds no reduction"):
        _hoist(src, rename_groups={"top_next": "top"})
    assert _hoist(src) == ast.unparse(ast.parse(textwrap.dedent(src)))


def test_a_reduce_of_a_value_updated_with_a_reduce_result_is_refused() -> None:
    """The sum's input is bound from the lane's element and then updated
    with the lane's max (``d -= m``): the sum reads the max through the
    name it reduces, which holds what every statement ahead of the sum left
    in it and not only what the last plain assignment bound.  (A branch
    that reads the max is refused by ``_per_lane_reduce_escape``.)"""
    src = """
    for vec_lane_1 in cutlass.range_constexpr(4):
        v = cutlass.Float32(_v0[vec_lane_1])
        m = cutlass.Float32(cute.arch.warp_reduction_max(v, threads_in_group=4))
        vals.append(cutlass.BFloat16(v))
        d = cutlass.Float32(v)
        d -= m
        s = cutlass.Float32(cute.arch.warp_reduction_sum(d, threads_in_group=4))
    """
    with pytest.raises(exc.BackendUnsupported, match="feeds no reduction"):
        _hoist(src)


def test_a_reduce_result_staged_in_an_element_of_a_name_is_followed() -> None:
    """The max is stored into an element of a name and read back from it
    for the sum's input: a store into an element passes the result to the
    whole name.  Stored there with nothing read back, it changes nothing:
    the loop is kept as it is."""
    src = """
    for vec_lane_1 in cutlass.range_constexpr(4):
        v = cutlass.Float32(_v0[vec_lane_1])
        m = cutlass.Float32(cute.arch.warp_reduction_max(v, threads_in_group=4))
        vals.append(cutlass.BFloat16(v))
        scratch[0] = m
        d = cutlass.Float32(v - {centre})
        s = cutlass.Float32(cute.arch.warp_reduction_sum(d, threads_in_group=4))
    """
    with pytest.raises(exc.BackendUnsupported, match="feeds no reduction"):
        _hoist(src.format(centre="scratch[0]"))
    kept = src.format(centre="shift")
    assert _hoist(kept) == ast.unparse(ast.parse(textwrap.dedent(kept)))


def test_a_carried_name_bound_anew_in_every_lane_holds_no_partial() -> None:
    """The max is bound to the carried name and then, in every lane, a value
    that reads no reduce is: the next lane's sum reads that value, and the
    loop is kept as it is, not refused."""
    src = """
    for vec_lane_1 in cutlass.range_constexpr(4):
        top_copy = top
        v = cutlass.Float32(_v0[vec_lane_1])
        d = cutlass.Float32(v - top_copy)
        top_next = cutlass.Float32(cute.arch.warp_reduction_max(v, threads_in_group=4))
        vals.append(cutlass.BFloat16(v))
        s = cutlass.Float32(cute.arch.warp_reduction_sum(d, threads_in_group=4))
        top_next = cutlass.Float32(0)
    """
    assert _hoist(src, rename_groups={"top_next": "top"}) == ast.unparse(
        ast.parse(textwrap.dedent(src))
    )


def test_a_reduce_that_reads_a_carried_partial_hoists_without_a_statement() -> None:
    """Only the statement between the reduces keeps that loop: without it
    both reduces hoist, and the sum reads the carried max of the blocks
    before in every lane."""
    src = _step(_LAGGED_STEP, "between", "pass")
    hoisted = _hoist(src, rename_groups=_LAGGED_RENAMES)
    assert "warp_reduction_max(_helion_vfold_acc_0" in hoisted
    assert "warp_reduction_sum(_helion_vfold_acc_1" in hoisted


_center_rows = helion.kernel(centered_rows, backend="cute", static_shapes=True)


@pytest.mark.parametrize("vector", [1, 4])
def test_a_tile_sum_read_per_element_is_not_split_by_vector_lanes(vector: int) -> None:
    """Four threads hold a 16-column tile: as a lane loop (one element per
    lane) the sum is complete before its elements read it; as four vector
    lanes the reduce is hoisted behind a V-fold of the packet and the
    elements are stored from a V-loop behind it.  That loop is one of
    lanes without ``cute_pair_lane_math`` and, with it (the default), one
    of the lane pairs that the pairing pass makes of it."""
    x = torch.empty(64, 64, dtype=torch.float32)
    for pairs in (True, False):
        config = helion.Config(
            block_sizes=[16, 1],
            num_threads=[4, 1],
            cute_vector_widths=[vector, 1],
            **({} if pairs else {"cute_pair_lane_math": False}),
        )
        with mock_cuda_unavailable(), cpu_render_target():
            bound = cpu_bind(_center_rows, (x,))
            code = bound.to_code(bound.config_spec.normalized_config(config))
        if vector == 1:
            assert "warp_reduction_sum(sum_1_lane_acc" in code
            continue
        reduce = code.index("cute.arch.warp_reduction_sum(_helion_vfold_acc_0")
        assert code.count("cute.arch.warp_reduction_sum(") == 1
        loops = [
            match.start()
            for match in re.finditer(
                r"for vec_lane_0 in cutlass.range_constexpr\(4\)", code
            )
        ]
        if pairs:
            (fold,) = loops
            trailing = code.index("for vec_lane_0_pair in cutlass.range_constexpr(2)")
            element = "cute.arch.sub_packed_f32x2("
        else:
            fold, trailing = loops
            element = "v - sum_1"
        assert fold < reduce < trailing
        assert code.count(element) == 1 and code.index(element) > trailing
        assert code.index("_cute_store_u32_vec(") > trailing


# A V-loop of ``unfoldable_vec_lanes`` (it reduces another block as well, one
# output element per lane) that keeps a reduction over its own block (a call
# recorded as a fold site of its lane variable: the same reduce of the same
# value, ``fold_site_identity``) is refused, without an analysis of what it
# computes.  On the other side of either condition the loop is what it is
# without the refusal: an unfoldable loop is left alone, a foldable one is
# hoisted (or checked) as any V-loop.
_OWN_BLOCK_LOOP = """
for vec_lane_1 in cutlass.range_constexpr(4):
    v = cutlass.Float32(_v0[vec_lane_1])
    s = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=32))
    acc = acc + s
"""
# The recorded site: the loop's own reduce; the same reduce of another value
# (a reduction of that shape over another block); another reduce.
_OWN_BLOCK_SITES = {
    "kept": "cute.arch.warp_reduction_sum(v, threads_in_group=32)",
    "same_shape_other_value": "cute.arch.warp_reduction_sum(w, threads_in_group=32)",
    "another": "cute.arch.warp_reduction_max(w, threads_in_group=16)",
}


def _hoist_own_block(
    src: str,
    unfoldable: set[str],
    sites: dict[str, set[tuple[str, str]]],
    lanes: dict[str, str] | None = None,
) -> str:
    """``hoist_warp_reduce_from_vloop`` of ``src`` with the V-loops named in
    ``unfoldable`` unfoldable and the fold sites ``sites`` recorded; the
    loops named in ``lanes`` are marked as walking that lane variable."""
    body = ast.parse(textwrap.dedent(src)).body
    for node in ast.walk(ast.Module(body=body, type_ignores=[])):
        if isinstance(node, ast.For) and isinstance(node.target, ast.Name):
            if node.target.id in (lanes or {}):
                setattr(node, HELION_VEC_LANE_OF_ATTR, (lanes or {})[node.target.id])
    hoisted = hoist_warp_reduce_from_vloop(
        body, unfoldable_vec_lanes=unfoldable, own_block_sites=sites
    )
    return ast.unparse(ast.Module(body=hoisted, type_ignores=[]))


@pytest.mark.parametrize("site", [*_OWN_BLOCK_SITES, "none"])
@pytest.mark.parametrize("unfoldable", [True, False], ids=["unfoldable", "foldable"])
def test_an_unfoldable_loop_that_keeps_an_own_block_reduction_is_refused(
    unfoldable: bool, site: str
) -> None:
    lanes = {"vec_lane_1"} if unfoldable else set()
    sites = {fold_site_identity(_OWN_BLOCK_SITES[site])} if site != "none" else set()
    if unfoldable and site == "kept":
        with pytest.raises(exc.BackendUnsupported, match="own block left in the loop"):
            _hoist_own_block(_OWN_BLOCK_LOOP, lanes, {"vec_lane_1": sites})
        return
    # As without a recorded site: left alone when unfoldable, else V-folded.
    code = _hoist_own_block(_OWN_BLOCK_LOOP, lanes, {"vec_lane_1": sites})
    assert code == _hoist_own_block(_OWN_BLOCK_LOOP, lanes, {})
    assert ("_helion_vfold_acc" in code) == (not unfoldable)


# The loop under a statement whose bodies the hoist does not walk: refused
# there too, and left alone where the recorded site is another value's.
_ENCLOSING = {
    "while": ("while flag:\n{loop}\n    flag = False", "    "),
    "try": ("try:\n{loop}\nexcept Exception:\n    pass", "    "),
    "match": ("match flag:\n    case True:\n{loop}", "        "),
}


@pytest.mark.parametrize("site", ["kept", "same_shape_other_value"])
@pytest.mark.parametrize("enclosing", list(_ENCLOSING))
def test_an_own_block_loop_is_refused_wherever_it_stands(
    enclosing: str, site: str
) -> None:
    template, indent = _ENCLOSING[enclosing]
    loop = textwrap.indent(textwrap.dedent(_OWN_BLOCK_LOOP).strip(), indent)
    src = template.format(loop=loop)
    sites = {"vec_lane_1": {fold_site_identity(_OWN_BLOCK_SITES[site])}}
    if site == "kept":
        with pytest.raises(exc.BackendUnsupported, match="own block left in the loop"):
            _hoist_own_block(src, {"vec_lane_1"}, sites)
        return
    code = _hoist_own_block(src, {"vec_lane_1"}, sites)
    assert code == _hoist_own_block(src, {"vec_lane_1"}, {})
    assert "_helion_vfold_acc" not in code


def test_a_reduce_of_another_block_with_a_site_key_is_no_own_block_site() -> None:
    """Two loops of one lane variable: the first, foldable, keeps its own
    block's sum of ``v`` (the recorded site); the second, unfoldable, a sum
    of the same shape of ``w`` over another block.  The second keeps no
    site: the code is the code without one, the first loop V-folded."""
    src = """
    for vec_lane_1 in cutlass.range_constexpr(4):
        v = cutlass.Float32(_v0[vec_lane_1])
        s = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=32))
        acc = acc + s
    for vec_lane_2 in cutlass.range_constexpr(4):
        w = cutlass.Float32(_w0[vec_lane_2])
        t = cutlass.Float32(cute.arch.warp_reduction_sum(w, threads_in_group=32))
        (out.iterator + cutlass.Int32(lane_base + vec_lane_2)).store(t)
    """
    lanes = {"vec_lane_1": "lane_1", "vec_lane_2": "lane_1"}
    sites = {"lane_1": {fold_site_identity(_OWN_BLOCK_SITES["kept"])}}
    code = _hoist_own_block(src, {"vec_lane_2"}, sites, lanes)
    assert code == _hoist_own_block(src, {"vec_lane_2"}, {}, lanes)
    assert "_helion_vfold_acc" in code


# A count updated inside the V-loop runs once per lane where the program
# runs it once per tile: it stays the tile's extent, as it is judged against
# the extents before the statement, and a partial combined with it is
# refused.  Overwritten with a constant, it is no extent (accepted, as
# before).
_COUNT_UPDATED_IN_THE_LOOP = """
for tile_offset_1 in range(0, 16, 16):
    tile_end = cutlass.Int32(tile_offset_1 + 16)
    weight = cutlass.Float32(tile_end - tile_offset_1)
    for vec_lane_1 in cutlass.range_constexpr(4):
        v = cutlass.Float32(_v0[vec_lane_1])
        (out0.iterator + cutlass.Int32(lane_base + vec_lane_1)).store(cutlass.BFloat16(v))
        s = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=4))
        {update}
        mean_c = s / weight
        acc = acc + mean_c
        acc1 = acc1 + cutlass.Float32(cute.arch.warp_reduction_sum(v * v, threads_in_group=4))
"""


@pytest.mark.parametrize(
    ("update", "refused"),
    [
        ("weight = weight * 2.0", True),
        ("weight *= 2.0", True),
        ("weight = cutlass.Float32(2.0)", False),
    ],
    ids=["assignment", "augmented", "constant"],
)
def test_a_count_updated_in_the_loop_stays_the_tiles_extent(
    update: str, refused: bool
) -> None:
    src = _COUNT_UPDATED_IN_THE_LOOP.format(update=update)
    if refused:
        with pytest.raises(exc.BackendUnsupported, match=r"tile's extent \(weight\)"):
            _hoist(src)
    else:
        assert "_helion_vfold_acc" not in _hoist(src)


# A V-loop under a statement whose lists the hoist does not walk is neither
# hoisted nor checked by the walk: it is checked where it stands, refused
# where the check gives a reason and left as written where it does not.
_LOOPS_LEFT_IN_PLACE = {
    "per_element": (
        "    s = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=4))",
        "    vals.append(v - s)",
    ),
    "carry": (
        "    s = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=4))",
        "    acc = acc + s",
    ),
}


@pytest.mark.parametrize("loop", list(_LOOPS_LEFT_IN_PLACE))
@pytest.mark.parametrize("enclosing", list(_ENCLOSING))
def test_a_loop_the_walk_does_not_reach_is_checked(enclosing: str, loop: str) -> None:
    template, indent = _ENCLOSING[enclosing]
    lines = [
        "for vec_lane_1 in cutlass.range_constexpr(4):",
        "    v = cutlass.Float32(_v0[vec_lane_1])",
        *_LOOPS_LEFT_IN_PLACE[loop],
    ]
    src = template.format(loop=textwrap.indent("\n".join(lines), indent))
    if loop == "per_element":
        with pytest.raises(
            exc.BackendUnsupported, match="other than an assignment reads"
        ):
            _hoist(src)
        return
    code = _hoist(src)
    assert code == ast.unparse(ast.parse(src)), code


def _enclosed(enclosing: str, loop: str) -> str:
    """``loop`` under the statement ``enclosing`` names (``_ENCLOSING``)."""
    template, indent = _ENCLOSING[enclosing]
    return template.format(loop=textwrap.indent(loop.strip(), indent))


# Such a loop stays as written whatever its statements are, each reduce once
# per lane.  Where the walk reaches it, the online step hoists, and is
# refused where a statement of the lane keeps it; here each lane's sum would
# read that lane's max with the statement and without, and the carried form
# would take a lane's elements against the maxima of the lanes ahead of it.
_UNWALKED_STEPS = {
    "store": (_ONLINE_STEP, _STORE, None, "feeds no reduction"),
    "no_statement": (_ONLINE_STEP, "pass", None, "around the loop keeps"),
    "carried": (_LAGGED_STEP, "pass", _LAGGED_RENAMES, "around the loop keeps"),
}


@pytest.mark.parametrize(
    ("enclosing", "step"),
    [
        *((enclosing, "store") for enclosing in _ENCLOSING),
        *((enclosing, "no_statement") for enclosing in _ENCLOSING),
        ("while", "carried"),
    ],
)
def test_a_loop_the_walk_does_not_reach_is_refused_for_a_reduce_that_reads_a_partial(
    enclosing: str, step: str
) -> None:
    template, between, renames, reason = _UNWALKED_STEPS[step]
    src = _enclosed(enclosing, _step(template, "between", between))
    with pytest.raises(exc.BackendUnsupported, match=reason) as refused:
        _hoist(src, rename_groups=renames)
    assert "reads a lane's partial" in str(refused.value)
    if renames is not None:
        # Without the merge the carried max is a value from outside the loop.
        assert _hoist(src) == ast.unparse(ast.parse(src))


@pytest.mark.parametrize("enclosing", list(_ENCLOSING))
def test_a_loop_the_walk_does_not_reach_stays_where_the_walk_leaves_it(
    enclosing: str,
) -> None:
    """A loop that a reduce keeps from hoisting (a max whose dtype nothing
    states) and one whose reduces do not read each other stay as written
    around a store, as they do where the walk reaches them."""
    unstated = _step(_ONLINE_STEP, "between", _STORE).replace(
        "cutlass.Float32(_v0[vec_lane_1])", "_v0[vec_lane_1]"
    )
    assert "v = _v0[vec_lane_1]" in unstated
    for loop in (unstated, _step(_UNRELATED_STEP, "between", _STORE)):
        src = _enclosed(enclosing, loop)
        assert _hoist(src) == ast.unparse(ast.parse(src))


def test_a_partial_combined_with_the_tiles_extent_is_refused() -> None:
    """Inductor's looped Welford, its V-loop kept by an element store beside
    two reductions: each lane's sum, divided by the tile's count that the
    statements ahead of the loop compute from tile_end, is taken for the
    tile's mean and merged with the tile's weight once per lane."""
    src = """
    for tile_offset_1 in range(0, 3136, _BLOCK_SIZE_1):
        tile_end = cutlass.Int32(tile_offset_1 + _BLOCK_SIZE_1)
        count = cutlass.Float32(1.0 * (tile_end + -1 * tile_offset_1 + 0.0))
        scale = 1.0 / (_BLOCK_SIZE_1 + 0.0)
        weight = count * scale
        share = count / (acc2 + count)
        for vec_lane_1 in cutlass.range_constexpr(4):
            v = cutlass.Float32(_v0[vec_lane_1])
            (out0.iterator + cutlass.Int32(lane_base + vec_lane_1)).store(cutlass.BFloat16(v))
            scaled = v * scale
            s = cutlass.Float32(cute.arch.warp_reduction_sum(scaled, threads_in_group=32))
            mean_c = s / weight
            d = v - mean_c
            square = d * d
            m2_c = cutlass.Float32(cute.arch.warp_reduction_sum(square, threads_in_group=32))
            acc = acc + (mean_c - acc) * share
            acc1 = acc1 + m2_c
        acc2 = acc2 + count
    """
    with pytest.raises(exc.BackendUnsupported, match="combined with the tile's extent"):
        _hoist(src)


def test_a_partial_combined_with_a_count_the_loop_computes_is_refused() -> None:
    """The same merge with the tile's count computed inside the V-loop from
    tile_end; a mask compared against tile_end (under a cast) is no count."""
    src = """
    for tile_offset_1 in range(0, 3136, _BLOCK_SIZE_1):
        tile_end = cutlass.Int32(tile_offset_1 + _BLOCK_SIZE_1)
        for vec_lane_1 in cutlass.range_constexpr(4):
            v = cutlass.Float32(_v0[vec_lane_1])
            (out0.iterator + cutlass.Int32(lane_base + vec_lane_1)).store(cutlass.BFloat16(v))
            inside = cutlass.Boolean(lane_base + vec_lane_1 < tile_end)
            kept = v if inside else cutlass.Float32(0)
            s = cutlass.Float32(cute.arch.warp_reduction_sum(kept, threads_in_group=32))
            count = cutlass.Float32(tile_end - tile_offset_1)
            mean_c = s / count
            d = v - mean_c
            square = d * d
            m2_c = cutlass.Float32(cute.arch.warp_reduction_sum(square, threads_in_group=32))
            acc = acc + mean_c
            acc1 = acc1 + m2_c
    """
    with pytest.raises(exc.BackendUnsupported, match=r"tile's extent \(count\)"):
        _hoist(src)


def test_a_sum_of_partials_of_scaled_elements_stays() -> None:
    """Elements scaled by the tile's count ahead of their reduce: each lane's
    partial is a sum, and adding every lane's into the carry gives the
    tile's, so the loop stays (the partial is no extent of the tile)."""
    src = textwrap.dedent(
        """
        for tile_offset_1 in range(0, 3136, _BLOCK_SIZE_1):
            tile_end = cutlass.Int32(tile_offset_1 + _BLOCK_SIZE_1)
            w = cutlass.Float32(1.0) / cutlass.Float32(tile_end - tile_offset_1)
            for vec_lane_1 in cutlass.range_constexpr(4):
                v = cutlass.Float32(_v0[vec_lane_1])
                (out0.iterator + cutlass.Int32(lane_base + vec_lane_1)).store(cutlass.BFloat16(v))
                t = v * w
                s = cutlass.Float32(cute.arch.warp_reduction_sum(t, threads_in_group=32))
                square = t * t
                q = cutlass.Float32(cute.arch.warp_reduction_sum(square, threads_in_group=32))
                total = total + s
                total2 = total2 + q
        """
    )
    assert _hoist(src) == ast.unparse(ast.parse(src))


@helion.kernel(backend="cute", static_shapes=True)
def _welford_with_copy(
    x: torch.Tensor, copy: torch.Tensor, out_mean: torch.Tensor, out_m2: torch.Tensor
) -> None:
    # Inductor's looped Welford of a BatchNorm over its NCHW rdim N * H * W
    # (4 x 96 of each of 8 channels), whose chunk loop also copies the values
    # it reads: x and copy are flat [4 * 8 * 96].
    for tile_x in hl.tile(8):
        acc = hl.zeros([tile_x], dtype=torch.float32)
        acc1 = hl.zeros([tile_x], dtype=torch.float32)
        acc2 = hl.zeros([tile_x], dtype=torch.float32)
        for tile_r in hl.tile(384):
            index = (
                96 * tile_x.index.reshape([tile_x, 1])
                + 768 * (tile_r.index // 96)
                + tile_r.index % 96
            )
            v = x[index]
            copy[index] = v
            weight = 1.0 * (tile_r.end - tile_r.begin)
            scale = 1.0 / tile_r.block_size
            block_sum = torch.sum(v * scale, -1)
            full = hl.full([], weight, dtype=torch.float32)
            block_mean = block_sum / (full * scale)
            d = v - block_mean.reshape([tile_x, 1])
            block_m2 = torch.sum(d * d, -1)
            new_weight = acc2 + weight
            delta = torch.where(acc == block_mean, 0.0, block_mean - acc)
            share = torch.where(new_weight == 0.0, 0.0, full / new_weight)
            acc = acc + delta * share
            acc1 = acc1 + block_m2 + delta * (acc2 * share) * delta
            acc2 = new_weight
        out_mean[tile_x] = acc
        out_m2[tile_x] = acc1


def _welford_config(vector: int) -> helion.Config:
    return helion.Config(
        block_sizes=[1, 512], num_threads=[1, 128], cute_vector_widths=[1, vector]
    )


@pytest.mark.parametrize("vector", [1, 4])
def test_a_welford_chunk_loop_that_stores_apart_folds_its_vector_lanes(
    vector: int,
) -> None:
    """The copy's tensor is apart from x (two allocations): the chunk's two
    reductions fold over the vector lanes, one block reduction each, and
    the copy's stores run in the first fold loop
    (KernelTensors.store_keeps_loads())."""
    x = torch.empty(4 * 8 * 96, dtype=torch.float32)
    args = (x, torch.empty_like(x), torch.empty(8), torch.empty(8))
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(_welford_with_copy, args)
        code = bound.to_code(
            bound.config_spec.normalized_config(_welford_config(vector))
        )
    assert code.count("_cute_grouped_reduce_shared_two_stage(") == 2, code
    if vector > 1:
        assert "_helion_vfold_acc_1" in code, code


def test_a_welford_chunk_loop_that_may_store_into_its_input_is_refused() -> None:
    """The copy may write x itself (the same tensor passed twice): a second
    fold loop would read the stored values, so the loop keeps its lanes, and
    each lane's block sum would be read as the chunk's (on GB300 the mean of
    3136 values of x + 1 came out 0.2): the config is refused."""
    x = torch.empty(4 * 8 * 96, dtype=torch.float32)
    args = (x, x, torch.empty(8), torch.empty(8))
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(_welford_with_copy, args)
        config = bound.config_spec.normalized_config(_welford_config(4))
        with pytest.raises(exc.BackendUnsupported, match="the tile's extent"):
            bound.to_code(config)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_cuda_welford_chunk_loop_that_stores_apart_matches_eager() -> None:
    """The folded Welford beside the copy's stores: the copy, the mean and
    m2 of each channel of an NCHW [4, 8, 96] (one partial last chunk of
    the 384 values at a block of 256) match eager."""
    kernel = helion.kernel(
        _welford_with_copy.fn,
        backend="cute",
        static_shapes=True,
        config=helion.Config(
            block_sizes=[1, 256], num_threads=[1, 64], cute_vector_widths=[1, 4]
        ),
    )
    image = torch.randn(4, 8, 96, device=DEVICE) + 1.0
    x = image.reshape(-1)
    copy = torch.empty_like(x)
    mean = torch.empty(8, device=DEVICE)
    m2 = torch.empty(8, device=DEVICE)
    kernel(x, copy, mean, m2)
    torch.testing.assert_close(copy, x, rtol=0, atol=0)
    channels = image.permute(1, 0, 2).reshape(8, -1)
    torch.testing.assert_close(mean, channels.mean(-1), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(
        m2,
        ((channels - channels.mean(-1, keepdim=True)) ** 2).sum(-1),
        rtol=1e-4,
        atol=1e-4,
    )


@helion.kernel(backend="cute", static_shapes=True)
def _stored_online_rows(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    logsumexp = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        top = hl.full([tile_m], float("-inf"), dtype=torch.float32)
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            block_max = torch.amax(v, dim=-1)
            out[tile_m, tile_n] = v.to(out.dtype)
            block_sum = torch.sum(torch.exp(v - block_max[:, None]), dim=-1)
            peak = torch.maximum(top, block_max)
            acc = acc * torch.exp(top - peak) + block_sum * torch.exp(block_max - peak)
            top = peak
        logsumexp[tile_m] = top + torch.log(acc)
    return logsumexp


@helion.kernel(backend="cute", static_shapes=True)
def _stored_lagged_rows(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    totals = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        top = hl.zeros([tile_m], dtype=torch.float32)
        total = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            lagged = v - top[:, None]
            block_max = torch.amax(v, dim=-1)
            out[tile_m, tile_n] = v.to(out.dtype)
            total = total + torch.sum(lagged, dim=-1)
            top = torch.maximum(top, block_max)
        totals[tile_m] = total
    return totals


@helion.kernel(backend="cute", static_shapes=True)
def _stored_last_max_rows(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    totals = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        last = hl.zeros([tile_m], dtype=torch.float32)
        total = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            lagged = v - last[:, None]
            last = torch.amax(v, dim=-1)
            out[tile_m, tile_n] = v.to(out.dtype)
            total = torch.sum(lagged, dim=-1)
        totals[tile_m] = total
    return totals


@pytest.mark.parametrize(
    ("kernel", "vector"),
    [
        (_stored_online_rows, 1),
        (_stored_online_rows, 4),
        (_stored_lagged_rows, 1),
        (_stored_lagged_rows, 4),
        # Its scalar lanes the lane split refuses, as it does without this
        # pass, for a reason of its own (the max is carried as the reduce
        # binds it).
        (_stored_last_max_rows, 4),
    ],
)
def test_a_tile_stored_between_a_max_and_a_sum_that_reads_it_is_not_dropped(
    kernel: helion.Kernel, vector: int
) -> None:
    """A step that stores its tile between a max and a sum that reads it, in
    the same lane (an online softmax step) or through a carried value (the
    max that the step raises, or the max of the tile before, carried as its
    reduce binds it): scalar lanes, which the pass does not touch, store
    every element where the lowering takes them, and four vector lanes,
    whose store the hoist of the two reduces has no place for, are
    refused.  (Kept in the loop, each lane's sum would read a lane's max:
    NaN for an online step's row whose lane holds nothing but -inf, and for
    a carried max a sum against the maxima of the lanes before.)"""
    x = torch.empty(64, 256, dtype=torch.float32)
    out = torch.empty(64, 256, dtype=torch.bfloat16)
    config = helion.Config(
        block_sizes=[4, 128], num_threads=[0, 32], cute_vector_widths=[1, vector]
    )
    with mock_cuda_unavailable(), cpu_render_target():
        bound = cpu_bind(kernel, (x, out))
        config = bound.config_spec.normalized_config(config)
        if vector == 1:
            assert ".store(cutlass.BFloat16(" in bound.to_code(config)
            return
        with pytest.raises(exc.BackendUnsupported, match="feeds no reduction"):
            bound.to_code(config)


@helion.kernel(backend="cute", static_shapes=True)
def _max_and_sum_around_a_store(
    x: torch.Tensor, out: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = x.shape
    row_max = torch.empty([m], dtype=torch.float32, device=x.device)
    row_sum = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        top = hl.full([tile_m], float("-inf"), dtype=torch.float32)
        total = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n]
            top = torch.maximum(top, torch.amax(v, dim=-1))
            out[tile_m, tile_n] = v.to(out.dtype)
            total = total + torch.sum(v, dim=-1)
        row_max[tile_m] = top
        row_sum[tile_m] = total
    return row_max, row_sum


_STORED_BETWEEN_CONFIG = helion.Config(
    block_sizes=[4, 128], num_threads=[0, 32], cute_vector_widths=[1, 4]
)


@pytest.mark.parametrize("columns", [256, 251])
def test_a_tile_stored_between_a_max_and_a_sum_apart_keeps_the_loop(
    columns: int,
) -> None:
    """A max and a sum that does not read it, around the store of their
    tile: the vector lane loop keeps both reduces and the store (a packet's
    elements where the tile divides the row, one masked element per lane
    where it does not), each lane's max and sum folded into the row's."""
    x = torch.empty(61, columns, dtype=torch.float32)
    out = torch.empty(61, columns, dtype=torch.bfloat16)
    with mock_cuda_unavailable(), cpu_render_target():
        bound = cpu_bind(_max_and_sum_around_a_store, (x, out))
        code = bound.to_code(
            bound.config_spec.normalized_config(_STORED_BETWEEN_CONFIG)
        )
    (loop,) = [
        node
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and node.target.id.startswith("vec_lane")
    ]
    body = ast.unparse(loop)
    assert body.count("_cute_grouped_reduce_warp(") == 2, body
    assert body.count(".append(") + body.count(".store(") == 1, body
    assert "_helion_vfold_acc" not in code


@pytest.mark.cuda
@skipIfNotCUDA()
def test_cuda_tile_stored_between_a_max_and_a_sum_apart_matches_eager() -> None:
    """The kept loop on a device, at rows the tile and the vector width do
    not divide: the stored tile and each row's max bitwise, its sum close."""
    kernel = helion.kernel(
        _max_and_sum_around_a_store.fn,
        backend="cute",
        static_shapes=True,
        config=_STORED_BETWEEN_CONFIG,
    )
    x = torch.randn(61, 251, device=DEVICE)
    out = torch.zeros(61, 251, dtype=torch.bfloat16, device=DEVICE)
    row_max, row_sum = kernel(x, out)
    torch.testing.assert_close(out, x.to(torch.bfloat16), rtol=0, atol=0)
    torch.testing.assert_close(row_max, x.amax(-1), rtol=0, atol=0)
    torch.testing.assert_close(row_sum, x.sum(-1), rtol=1e-5, atol=1e-4)


@helion.kernel(backend="cute", static_shapes=True, config=_STORED_BETWEEN_CONFIG)
def _sum_and_maximum_of_neighbors(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, n, _ = x.shape
    row_sum = torch.empty([m], dtype=torch.float32, device=x.device)
    row_max = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        total = hl.zeros([tile_m], dtype=torch.float32)
        top = hl.full([tile_m], float("-inf"), dtype=torch.float32)
        for tile_n in hl.tile(n):
            v = x[tile_m, tile_n, 0] + x[tile_m, tile_n, 1]
            v = v + x[tile_m, tile_n, 2] + x[tile_m, tile_n, 3]
            total = total + torch.sum(v, dim=-1)
            top = torch.maximum(top, torch.amax(v, dim=-1))
        row_sum[tile_m] = total
        row_max[tile_m] = top
    return row_sum, row_max


def test_each_fold_loop_loads_the_packet_of_its_lane() -> None:
    """``merge_literal_offset_loads`` makes one load of the four elements, in
    place.  While the two loops held the same statements the second one read
    the packet that the first one had loaded, for its last lane."""
    with mock_cuda_unavailable(), cpu_render_target():
        bound = cpu_bind(_sum_and_maximum_of_neighbors, (torch.empty(64, 1024, 4),))
        code = bound.to_code(
            bound.config_spec.normalized_config(_STORED_BETWEEN_CONFIG)
        )
    loops = [
        ast.unparse(node)
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.For) and ast.unparse(node.target) == "vec_lane_1"
    ]
    assert [loop.count(" = cute.arch.load(x.iterator") for loop in loops] == [1, 1]


@pytest.mark.cuda
@skipIfNotCUDA()
def test_cuda_two_reductions_of_neighboring_elements_match_eager() -> None:
    """The maximum was that of the threads' last lanes."""
    x = torch.randint(-999, 999, (16, 1024, 4), device=DEVICE).to(torch.float32)
    row_sum, row_max = _sum_and_maximum_of_neighbors(x)
    assert torch.equal(row_sum, x.sum(-1).sum(-1))
    assert torch.equal(row_max, x.sum(-1).amax(-1))


# A statement that the collapse takes behind the lane loop runs once where
# it ran once a lane, behind every statement that stays: it is register
# work.  Four packets of two lanes a thread, a grouped maximum of the lane
# value into a carried maximum, the lane value stored behind the reduce; the
# reduce's third lane index, ``k``, is bound at the lane loop's level.
_LOADED_INDEX_ROW = """
c = cute.make_rmem_tensor(1, cutlass.Int32)
seen = []
a = cutlass.Float32(float('-inf'))
for tile_offset_1 in range(cutlass.Int32(0), cutlass.Int32(1024), cutlass.Int32(1024)):
    for lane_1 in range(4):
        lane_base_1 = tile_offset_1 + cutlass.Int32(cute.arch.thread_idx()[0]) * 8 + cutlass.Int32(lane_1) * 2
        _packet = cute.arch.load(x.iterator + cutlass.Int32(lane_base_1), ir.VectorType.get([2], cutlass.Uint16.mlir_type))
        _vals = []
        c[0] = cutlass.Int32(lane_1)
        seen.append(cutlass.Int32(lane_1))
        k = {index}
        for vec_lane_1 in cutlass.range_constexpr(2):
            a_copy = a
            v = cutlass.Float32(cutlass.Uint16(_packet[vec_lane_1]).bitcast(cutlass.Float16))
            strided_lane = cutlass.Int32(cute.arch.thread_idx()[0])
            strided_lane_in_group = strided_lane % 128
            strided_reduce_result = _cute_grouped_reduce_shared_two_stage(v, 'max', cutlass.Float32(float('-inf')), strided_lane, strided_lane_in_group, {operand}, pre=1, group_span=128, group_count=1)
            r0 = cutlass.Float32(strided_reduce_result)
            _vals.append(cutlass.Float16(v).bitcast(cutlass.Uint16))
            a_next = cute.math.max(cutlass.Float32(a_copy), cutlass.Float32(r0), propagate_nan=True)
        _cute_store_u16_vec(out.iterator + cutlass.Int32(lane_base_1), _vals)
(res.iterator + cutlass.Int32(0)).store(cutlass.Float32(a))
"""  # noqa: B950
_LOADED_INDEX_REDUCE = (
    "_cute_grouped_reduce_shared_two_stage(v, 'max', cutlass.Float32(float('-inf')), "
    "strided_lane, strided_lane_in_group, {operand}, pre=1, group_span=128, "
    "group_count=1)"
)
_FROM_NAMES = "cutlass.Int32(cute.arch.thread_idx()[0]) % 1"
# The statement that binds ``k``, and the reduce's third index.  Why each
# is its own case.  By what the statement calls: a ``.load()`` is no
# register computation (the input's too, a tensor that nothing stores to:
# the rule is by form), an atomic is an effect, which would run once where
# the list runs it once a lane, and so is a call that is not known.  By the
# element it reads: of a stored tensor, of a register cache, and of a table
# behind a module's attribute (no name the statement is held to, so only
# the rule on elements declines it, whatever name a statement left in the
# loop fills the table through).  By the names it reads, which are not its
# own: the cache read whole, and a list's length (1, 2, 3, 4 as written, 4
# once taken out).  By the two places that change a name without binding
# it (an element's base, a method's receiver): a cache or a list that the
# reduce's call takes whole, its operand, while a statement left in the
# loop fills it.
_INDEX_NOT_OF_NAMES: dict[str, tuple[str, str]] = {
    "a load of a stored tensor": (
        "cutlass.Int32((out.iterator + cutlass.Int32(0)).load())",
        "k",
    ),
    "a load of a tensor that nothing stores to": (
        "cutlass.Int32((x.iterator + cutlass.Int32(0)).load())",
        "k",
    ),
    "an atomic": (
        "cutlass.Int32(cute.arch.atomic_add(res.iterator + cutlass.Int32(1), cutlass.Int32(1)))",
        "k",
    ),
    "a call that is not known": ("cutlass.Int32(helper())", "k"),
    "an element of a stored tensor": ("cutlass.Int32(out[cutlass.Int32(0)])", "k"),
    "an element of a register cache": ("cutlass.Int32(c[0])", "k"),
    "an element behind a module's attribute": ("cutlass.Int32(math.table[0])", "k"),
    "a register cache read whole": ("cutlass.Int32(c)", "k"),
    "the length of a list": ("cutlass.Int32(len(seen))", "k"),
    "a register cache that the loop fills, as the reduce's operand": (_FROM_NAMES, "c"),
    "a list that the loop appends to, as the reduce's operand": (_FROM_NAMES, "seen"),
}


def _hoist_loaded_index_row(index: str, operand: str = "k") -> list[str]:
    body = ast.parse(_LOADED_INDEX_ROW.format(index=index, operand=operand)).body
    tensors = ("x", "out", "res")
    memory = MemoryFacts.of(
        body,
        frozenset(tensors),
        [frozenset(pair) for pair in itertools.combinations(tensors, 2)],
        frozenset({"out", "res"}),
        {"a_next": "a"},
    )
    site = _LOADED_INDEX_REDUCE.format(operand=operand)
    result = hoist_warp_reduce_from_vloop(
        body,
        rename_groups={"a_next": "a", "a": "a"},
        reduce_input_dtypes={"v": "cutlass.Float32"},
        own_block_sites={"lane_1": {fold_site_identity(site)}},
        memory=memory,
    )
    return ast.unparse(ast.Module(body=result, type_ignores=[])).splitlines()


def _line_of(lines: list[str], text: str) -> int:
    return next(i for i, line in enumerate(lines) if text in line)


@pytest.mark.parametrize("form", _INDEX_NOT_OF_NAMES)
def test_the_collapse_leaves_a_reduce_whose_index_is_loaded_or_has_an_effect(
    form: str,
) -> None:
    """The statement that binds the reduce's index stands in the lane loop,
    ahead of the lane's stores, and loads memory, has an effect or reads a
    name that is not its own; or the reduce takes a name that a statement
    left in the loop changes in place.  The collapse would run it once,
    behind the stores of every lane: another value of ``out[0]`` reaches
    the reduce, and the atomic runs once for four times.  So the reduce
    stays in its lane loop."""
    lines = _hoist_loaded_index_row(*_INDEX_NOT_OF_NAMES[form])
    reduce = lines[_line_of(lines, "strided_reduce_result = ")]
    assert len(reduce) - len(reduce.lstrip()) == 8, "\n".join(lines)
    assert _line_of(lines, "k = ") < _line_of(lines, "_cute_store_u16_vec(")


def test_the_collapse_takes_a_reduce_whose_index_is_computed_from_names() -> None:
    """The twin: the index is computed from the thread's position, as the
    emitters write it, and the reduce is taken behind the lane loop."""
    lines = _hoist_loaded_index_row(_FROM_NAMES)
    reduce = lines[_line_of(lines, "strided_reduce_result = ")]
    assert len(reduce) - len(reduce.lstrip()) == 4, "\n".join(lines)
    assert sum(line.lstrip().startswith("for vec_lane_1") for line in lines) == 2


_FOLDED_ROW_BESIDE = """
a = cutlass.Float32(float('-inf'))
for tile_offset_1 in range(cutlass.Int32(0), cutlass.Int32(1024), cutlass.Int32(1024)):
    for lane_1 in range(4):
        lane_base_1 = tile_offset_1 + cutlass.Int32(cute.arch.thread_idx()[0]) * 8 + cutlass.Int32(lane_1) * 2
        _packet = cute.arch.load(x.iterator + cutlass.Int32(lane_base_1), ir.VectorType.get([2], cutlass.Uint16.mlir_type))
        a_copy = a
        acc = cutlass.Float32(float('-inf'))
        for vec_lane_1 in cutlass.range_constexpr(2):
            v = cutlass.Float32(cutlass.Uint16(_packet[vec_lane_1]).bitcast(cutlass.Float16))
            acc = cute.arch.fmax(acc, v, nan=True)
            {beside}
        {index}
        strided_lane_in_group = strided_lane % 128
        strided_reduce_result = _cute_grouped_reduce_shared_two_stage(acc, 'max', cutlass.Float32(float('-inf')), strided_lane, strided_lane_in_group, {pre}, pre=1, group_span=128, group_count=1)
        r0 = cutlass.Float32(strided_reduce_result)
        a_next = cute.math.max(cutlass.Float32(a_copy), cutlass.Float32(r0), propagate_nan=True)
        {behind}
(res.iterator + cutlass.Int32(0)).store(cutlass.Float32(a))
"""  # noqa: B950


def _taken_out(
    index: str,
    behind: str,
    renames: dict[str, str],
    beside: str = "pass",
    pre: str = "0",
) -> bool:
    body = ast.parse(
        _FOLDED_ROW_BESIDE.format(index=index, behind=behind, beside=beside, pre=pre)
    ).body
    result = hoist_warp_reduce_from_vloop(
        body, rename_groups={"a_next": "a", "a": "a", **renames}
    )
    lines = ast.unparse(ast.Module(body=result, type_ignores=[])).splitlines()
    (reduce,) = (line for line in lines if "strided_reduce_result = " in line)
    return len(reduce) - len(reduce.lstrip()) == 4


# Why each is its own case: only the statement that copies a carry may read
# it ahead of its update (an index that reads the carry under another
# spelling would read the carry of the lane before as written, and the
# carry from ahead of the loop once it is taken out); a tuple target binds
# each of its names (the name bound beside the index is read by a statement
# that stays, which would run ahead of the binding); a fold binds the
# accumulator itself (the accumulator combined into another name in its
# V-loop is a read of the lanes before as well); the lane variable compares
# under the final rename like every other name.
_MORE_CROSSED: dict[str, tuple[str, ...] | tuple[object, ...]] = {
    "the lane variable under the final rename": (
        f"strided_lane = {_THREAD}",
        "pass",
        {"lane_1": "lane_x"},
        "pass",
        "lane_1",
    ),
    "the accumulator combined into another name in its V-loop": (
        f"strided_lane = {_THREAD}",
        "pass",
        {},
        (
            "t = cute.arch.fmax(acc, v, nan=True)\n"
            "            (out.iterator + lane_base_1 + vec_lane_1).store(t)"
        ),
    ),
    "the carry read by an index under another spelling": (
        f"strided_lane = {_THREAD} + cutlass.Int32(alias)",
        "pass",
        {"alias": "a"},
    ),
    "a name bound beside the index is read in the loop": (
        f"strided_lane, spare = ({_THREAD}, cutlass.Int32(0))",
        "(out.iterator + cutlass.Int32(lane_base_1 + spare)).store(cutlass.Float32(0))",
        {},
    ),
}


@pytest.mark.parametrize("form", _MORE_CROSSED)
def test_the_collapse_leaves_a_lane_loop_for_each_condition_of_its_rule(
    form: str,
) -> None:
    assert not _taken_out(*_MORE_CROSSED[form])  # type: ignore[arg-type]
    assert _taken_out(f"strided_lane = {_THREAD}", "pass", {})


# The loop of its own is built from the V-loop's body, and the loop's header
# is written again for every loop the form holds.
_ELSE_ROW = """
_v0 = cute.arch.load(x.iterator + lane_base_1, ir.VectorType.get([4], cutlass.Float32.mlir_type))
for vec_lane_1 in cutlass.range_constexpr(4):
    v = cutlass.Float32(_v0[vec_lane_1])
    s = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=4))
    (out.iterator + lane_base_1 + vec_lane_1).store({stored})
{orelse}
"""
_ELSE = "else:\n    (out.iterator + lane_base_1 + 4).store(cutlass.Float32(1.0))"


def _hoist_else_row(stored: str, orelse: str) -> str | None:
    """The pass's output for ``_ELSE_ROW``; None where it is the list."""
    text = _ELSE_ROW.format(stored=stored, orelse=orelse)
    body = ast.parse(text).body
    tensors = frozenset({"x", "out"})
    memory = MemoryFacts.of(body, tensors, [tensors], frozenset({"out"}))
    hoisted = hoist_warp_reduce_from_vloop(body, memory=memory)
    code = ast.unparse(ast.Module(body=hoisted, type_ignores=[]))
    return None if code == ast.unparse(ast.parse(text)) else code


def test_a_v_loop_with_an_else_clause_gets_no_loop_of_its_own() -> None:
    """The hoisted form is built from the V-loop's body, so the loop's
    ``else`` clause would be gone with its store.  No emitter writes one:
    the loop keeps its reduces, as it does without a loop of its own (kept
    where its store reads no reduce, refused where it does).  The twin
    without the clause takes the loop of its own.  The form asks that of
    the loop itself, whatever the kernel's facts were read off."""
    assert _hoist_else_row("v", _ELSE) is None
    with pytest.raises(exc.BackendUnsupported, match=_KEPT_LOOP):
        _hoist_else_row("v - s", _ELSE)
    twin = _hoist_else_row("v - s", "")
    assert twin is not None and twin.count("for vec_lane_1") == 2
    handed = MemoryFacts(
        frozenset({"x", "out"}),
        [frozenset({"x", "out"})],
        frozenset({"_v0"}),
        frozenset({"out"}),
    )
    for orelse, loops in ((_ELSE, 1), ("", 2)):
        body = ast.parse(_ELSE_ROW.format(stored="v", orelse=orelse)).body
        hoisted = hoist_warp_reduce_from_vloop(body, memory=handed)
        code = ast.unparse(ast.Module(body=hoisted, type_ignores=[]))
        assert code.count("for vec_lane_1") == loops


_HEADER_ROW = """
_v0 = cute.arch.load(x.iterator + lane_base_1, ir.VectorType.get([4], cutlass.Float32.mlir_type))
n = 4
for vec_lane_1 in cutlass.range_constexpr({header}):
{statements}
"""
_H_LANE = "    v = cutlass.Float32(_v0[vec_lane_1])"
_H_SUM = "    s = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=4))"
_H_STORE = "    (out.iterator + lane_base_1 + vec_lane_1).store(v - s)"


def _hoist_header_row(
    header: str, *statements: str, renames: dict[str, str] | None = None
) -> str:
    text = _HEADER_ROW.format(header=header, statements="\n".join(statements))
    body = ast.parse(text).body
    tensors = frozenset({"x", "out"})
    memory = MemoryFacts.of(body, tensors, [tensors], frozenset({"out"}), renames)
    hoisted = hoist_warp_reduce_from_vloop(body, rename_groups=renames, memory=memory)
    return ast.unparse(ast.Module(body=hoisted, type_ignores=[]))


@pytest.mark.parametrize(
    ("statements", "renames"),
    [
        # bound for all lanes ahead of the reduce: hoisted, it runs ahead of
        # the folds' loops, which would walk two lanes for four
        (("    n = 2", _H_LANE, _H_SUM, _H_STORE), None),
        # bound behind the reduce: the loop of its own would walk two lanes
        ((_H_LANE, _H_SUM, "    n = 2", _H_STORE), None),
        # bound under a name that the final rename spells as the iterator's
        (("    n_next = 2", _H_LANE, _H_SUM, _H_STORE), {"n_next": "n"}),
    ],
)
def test_a_v_loop_whose_iterator_reads_a_name_the_body_binds_keeps_its_reduces(
    statements: tuple[str, ...], renames: dict[str, str] | None
) -> None:
    """In place a loop's iterator is evaluated once, ahead of every
    statement of the body.  The hoisted form writes it again for each loop
    it forms, behind the statements for all lanes and behind the folds: an
    iterator that reads a name the body binds would walk other lanes.  The
    emitters write ``cutlass.range_constexpr(<int>)``; an iterator that
    reads a name nothing in the body binds is the same wherever it stands,
    and so is one beside a binding of a name of its own (the third list
    without its rename)."""
    with pytest.raises(exc.BackendUnsupported, match=_KEPT_LOOP):
        _hoist_header_row("0, n", *statements, renames=renames)
    for header in ("4", "0, 4", "0, n"):
        code = _hoist_header_row(header, _H_LANE, _H_SUM, _H_STORE)
        assert code.count("for vec_lane_1") == 2
    if renames:
        code = _hoist_header_row("0, n", *statements)
        assert code.count("for vec_lane_1") == 2


def test_a_v_loop_whose_iterator_is_not_of_the_emitters_forms_keeps_its_reduces() -> (
    None
):
    """The names an iterator reads are told by their contexts, which stand
    where the grammar puts them in the emitters' forms: an iterator that
    holds anything else (here a name with a Store context, which a reader
    of Load contexts would not see) gets no loop of its own, whatever the
    kernel's facts were read off."""
    statements = ("    n = 2", _H_LANE, _H_SUM, _H_STORE)
    text = _HEADER_ROW.format(header="0, n", statements="\n".join(statements))
    body = ast.parse(text).body
    loop = body[-1]
    assert isinstance(loop, ast.For) and isinstance(loop.iter, ast.Call)
    bound = loop.iter.args[1]
    assert isinstance(bound, ast.Name)
    bound.ctx = ast.Store()
    handed = MemoryFacts(
        frozenset({"x", "out"}),
        [frozenset({"x", "out"})],
        frozenset({"_v0"}),
        frozenset({"out"}),
    )
    with pytest.raises(exc.BackendUnsupported, match=_KEPT_LOOP):
        hoist_warp_reduce_from_vloop(body, memory=handed)


_SECOND_NAME = "reduction left in a vector lane loop: the final rename gives a lane"


def test_a_loop_whose_reader_has_a_lane_values_final_name_is_not_left_with_a_partial() -> (
    None
):
    """``result = s + peek`` with ``peek`` renamed to the lane value: hoisted
    as written, ``peek`` is read once behind the loop, which the emitted
    text does per lane.  Left in its loop, the sum would be one lane's and
    nothing asks who reads it under that name, so the config is refused.
    Without the rename the loop hoists."""
    src = """
    for vec_lane_1 in cutlass.range_constexpr(4):
        v = cutlass.Float32(_v0[vec_lane_1])
        s = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=4))
        result = s + peek
    observed = result
    """
    with pytest.raises(exc.BackendUnsupported, match=_SECOND_NAME):
        _hoist(src, {"peek": "v"})
    assert "_helion_vfold_acc" in _hoist(src, {"peek": "peek"})


# The hoist reads names as written.  A final rename that gives a reduce's
# lane index and the lane's loaded value one name is no rename the emitters
# make; the config is refused.
_MERGED_ROW = f"""
a = cutlass.Float32(0)
for tile_offset_1 in range(cutlass.Int32(0), cutlass.Int32(256), cutlass.Int32(256)):
    for lane_1 in range(2):
        lane_base_1 = tile_offset_1 + (cutlass.Int32(lane_1) * 32 + {_THREAD}) * 4
        _pk0 = cute.arch.load(x.iterator + cutlass.Int32(lane_base_1), ir.VectorType.get([4], cutlass.Uint32.mlir_type))
        for vec_lane_1 in cutlass.range_constexpr(4):
            a_copy = a
            unread = cutlass.Float32(0)
            load = cutlass.Uint32(_pk0[vec_lane_1]).bitcast(cutlass.Float32)
            v_0 = cutlass.Float32(load)
            strided_lane = {_THREAD}
            strided_lane_in_group = strided_lane % 32
            strided_lane_mod_pre = strided_lane_in_group % 1
            strided_reduce_result = _cute_grouped_reduce_shared_two_stage(v_0, 'sum', cutlass.Float32(0), strided_lane, strided_lane_in_group, strided_lane_mod_pre, pre=1, group_span=32, group_count=1)
            s_0 = cutlass.Float32(strided_reduce_result)
            a_next = a_copy + s_0
(res.iterator + cutlass.Int32(0)).store(cutlass.Float32(a))
"""  # noqa: B950
_MERGED_REDUCE = (
    "_cute_grouped_reduce_shared_two_stage(v_0, 'sum', cutlass.Float32(0), strided_lane, "
    "strided_lane_in_group, strided_lane_mod_pre, pre=1, group_span=32, group_count=1)"
)


_M_COPY = "            a_copy = a\n"
_M_UNREAD = "            unread = cutlass.Float32(0)\n"
_M_LANE = "            v_0 = cutlass.Float32(load)\n"
assert all(_MERGED_ROW.count(line) == 1 for line in (_M_COPY, _M_UNREAD, _M_LANE))


def _emitted_merged_row(
    renames: dict[str, str], row: str = _MERGED_ROW, load_targets: str = ""
) -> list[str]:
    """The pass's output for ``row`` as the final rename spells it, with
    the targets named ``load_targets`` given a Load context."""
    body = ast.parse(row).body
    for node in ast.walk(ast.Module(body=body, type_ignores=[])):
        for target in binding_targets(node):
            if isinstance(target, ast.Name) and target.id == load_targets:
                target.ctx = ast.Load()
    tensors = ("x", "res")
    pairs = [frozenset(pair) for pair in itertools.combinations(tensors, 2)]
    result = hoist_warp_reduce_from_vloop(
        body,
        rename_groups=dict(renames),
        reduce_input_dtypes={"v_0": "cutlass.Float32"},
        own_block_sites={"lane_1": {fold_site_identity(_MERGED_REDUCE)}},
        memory=MemoryFacts.of(
            body, frozenset(tensors), pairs, frozenset({"res"}), dict(renames)
        ),
    )
    tree = ast.Module(body=result, type_ignores=[])
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in renames:
            node.id = renames[node.id]
    return [line.strip() for line in ast.unparse(tree).splitlines()]


def _index_binding_ahead_of_the_reduce(lines: list[str], index: str) -> str:
    reduce = next(
        i for i, line in enumerate(lines) if line.startswith("strided_reduce_result = ")
    )
    assert f", {index}, strided_lane_in_group," in lines[reduce]
    return [line for line in lines[:reduce] if line.startswith(f"{index} = ")][-1]


def _refused_merged_row(
    renames: dict[str, str], row: str = _MERGED_ROW, load_targets: str = ""
) -> bool:
    """Whether the pass refuses ``row`` for a lane value's second name; a
    row it takes has its reduce's fold."""
    try:
        lines = _emitted_merged_row(renames, row, load_targets)
    except exc.BackendUnsupported as refusal:
        assert _SECOND_NAME in str(refusal)
        return True
    assert any(line.startswith("_helion_vfold_acc") for line in lines)
    return False


def test_a_final_rename_that_gives_a_lane_value_a_second_name_is_refused() -> None:
    """As written the reduce of every lane is called with the thread's index
    (bound behind the lane value in the vector lane loop).  Hoisted, the
    index's statement would stand ahead of the fold loop, whose ``load = ``
    binds the same final name again, and the reduce would be called with
    the last lane's loaded value.  Left in the loop, the reduce would run
    once per lane.  So the config is refused wherever a lane value has a
    second name in a loop whose reduces would hoist and the hoist's order
    of its bindings and readers could differ from the loop's; the twin
    without the extra group is hoisted and collapsed."""
    merged = {"a_next": "a", "a": "a", "strided_lane": "load", "load": "load"}
    assert _refused_merged_row(merged)
    # a reduce's result is moved like a statement for all lanes
    assert _refused_merged_row({"a_next": "a", "strided_reduce_result": "load"})
    # A statement for all lanes that binds the lane value's final name: ahead
    # of the lane value, with every reader behind that and under the lane
    # value's name, the order is the loop's in both forms ...
    unread = {"a_next": "a", "unread": "v_0"}
    assert not _refused_merged_row(unread)
    # ... behind the lane value it is what the reduce reads as emitted, and
    # hoisted it would run ahead of the fold loop, which reads the loads
    # (the names by their places: a target may carry no Store context) ...
    behind = _MERGED_ROW.replace(_M_UNREAD, "").replace(_M_LANE, _M_LANE + _M_UNREAD)
    for load_targets in ("", "v_0", "unread"):
        assert _refused_merged_row(unread, behind, load_targets)
    # ... and so does a reader of the variable ahead of the lane value (it
    # holds the lane before) and one that spells the moved name behind it
    # (the hoist would take it for the same in every lane).
    early = _MERGED_ROW.replace(_M_COPY, "            early = peek\n" + _M_COPY)
    assert _refused_merged_row({**unread, "peek": "v_0"}, early)
    late = _MERGED_ROW.replace(
        _M_LANE, _M_LANE + "            late = cutlass.Float32(unread)\n"
    )
    assert _refused_merged_row(unread, late)
    # A reader under a name that no statement of the loop binds is one too:
    # as emitted it holds the lane's load, and hoisted it would stand ahead
    # of the fold loop with what the statement for all lanes left
    # (whether or not a statement for all lanes binds the variable, and
    # under the lane value's own name as well: the second name is the
    # reader's then).
    third = _MERGED_ROW.replace(
        _M_LANE,
        "            late = cutlass.Float32(peek)\n"
        "            v_0 = cutlass.Float32(load + late)\n",
    )
    peek = {"a_next": "a", "peek": "load"}
    assert _refused_merged_row({**peek, "unread": "load"}, third)
    assert _refused_merged_row(peek, third)
    bound_twice = third.replace(_M_UNREAD, "            load = cutlass.Float32(0)\n")
    assert _refused_merged_row(peek, bound_twice)
    # So is a reader under the name of an earlier per-lane binding than the
    # one that reaches it (the load's bits, where the emitted text reads the
    # cast).
    stale = _MERGED_ROW.replace(
        _M_LANE, _M_LANE + "            late = cutlass.Float32(load)\n"
    )
    assert _refused_merged_row({**unread, "load": "v_0"}, stale)
    # One name bound for all lanes and per lane is no merged name: the hoist
    # reads it as written, as it does without a rename of the lane's names.
    once = _MERGED_ROW.replace(
        _M_UNREAD,
        "            v_0 = cutlass.Float32(0)\n"
        "            early = v_0 + cutlass.Float32(1)\n",
    )
    assert not _refused_merged_row({"a_next": "a"}, once)
    twin = _emitted_merged_row({"a_next": "a", "a": "a"})
    assert "thread_idx" in _index_binding_ahead_of_the_reduce(twin, "strided_lane")
    lane_loop = next(i for i, line in enumerate(twin) if line.startswith("for lane_1"))
    reduce = next(
        i for i, line in enumerate(twin) if line.startswith("strided_reduce_result = ")
    )
    assert reduce > lane_loop
    assert not any("cute.arch.load(" in line for line in twin[reduce:])
