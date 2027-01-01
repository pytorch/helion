"""GPU-free coverage for the lane-invariant tail of a split lane loop.

``split_lane_loop_reductions`` (``tile_strategy.py``) lowers a lane loop
holding a ``_helion_lane_reduce`` marker into an accumulate pass, the
cross-thread combine, the lane-invariant tail once, and a consume pass for the
lane-varying side effects.  The tail used to be emitted between the passes
whatever the body's order, so ``out[tile_m, :] = row; out[tile_m, 0] = 0.0``
zeroed the element before the consume pass overwrote it.  A tail statement
that must stay after a consume-pass statement, by the lane-loop
distribution's ordering (registers, tensors, unknown effects, non-relaxed
atomics), now follows the consume pass together with the statements ordered
after it; one that must also stay before another consume-pass statement is
rejected; the rest keep their place between the passes.

A row that is stored, reduced and read back puts the barrier of its
read-back between two per-lane statements.  The stores such a statement
follows run in the accumulate pass when they read no reduction of the loop
and nothing they are moved ahead of can see them; the lane-invariant
producers of that pass then run once ahead of it, and the barrier stands
between the passes where every thread of the block reaches it.
"""

from __future__ import annotations

import ast
import functools
import textwrap
from typing import TYPE_CHECKING
from typing import Any

import pytest
import torch

import helion
from helion import exc
from helion._compiler.cute.lane_loops.markers import HELION_BARRIER_ROUND_ATTR
from helion._compiler.cute.lane_loops.markers import HELION_LANE_CARRY_ATTR
from helion._compiler.cute.lane_loops.markers import _create_lane_loop
from helion._compiler.cute.lane_loops.markers import _lane_reduce_marker_expr
from helion._compiler.cute.lane_loops.markers import _Round
from helion._compiler.cute.lane_loops.split import _lane_invariant_tail_after_consume
from helion._compiler.cute.lane_loops.split import _lane_invariant_tail_order
from helion._compiler.cute.lane_loops.split import _stores_for_accumulate_pass
from helion._compiler.cute.lane_loops.split import split_lane_loop_reductions
from helion._compiler.cute.lane_loops.statements import is_barrier
from helion._testing import DEVICE
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import mock_cuda_unavailable
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


# --- the placement rules, on generated-code-shaped statements ---------------

_ROW_LOAD = (
    "row = (x.iterator + i * x.layout.stride[0] + lane * x.layout.stride[1]).load()"
)
_ROW_STORE = (
    "(out.iterator + i * out.layout.stride[0] + lane * out.layout.stride[1]).store(row)"
)
_ROW_STORE_AGAIN = "(out.iterator + i * out.layout.stride[0] + lane * out.layout.stride[1]).store(row * 2)"
_ZERO = "(out.iterator + i * out.layout.stride[0]).store(cutlass.Float32(0.0))"
_OTHER_STORE = "(out2.iterator + i * out2.layout.stride[0] + lane * out2.layout.stride[1]).store(row)"
_FLAG_STORE = (
    "(flags.iterator + i * flags.layout.stride[0]).store(cutlass.Float32(1.0))"
)
_FIRST_LOAD = "first = (out.iterator + i * out.layout.stride[0]).load()"
_TWICE = "twice = first * 2"
_TWICE_STORE = "(flags.iterator + i * flags.layout.stride[0]).store(twice)"
_SCALED_STORE = (
    "(out2.iterator + i * out2.layout.stride[0] + lane * out2.layout.stride[1])"
    ".store(row * first)"
)
_MYSTERY = "_helion_mystery(out.iterator + lane, row)"
_PACKED_MARKER_LOAD = (
    "load = _helion_persistent_branch_vec_load(1, 8, 'cutlass.BFloat16', '', "
    "packed.iterator + lane * packed.layout.stride[0], None)"
)
_CONVERT = "v = cutlass.Float32(load)"
_STATE_MARKER_STORE = (
    "_helion_persistent_branch_vec_store(1, 8, 'cutlass.BFloat16', "
    "next_state.iterator + lane * next_state.layout.stride[0], v, None)"
)
_OUT_MARKER_STORE = (
    "_helion_persistent_branch_vec_store(1, 8, 'cutlass.BFloat16', "
    "out.iterator + lane * out.layout.stride[0], v, None)"
)
_X_ZERO = "(x.iterator + i * x.layout.stride[0]).store(cutlass.Float32(0.0))"
_GEOMETRY_LANE = (
    "reduce_lane = cutlass.Int32(cute.arch.thread_idx()[0]) "
    "+ cutlass.Int32(cute.arch.thread_idx()[1]) * cutlass.Int32(cute.arch.block_dim()[0])"
)
_MYSTERY_VALUE = "v = _helion_mystery(out.iterator + i, 3)"
_TWICE_MYSTERY = "w = v * 2"
_TWICE_MYSTERY_STORE = "(flags.iterator + i * flags.layout.stride[0]).store(w)"
_UNRELATED_REGISTER = "k = i * 2"
_UNRELATED_STORE = "(flags.iterator + i * flags.layout.stride[0]).store(k)"
_INLINE_ASM = (
    "packed_code = _cute_inline_asm_elementwise((reduced,), "
    "asm='{ .reg .b16 code_pair; "
    "cvt.rp.satfinite.ue8m0x2.f32 code_pair, $1, $1; "
    "cvt.u32.u16 $0, code_pair; }', "
    "constraints='=r,f', dtype=cutlass.Int32, is_pure=True)"
)
_INLINE_ASM_STORE = (
    "(out2.iterator + i * out2.layout.stride[0] + lane * out2.layout.stride[1])"
    ".store(row * cutlass.Float32(packed_code))"
)


def _order(
    *lines: str,
    invariant: set[int],
    accumulated: set[int],
    consumed: set[int],
) -> set[int]:
    statements = ast.parse(textwrap.dedent("\n".join(lines))).body
    return _lane_invariant_tail_after_consume(
        list(statements),
        invariant=invariant,
        accumulated=accumulated,
        consumed=consumed,
        rename_groups={},
    )


def test_a_store_after_a_per_lane_store_of_its_tensor_follows_the_pass() -> None:
    after = _order(
        _ROW_LOAD, _ROW_STORE, _ZERO, invariant={2}, accumulated={0}, consumed={0, 1}
    )
    assert after == {2}


def test_a_store_before_a_per_lane_store_of_its_tensor_stays_between_the_passes() -> (
    None
):
    after = _order(
        _ROW_LOAD, _ZERO, _ROW_STORE, invariant={1}, accumulated={0}, consumed={0, 2}
    )
    assert after == set()


def test_a_store_into_another_tensor_stays_between_the_passes() -> None:
    after = _order(
        _ROW_LOAD,
        _ROW_STORE,
        _FLAG_STORE,
        _OTHER_STORE,
        invariant={2},
        accumulated={0},
        consumed={0, 1, 3},
    )
    assert after == set()


def test_a_store_between_two_per_lane_stores_of_its_tensor_is_rejected() -> None:
    with pytest.raises(exc.BackendUnsupported, match="between per-lane statements"):
        _order(
            _ROW_LOAD,
            _ROW_STORE,
            _ZERO,
            _ROW_STORE_AGAIN,
            invariant={2},
            accumulated={0},
            consumed={0, 1, 3},
        )


def test_the_statements_ordered_after_a_moved_load_move_with_it() -> None:
    # The load of ``out`` follows the per-lane stores; the register statement
    # and the store that read its result cannot stay ahead of it.
    after = _order(
        _ROW_LOAD,
        _ROW_STORE,
        _FIRST_LOAD,
        _TWICE,
        _TWICE_STORE,
        invariant={2, 3, 4},
        accumulated={0},
        consumed={0, 1},
    )
    assert after == {2, 3, 4}


def test_a_moved_load_the_pass_reads_is_rejected() -> None:
    with pytest.raises(exc.BackendUnsupported, match="between per-lane statements"):
        _order(
            _ROW_LOAD,
            _ROW_STORE,
            _FIRST_LOAD,
            _SCALED_STORE,
            invariant={2},
            accumulated={0},
            consumed={0, 1, 3},
        )


def test_a_store_ordered_before_an_accumulated_load_of_its_tensor_is_rejected() -> None:
    with pytest.raises(exc.BackendUnsupported, match="before the accumulate pass"):
        _order(_X_ZERO, _ROW_LOAD, invariant={0}, accumulated={1}, consumed={1})


def test_unknown_effects_in_the_pass_order_the_tail() -> None:
    # A call the ordering cannot see through keeps every memory access on its
    # side: the flag store follows one such call, and is rejected between two.
    after = _order(
        _ROW_LOAD,
        _MYSTERY,
        _FLAG_STORE,
        invariant={2},
        accumulated={0},
        consumed={0, 1},
    )
    assert after == {2}
    with pytest.raises(exc.BackendUnsupported, match="between per-lane statements"):
        _order(
            _ROW_LOAD,
            _MYSTERY,
            _FLAG_STORE,
            _MYSTERY,
            invariant={2},
            accumulated={0},
            consumed={0, 1, 3},
        )


def test_register_use_of_an_unknown_calls_result_moves_with_it() -> None:
    # The call touches ``out`` and follows the consume pass; the register
    # statement reading the value it binds, and the store reading that, go
    # with it instead of being emitted ahead of the definition they read.
    after = _order(
        _ROW_LOAD,
        _ROW_STORE,
        _MYSTERY_VALUE,
        _TWICE_MYSTERY,
        _TWICE_MYSTERY_STORE,
        invariant={2, 3, 4},
        accumulated={0},
        consumed={0, 1},
    )
    assert after == {2, 3, 4}
    # A register statement sharing no local name with the call keeps its
    # place between the passes.
    after = _order(
        _ROW_LOAD,
        _ROW_STORE,
        _MYSTERY_VALUE,
        _UNRELATED_REGISTER,
        _UNRELATED_STORE,
        invariant={2, 3, 4},
        accumulated={0},
        consumed={0, 1},
    )
    assert after == {2, 4}


def test_thread_geometry_reads_are_ordered_like_registers() -> None:
    # The persistent two-stage reduce derives its lane from ``thread_idx`` and
    # ``block_dim``; reading the launch geometry has no effect, so the
    # statement neither follows the loads before it nor precedes the store.
    after = _order(
        _ROW_LOAD,
        _ROW_STORE,
        _GEOMETRY_LANE,
        _OTHER_STORE,
        invariant={2},
        accumulated={0},
        consumed={0, 1, 3},
    )
    assert after == set()


def test_pure_scalar_inline_asm_can_run_between_the_lane_passes() -> None:
    after = _order(
        _ROW_LOAD,
        _ROW_STORE,
        _INLINE_ASM,
        _INLINE_ASM_STORE,
        invariant={2},
        accumulated={0},
        consumed={0, 1, 3},
    )
    assert after == set()


@pytest.mark.parametrize("purity", ["False", "runtime_purity", "1", "missing"])
def test_inline_asm_without_proven_purity_keeps_memory_order(purity: str) -> None:
    statement = (
        _INLINE_ASM.replace(", is_pure=True", "")
        if purity == "missing"
        else _INLINE_ASM.replace("is_pure=True", f"is_pure={purity}")
    )
    with pytest.raises(exc.BackendUnsupported, match="between per-lane statements"):
        _order(
            _ROW_LOAD,
            _ROW_STORE,
            statement,
            _INLINE_ASM_STORE,
            invariant={2},
            accumulated={0},
            consumed={0, 1, 3},
        )


@pytest.mark.parametrize(
    "replacement",
    [
        "ld.global.u32 $0, [$1];",
        "mov.u32 $0, %clock;",
        "bar.sync 0; mov.u32 $0, $1;",
    ],
)
def test_declared_pure_memory_and_synchronization_asm_remain_opaque(
    replacement: str,
) -> None:
    start = _INLINE_ASM.index("asm='") + len("asm='")
    end = _INLINE_ASM.index("', constraints=")
    statement = _INLINE_ASM[:start] + replacement + _INLINE_ASM[end:]
    with pytest.raises(exc.BackendUnsupported, match="between per-lane statements"):
        _order(
            _ROW_LOAD,
            _ROW_STORE,
            statement,
            _INLINE_ASM_STORE,
            invariant={2},
            accumulated={0},
            consumed={0, 1, 3},
        )


@pytest.mark.parametrize(
    "argument",
    [
        "row",
        "unknown_call(reduced)",
        "(out.iterator + i * out.layout.stride[0]).load()",
    ],
)
def test_pure_inline_asm_preserves_argument_dependencies(argument: str) -> None:
    statement = _INLINE_ASM.replace("(reduced,)", f"({argument},)")
    with pytest.raises(exc.BackendUnsupported, match="between per-lane statements"):
        _order(
            _ROW_LOAD,
            _ROW_STORE,
            statement,
            _INLINE_ASM_STORE,
            invariant={2},
            accumulated={0},
            consumed={0, 1, 3},
        )


def test_persistent_vector_markers_are_loads_and_stores_of_their_tensors() -> None:
    # The persistent-reduction markers expand into a vector load and a vector
    # store after the split: a store into ``out`` between a load of ``packed``
    # and a store into ``next_state`` keeps its place, and one after a marker
    # store into ``out`` follows the pass.
    after = _order(
        _PACKED_MARKER_LOAD,
        _CONVERT,
        _ZERO,
        _STATE_MARKER_STORE,
        invariant={2},
        accumulated={0, 1},
        consumed={0, 1, 3},
    )
    assert after == set()
    after = _order(
        _PACKED_MARKER_LOAD,
        _CONVERT,
        _OUT_MARKER_STORE,
        _ZERO,
        invariant={3},
        accumulated={0, 1},
        consumed={0, 1, 2},
    )
    assert after == {3}


# --- the stores the accumulate pass issues -----------------------------------
#
# A lane-invariant statement between two statements of the consume pass has
# no position (above).  The per-lane stores it follows leave the consume pass
# for the accumulate pass when they read no reduction of the loop and nothing
# they are moved ahead of can see them (``_stores_for_accumulate_pass``).
# Each case is one lane body: the consume-pass statements the invariant
# statement follows, the statements the accumulate pass runs, the reductions.

_TWICE_ROW = "twice = row * 2"
_STORE_TWICE = (
    "(out.iterator + i * out.layout.stride[0] + lane * out.layout.stride[1])"
    ".store(twice)"
)
_REDUCE = "total = _helion_lane_reduce(twice, 'sum', 0.0)"
_MEAN = "mean = total / 8"
_BARRIER = "cute.arch.sync_threads()"
_READ_BACK = (
    "stored = (out.iterator + i * out.layout.stride[0] "
    "+ lane * out.layout.stride[1]).load()"
)
_CENTER = "centered = stored - mean"
_CENTER_STORE = (
    "(out2.iterator + i * out2.layout.stride[0] + lane * out2.layout.stride[1])"
    ".store(centered)"
)
# What follows the row's store in a body that reads the row back: the
# reduction, the barrier of the read-back, the read-back and its consumer.
_READ_BACK_TAIL = (_REDUCE, _MEAN, _BARRIER, _READ_BACK, _CENTER, _CENTER_STORE)
_PIVOT = "pivot = (x.iterator + i * x.layout.stride[0]).load()"
_SHIFT = "shifted = twice - pivot"
_REDUCE_SHIFTED = "total = _helion_lane_reduce(shifted, 'sum', 0.0)"
# The pairs of tensors proven disjoint: an output the kernel allocates is
# apart from every other tensor; ``y`` is an argument nothing is known about.
_APART = frozenset(
    frozenset(pair)
    for pair in (
        ("x", "out"),
        ("x", "out2"),
        ("out", "out2"),
        ("hist", "x"),
        ("hist", "out"),
        ("hist", "out2"),
        ("scratch", "x"),
        ("scratch", "out"),
        ("scratch", "out2"),
    )
)


def _issued(
    *lines: str,
    followed: set[int],
    accumulate: set[int],
    markers: set[int],
) -> tuple[set[int], set[int]] | None:
    """The stores of ``followed`` the accumulate pass issues and the
    producers that go with them, or None."""
    statements = ast.parse(textwrap.dedent("\n".join(lines))).body
    return _stores_for_accumulate_pass(
        list(statements),
        followed,
        accumulate=accumulate,
        marker_indices=markers,
        rename_groups={},
        proven_disjoint_tensor_pairs=_APART,
    )


def test_a_store_that_reads_no_reduction_is_issued_by_the_accumulate_pass() -> None:
    # The load of the stored row behind the barrier touches the stored tensor
    # too, but it follows the store in the body and runs behind the pass.
    assert _issued(
        _ROW_LOAD,
        _TWICE_ROW,
        _STORE_TWICE,
        *_READ_BACK_TAIL,
        followed={0, 2},
        accumulate={0, 1},
        markers={3},
    ) == ({2}, {0, 1})


def test_a_store_that_reads_the_reduction_stays_in_the_consume_pass() -> None:
    assert (
        _issued(
            _ROW_LOAD,
            _TWICE_ROW,
            _REDUCE,
            _MEAN,
            "(out.iterator + i * out.layout.stride[0] "
            "+ lane * out.layout.stride[1]).store(twice - mean)",
            *_READ_BACK_TAIL[2:],
            followed={0, 4},
            accumulate={0, 1},
            markers={2},
        )
        is None
    )


def test_a_store_into_the_tensor_its_producers_load_stays() -> None:
    # The accumulate pass would store lane 0's element ahead of lane 1's load
    # of the tensor, and the consume pass's rerun of the load would read what
    # was stored.
    assert (
        _issued(
            _ROW_LOAD,
            "old = (out.iterator + i * out.layout.stride[0] "
            "+ lane * out.layout.stride[1]).load()",
            "twice = row * 2 + old",
            _STORE_TWICE,
            *_READ_BACK_TAIL,
            followed={0, 1, 3},
            accumulate={0, 1, 2},
            markers={4},
        )
        is None
    )


def test_a_statement_ahead_of_the_store_that_touches_its_tensor_keeps_it() -> None:
    # The zeroing store runs between the passes; the row's store issued by the
    # accumulate pass would precede it.
    assert (
        _issued(
            _ROW_LOAD,
            _TWICE_ROW,
            _ZERO,
            _STORE_TWICE,
            *_READ_BACK_TAIL,
            followed={0, 3},
            accumulate={0, 1},
            markers={4},
        )
        is None
    )


def test_a_load_of_the_stored_tensor_in_the_accumulate_pass_keeps_the_store() -> None:
    # The reduction reads an element of the stored row: the pass would load
    # it between the stores of two lanes.
    assert (
        _issued(
            _ROW_LOAD,
            _TWICE_ROW,
            _STORE_TWICE,
            "pivot = (out.iterator + i * out.layout.stride[0]).load()",
            _SHIFT,
            _REDUCE_SHIFTED,
            *_READ_BACK_TAIL[1:],
            followed={0, 2},
            accumulate={0, 1, 3, 4},
            markers={5},
        )
        is None
    )


def test_a_load_of_another_tensor_in_the_accumulate_pass_lets_the_store_move() -> None:
    assert _issued(
        _ROW_LOAD,
        _TWICE_ROW,
        _STORE_TWICE,
        _PIVOT,
        _SHIFT,
        _REDUCE_SHIFTED,
        *_READ_BACK_TAIL[1:],
        followed={0, 2},
        accumulate={0, 1, 3, 4},
        markers={5},
    ) == ({2}, {0, 1})


@pytest.mark.parametrize(
    ("lines", "followed", "accumulate", "marker"),
    [
        # In the accumulate pass, behind the store.
        (
            (_ROW_LOAD, "seen = _helion_mystery(row)", _TWICE_ROW, _STORE_TWICE),
            {0, 3},
            {0, 1, 2},
            4,
        ),
        # Ahead of the store, staying behind the pass.
        (
            ("_helion_mystery(i)", _ROW_LOAD, _TWICE_ROW, _STORE_TWICE),
            {1, 3},
            {1, 2},
            4,
        ),
    ],
    ids=["in_the_pass", "ahead_of_the_store"],
)
def test_a_call_of_unknown_effects_keeps_the_store(
    lines: tuple[str, ...], followed: set[int], accumulate: set[int], marker: int
) -> None:
    assert (
        _issued(
            *lines,
            *_READ_BACK_TAIL,
            followed=followed,
            accumulate=accumulate,
            markers={marker},
        )
        is None
    )


def test_a_non_relaxed_atomic_ahead_of_the_store_keeps_it() -> None:
    # The atomic addresses a tensor apart from the stored one, but it fences
    # every memory access.
    assert (
        _issued(
            "cute.arch.atomic_add(hist.iterator + i, 1)",
            _ROW_LOAD,
            _TWICE_ROW,
            _STORE_TWICE,
            *_READ_BACK_TAIL,
            followed={1, 3},
            accumulate={1, 2},
            markers={4},
        )
        is None
    )


@pytest.mark.parametrize(
    "write",
    [
        _STORE_TWICE.replace(").store(", ", ").replace(
            "(out.iterator", "cute.arch.atomic_add(out.iterator"
        ),
        _STORE_TWICE.replace("(twice)", "(_helion_mystery(twice))"),
        f"if keep:\n    {_STORE_TWICE}\n    seen = lane",
    ],
    ids=["atomic", "unknown_value", "store_beside_a_binding"],
)
def test_only_a_plain_store_of_known_effects_moves(write: str) -> None:
    assert (
        _issued(
            _ROW_LOAD,
            _TWICE_ROW,
            write,
            *_READ_BACK_TAIL,
            followed={0, 2},
            accumulate={0, 1},
            markers={3},
        )
        is None
    )


def test_a_producer_that_loads_a_tensor_not_proven_apart_keeps_the_store() -> None:
    # ``y`` is an argument that may be the stored tensor.
    assert (
        _issued(
            _ROW_LOAD.replace("x.", "y."),
            _TWICE_ROW,
            _STORE_TWICE,
            *_READ_BACK_TAIL,
            followed={0, 2},
            accumulate={0, 1},
            markers={3},
        )
        is None
    )


@pytest.mark.parametrize(
    "producer",
    [
        # A collective: the threads of a warp meet in it.
        "twice = cute.arch.warp_reduction_sum(row, threads_in_group=32)",
        # A relaxed atomic of another tensor whose old value the store reads.
        "twice = row + cute.arch.atomic_add(hist.iterator + i, val=1, sem='relaxed')",
    ],
    ids=["collective", "atomic"],
)
def test_a_producer_the_accumulate_pass_cannot_run_keeps_the_store(
    producer: str,
) -> None:
    assert (
        _issued(
            _ROW_LOAD,
            producer,
            _STORE_TWICE,
            *_READ_BACK_TAIL,
            followed={0, 2},
            accumulate={0},
            markers={3},
        )
        is None
    )


def test_a_producer_behind_a_store_of_what_it_loads_keeps_its_store() -> None:
    # The store's operand is loaded from a tensor that a consume-pass store
    # ahead of the load fills: in the accumulate pass the load would run
    # before that store.
    assert (
        _issued(
            _ROW_LOAD,
            "(scratch.iterator + lane).store(row)",
            "again = (scratch.iterator + lane).load()",
            "twice = again * 2",
            _STORE_TWICE,
            _REDUCE.replace("twice", "row"),
            *_READ_BACK_TAIL[1:],
            followed={0, 4},
            accumulate={0},
            markers={5},
        )
        is None
    )


def test_a_producer_that_loads_what_the_pass_already_stores_keeps_its_store() -> None:
    # An earlier conflict moved the store of ``scratch`` into the accumulate
    # pass.  The operand of the second store is loaded from that tensor: run
    # with the pass, beside that store or once ahead of it, the load would
    # not follow the stores of every lane, as it does in the body.
    assert (
        _issued(
            _ROW_LOAD,
            "(scratch.iterator + lane).store(row)",
            "again = (scratch.iterator + i).load()",
            "twice = again * 2",
            _STORE_TWICE,
            _REDUCE.replace("twice", "row"),
            *_READ_BACK_TAIL[1:],
            followed={4},
            accumulate={0, 1},
            markers={5},
        )
        is None
    )


@pytest.mark.parametrize(
    "lines",
    [
        # The pass adds ``twice`` up behind its other statements: it would
        # reduce the later binding.
        (_REDUCE, "twice = twice + 1", _STORE_TWICE, _MEAN),
        # A statement that stays behind reads ``row`` as the load bound it.
        (_REDUCE, _MEAN, "shifted = row - mean", "row = row + 1", _ROW_STORE),
        # A statement that stays behind binds ``spare`` too, and would bind it
        # behind the producer.
        (
            _REDUCE,
            _MEAN,
            "spare = mean * 2",
            "extra, spare = (row + 1, row)",
            _ROW_STORE.replace("store(row)", "store(extra)"),
        ),
    ],
    ids=["reduced", "read", "bound"],
)
def test_a_producer_that_binds_a_name_again_keeps_its_store(
    lines: tuple[str, ...],
) -> None:
    body = (_ROW_LOAD, _TWICE_ROW, *lines, _BARRIER, _READ_BACK)
    (store,) = (index for index, line in enumerate(body) if ".store(" in line)
    assert _issued(*body, followed={store}, accumulate={0, 1}, markers={2}) is None


def test_loads_alone_do_not_move() -> None:
    # The statement follows only a load of the consume pass: no store would
    # leave that pass, and the order stays unresolved.
    assert (
        _issued(
            _ROW_LOAD,
            _TWICE_ROW,
            _STORE_TWICE,
            *_READ_BACK_TAIL,
            followed={0},
            accumulate={0, 1},
            markers={3},
        )
        is None
    )


def test_stores_that_move_together_keep_their_order() -> None:
    # Two stores of one row: neither is held back by the other.
    assert _issued(
        _ROW_LOAD,
        _TWICE_ROW,
        _STORE_TWICE,
        _STORE_TWICE.replace("twice)", "row)"),
        *_READ_BACK_TAIL,
        followed={0, 2, 3},
        accumulate={0, 1},
        markers={4},
    ) == ({2, 3}, {0, 1})


def test_the_stores_behind_a_statement_that_follows_the_pass_are_named() -> None:
    # The register statement follows the load of the stored row, which
    # follows the row's store: the store is what the conflict names.
    statements = ast.parse(
        "\n".join(
            (
                _ROW_LOAD,
                _ROW_STORE,
                _FIRST_LOAD,
                _TWICE,
                _SCALED_STORE.replace("first", "twice"),
            )
        )
    ).body
    after, conflict = _lane_invariant_tail_order(
        list(statements),
        invariant={2, 3},
        accumulated={0},
        consumed={0, 1, 4},
        rename_groups={},
    )
    assert after == {2}
    assert conflict is not None and conflict.followed == {1}
    assert "twice = first * 2" in conflict.reason


# --- the split of one lane body ----------------------------------------------


def _lane_marker(value: str) -> str:
    """A sum of ``value`` over the lanes of ``lane``, one thread per row."""
    return _lane_reduce_marker_expr(
        value, "sum", "cutlass.Float32(0)", 1, owner_lane="lane"
    )


def _lane_loop(*lines: str) -> ast.For:
    return _create_lane_loop(
        "lane", 8, list(ast.parse(textwrap.dedent("\n".join(lines))).body)
    )


def _read_back_loop() -> ast.For:
    """A row stored, reduced and read back."""
    return _lane_loop(
        _ROW_LOAD,
        _TWICE_ROW,
        _STORE_TWICE,
        f"total = {_lane_marker('twice')}",
        *_READ_BACK_TAIL[1:],
    )


def _split(body: list[ast.AST], **options: Any) -> list[ast.AST]:
    return split_lane_loop_reductions(
        body, proven_disjoint_tensor_pairs=set(_APART), **options
    )


def _lane_passes(statements: list[ast.AST]) -> list[ast.For]:
    return [
        statement
        for statement in statements
        if isinstance(statement, ast.For) and ast.unparse(statement.target) == "lane"
    ]


def _in(statement: str, node: ast.AST) -> bool:
    """Whether ``node`` holds the statement ``statement`` (one line)."""
    return any(
        isinstance(child, ast.stmt) and ast.unparse(child) == statement
        for child in ast.walk(node)
    )


def _unparsed(line: str) -> str:
    return ast.unparse(ast.parse(line).body[0])


def test_the_split_issues_the_store_ahead_of_the_barrier_of_its_read_back() -> None:
    lowered = _split([_read_back_loop()])
    accumulate, consume = _lane_passes(lowered)
    assert _in(_unparsed(_STORE_TWICE), accumulate)
    assert not _in(_unparsed(_STORE_TWICE), consume)
    # The barrier stands once between the passes, under no guard.
    (barrier,) = [
        index
        for index, statement in enumerate(lowered)
        if ast.unparse(statement) == _BARRIER
    ]
    assert lowered.index(accumulate) < barrier < lowered.index(consume)
    assert not any(_BARRIER in ast.unparse(loop) for loop in (accumulate, consume))
    # The consume pass reads the row back and does not run its producers again.
    assert _in(_unparsed(_READ_BACK), consume)
    assert not _in(_unparsed(_ROW_LOAD), consume)


def test_the_lane_invariant_producers_of_a_pass_with_stores_run_once_ahead() -> None:
    # The pivot's load and the value computed from it read no lane: both run
    # ahead of the pass, in the body's order.
    scaled = "scaled = pivot * 2"
    shifted = "shifted = twice - scaled"
    lowered = _split(
        [
            _lane_loop(
                _ROW_LOAD,
                _TWICE_ROW,
                _STORE_TWICE,
                _PIVOT,
                scaled,
                shifted,
                f"total = {_lane_marker('shifted')}",
                *_READ_BACK_TAIL[1:],
            )
        ]
    )
    accumulate, _consume = _lane_passes(lowered)
    ahead = [ast.unparse(s) for s in lowered[: lowered.index(accumulate)]]
    assert ahead.count(_unparsed(_PIVOT)) == 1 and ahead.count(scaled) == 1
    assert ahead.index(_unparsed(_PIVOT)) < ahead.index(scaled)
    behind = [ast.unparse(s) for s in lowered[lowered.index(accumulate) + 1 :]]
    assert _unparsed(_PIVOT) not in behind and scaled not in behind
    assert not _in(_unparsed(_PIVOT), accumulate) and not _in(scaled, accumulate)
    assert _in(shifted, accumulate)


def test_a_pass_without_stores_keeps_its_lane_invariant_producers_per_lane() -> None:
    lowered = _split(
        [
            _lane_loop(
                _ROW_LOAD,
                _TWICE_ROW,
                _PIVOT,
                _SHIFT,
                f"total = {_lane_marker('shifted')}",
                _MEAN,
                "centered = twice - mean - pivot",
                _CENTER_STORE,
            )
        ]
    )
    accumulate, consume = _lane_passes(lowered)
    assert _in(_unparsed(_PIVOT), accumulate)
    # And once between the passes, for the consume pass.
    between = lowered[lowered.index(accumulate) + 1 : lowered.index(consume)]
    assert sum(ast.unparse(s) == _unparsed(_PIVOT) for s in between) == 1


def test_a_lane_invariant_branch_stays_in_the_pass_that_issues_stores() -> None:
    # Only plain assignments run ahead of the pass: a branch that binds the
    # reduction's scale stays where the split has always run it, per lane and
    # once between the passes.
    scale = "if flag:\n    scale = 2.0\nelse:\n    scale = 3.0"
    lowered = _split(
        [
            _lane_loop(
                _ROW_LOAD,
                _TWICE_ROW,
                _STORE_TWICE,
                scale,
                "shifted = twice * scale",
                f"total = {_lane_marker('shifted')}",
                *_READ_BACK_TAIL[1:],
            )
        ]
    )
    accumulate, consume = _lane_passes(lowered)
    assert _in(_unparsed(scale), accumulate)
    assert not any(isinstance(s, ast.If) for s in lowered[: lowered.index(accumulate)])
    between = lowered[lowered.index(accumulate) + 1 : lowered.index(consume)]
    assert sum(isinstance(s, ast.If) for s in between) == 1


def test_an_assignment_that_reads_what_a_branch_binds_stays_in_the_pass() -> None:
    # ``scaled`` computes the same in every lane, but the branch that binds
    # ``scale`` stays in the pass: ahead of it the assignment would read the
    # name before the branch has bound it.  ``offset``, which reads
    # ``scaled``, stays with it.
    scale = "if flag:\n    scale = 2.0\nelse:\n    scale = 3.0"
    scaled = "scaled = pivot * scale"
    offset = "offset = scaled + 1"
    lowered = _split(
        [
            _lane_loop(
                _ROW_LOAD,
                _TWICE_ROW,
                _STORE_TWICE,
                _PIVOT,
                scale,
                scaled,
                offset,
                "shifted = twice - offset",
                f"total = {_lane_marker('shifted')}",
                *_READ_BACK_TAIL[1:],
            )
        ]
    )
    accumulate, _consume = _lane_passes(lowered)
    ahead = [ast.unparse(s) for s in lowered[: lowered.index(accumulate)]]
    assert _unparsed(_PIVOT) in ahead
    assert scaled not in ahead and offset not in ahead
    in_pass = [ast.unparse(s) for s in accumulate.body]
    assert (
        in_pass.index(_unparsed(scale)) < in_pass.index(scaled) < in_pass.index(offset)
    )


def test_a_producer_that_follows_the_consume_pass_keeps_its_copy_there() -> None:
    # The pivot's load follows a per-lane statement of unknown effects: the
    # copy the split places behind the consume pass stays, beside the one
    # that runs ahead of the accumulate pass.
    lowered = _split(
        [
            _lane_loop(
                _ROW_LOAD,
                _TWICE_ROW,
                _STORE_TWICE,
                _FIRST_LOAD,
                "seen = _helion_mystery(row)",
                _PIVOT,
                _SHIFT,
                f"total = {_lane_marker('shifted')}",
                _CENTER_STORE.replace("centered", "row * first + seen + total"),
            )
        ]
    )
    accumulate, consume = _lane_passes(lowered)
    pivots = [
        index
        for index, statement in enumerate(lowered)
        if ast.unparse(statement) == _unparsed(_PIVOT)
    ]
    assert len(pivots) == 2
    assert pivots[0] < lowered.index(accumulate) and lowered.index(consume) < pivots[1]
    assert not _in(_unparsed(_PIVOT), accumulate)


def _around(header: str, loop: ast.For) -> list[ast.AST]:
    """``loop`` as the body of the compound statement ``header``."""
    (statement,) = ast.parse(f"{header}\n    pass").body
    assert isinstance(statement, (ast.If, ast.For, ast.While))
    statement.body = [loop]
    return [statement]


_NOT_EVERY_THREAD = "not proven to be reached by every thread of the block"


@pytest.mark.parametrize(
    ("header", "uniform"),
    [
        ("if flag:", {"flag"}),
        ("for outer in range(4):", set()),
        ("for outer in range(cutlass.Int32(0), cutlass.Int32(n), 4):", {"n"}),
    ],
    ids=["uniform_branch", "literal_loop", "uniform_loop"],
)
def test_a_barrier_between_the_passes_stands_where_every_thread_reaches_it(
    header: str, uniform: set[str]
) -> None:
    (statement,) = _split(_around(header, _read_back_loop()), uniform_names=uniform)
    assert isinstance(statement, (ast.If, ast.For))
    assert sum(ast.unparse(s) == _BARRIER for s in statement.body) == 1


@pytest.mark.parametrize(
    ("header", "uniform"),
    [
        # A branch on a thread coordinate, and on a value of unknown origin.
        ("if cute.arch.thread_idx()[0] < 4:", set()),
        ("if flag:", set()),
        # Loop bounds a thread loaded (the rows of a jagged tile).
        ("for outer in range(begin, end):", set()),
        ("for outer in range(cute.arch.thread_idx()[0]):", set()),
        ("while pending:", {"pending"}),
    ],
    ids=["thread_branch", "unknown_branch", "loaded_bounds", "thread_bounds", "while"],
)
def test_a_barrier_between_the_passes_is_refused_where_threads_may_part(
    header: str, uniform: set[str]
) -> None:
    with pytest.raises(exc.BackendUnsupported, match=_NOT_EVERY_THREAD):
        _split(_around(header, _read_back_loop()), uniform_names=uniform)


def test_a_conditional_exit_ahead_of_the_loop_refuses_the_barrier() -> None:
    (outer,) = ast.parse("for outer in range(4):\n    if done:\n        break").body
    assert isinstance(outer, ast.For)
    outer.body.append(_read_back_loop())
    with pytest.raises(exc.BackendUnsupported, match=_NOT_EVERY_THREAD):
        _split([outer], uniform_names={"done"})


def test_a_body_its_caller_runs_on_some_threads_refuses_the_barrier() -> None:
    # ``cta_uniform=False``: the caller places the result under a condition
    # of its own.
    with pytest.raises(exc.BackendUnsupported, match=_NOT_EVERY_THREAD):
        _split([_read_back_loop()], cta_uniform=False)


def _loop_with_a_barrier_beside_a_sum(asked: _Round) -> ast.For:
    loop = _lane_loop(
        _ROW_LOAD,
        f"total = {_lane_marker('row')}",
        "for j in range(2):",
        "    cute.arch.sync_threads()",
        "    (out.iterator + j).store(total)",
    )
    (barrier,) = filter(is_barrier, ast.walk(loop))
    setattr(barrier, HELION_BARRIER_ROUND_ATTR, asked)
    return loop


@pytest.mark.parametrize("cta_uniform", [True, False])
def test_a_barrier_in_a_loop_beside_a_sum_is_refused(cta_uniform: bool) -> None:
    with pytest.raises(exc.BackendUnsupported, match="containing sync_threads"):
        _split(
            [_loop_with_a_barrier_beside_a_sum(_Round.NEWER)], cta_uniform=cta_uniform
        )


@pytest.mark.parametrize("beside_a_sum", [True, False])
@pytest.mark.parametrize("cta_uniform", [True, False])
def test_a_barrier_of_the_last_round_stays_if_every_thread_comes_to_it(
    cta_uniform: bool, beside_a_sum: bool
) -> None:
    """That round refuses nothing, so where some threads may not, its barriers go."""
    (ahead,) = ast.parse("cute.arch.sync_threads()").body
    setattr(ahead, HELION_BARRIER_ROUND_ATTR, _Round.OUTER)
    body: list[ast.AST] = [ahead]
    if beside_a_sum:
        body.append(_loop_with_a_barrier_beside_a_sum(_Round.OUTER))
    barriers = len(body) if cta_uniform else 0
    code = "\n".join(map(ast.unparse, _split(body, cta_uniform=cta_uniform)))
    assert code.count("cute.arch.sync_threads()") == barriers, code


def _branch_in_a_loop(first: str, last: str) -> tuple[ast.For, ast.If]:
    """``for outer in range(4)`` around the statements ``first``, a read-back
    loop under ``if flag:`` and the statements ``last``."""
    source = (
        f"for outer in range(4):\n    {first}\n    if flag:\n        pass\n    {last}"
    )
    (outer,) = ast.parse(source).body
    assert isinstance(outer, ast.For)
    (branch,) = (s for s in outer.body if isinstance(s, ast.If))
    branch.body = [_read_back_loop()]
    return outer, branch


def _branch_behind(*ahead: str) -> list[ast.AST]:
    """The statements ``ahead`` and, behind them, a read-back loop under
    ``if flag:``."""
    *statements, branch = ast.parse("\n".join([*ahead, "if flag:\n    pass"])).body
    assert isinstance(branch, ast.If)
    branch.body = [_read_back_loop()]
    return [*statements, branch]


_PER_THREAD = "cute.arch.thread_idx()[0] < 32"
# ``flag_1`` is another spelling of the variable ``flag``: its loop-output name.
_FLAG_SPELLINGS = {"flag_1": "flag"}


@pytest.mark.parametrize(
    ("assignment", "renames", "branch_in_the_loop"),
    [
        (f"flag = {_PER_THREAD}", {}, True),
        # The loop assigns the flag under its loop-output name.
        (f"flag_1 = {_PER_THREAD}", _FLAG_SPELLINGS, True),
        # The same assignment, with the branch behind the loop: the branch
        # tests what the loop's last iteration bound for each thread.
        (f"flag_1 = {_PER_THREAD}", _FLAG_SPELLINGS, False),
    ],
    ids=["name", "alias", "alias_ahead_of_the_branch"],
)
def test_a_branch_on_what_the_loop_assigns_behind_it_refuses_the_barrier(
    assignment: str, renames: dict[str, str], branch_in_the_loop: bool
) -> None:
    # ``flag`` is uniform when the loop begins; from the second iteration on
    # the branch tests what the iteration before bound for each thread.
    if branch_in_the_loop:
        body: list[ast.AST] = [_branch_in_a_loop("pass", assignment)[0]]
    else:
        body = _branch_behind(f"for outer in range(4):\n    {assignment}")
    with pytest.raises(exc.BackendUnsupported, match=_NOT_EVERY_THREAD):
        _split(body, uniform_names={"flag"}, rename_groups=renames)


@pytest.mark.parametrize(
    "ahead",
    [
        f"flag_1 = {_PER_THREAD}",
        f"if n > 2:\n    flag_1 = {_PER_THREAD}",
        f"while n > 2:\n    flag_1 = {_PER_THREAD}",
        # The canonical name is written and the test reads it: no rename.
        f"for outer in range(4):\n    flag = {_PER_THREAD}",
    ],
    ids=["assignment", "branch", "while", "loop_writes_the_name_it_tests"],
)
def test_a_branch_on_a_variable_written_ahead_of_it_refuses_the_barrier(
    ahead: str,
) -> None:
    # A statement that leaves a variable unproven leaves every spelling of
    # it unproven: ``flag`` was uniform ahead of the statement.
    with pytest.raises(exc.BackendUnsupported, match=_NOT_EVERY_THREAD):
        _split(
            _branch_behind(ahead),
            uniform_names={"flag", "n"},
            rename_groups=_FLAG_SPELLINGS,
        )


def test_loop_bounds_written_under_another_spelling_refuse_the_barrier() -> None:
    # The loop's bound is the variable that the statement ahead of it bound
    # for each thread, under its other spelling.
    count, loop = ast.parse(
        "n_1 = cute.arch.thread_idx()[0]\nfor outer in range(n):\n    pass"
    ).body
    assert isinstance(loop, ast.For)
    loop.body = [_read_back_loop()]
    with pytest.raises(exc.BackendUnsupported, match=_NOT_EVERY_THREAD):
        _split([count, loop], uniform_names={"n"}, rename_groups={"n_1": "n"})


def test_a_uniform_value_under_another_spelling_keeps_the_barrier() -> None:
    # ``flag_1 = n > 2`` binds the variable to a value every thread has.
    *_, branch = body = _branch_behind("flag_1 = n > 2")
    assert isinstance(branch, ast.If)
    _split(body, uniform_names={"flag", "n"}, rename_groups=_FLAG_SPELLINGS)
    assert sum(ast.unparse(s) == _BARRIER for s in branch.body) == 1


def test_a_branch_on_what_the_loop_assigns_ahead_of_it_keeps_the_barrier() -> None:
    # Every iteration binds ``flag`` from uniform values before it tests it.
    outer, branch = _branch_in_a_loop("flag = n > 2", "pass")
    _split([outer], uniform_names={"n"})
    assert sum(ast.unparse(s) == _BARRIER for s in branch.body) == 1


def test_a_pass_that_hands_back_lane_carries_keeps_its_statements() -> None:
    # The hand-back of a value the lane carries through a serial loop runs in
    # the accumulate pass under rules of its own: no store joins it.
    loop = _lane_loop(
        _ROW_LOAD,
        _TWICE_ROW,
        "carried = row",
        _STORE_TWICE,
        f"total = {_lane_marker('twice')}",
        *_READ_BACK_TAIL[1:],
    )
    setattr(loop.body[2], HELION_LANE_CARRY_ATTR, True)
    with pytest.raises(exc.BackendUnsupported, match="between per-lane statements"):
        _split([loop])


def test_a_pass_that_keeps_a_running_sum_keeps_its_statements() -> None:
    # A certified running sum fixes the order of its accumulate pass: the
    # store between its zeroing and its second store stays declined.
    loop = _lane_loop(
        _ROW_LOAD,
        _TWICE_ROW,
        "partial = row * 3",
        "dot = dot + partial",
        _STORE_TWICE,
        f"total = {_lane_marker('twice')}",
        _ZERO,
        _STORE_TWICE.replace("twice)", "twice * 2)"),
    )
    with pytest.raises(exc.BackendUnsupported, match="between per-lane statements"):
        _split([loop], running_sums={"dot"})


# --- the rules in generated kernels -----------------------------------------


def _generate(kernel: object, args: tuple[torch.Tensor, ...], **config: object) -> str:
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, args)
        return bound.to_code(helion.Config.from_dict(config))


def _kernel_function(code: str) -> ast.FunctionDef:
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_"):
            return node
    raise AssertionError(code)


def _pass_indices(function: ast.FunctionDef) -> list[int]:
    """The positions of the lane passes among the kernel's statements."""
    return [
        index
        for index, statement in enumerate(function.body)
        if isinstance(statement, ast.For)
    ]


def _store_calls(node: ast.AST, tensor: str) -> list[ast.Call]:
    return [
        call
        for call in ast.walk(node)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "store"
        and f"{tensor}.iterator" in ast.unparse(call.func.value)
    ]


def _tail_store_index(
    function: ast.FunctionDef, tensor: str, value: Callable[[str], bool]
) -> int:
    """The position of the one tail statement storing such a ``value`` into
    ``tensor`` (possibly under an owner predicate)."""
    (index,) = [
        index
        for index, statement in enumerate(function.body)
        if not isinstance(statement, ast.For)
        and any(
            value(ast.unparse(call.args[0])) for call in _store_calls(statement, tensor)
        )
    ]
    return index


def _is_zero(value: str) -> bool:
    return value == "cutlass.Float32(0.0)"


def _is_a_sum(value: str) -> bool:
    return value.startswith(("cutlass.Float32(sum", "cutlass.Float32(v_"))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _copy_then_zero(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty_like(x)
    sums = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(x.size(0)):
        row = x[tile_m, :]
        out[tile_m, :] = row
        out[tile_m, 0] = 0.0
        sums[tile_m] = torch.sum(row, dim=1)
    return out, sums


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _zero_then_copy(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty_like(x)
    sums = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(x.size(0)):
        row = x[tile_m, :]
        out[tile_m, 0] = 0.0
        out[tile_m, :] = row
        sums[tile_m] = torch.sum(row, dim=1)
    return out, sums


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _copy_zero_copy_again(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty_like(x)
    sums = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(x.size(0)):
        row = x[tile_m, :]
        out[tile_m, :] = row
        out[tile_m, 0] = 0.0
        out[tile_m, :] = row * 2
        sums[tile_m] = torch.sum(row, dim=1)
    return out, sums


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _copy_then_sum_into_the_row(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m in hl.tile(x.size(0)):
        row = x[tile_m, :]
        out[tile_m, :] = row
        out[tile_m, 0] = torch.sum(row, dim=1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _copy_then_flag(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out = torch.empty_like(x)
    out2 = torch.empty_like(x)
    flags = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(x.size(0)):
        row = x[tile_m, :]
        out[tile_m, :] = row
        flags[tile_m] = torch.sum(row, dim=1)
        out2[tile_m, :] = row * 2
    return out, out2, flags


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _softmax_then_zero(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m in hl.tile(x.size(0)):
        row = x[tile_m, :]
        m = torch.amax(row, dim=1, keepdim=True)
        e = torch.exp(row - m)
        s = torch.sum(e, dim=1, keepdim=True)
        out[tile_m, :] = e / s
        out[tile_m, 0] = 0.0
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _zero_then_softmax(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m in hl.tile(x.size(0)):
        row = x[tile_m, :]
        m = torch.amax(row, dim=1, keepdim=True)
        e = torch.exp(row - m)
        s = torch.sum(e, dim=1, keepdim=True)
        out[tile_m, 0] = 0.0
        out[tile_m, :] = e / s
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _softmax_zero_softmax_again(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m in hl.tile(x.size(0)):
        row = x[tile_m, :]
        m = torch.amax(row, dim=1, keepdim=True)
        e = torch.exp(row - m)
        s = torch.sum(e, dim=1, keepdim=True)
        out[tile_m, :] = e / s
        out[tile_m, 0] = 0.0
        out[tile_m, :] = e * 2
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _reduction_inline_asm(x: torch.Tensor, is_pure: hl.constexpr) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m in hl.tile(x.size(0)):
        row = x[tile_m, :]
        maximum = torch.amax(row, dim=1)
        scale = hl.inline_asm_elementwise(
            "mov.f32 $0, $1;",
            "=f,f",
            [maximum],
            dtype=torch.float32,
            is_pure=is_pure,
            pack=1,
        )
        out[tile_m, :] = row * scale[:, None]
    return out


# One program per row; its 32 (or 8) threads sweep the 256 columns in 8 (or
# 32) lane iterations, so every tile store of ``out`` is a consume-pass store.
_CONFIG = {
    "block_sizes": [1],
    "num_threads": [0, 32],
    "reduction_loops": [None],
    "cute_vector_widths": [1, 1],
}
_CONFIG_FEW_THREADS = {**_CONFIG, "num_threads": [0, 8]}
_ARGS = (torch.empty((8, 256)),)


@pytest.mark.parametrize(
    "config", [_CONFIG, _CONFIG_FEW_THREADS], ids=["threads32", "threads8"]
)
@pytest.mark.parametrize(
    "kernel", [_copy_then_zero, _softmax_then_zero], ids=["one_pass", "dependent"]
)
def test_store_after_the_per_lane_store_of_its_tensor_follows_the_consume_pass(
    kernel: object, config: dict[str, object]
) -> None:
    # The consume pass (the last lane pass) stores every element of ``out``;
    # the zeroing store that follows it in the body follows it in the kernel.
    code = _generate(kernel, _ARGS, **config)
    function = _kernel_function(code)
    passes = _pass_indices(function)
    assert len(passes) >= 2, code
    assert _store_calls(function.body[passes[-1]], "out"), code
    assert _tail_store_index(function, "out", _is_zero) > passes[-1], code


@pytest.mark.parametrize(
    "kernel", [_zero_then_copy, _zero_then_softmax], ids=["one_pass", "dependent"]
)
def test_store_before_the_per_lane_store_of_its_tensor_rejects_the_config(
    kernel: object,
) -> None:
    # Every thread of the row stores the zero, then thread 0 overwrites the
    # element in the consume pass: another thread's zero may land after it,
    # and the barrier between them cannot sit in the body the reduction split
    # rewrites.
    with pytest.raises(exc.BackendUnsupported, match="a body a later pass rewrites"):
        _generate(kernel, _ARGS, **_CONFIG)


def test_reduced_value_stored_into_the_copied_row_follows_the_consume_pass() -> None:
    # The store of the reduction result is owner-guarded (every thread holds
    # the combined value); the guard moves with it after the consume pass.
    code = _generate(_copy_then_sum_into_the_row, _ARGS, **_CONFIG)
    function = _kernel_function(code)
    passes = _pass_indices(function)
    index = _tail_store_index(function, "out", _is_a_sum)
    assert index > passes[-1], code
    assert isinstance(function.body[index], ast.If), code


def test_store_into_another_tensor_stays_between_the_passes() -> None:
    # A tail store the consume pass's accesses are independent of keeps its
    # place, ahead of the pass.
    code = _generate(_copy_then_flag, _ARGS, **_CONFIG)
    function = _kernel_function(code)
    passes = _pass_indices(function)
    assert _store_calls(function.body[passes[-1]], "out"), code
    assert _store_calls(function.body[passes[-1]], "out2"), code
    assert passes[0] < _tail_store_index(function, "flags", _is_a_sum) < passes[-1], (
        code
    )


@pytest.mark.parametrize(
    "kernel",
    [_copy_zero_copy_again, _softmax_zero_softmax_again],
    ids=["one_pass", "dependent"],
)
def test_store_between_two_per_lane_stores_of_its_tensor_rejects_the_config(
    kernel: object,
) -> None:
    # Two consume-pass stores of ``out`` surround the zeroing store: neither
    # side of the pass keeps the body's order.  The race check refuses it
    # first: the other threads' zeros race with thread 0's stores of the
    # element in the body the reduction split rewrites.
    with pytest.raises(exc.BackendUnsupported, match="a body a later pass rewrites"):
        _generate(kernel, _ARGS, **_CONFIG)


def test_generated_pure_inline_asm_runs_once_between_lane_passes() -> None:
    with mock_cuda_unavailable():
        bound = cpu_bind(_reduction_inline_asm, (*_ARGS, True))
        code = bound.to_code(helion.Config.from_dict(_CONFIG_FEW_THREADS))
    function = _kernel_function(code)
    passes = _pass_indices(function)
    (asm_index,) = [
        index
        for index, statement in enumerate(function.body)
        if not isinstance(statement, ast.For)
        and any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_cute_inline_asm_elementwise"
            for node in ast.walk(statement)
        )
    ]
    assert passes[0] < asm_index < passes[-1], code
    calls = [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_cute_inline_asm_elementwise"
    ]
    assert len(calls) == 1, code


def test_generated_impure_inline_asm_rejects_the_lane_split() -> None:
    with mock_cuda_unavailable():
        bound = cpu_bind(_reduction_inline_asm, (*_ARGS, False))
        # This opaque effect consumes the reduction result; the proved snapshot
        # schedule admits only a producer before the reduction.
        with pytest.raises(
            exc.BackendUnsupported,
            match="impure inline assembly has no proved snapshot/order schedule",
        ):
            bound.to_code(helion.Config.from_dict(_CONFIG_FEW_THREADS))


# --- a stored row read back behind its reduction ----------------------------
#
# The kernels store a row, reduce it and load what they stored (what a looped
# reduction of TorchInductor does: its second loop reloads the buffer its
# first loop filled).  The store runs in the first lane pass, the barrier of
# the read-back once between the passes and the read-back in the last pass.


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _store_reduce_read_back(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty_like(x)
    out2 = torch.empty_like(x)
    for tile_m in hl.tile(x.size(0)):
        doubled = x[tile_m, :] * 2
        out[tile_m, :] = doubled
        mean = torch.mean(doubled, dim=1)
        stored = out[tile_m, :]
        out2[tile_m, :] = stored - mean[:, None]
    return out, out2


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _reduce_store_read_back(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # The stored row reads the reduction: the store is a consumer, and so is
    # the read-back behind its barrier.
    out = torch.empty_like(x)
    out2 = torch.empty_like(x)
    for tile_m in hl.tile(x.size(0)):
        row = x[tile_m, :]
        total = torch.sum(row, dim=1)
        out[tile_m, :] = row - total[:, None]
        stored = out[tile_m, :]
        out2[tile_m, :] = stored * 2
    return out, out2


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _copy_zero_read_back(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty_like(x)
    out2 = torch.empty_like(x)
    for tile_m in hl.tile(x.size(0)):
        row = x[tile_m, :]
        out[tile_m, :] = row
        out[tile_m, 0] = 0.0
        total = torch.sum(row, dim=1)
        stored = out[tile_m, :]
        out2[tile_m, :] = stored + total[:, None]
    return out, out2


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _zero_then_read_back(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # No per-lane store stands ahead of the barrier: the row another
    # statement filled gets one element zeroed and is then read per lane.
    out = x.clone()
    out2 = torch.empty_like(x)
    for tile_m in hl.tile(x.size(0)):
        row = x[tile_m, :]
        out[tile_m, 3] = 0.0
        total = torch.sum(row, dim=1)
        stored = out[tile_m, :]
        out2[tile_m, :] = stored + total[:, None]
    return out, out2


@helion.kernel(
    backend="cute", static_shapes=True, autotune_effort="none", cute_rng_stream="word0"
)
def _dropout_read_back(
    x: torch.Tensor, seeds: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # A dropped-out row stored, centered about its mean and read back; the
    # mean is taken about the row's first element, formed again with that
    # element's own draw behind the row's store.
    rows, hidden = x.shape
    dropped_out = torch.empty_like(x)
    centered_out = torch.empty_like(x)
    for tile_r in hl.tile(rows):
        seed = seeds[0]
        keep = hl.rand([tile_r, hidden], seed=seed) > 0.1
        dropped = keep.to(torch.float32) * x[tile_r, :]
        dropped_out[tile_r, :] = dropped
        keep_first = (
            hl.rand([], seed=seed, offsets=tile_r.index.to(torch.int64) * hidden) > 0.1
        )
        first = keep_first.to(torch.float32) * x[tile_r, 0]
        mean = first + torch.mean(dropped - first[:, None], dim=-1)
        stored = dropped_out[tile_r, :]
        centered_out[tile_r, :] = stored - mean[:, None]
    return dropped_out, centered_out


# Two rows per thread of the row axis: the column lanes sit in a row lane
# loop, which holds the barrier.
_CONFIG_ROW_LANES = {**_CONFIG, "block_sizes": [4], "num_threads": [2, 32]}
# A row with a draw is persistent by itself (no ``reduction_loops`` entry):
# scalar lanes, row lanes, and one 4-element packet per thread.
_DRAW_CONFIGS: dict[str, dict[str, object]] = {
    "lanes": {
        "block_sizes": [1],
        "num_threads": [0, 32],
        "cute_vector_widths": [1, 1],
    },
    "row_lanes": {
        "block_sizes": [4],
        "num_threads": [2, 32],
        "cute_vector_widths": [1, 1],
    },
    "packets": {
        "block_sizes": [1],
        "num_threads": [1, 64],
        "cute_vector_widths": [4, 1],
        "cute_unpadded_rows": True,
    },
}
_SEEDS = torch.tensor([123456789, 987654321], dtype=torch.int64)
_BARRIER_CALL = "cute.arch.sync_threads()"


def _device_kernel(code: str) -> ast.FunctionDef:
    """The ``@cute.kernel`` function of a module (a kernel with a draw also
    defines a helper for the draw's cutoff)."""
    (kernel,) = [
        node
        for node in ast.parse(code).body
        if isinstance(node, ast.FunctionDef)
        and any(ast.unparse(d) == "cute.kernel" for d in node.decorator_list)
    ]
    return kernel


def _pass_block(function: ast.FunctionDef) -> list[ast.stmt]:
    """The statement list that holds the lane passes: the kernel's, or the
    body of the row lane loop around them."""
    block = function.body
    while True:
        loops = [statement for statement in block if isinstance(statement, ast.For)]
        if len(loops) != 1 or not any(isinstance(s, ast.For) for s in loops[0].body):
            return block
        block = loops[0].body


def _accesses(node: ast.AST, tensor: str, method: str) -> int:
    """How many ``.load()`` or ``.store()`` calls in ``node`` address ``tensor``."""
    return sum(
        isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == method
        and f"{tensor}.iterator" in ast.unparse(call.func.value)
        for call in ast.walk(node)
    )


def _read_back_layout(code: str) -> tuple[list[ast.stmt], int, int, int]:
    """The block holding the passes of a kernel with one barrier, with the
    positions of the first pass, the barrier and the last pass in it."""
    block = _pass_block(_device_kernel(code))
    passes = [i for i, statement in enumerate(block) if isinstance(statement, ast.For)]
    assert len(passes) == 2, code
    assert code.count(_BARRIER_CALL) == 1, code
    (barrier,) = [
        i
        for i, statement in enumerate(block)
        if ast.unparse(statement) == _BARRIER_CALL
    ]
    return block, passes[0], barrier, passes[1]


@pytest.mark.parametrize(
    "config",
    [_CONFIG, _CONFIG_FEW_THREADS, _CONFIG_ROW_LANES],
    ids=["threads32", "threads8", "row_lanes"],
)
def test_stored_row_is_read_back_behind_one_barrier(config: dict[str, object]) -> None:
    code = _generate(_store_reduce_read_back, _ARGS, **config)
    block, first, barrier, last = _read_back_layout(code)
    assert first < barrier < last, code
    # The first pass stores the row and does not load it; the last pass loads
    # what was stored and not the input again.
    assert _accesses(block[first], "out", "store") == 1, code
    assert _accesses(block[first], "out", "load") == 0, code
    assert _accesses(block[last], "out", "load") == 1, code
    assert _accesses(block[last], "out", "store") == 0, code
    assert _accesses(block[last], "x", "load") == 0, code


def test_producers_that_read_no_lane_stand_ahead_of_the_storing_pass_once() -> None:
    # Under register reloads two rules name the producers that read no lane:
    # the reloads' own, for every split, and that of a pass that issues
    # stores.  Here both name the doubling's constant, which stands ahead of
    # the first pass once and is no statement of the pass.
    code = _generate(
        _store_reduce_read_back, _ARGS, **_CONFIG, cute_reduction_reloads=["register"]
    )
    block, first, _barrier, _last = _read_back_layout(code)
    ahead = [ast.unparse(statement) for statement in block[:first]]
    constants = [statement for statement in ahead if statement.endswith(" = 2")]
    assert len(constants) == 1, code
    assert constants[0] not in [ast.unparse(s) for s in block[first].body], code
    assert len(ahead) == len(set(ahead)), code


def test_store_that_reads_the_reduction_keeps_the_config_declined() -> None:
    with pytest.raises(exc.BackendUnsupported, match="between per-lane statements"):
        _generate(_reduce_store_read_back, _ARGS, **_CONFIG)


def test_zeroing_of_the_stored_row_stays_between_its_store_and_its_read_back() -> None:
    code = _generate(_copy_zero_read_back, _ARGS, **_CONFIG)
    block, first, barrier, last = _read_back_layout(code)
    assert _accesses(block[first], "out", "store") == 1, code
    zero = _tail_store_index(_kernel_function(code), "out", _is_zero)
    assert first < zero < barrier < last, code


def test_barrier_of_a_read_back_stands_between_passes_that_move_no_store() -> None:
    code = _generate(_zero_then_read_back, _ARGS, **_CONFIG)
    block, first, barrier, last = _read_back_layout(code)
    assert _accesses(block[first], "out", "store") == 0, code
    zero = _tail_store_index(_kernel_function(code), "out", _is_zero)
    assert first < zero < barrier < last, code
    assert _accesses(block[last], "out", "load") == 1, code


@pytest.mark.parametrize("layout", ["lanes", "row_lanes"])
def test_scalar_draw_behind_the_rows_store_runs_once_ahead_of_the_pass(
    layout: str,
) -> None:
    code = _generate(_dropout_read_back, (_ARGS[0], _SEEDS), **_DRAW_CONFIGS[layout])
    block, first, barrier, last = _read_back_layout(code)
    assert first < barrier < last, code
    assert _accesses(block[first], "dropped_out", "store") == 1, code
    assert _accesses(block[last], "dropped_out", "load") == 1, code
    assert _accesses(block[last], "x", "load") == 0, code
    # The first element's load (column 0) and the seed's: once in the kernel,
    # ahead of the first pass.
    ahead = ast.Module(body=block[:first], type_ignores=[])
    kernel = _device_kernel(code)
    for tensor in ("seeds", "x"):
        assert _accesses(ahead, tensor, "load") == 1, code
    assert _accesses(kernel, "seeds", "load") == 1, code
    assert _accesses(kernel, "x", "load") == 2, code


def test_packets_of_a_row_with_a_draw_are_stored_and_read_back() -> None:
    code = _generate(_dropout_read_back, (_ARGS[0], _SEEDS), **_DRAW_CONFIGS["packets"])
    assert code.count(_BARRIER_CALL) == 1, code
    before, after = code.split(_BARRIER_CALL)
    assert "_cute_store_u32_vec(dropped_out.iterator" in before, code
    assert "cute.arch.load(dropped_out.iterator" in after, code
    assert "cute.arch.load(x.iterator" not in after, code


# GPU numerics for the lane-invariant tail of a split lane loop.
#
# The codegen tests above check where the tail statements are emitted; these
# kernels run them.  A row's zeroing store
# after the copy of the row used to be overwritten by the consume pass, so
# ``out[:, 0]`` held ``x[:, 0]`` instead of zero.


def _run(kernel: object, x: torch.Tensor, **config: object) -> Any:
    bound = kernel.bind((x,))  # pyrefly: ignore [missing-attribute]
    return bound.compile_config(helion.Config.from_dict(config))(x)


def _rows() -> torch.Tensor:
    torch.manual_seed(0)
    return torch.randn((8, 256), device=DEVICE)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "config", [_CONFIG, _CONFIG_FEW_THREADS], ids=["threads32", "threads8"]
)
def test_zero_after_the_copy_matches_reference(config: dict[str, object]) -> None:
    x = _rows()
    out, sums = _run(_copy_then_zero, x, **config)
    expected = x.clone()
    expected[:, 0] = 0.0
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    torch.testing.assert_close(sums, x.sum(dim=1))


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "config", [_CONFIG, _CONFIG_FEW_THREADS], ids=["threads32", "threads8"]
)
def test_zero_after_the_softmax_matches_reference(config: dict[str, object]) -> None:
    x = _rows()
    out = _run(_softmax_then_zero, x, **config)
    expected = torch.softmax(x, dim=1)
    expected[:, 0] = 0.0
    torch.testing.assert_close(out, expected)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_reduced_value_stored_into_the_copied_row_matches_reference() -> None:
    x = _rows()
    out = _run(_copy_then_sum_into_the_row, x, **_CONFIG)
    expected = x.clone()
    expected[:, 0] = x.sum(dim=1)
    torch.testing.assert_close(out, expected)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_store_into_another_tensor_matches_reference() -> None:
    x = _rows()
    out, out2, flags = _run(_copy_then_flag, x, **_CONFIG)
    torch.testing.assert_close(out, x, rtol=0, atol=0)
    torch.testing.assert_close(out2, x * 2, rtol=0, atol=0)
    torch.testing.assert_close(flags, x.sum(dim=1))


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "kernel",
    [_copy_zero_copy_again, _softmax_zero_softmax_again],
    ids=["one_pass", "dependent"],
)
def test_store_between_two_per_lane_stores_of_its_tensor_rejects_the_config_on_device(
    kernel: object,
) -> None:
    x = _rows()
    with pytest.raises(exc.BackendUnsupported, match="a body a later pass rewrites"):
        _run(kernel, x, **_CONFIG)


# GPU numerics for a stored row that is read back behind its reduction.


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "config",
    [_CONFIG, _CONFIG_FEW_THREADS, _CONFIG_ROW_LANES],
    ids=["threads32", "threads8", "row_lanes"],
)
def test_stored_row_read_back_matches_reference(config: dict[str, object]) -> None:
    x = _rows()
    out, out2 = _run(_store_reduce_read_back, x, **config)
    doubled = x * 2
    torch.testing.assert_close(out, doubled, rtol=0, atol=0)
    torch.testing.assert_close(out2, doubled - doubled.mean(dim=1, keepdim=True))


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("kernel", "column"),
    [(_copy_zero_read_back, 0), (_zero_then_read_back, 3)],
    ids=["stored_row", "filled_row"],
)
def test_zeroed_element_is_read_back_as_zero(kernel: object, column: int) -> None:
    x = _rows()
    out, out2 = _run(kernel, x, **_CONFIG)
    expected = x.clone()
    expected[:, column] = 0.0
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    torch.testing.assert_close(out2, expected + x.sum(dim=1, keepdim=True))


@functools.cache
def _dropout_outputs(layout: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The input and the two outputs of ``_dropout_read_back`` at one of
    ``_DRAW_CONFIGS``, compiled and launched once per process."""
    x = _rows()
    seeds = _SEEDS.to(DEVICE)
    bound = _dropout_read_back.bind((x, seeds))
    config = helion.Config.from_dict(_DRAW_CONFIGS[layout])
    dropped, centered = bound.compile_config(config)(x, seeds)
    return x, dropped, centered


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("layout", list(_DRAW_CONFIGS))
def test_dropped_out_row_read_back_matches_reference(layout: str) -> None:
    x, dropped, centered = _dropout_outputs(layout)
    # Every element is kept or dropped, about one in ten dropped.
    kept = dropped == x
    assert bool((kept | (dropped == 0)).all())
    assert 0.85 < float(kept.float().mean()) < 0.95
    torch.testing.assert_close(centered, dropped - dropped.mean(dim=1, keepdim=True))
    # The draws do not depend on how the threads share the row.
    torch.testing.assert_close(dropped, _dropout_outputs("lanes")[1], rtol=0, atol=0)
