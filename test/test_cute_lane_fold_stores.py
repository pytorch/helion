"""Stores of lane values behind a vector lane loop's reductions
(``fold_lane_reductions``): an online softmax that also stores the elements
it reduces keeps its packets, the reductions fold across the lanes once per
trip, and one lane loop behind them stores each lane's elements.
``test_cute_lane_fold_reductions.py`` checks the stored values on a GPU.
"""

from __future__ import annotations

import ast
import dataclasses
import itertools
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import helion
from helion import exc
from helion._compiler import runtime_tensor_guards
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.compile_environment import RuntimeInputSpecialization
from helion._compiler.cute.cache_policy_loads import MASKED_PACKET_LOAD_HELPER_NAMES
from helion._compiler.cute.fold_lane_reductions import fold_lane_reductions
from helion._compiler.cute.lane_memory_order import REALIGNED_PACKET_LOAD
from helion._compiler.cute.lane_memory_order import MemoryFacts
from helion._compiler.cute.lane_memory_order import device_memory_facts
from helion._compiler.cute.lane_memory_order import environments_of_the_code
from helion._compiler.cute.lane_memory_order import register_names
from helion._compiler.device_function import SymbolArgument
from helion._compiler.device_function import TensorArg
from helion._testing import cpu_render_target
from helion._testing import skipIfRefEager
from helion._testing.cute_codegen import codes_not_held_to_the_storage_facts
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.cute_lane_fold import copy_config
from helion._testing.cute_lane_fold import copy_inputs
from helion._testing.cute_lane_fold import device_loop_body
from helion._testing.cute_lane_fold import fold_sites
from helion._testing.cute_lane_fold import lane_body
from helion._testing.cute_lane_fold import new_var_factory
from helion._testing.cute_lane_fold import online_softmax_rows_copy
from helion._testing.cute_lane_fold import online_softmax_rows_two_copies

pytestmark = pytest.mark.cpu_only


def _fold(
    body: list[ast.stmt],
    rename_groups: dict[str, str] | None = None,
    memory: MemoryFacts | None = None,
) -> list[ast.stmt]:
    """The pass on a hand-written body whose tensor argument is ``out``."""
    if memory is None:
        memory = MemoryFacts(
            tensors=frozenset({"out"}),
            registers=register_names(body),
            written=frozenset(),
        )
    return fold_lane_reductions(
        body,
        fold_sites(body),
        new_var_factory(),
        rename_groups,
        memory,
    )


@skipIfRefEager("generates code")
def test_a_store_behind_the_reductions_runs_in_a_lane_loop_of_its_own() -> None:
    """Online softmax that also stores the elements it reduces, two columns
    a packet and eight packets a thread: the reductions fold across the
    lanes once per trip, and behind them one lane loop stores each packet
    from the lanes the load phase kept (no second load)."""
    kernel = helion.kernel(
        online_softmax_rows_copy,
        backend="cute",
        static_shapes=True,
        autotune_effort="full",
    )
    with mock_cuda_unavailable(), cpu_render_target():
        bound = cpu_bind(kernel, copy_inputs("cpu"))
        loop = device_loop_body(bound.to_code(copy_config(2)))
    assert loop.count("_cute_grouped_reduce_warp(") == 2
    assert loop.count("cute.arch.load(") == 2
    tree = ast.parse(loop).body[0]
    assert isinstance(tree, ast.For)
    top = [ast.unparse(stmt) for stmt in tree.body]
    stores = [index for index, text in enumerate(top) if "_cute_store_u16_vec(" in text]
    reduces = [
        index for index, text in enumerate(top) if "_cute_grouped_reduce_warp(" in text
    ]
    assert len(stores) == 1 and stores[0] > reduces[-1]
    store = top[stores[0]]
    assert store.startswith("for lane_1 in cutlass.range_constexpr(8):")
    assert "_lane_unroll_loads_0[lane_1]" in store
    assert "cute.math.exp" not in store and "fmax" not in store


@skipIfRefEager("generates code")
def test_two_stores_behind_the_reductions_share_the_lane_loop_only_apart() -> None:
    """The online softmax storing its elements into one argument and their
    negation into another, two columns a packet.  Where the two arguments
    are proven apart, eight packets a thread store both in one lane loop
    behind the reductions, and one packet a thread (four warps a row)
    stores both behind the V-loop that collects their lanes.  Views of one
    buffer are refused at both: the V-loop keeps its reductions, so nothing
    is stored behind them (``hoist_warp_reduce``).
    ``test_cute_lane_fold_reductions.py`` checks both outputs on a GPU."""
    kernel = helion.kernel(
        online_softmax_rows_two_copies, backend="cute", static_shapes=True
    )
    x, bias = copy_inputs("cpu")
    buffer = torch.empty(16, 4090 + 32, dtype=torch.bfloat16)
    one_packet = copy_config(2, block_sizes=[8, 256], num_threads=[0, 128])
    with (
        mock_cuda_unavailable(),
        cpu_render_target(reduction_smem_budget_bytes=232448),
    ):
        apart = cpu_bind(kernel, (x, bias, torch.empty_like(x), torch.empty_like(x)))
        loop = device_loop_body(apart.to_code(copy_config(2)))
        single = device_loop_body(apart.to_code(one_packet))
        overlapping = cpu_bind(kernel, (x, bias, buffer[:, :-32], buffer[:, 32:]))
        for config in (one_packet, copy_config(2)):
            with pytest.raises(exc.BackendUnsupported, match="feeds no reduction"):
                overlapping.to_code(config)
    tree = ast.parse(loop).body[0]
    assert isinstance(tree, ast.For)
    top = [ast.unparse(stmt) for stmt in tree.body]
    stores = [text for text in top if "_cute_store_u16_vec(" in text]
    assert len(stores) == 1 and top.index(stores[0]) == len(top) - 1
    assert stores[0].startswith("for lane_1 in cutlass.range_constexpr(8):")
    assert stores[0].count("_cute_store_u16_vec(") == 2
    # One packet a thread: no lane loop to fold, and the two packet stores
    # stand behind the V-loop that fills their lists, the last of the lane.
    assert "cutlass.range_constexpr(8)" not in single
    filled = single.rindex(".append(")
    assert single.rindex("_cute_grouped_reduce_shared_two_stage(") < filled
    assert single.count("_cute_store_u16_vec(") == 2
    assert filled < single.index("_cute_store_u16_vec(out.iterator")
    assert filled < single.index("_cute_store_u16_vec(negated.iterator")


@skipIfRefEager("generates code")
@pytest.mark.parametrize(
    ("vec", "extra"),
    [
        pytest.param(8, {}, id="guarded-packet"),
        pytest.param(
            4, {"cute_store_packet_tiers": True, "cute_tail_peel": True}, id="tiers"
        ),
    ],
)
def test_a_guarded_packet_store_behind_the_reductions_keeps_the_fold(
    vec: int, extra: dict[str, bool]
) -> None:
    """Packets whose rows end inside one (4090 columns): the store behind
    the reductions is an ``if`` over the packet store and the element loop
    with its own masks.  That ``if`` is the store's, not a lane's guarded
    packets: the reductions fold once per trip and the ``if`` runs in the
    lane loop behind them."""
    kernel = helion.kernel(online_softmax_rows_copy, backend="cute", static_shapes=True)
    with mock_cuda_unavailable(), cpu_render_target():
        bound = cpu_bind(kernel, copy_inputs("cpu"))
        code = bound.to_code(copy_config(vec, **extra))
    trips = [
        node
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and node.target.id == "tile_offset_1"
        and any("_cute_store_u16_vec(" in ast.unparse(stmt) for stmt in node.body)
    ]
    assert trips
    for trip in trips:
        top = [ast.unparse(stmt) for stmt in trip.body]
        reduces = [
            index
            for index, text in enumerate(top)
            if "_cute_grouped_reduce_warp(" in text
        ]
        assert len(reduces) == 2
        # (folded: no reduction is left inside a lane loop)
        assert all(top[index].startswith(("amax = ", "sum_1 = ")) for index in reduces)
        stores = [
            index for index, text in enumerate(top) if "_cute_store_u16_vec(" in text
        ]
        assert len(stores) == 1 and stores[0] > reduces[-1]
        store = trip.body[stores[0]]
        assert isinstance(store, ast.For)
        assert ast.unparse(store.iter).startswith("cutlass.range_constexpr(")
        guards = [stmt for stmt in store.body if isinstance(stmt, ast.If)]
        assert guards
        assert any(
            isinstance(node, ast.For) for guard in guards for node in ast.walk(guard)
        )


def test_pass_stores_lane_values_once_per_lane_behind_the_reductions() -> None:
    """A store of a lane's value behind the last reduction (``out[tile] =
    amax(tile)``) runs in a lane loop behind the folded reduction and the
    statements after it, with the lane values it reads."""
    body = lane_body("(out.iterator + lane_base_1).store(amax)")
    out = _fold(body)
    loop = out[0]
    assert isinstance(loop, ast.For)
    top = [ast.unparse(stmt) for stmt in loop.body]
    assert top[-2] == "m = v_2"
    assert top[-1] == (
        "for lane_1 in cutlass.range_constexpr(2):\n"
        "    lane_base_1 = tile_offset_1 + (cutlass.Int32(lane_1) * 128 + tid) * 16\n"
        "    (out.iterator + lane_base_1).store(amax)"
    )
    assert sum("_cute_grouped_reduce_shared_two_stage(" in text for text in top) == 1


def test_pass_rejects_a_store_in_a_lane_body_that_binds_its_lane_variable() -> None:
    """``lane_1 = 0`` in the lane body reads no lane value: the fold would
    run it once, ahead of its loops and of the trailing loop, which bind
    the lane variable lane by lane, where in place every lane runs with 0.
    The twin binds another name."""
    head = (
        "        lane_base_1 = tile_offset_1 + (cutlass.Int32(lane_1) * 128 + tid) * 16\n"
        "        vec = _lane_unroll_loads_0[lane_1]"
    )
    source = ast.unparse(
        ast.Module(
            body=lane_body("(out.iterator + lane_base_1).store(amax)"),
            type_ignores=[],
        )
    )
    assert source.count(head) == 1
    with pytest.raises(exc.BackendUnsupported, match="lane_1 is bound again"):
        _fold(ast.parse(source.replace(head, "        lane_1 = 0\n" + head)).body)
    (loop,) = _fold(ast.parse(source.replace(head, "        k = 0\n" + head)).body)
    assert ".store(amax)" in ast.unparse(loop)


def _packet_store_body(start: str = "vals = []", extra: str = "") -> list[ast.stmt]:
    """``_lane_body`` with a packet store of the lane's elements behind the
    reduction, its lanes collected in a list the body starts (the form
    ``affine_vector_io`` gives a store whose alignment is proven)."""
    source = (
        ast.unparse(ast.Module(body=lane_body(extra), type_ignores=[]))
        .replace(
            "        acc = cutlass.Float32(float('-inf'))\n",
            f"        {start}\n        acc = cutlass.Float32(float('-inf'))\n",
        )
        .replace(
            "        m = v_2",
            "        for vec_lane_1 in cutlass.range_constexpr(16):\n"
            "            v_0 = cutlass.Float32(cutlass.Uint16(vec[vec_lane_1]).bitcast(cutlass.BFloat16))\n"
            "            vals.append(cutlass.BFloat16(v_0 - amax).bitcast(cutlass.Uint16))\n"
            "        _cute_store_u16_vec(out.iterator + lane_base_1, vals)\n"
            "        m = v_2",
        )
    )
    assert "vals.append(" in source and start in source
    return ast.parse(source).body


def test_pass_starts_a_packet_stores_lane_list_once_per_lane() -> None:
    """The list that collects a packet store's lanes is started in the lane
    loop of the store, not once before the folds (every lane would append to
    it), and the fold of the reduction is not run again for the store."""
    body = _packet_store_body()
    out = _fold(body)
    loop = out[0]
    assert isinstance(loop, ast.For)
    top = [ast.unparse(stmt) for stmt in loop.body]
    assert top[-2] == "m = v_2"
    assert not any(text == "vals = []" for text in top)
    assert top[-1] == (
        "for lane_1 in cutlass.range_constexpr(2):\n"
        "    lane_base_1 = tile_offset_1 + (cutlass.Int32(lane_1) * 128 + tid) * 16\n"
        "    vec = _lane_unroll_loads_0[lane_1]\n"
        "    vals = []\n"
        "    for vec_lane_1 in cutlass.range_constexpr(16):\n"
        "        v_0 = cutlass.Float32(cutlass.Uint16(vec[vec_lane_1]).bitcast(cutlass.BFloat16))\n"
        "        vals.append(cutlass.BFloat16(v_0 - amax).bitcast(cutlass.Uint16))\n"
        "    _cute_store_u16_vec(out.iterator + lane_base_1, vals)"
    )


@pytest.mark.parametrize(
    "start, extra, reason",
    [
        # A list the body does not start empty.
        ("vals = [amax0]", "", "does not start empty"),
        # A list something else reads.
        ("vals = []", "count = len(vals)", "does not start empty"),
    ],
)
def test_pass_rejects_a_packet_store_list_it_cannot_restart(
    start: str, extra: str, reason: str
) -> None:
    body = _packet_store_body(start, extra)
    with pytest.raises(exc.BackendUnsupported, match=reason):
        _fold(body)


def test_pass_rejects_a_store_of_lane_values_before_the_last_reduction() -> None:
    """Only stores behind the last reduction move behind the folds."""
    source = ast.unparse(ast.Module(body=lane_body(), type_ignores=[])).replace(
        "        acc = cutlass.Float32(float('-inf'))\n",
        "        (out.iterator + lane_base_1).store(strided_lane)\n"
        "        acc = cutlass.Float32(float('-inf'))\n",
    )
    body = ast.parse(source).body
    with pytest.raises(exc.BackendUnsupported, match="not a pure register computation"):
        _fold(body)


@pytest.mark.parametrize(
    "extra, consumer, reason",
    [
        # A lane-invariant load behind the store would run ahead of it.
        (
            "(out.iterator + lane_base_1).store(amax)",
            "m = (out + tile_offset_1).load()",
            "follows a store",
        ),
        # So would a subscript of a tensor, which lowers to a load.
        (
            "(out.iterator + lane_base_1).store(amax)",
            "m = out[tile_offset_1]",
            "follows a store",
        ),
        # So would a barrier.
        (
            "(out.iterator + lane_base_1).store(amax)\n        cute.arch.sync_threads()",
            "m = v_2",
            "follows a store",
        ),
        # A name bound under a condition has no certain definition.
        (
            (
                "if lane_1 == 1:\n            vec = _lane_unroll_loads_0[0]\n"
                "            (out.iterator + 1).store(vec[1])"
            ),
            "(out.iterator + lane_base_1).store(vec[0])",
            "bound under a condition",
        ),
        # A lane name the body also binds once for all lanes.
        (
            "lane_base_1 = tile_offset_1",
            "(out.iterator + lane_base_1).store(amax)",
            "bound per lane and once for all",
        ),
    ],
)
def test_pass_rejects_stores_it_cannot_place_behind_the_folds(
    extra: str, consumer: str, reason: str
) -> None:
    body = lane_body(extra, consumer)
    with pytest.raises(exc.BackendUnsupported, match=reason):
        _fold(body)


_STORE_LOOP = (
    "for j in cutlass.range_constexpr(2):\n"
    "            (out.iterator + lane_base_1 + j).store(amax)"
)


@pytest.mark.parametrize(
    "extra, consumer",
    [
        # A statement for all lanes behind the loop reads its target: run
        # ahead of the trailing loop, it would read a ``j`` nothing has bound.
        (_STORE_LOOP, "m = cutlass.Float32(j)"),
        (f"{_STORE_LOOP}\n        n = cutlass.Float32(j)", "m = v_2"),
        # A second store reads the target the loop left.
        (
            f"{_STORE_LOOP}\n        (out.iterator + lane_base_1 + 64 + j).store(amax)",
            "m = v_2",
        ),
        # The target of a loop that feeds the reduction, read by the store.
        ("(out.iterator + lane_base_1 + vec_lane_1).store(amax)", "m = v_2"),
    ],
    ids=["carried", "for all lanes", "second store", "another loop's target"],
)
def test_pass_rejects_a_store_beside_a_loop_target_read_outside_its_loop(
    extra: str, consumer: str
) -> None:
    """A ``for`` binds its target, which the pass's reads and writes of a
    statement leave out.  The trailing loop is formed only where no target
    of the lane body's loops is read outside the loop that binds it: the
    checks of the names the loop binds then need not follow a target."""
    with pytest.raises(exc.BackendUnsupported, match="is read outside that loop"):
        _fold(lane_body(extra, consumer))
    out = _fold(lane_body(_STORE_LOOP, "m = v_2"))
    trailing = ast.unparse(out[0].body[-1])  # type: ignore[attr-defined]
    assert trailing.startswith("for lane_1 in cutlass.range_constexpr(2):")
    assert "for j in cutlass.range_constexpr(2):" in trailing


def test_pass_takes_a_branch_that_stores_nothing_for_register_work() -> None:
    """A branch on lane values that stores nothing is no trailing store: it
    is register work of a lane body with an ``if`` of its own, and a name
    it binds that nothing reads is dropped with it."""
    out = _fold(lane_body("if lane_1 == 1:\n            keep = v_2", "m = v_2"))
    code = ast.unparse(ast.Module(body=out, type_ignores=[]))
    assert "keep" not in code
    assert code.count("for lane_1 in cutlass.range_constexpr(2):") == 2
    assert code.rstrip().endswith("m = v_2")


_REGISTER_BRANCH = "if lane_1 == 1:\n            keep = v_2"
_STORE = "(out.iterator + lane_base_1).store(amax)"


@pytest.mark.parametrize(
    "extra",
    [
        pytest.param(f"{_REGISTER_BRANCH}\n        {_STORE}", id="branch-store"),
        pytest.param(f"{_STORE}\n        {_REGISTER_BRANCH}", id="store-branch"),
        pytest.param(
            f"{_REGISTER_BRANCH}\n"
            "        if lane_base_1 % 16 == 0:\n"
            f"            {_STORE}\n"
            "        else:\n"
            "            (out.iterator + lane_base_1 + 1).store(amax)",
            id="branch-guarded-store",
        ),
    ],
)
def test_pass_refuses_a_store_beside_a_branch_of_register_work(extra: str) -> None:
    """A lane body with a branch of register work takes the analysis of a
    lane's guarded packets, which is of register work alone: a store behind
    its reductions is an effect of a lane, not a trailing store.  (Each
    form folds alone: the two tests above.)"""
    with pytest.raises(exc.BackendUnsupported, match="not a pure register computation"):
        _fold(lane_body(extra))


def test_pass_refuses_a_store_behind_the_reductions_of_guarded_packets() -> None:
    """A lane whose packets are folded under a guard (a zero lane where the
    packet would leave the row): the reduction folds, and not with a store
    behind it."""

    def guarded(extra: str) -> list[ast.stmt]:
        body = lane_body(extra)
        lanes = body[0].body[-1]  # type: ignore[attr-defined]
        position = next(
            index for index, stmt in enumerate(lanes.body) if isinstance(stmt, ast.For)
        )
        guard = ast.parse(
            "if lane_base_1 < 16000:\n    pass\n"
            "else:\n    acc = cute.arch.fmax(acc, cutlass.Float32(0), nan=True)"
        ).body[0]
        assert isinstance(guard, ast.If)
        guard.body = [lanes.body[position]]
        lanes.body[position] = guard
        return ast.parse(ast.unparse(ast.Module(body=body, type_ignores=[]))).body

    code = ast.unparse(ast.Module(body=_fold(guarded("")), type_ignores=[]))
    assert code.count("_cute_grouped_reduce_shared_two_stage(") == 1
    assert "_fold_parts_1.append(acc)" in code
    with pytest.raises(exc.BackendUnsupported, match="not a pure register computation"):
        _fold(guarded(_STORE))


def test_pass_reads_registers_behind_a_store() -> None:
    """A subscript of a packet list reads no memory: it may stay ahead of
    the trailing loop."""
    body = lane_body(
        "(out.iterator + lane_base_1).store(amax)", "m = _lane_unroll_loads_0[0][0]"
    )
    out = _fold(body)
    top = [ast.unparse(stmt) for stmt in out[0].body]  # type: ignore[attr-defined]
    assert top[-2] == "m = _lane_unroll_loads_0[0][0]"
    assert top[-1].startswith("for lane_1 in cutlass.range_constexpr(2):")


def test_pass_sees_a_stores_read_of_a_name_its_other_branch_binds() -> None:
    """The ``else`` branch reads ``vec`` although the other branch binds it:
    the statement reads a name it also writes, which the trailing loop
    cannot replay (without the read taken per path the lane's own ``vec``
    would be left out of the loop and the body accepted)."""
    body = lane_body(
        "if lane_1 == 1:\n            vec = _lane_unroll_loads_0[0]\n"
        "            (out.iterator + 1).store(vec[1])\n"
        "        else:\n            (out.iterator + lane_base_1).store(vec[0])"
    )
    with pytest.raises(exc.BackendUnsupported, match="carried across the lanes"):
        _fold(body)


def test_pass_compares_a_stores_reads_through_the_final_rename() -> None:
    """``next_m`` is the loop-output name of ``m``: once renamed, the write
    behind the store would run ahead of the trailing loop's read of ``m``."""
    body = lane_body("(out.iterator + lane_base_1).store(m)", "next_m = v_2")
    out = _fold(body)
    assert "(out.iterator + lane_base_1).store(m)" in ast.unparse(out[0])
    body = lane_body("(out.iterator + lane_base_1).store(m)", "next_m = v_2")
    with pytest.raises(exc.BackendUnsupported, match="has another name"):
        _fold(body, {"next_m": "m"})
    # The walk to the store's definitions too: ``new_base`` becomes the
    # lane base the store reads, bound once for all lanes behind the per-lane
    # binding.
    body = lane_body(
        "new_base = tile_offset_1", "(out.iterator + lane_base_1).store(amax)"
    )
    with pytest.raises(exc.BackendUnsupported, match="bound per lane and once"):
        _fold(body, {"new_base": "lane_base_1"})
    # Which statements are per lane is decided on the names as written, so
    # a lane value read under another name rejects the config.
    body = lane_body(
        "saved = other_vec[0]", "(out.iterator + lane_base_1).store(saved)"
    )
    with pytest.raises(exc.BackendUnsupported, match="has another name"):
        _fold(body, {"other_vec": "vec"})


def test_pass_takes_a_pulled_in_statements_reads_on_every_path() -> None:
    """The loop pulled in for the store reads ``m`` on lane 0 only: the
    redefinition behind the store still counts."""
    body = lane_body(
        "for j in cutlass.range_constexpr(1):\n"
        "            if lane_1 == 1:\n                m = 10\n"
        "            saved = m\n"
        "        (out.iterator + lane_base_1).store(saved)",
        "m = 42",
    )
    with pytest.raises(exc.BackendUnsupported, match="redefines after it|bound"):
        _fold(body)


@pytest.mark.parametrize(
    "consumer",
    [
        # CuTe's ``pointer[k]`` is ``(pointer + k).load()``.
        "m = out.iterator[tile_offset_1]",
        # A list that holds a tensor.
        "m = views[0][tile_offset_1]",
        # What a call returns, here a pointer: only the components of the
        # device's indices are known to read no memory.
        "m = max(out.iterator, out.iterator)[tile_offset_1]",
    ],
)
def test_pass_takes_unproven_subscripts_behind_a_store_for_loads(
    consumer: str,
) -> None:
    body = lane_body("(out.iterator + lane_base_1).store(amax)", consumer)
    body.insert(0, ast.parse("views = [out]").body[0])
    with pytest.raises(exc.BackendUnsupported, match="follows a store"):
        _fold(body)


def test_pass_keeps_a_store_apart_from_the_memory_its_lanes_are_read_from() -> None:
    """The trailing loop loads a lane's packet after the lanes before it
    stored: the store's tensor has to be proven disjoint from every other
    tensor of the kernel, the load's among them."""
    source = "(out.iterator + lane_base_1).store((x.iterator + lane_base_1).load())"
    for disjoint, accepted in (((), False), ((frozenset({"x", "out"}),), True)):
        body = lane_body(source)
        memory = MemoryFacts(
            tensors=frozenset({"x", "out"}),
            disjoint=disjoint,
            registers=register_names(body),
            written=frozenset(),
        )
        if accepted:
            out = _fold(body, None, memory)
            assert source in ast.unparse(out[0])
        else:
            with pytest.raises(exc.BackendUnsupported, match="not proven disjoint"):
                _fold(body, None, memory)


def test_pass_keeps_a_store_apart_from_the_memory_its_packets_were_loaded_from() -> (
    None
):
    """The load phase reads every lane's packet ahead of the folds, so the
    trailing loop reads registers, and behind the fold no reduction stands
    between a lane's load and its store.  The store's tensor has to be
    proven disjoint from every other tensor of the kernel, the argument the
    packets were loaded from among them, or be the kernel's one tensor (a
    thread stores the elements of its own packets).  A packet from
    elsewhere (a shared-memory stage) names no tensor argument, and the
    kernel's tensors are held against the store all the same."""
    source = "(out.iterator + lane_base_1).store(cutlass.Uint16(vec[0]))"
    apart = (frozenset({"x", "out"}),)
    for loaded, stored, disjoint, accepted in (
        ("x.iterator", "out", (), False),
        ("x.iterator", "out", apart, True),
        ("x.iterator", "x", (), True),
        ("ptr", "out", (), False),
        ("ptr", "out", apart, True),
    ):
        text = ast.unparse(lane_body(source.replace("out", stored)))
        body = ast.parse(
            text.replace("ptr + lane_base_1", f"{loaded} + lane_base_1")
        ).body
        memory = MemoryFacts.of(
            body, frozenset({"x", stored}), disjoint, written=frozenset()
        )
        if accepted:
            out = _fold(body, None, memory)
            assert source.replace("out", stored) in ast.unparse(out[0])
        else:
            with pytest.raises(exc.BackendUnsupported, match="not proven disjoint"):
                _fold(body, None, memory)


def test_pass_keeps_a_store_apart_from_the_packets_its_reductions_alone_read() -> None:
    """A store behind the reductions that reads none of the packets (it
    stores the tile's maximum) is held against them all the same: the
    thread barriers order a tile's loads against its stores through
    one tensor name only.  The store's tensor has to be proven disjoint
    from every other tensor of the kernel, or be its one tensor.  A load
    in the lane body through the stored argument, read by the reduction
    alone, keeps the fold out as well."""
    source = "(out.iterator + lane_base_1).store(amax)"
    apart = (frozenset({"x", "out"}),)
    for loaded, stored, disjoint, accepted in (
        ("x.iterator", "out", (), False),
        ("x.iterator", "out", apart, True),
        ("x.iterator", "x", (), True),
        ("ptr", "out", (), False),
        ("ptr", "out", apart, True),
    ):
        text = ast.unparse(lane_body(source.replace("out", stored)))
        body = ast.parse(
            text.replace("ptr + lane_base_1", f"{loaded} + lane_base_1")
        ).body
        memory = MemoryFacts.of(
            body, frozenset({"x", stored}), disjoint, written=frozenset()
        )
        if accepted:
            out = _fold(body, None, memory)
            assert source.replace("out", stored) in ast.unparse(out[0])
        else:
            with pytest.raises(exc.BackendUnsupported, match="not proven disjoint"):
                _fold(body, None, memory)
    text = ast.unparse(lane_body(source)).replace("ptr + lane", "x.iterator + lane")
    lanes = "cutlass.Uint16(vec[vec_lane_1]).bitcast(cutlass.BFloat16)"
    assert lanes in text
    body = ast.parse(
        text.replace(lanes, "(out.iterator + lane_base_1 + vec_lane_1).load()")
    ).body
    with pytest.raises(exc.BackendUnsupported, match="may write memory"):
        _fold(
            body,
            None,
            MemoryFacts.of(body, frozenset({"x", "out"}), apart, written=frozenset()),
        )


# A lane body that loads its packet itself (no load phase ahead of the lane
# loop), reduces it and stores one of its elements behind the reduction.
_PACKET_IN_THE_LANE_BODY = """
for tile_offset_1 in range(0, 16384, 4096):
    for lane_1 in cutlass.range_constexpr(2):
        lane_base_1 = tile_offset_1 + (cutlass.Int32(lane_1) * 128 + tid) * 16
        vec = cute.arch.load(LOADED.iterator + lane_base_1 + SHIFT, ir.VectorType.get([16], cutlass.Uint16.mlir_type))
        strided_lane = cutlass.Int32(cute.arch.thread_idx()[0])
        acc = cutlass.Float32(float('-inf'))
        for vec_lane_1 in cutlass.range_constexpr(16):
            v_0 = cutlass.Float32(cutlass.Uint16(vec[vec_lane_1]).bitcast(cutlass.BFloat16))
            acc = cute.arch.fmax(acc, v_0, nan=True)
        red = _cute_grouped_reduce_shared_two_stage(acc, 'max', cutlass.Float32(float('-inf')), strided_lane, strided_lane % 128, 0, pre=1, group_span=128, group_count=1)
        amax = cutlass.Float32(red)
        v_2 = cute.math.max(cutlass.Float32(m), cutlass.Float32(amax), propagate_nan=True)
        (STORED.iterator + lane_base_1).store(cutlass.Uint16(vec[0]))
        m = v_2
"""  # noqa: B950


@pytest.mark.parametrize(
    ("loaded", "stored", "shift", "accepted"),
    [("x", "out", 0, True), ("x", "x", 0, False), ("x", "x", 8, False)],
)
def test_pass_keeps_a_store_apart_from_a_packet_the_lane_body_loads(
    loaded: str, stored: str, shift: int, accepted: bool
) -> None:
    """The trailing lane loop loads such a packet again, behind the lanes
    before it and the other threads' stores.  Through another tensor that
    is proven apart the fold is taken and the packet loaded twice; through
    the stored tensor, the thread's own elements or another thread's, it
    is refused."""
    text = _PACKET_IN_THE_LANE_BODY.replace("LOADED", loaded)
    body = ast.parse(text.replace("STORED", stored).replace("SHIFT", str(shift))).body
    memory = MemoryFacts.of(
        body, frozenset({"x", "out"}), (frozenset({"x", "out"}),), frozenset({stored})
    )
    if accepted:
        (loop,) = _fold(body, None, memory)
        assert ast.unparse(loop).count("cute.arch.load(") == 2
    else:
        with pytest.raises(exc.BackendUnsupported, match="may write memory"):
            _fold(body, None, memory)


@pytest.mark.parametrize(
    "rebinding",
    [
        "x = out",
        "for x in (out,):\n    pass",
        "x, n = (out, 0)",
        "x._iterator = out.iterator",
        "for x._iterator in (out.iterator,):\n    pass",
    ],
)
def test_pass_takes_a_tensor_arguments_name_bound_again_for_no_tensor(
    rebinding: str,
) -> None:
    """A packet of ``x`` behind a statement of the kernel that binds ``x``
    to ``out``, or that stores ``out``'s pointer to the field behind
    ``x.iterator``, is a packet of the stored tensor, which the trailing
    lane loop would load again behind the stores of the lanes before: the
    kernel's facts name no stored tensor, and the store is rejected."""
    text = _PACKET_IN_THE_LANE_BODY.replace("LOADED", "x").replace("STORED", "out")
    text = text.replace("SHIFT", "8").strip()
    tensors = frozenset({"x", "out"})

    def fold(head: str) -> list[ast.stmt]:
        kernel = ast.parse(head + text).body
        memory = MemoryFacts.of(kernel, tensors, (tensors,), frozenset({"out"}))
        return _fold(kernel[-1:], None, memory)

    (loop,) = fold("")
    assert ast.unparse(loop).count("cute.arch.load(") == 2
    with pytest.raises(exc.BackendUnsupported, match="not proven disjoint"):
        fold(rebinding + "\n")


def test_pass_keeps_two_stores_apart_that_it_would_run_lane_by_lane() -> None:
    """The trailing loop runs both stores of a lane ahead of the next
    lane's, where the program finishes the first store of a tile before it
    begins the second: an element that both write (two views of one
    buffer) would keep the later lane's value.  Each stored tensor has to
    be proven disjoint from every other tensor of the kernel, the other
    stored one among them; two stores through one tensor are told apart by
    their subscripts, which is the thread barriers' check."""
    first = "(out.iterator + lane_base_1).store(amax)"
    apart = (frozenset({"out", "negated"}),)
    for second, disjoint, accepted in (
        ("(negated.iterator + lane_base_1).store(-amax)", (), False),
        ("(negated.iterator + lane_base_1).store(-amax)", apart, True),
        ("(out.iterator + lane_base_1).store(-amax)", (), True),
        # A store to one of the two, chosen per thread.
        (
            (
                "((negated.iterator + lane_base_1) if tid else "
                "(out.iterator + lane_base_1)).store(-amax)"
            ),
            (),
            False,
        ),
    ):
        body = lane_body(f"{first}\n        {second}")
        memory = MemoryFacts(
            tensors=frozenset({"out", "negated"} if "negated" in second else {"out"}),
            disjoint=disjoint,
            registers=register_names(body),
            written=frozenset(),
        )
        if accepted:
            loop = _fold(body, None, memory)[0]
            assert isinstance(loop, ast.For)
            trailing = ast.unparse(loop.body[-1])
            assert trailing.startswith("for lane_1 in cutlass.range_constexpr(2):")
            assert trailing.index(first) < trailing.index(second)
        else:
            with pytest.raises(exc.BackendUnsupported, match="not proven disjoint"):
                _fold(body, None, memory)


@pytest.mark.parametrize(
    "extra, consumer, reason",
    [
        # A store to memory that is no tensor argument (a register cache
        # could be read back as a register).
        ("(ptr + lane_base_1).store(amax)", "m = v_2", "not proven disjoint"),
        # A subscript store and an atomic are no trailing stores.
        ("out[lane_base_1] = amax", "m = v_2", "not a pure register computation"),
        (
            "cute.arch.atomic_add(out.iterator + lane_base_1, amax)",
            "m = v_2",
            "not a pure register computation",
        ),
        # A read through a load helper the relocation proof accepts only as
        # a load.
        (
            "(out.iterator + lane_base_1).store(amax)",
            "m = operator.getitem(out, tile_offset_1)",
            "follows a store",
        ),
        # A name the trailing loop binds that is bound once for all lanes
        # behind it: the loop's value would survive.
        (
            (
                "if lane_1 == 0:\n            k = 10\n"
                "            (out.iterator + lane_base_1).store(k)"
            ),
            "k = 42",
            "bound once for all lanes too",
        ),
    ],
)
def test_pass_rejects_what_the_memory_and_name_rules_do_not_cover(
    extra: str, consumer: str, reason: str
) -> None:
    body = lane_body(extra, consumer)
    with pytest.raises(exc.BackendUnsupported, match=reason):
        _fold(body)


def test_pass_keeps_the_trailing_loop_to_the_stores() -> None:
    """A carried update the fold has run, a lane value kept for a reader
    outside the loop, and a register filled by index are not replayed
    beside a store."""
    carried = ast.unparse(ast.Module(body=lane_body(), type_ignores=[])).replace(
        "        acc = cutlass.Float32(float('-inf'))\n",
        "        carry = carry + lane_1\n        acc = cutlass.Float32(float('-inf'))\n",
    )
    carried = carried.replace(
        "        m = v_2",
        "        (out.iterator + lane_base_1).store(carry)\n        m = v_2",
    )
    body = ast.parse(carried).body
    with pytest.raises(exc.BackendUnsupported, match="carried across the lanes"):
        _fold(body)
    body = lane_body(
        "keep = cutlass.Float32(lane_1)\n"
        "        (out.iterator + lane_base_1).store(amax)"
    )
    body.append(ast.parse("after = keep").body[0])
    with pytest.raises(exc.BackendUnsupported, match="kept beside a store"):
        _fold(body)
    indexed = ast.parse(
        "views = []\nviews.append(cutlass.Float32(0))\nviews[0] = out"
    ).body
    assert "views" not in register_names(indexed)


def test_a_scalar_load_with_a_cache_hint_is_no_register() -> None:
    """``cute.arch.load`` is the path of a packet load and of a scalar load
    with a cache hint.  The packet is a register, and so is one that a helper
    loads with a hint or under a mask; the scalar binds a value, and where the
    final rename folds it with a carry's other spellings the kernel keeps its
    register names."""
    packet = "ir.VectorType.get([8], cutlass.Uint16.mlir_type)"
    body = ast.parse(
        f"p = cute.arch.load(x.iterator + k, {packet}, cop='cs')\n"
        "s = cute.arch.load(x.iterator + k, cutlass.Float32, cop='cs')\n"
        "t = cute.arch.load(x.iterator + k, cutlass.Uint32)\n"
        "u = cute.arch.load(x.iterator + k)\n"
        "c = cute.make_rmem_tensor(4, cutlass.Float32)\n"
        "s_next = cute.math.max(s, cutlass.Float32(p[0]))"
    ).body
    assert register_names(body, {"x"}) == {"p", "c"}
    helpers = ast.parse(
        f"h = _cute_load_l1_l2_evict_first(x.iterator + k, {packet})\n"
        f"m = _cute_load_v16b_if(x.iterator + k, in_range, {packet})"
    ).body
    assert register_names(helpers, {"x"}) == {"h", "m"}
    facts = MemoryFacts.of(body, frozenset({"x"}), [], frozenset(), {"s_next": "s"})
    assert facts.registers == {"p", "c"}
    assert (
        MemoryFacts.of(
            body, frozenset({"x"}), [], frozenset(), {"s_next": "p"}
        ).registers
        == frozenset()
    )


def test_a_subscript_of_a_call_that_is_no_device_index_reads_memory() -> None:
    """``max(p, q)[k]`` subscripts whatever the call returns (a pointer:
    CuTe's ``pointer[k]`` is a load); only the components of the device's
    indices (``cute.arch.thread_idx()[0]``) are known to read none."""
    facts = MemoryFacts(tensors=frozenset({"x", "out"}), written=frozenset())
    pointer = ast.parse("m = max(out.iterator, out.iterator)[tile_offset_1]")
    assert facts.reads(pointer) == [None]
    view = ast.parse("m = cute.make_tensor(out.iterator, layout)[0]")
    assert facts.reads(view) == [None]
    index = ast.parse("m = cute.arch.thread_idx()[0] + cute.arch.block_idx()[1]")
    assert facts.reads(index) == []


def test_memory_facts_take_an_address_from_its_base() -> None:
    """A gathered offset names the tensor its index is loaded from, not the
    one the address points into; an unknown base may point anywhere."""
    facts = MemoryFacts(tensors=frozenset({"out", "ids"}), written=frozenset())
    gather = ast.parse("(p + (ids.iterator + lane).load()).load()").body[0]
    assert facts.reads(gather) == [None, frozenset({"ids"})]
    direct = ast.parse("(out.iterator + (ids.iterator + lane).load()).load()").body[0]
    assert facts.reads(direct) == [frozenset({"out"}), frozenset({"ids"})]
    assert facts.stores(ast.parse("out[i] = v").body[0]) == [frozenset({"out"})]
    assert not facts.stores_proven_apart([ast.parse("cache[i] = v").body[0]])
    # A list bound to a second name is no list of registers.
    body = ast.parse("views = []\nalias = views\nalias.append(out)").body
    assert "views" not in register_names(body)
    body = ast.parse("views = alias = []\nalias.append(out)").body
    assert not {"views", "alias"} & register_names(body)
    # Nor is one a pointer is appended to through a ``cutlass`` call, or
    # that is used as a value where the same node object is also a
    # subscript's base.
    body = ast.parse("views = []\nviews.append(cutlass.make_ptr(out))").body
    assert "views" not in register_names(body)
    body = ast.parse("views = []\nm = views[0]\nkeep(holder)").body
    shared = body[1].value.value  # type: ignore[attr-defined]
    body[2].value.args[0] = shared  # type: ignore[attr-defined]
    assert "views" not in register_names(body)
    # Nor is one that sits in another container.
    body = ast.parse("views = []\nholders = [views]\nholders[0].append(out)").body
    assert "views" not in register_names(body)
    # A tensor argument holds its tensor at entry: an alias and the argument
    # bound to each other do not vouch for one another, and a subscript of
    # the alias is a read of memory.
    body = ast.parse("p = x\nx = p").body
    registers = register_names(body, {"x"})
    assert not {"p", "x"} & registers
    facts = MemoryFacts(
        tensors=frozenset({"x", "out"}), registers=registers, written=frozenset()
    )
    assert facts.reads(ast.parse("v = p[3 - lane]").body[0]) == [None]
    store = ast.parse("(x.iterator + lane).store(v)").body[0]
    read = ast.parse("v = p[3 - lane]").body[0]
    assert facts.reads_a_stored_tensor([read], [store])
    assert not facts.reads_a_stored_tensor([read], [])
    # A packet a helper loads is a read too, of memory its call does not
    # name; a read through another argument is none of the stored tensor.
    vector = "ir.VectorType.get([4], cutlass.Float32.mlir_type)"
    helper = min(MASKED_PACKET_LOAD_HELPER_NAMES)
    masked = ast.parse(f"pk = {helper}(x.iterator + lane, mask, {vector})").body[0]
    assert facts.reads(masked) == [None]
    assert facts.reads_a_stored_tensor([masked], [store])
    elsewhere = ast.parse("(out.iterator + lane).store(v)").body[0]
    plain = ast.parse("v = (x.iterator + lane).load()").body[0]
    assert facts.reads_a_stored_tensor([plain], [store])
    assert not facts.reads_a_stored_tensor([plain], [elsewhere])
    # So are a packet loaded by ``cute.arch.load`` and a realigned one, of
    # the tensor their pointer names.
    packet = ast.parse(f"pk = cute.arch.load(x.iterator + lane, {vector})").body[0]
    realigned = ast.parse(
        f"pk = {REALIGNED_PACKET_LOAD}(x.iterator + lane, lane & 3, 4, cutlass.Uint32)"
    ).body[0]
    for load in (packet, realigned):
        assert facts.reads(load) == [frozenset({"x"})]
        assert facts.reads_a_stored_tensor([load], [store])
        assert not facts.reads_a_stored_tensor([load], [elsewhere])


def _device_function(**parameters: object) -> Any:
    """A stand-in for a device function of the tensor arguments ``x`` and
    ``out`` whose device IR stores nothing, with ``parameters`` set on it,
    on its code generator or on that one's CuTe state, whichever holds the
    name."""
    arguments = [TensorArg(name, torch.empty(4), name) for name in ("x", "out")]
    state = SimpleNamespace(wrapper_plans=[], partial_sums=[])
    codegen = SimpleNamespace(codegen_graphs=[], backend_state=state, _extra_params=[])
    fn = SimpleNamespace(
        variable_renames=dict,
        arguments=[*arguments, SymbolArgument("n", "4")],
        _tensor_args={argument.fake_value: argument for argument in arguments},
        codegen=codegen,
        wrapper_only_params=[],
        sourceless_prologue_params=set(),
        _scratch_args=[],
        _tensor_descriptor_args={},
    )
    codegen.device_function = fn
    for name, value in parameters.items():
        (holder,) = (holder for holder in (fn, codegen, state) if hasattr(holder, name))
        setattr(holder, name, value)
    return fn


@pytest.mark.parametrize(
    "parameter",
    [
        "wrapper_plans",
        "wrapper_only_params",
        "_extra_params",
        "sourceless_prologue_params",
        "_scratch_args",
        "_tensor_descriptor_args",
        "partial_sums",
    ],
)
def test_device_memory_facts_are_of_a_function_that_takes_its_tensor_arguments_alone(
    parameter: str,
) -> None:
    """The proof is about the device function's tensor arguments.  A
    function that takes a tensor under another name (a host wrapper plan's
    parameter, a tensor descriptor, a scratch buffer, an output a generated
    epilogue writes) reaches memory the proof would not be about: its
    stored tensors are not known and nothing is proven apart."""
    apart = [frozenset({"x", "out"})]
    body = ast.parse("kept = cute.make_rmem_tensor(4, cutlass.Float32)").body
    # (a binding's own launches: what the bind proved holds of every call)
    with CompileEnvironment(torch.device("cpu"), helion.Settings(backend="cute")):
        facts = device_memory_facts(_device_function(), apart, body)
        assert facts.tensors == {"x", "out"} and facts.registers == {"kept"}
        assert facts.written == frozenset() and facts.disjoint == apart
        assert facts.proven_apart(["out"])
        assert not device_memory_facts(_device_function(), [], body).proven_apart(
            ["out"]
        )
        taken = _device_function(**{parameter: ["p"]})
        facts = device_memory_facts(taken, apart, body)
    assert facts.written is None and facts.tensors == {"x", "out"}
    assert not facts.proven_apart(["out"]) and not facts.proven_apart()


def test_device_memory_facts_read_the_statements_with_the_final_renames() -> None:
    """The function's rename groups reach ``MemoryFacts.of``: a name that
    the final rename folds into a tensor argument's is a binding of it."""
    apart = [frozenset({"x", "out"})]
    body = ast.parse("next_x = out").body
    with CompileEnvironment(torch.device("cpu"), helion.Settings(backend="cute")):
        assert device_memory_facts(_device_function(), apart, body).proven_apart()
        folded = _device_function(variable_renames=lambda: {"next_x": "x"})
        facts = device_memory_facts(folded, apart, body)
    assert facts.written is None and not facts.proven_apart()


def test_a_tensor_argument_that_a_lowering_added_is_no_argument_of_the_proof() -> None:
    """The stored tensors are read off the graphs, which name the tensors
    the kernel was traced with.  A tensor argument that a lowering appended
    on its own (a persistent kernel's grid semaphore, which the grid
    barrier adds into with no graph node) may be stored through unseen:
    the stored tensors of such a function are not known, also where every
    pair of its arguments is given as proven."""
    semaphore = TensorArg("semaphore", torch.empty(4), "semaphore")
    apart = [
        frozenset(pair)
        for pair in (("x", "out"), ("x", "semaphore"), ("out", "semaphore"))
    ]
    with CompileEnvironment(torch.device("cpu"), helion.Settings(backend="cute")):
        fn = _device_function()
        assert device_memory_facts(fn, apart, ()).proven_apart(["out"])
        fn.arguments.append(semaphore)
        facts = device_memory_facts(fn, apart, ())
    assert facts.written is None and facts.tensors == {"x", "out", "semaphore"}
    assert not facts.proven_apart(["out"]) and not facts.proven_apart()


def test_an_element_has_one_index_only_where_rows_lie_apart() -> None:
    """``elements_proven_apart``: the tensors are ``proven_apart`` and no stored one
    overlaps itself.  What overlaps and is only loaded does not count."""
    names = frozenset({"x", "out"})
    apart = MemoryFacts(names, [names], written=frozenset({"out"}))
    assert apart.proven_apart() and not apart.elements_proven_apart()
    held = dataclasses.replace(apart, rows_apart=frozenset({"out"}))
    assert held.elements_proven_apart()
    assert not dataclasses.replace(held, disjoint=()).elements_proven_apart()
    assert not dataclasses.replace(held, written=None).elements_proven_apart()
    assert not dataclasses.replace(held, written=names).elements_proven_apart()


def test_a_stages_facts_are_asked_of_the_environment_whose_code_it_is() -> None:
    """A stage is rendered in an environment of its own, entered while
    its owner's is left (a root of the companion pipeline): its code serves
    the owner's calls.  The pairs its bind proved count where the owner's
    key holds the storage facts the stage's key holds, and where the
    owner's code is held to that key: not in an owner's module that asks no
    call for its storage facts, nor in a binding of the owner's that an
    unversioned bundle may hold."""
    key = runtime_tensor_guards._TENSOR_DISJOINT_MATRIX_SPECIALIZATION_KEY
    settings = helion.Settings(backend="cute")
    owner = CompileEnvironment(torch.device("cpu"), settings)
    stage = CompileEnvironment(torch.device("cpu"), settings)

    def keyed(env: CompileEnvironment, names: tuple[str, ...], facts: object) -> None:
        env.runtime_input_specializations[key] = RuntimeInputSpecialization(
            sources=(), classifier_identity=("matrix", names), classifier=len
        )
        env.bound_runtime_input_specialization_results[key] = facts

    def proven() -> bool:
        with owner, owner.suspend(), stage:
            assert CompileEnvironment.owners() == (owner,)
            facts = device_memory_facts(
                _device_function(), [frozenset({"x", "out"})], ()
            )
            return facts.proven_apart(["out"])

    assert CompileEnvironment.owners() == ()
    # The stage's key is its own: no call is dispatched to it.
    assert not proven()
    keyed(stage, ("x", "out"), (True,))
    assert not proven()
    keyed(owner, ("x", "out", "y"), (True,))
    assert not proven()
    keyed(owner, ("x", "out"), (False,))
    assert not proven()
    keyed(owner, ("x", "out"), (True,))
    assert proven()
    with owner.without_storage_facts():
        assert not proven()
    with owner.graph_buffer_inputs(()):
        assert not proven()
    owner.config_spec.unversioned_aot_owner = True
    assert not proven()
    owner.config_spec.unversioned_aot_owner = False
    assert proven() and CompileEnvironment.owners() == ()


def test_a_stage_of_a_stage_is_asked_of_every_environment_left_for_it() -> None:
    """A stage rendered inside a stage's render (a GEMM's stage inside a
    companion root's) serves the calls of the kernel: ``owners()`` names
    every environment that was left, innermost first, and the rule asks
    each.  With every key holding the stage's storage facts, a graph's
    context or a hold on the outermost environment alone takes the bind's
    proof away."""
    key = runtime_tensor_guards._TENSOR_DISJOINT_MATRIX_SPECIALIZATION_KEY
    settings = helion.Settings(backend="cute")
    kernel, root, stage = (
        CompileEnvironment(torch.device("cpu"), settings) for _ in range(3)
    )
    for env in (kernel, root, stage):
        env.runtime_input_specializations[key] = RuntimeInputSpecialization(
            sources=(), classifier_identity=("matrix", ("x", "out")), classifier=len
        )
        env.bound_runtime_input_specialization_results[key] = (True,)

    def proven() -> bool:
        with kernel, kernel.suspend(), root, root.suspend(), stage:
            assert CompileEnvironment.owners() == (root, kernel)
            assert environments_of_the_code(stage) == (stage, root, kernel)
            facts = device_memory_facts(
                _device_function(), [frozenset({"x", "out"})], ()
            )
            return facts.proven_apart(["out"])

    assert proven()
    with kernel.graph_buffer_inputs(()):
        assert not proven()
    with kernel.without_storage_facts():
        assert not proven()
    kernel.config_spec.unversioned_aot_owner = True
    assert not proven()
    kernel.config_spec.unversioned_aot_owner = False
    with root.graph_buffer_inputs(()):
        assert not proven()
    assert proven() and CompileEnvironment.owners() == ()
    with kernel, kernel.suspend(), root:
        assert CompileEnvironment.owners() == (kernel,)
    assert CompileEnvironment.owners() == ()


@skipIfRefEager("generates code")
def test_the_binds_proof_counts_only_for_the_calls_that_are_held_to_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pairs the rule is given are those proven for every call that
    the code being generated serves (``pairs_proven_for_the_calls``).  Two
    tensors of the caller are apart by the storage spans of the binding's
    key: in the bound kernel's own code every pair with a stored tensor is
    proven, and the stores behind the reductions take their lane loop.  In
    a module exported without its storage facts, in an Inductor graph
    (with and without the graph's copies of the tensors it hands on) and in a
    binding whose code an unversioned bundle may hold, only the pairs
    with the kernel's own allocation are left, and the config is refused
    as the parent refuses every store in a folded lane body.  A kernel
    that stores into its own allocations alone has one code for all."""
    from helion._compiler.cute import lane_memory_order

    seen: list[MemoryFacts] = []
    build = lane_memory_order.device_memory_facts

    def record(*args: object) -> object:
        seen.append(build(*args))
        return seen[-1]

    monkeypatch.setattr(lane_memory_order, "device_memory_facts", record)
    handed = helion.kernel(
        online_softmax_rows_two_copies, backend="cute", static_shapes=True
    )
    x, bias = copy_inputs("cpu")
    stored = {"out", "negated", "lse"}
    tensors = stored | {"x", "bias"}
    with (
        mock_cuda_unavailable(),
        cpu_render_target(reduction_smem_budget_bytes=232448),
    ):
        apart = cpu_bind(handed, (x, bias, torch.empty_like(x), torch.empty_like(x)))
        apart.to_code(copy_config(2))
        assert seen and all(facts.proven_apart() for facts in seen)
        for facts in seen:
            assert facts.tensors == tensors and facts.written == stored
        seen.clear()
        unasked = codes_not_held_to_the_storage_facts(apart)
        assert len(unasked) == 3
        for name, context in unasked.items():
            with (
                context(),
                pytest.raises(exc.BackendUnsupported, match="feeds no reduction"),
            ):
                apart.to_code(copy_config(2))
            assert seen and not any(facts.proven_apart() for facts in seen), name
            for facts in seen:
                # (what no call can hand the kernel under another name)
                assert {pair - {"lse"} for pair in facts.disjoint} == {
                    frozenset({other}) for other in tensors - {"lse"}
                }, name
            seen.clear()
        apart.to_code(copy_config(2))
        assert seen and all(facts.proven_apart() for facts in seen)
        apart.config_spec.unversioned_aot_owner = True
        with pytest.raises(exc.BackendUnsupported, match="feeds no reduction"):
            apart.to_code(copy_config(2))
        seen.clear()
        own = cpu_bind(
            helion.kernel(online_softmax_rows_copy, backend="cute", static_shapes=True),
            (x, bias),
        )
        code = own.to_code(copy_config(2))
        for context in codes_not_held_to_the_storage_facts(own).values():
            with context():
                assert own.to_code(copy_config(2)) == code
        own.config_spec.unversioned_aot_owner = True
        assert own.to_code(copy_config(2)) == code
        assert seen and all(facts.proven_apart() for facts in seen)


def test_memory_facts_hold_every_stored_tensor_against_every_other_tensor() -> None:
    """``proven_apart``: every tensor the kernel may store through
    (``written``, a fact of its device IR, and the tensors of the moved
    stores) is a tensor argument whose pair with every other tensor
    argument is proven disjoint, whatever the kernel does with the other
    one; two tensors that nothing stores through need no proof; a tensor
    is not held against itself; an address that names no tensor argument,
    or a kernel whose stored tensors are not known, has no proof."""
    x_out, y_out = frozenset({"x", "out"}), frozenset({"y", "out"})
    x_y = frozenset({"x", "y"})
    tensors = frozenset({"x", "y", "out"})
    outputs = MemoryFacts(tensors=tensors, disjoint=[x_out, y_out], written=frozenset())
    assert outputs.proven_apart(["out"])
    assert outputs.proven_apart()
    # (``x`` and ``y`` are not proven apart from each other)
    assert not outputs.proven_apart(["x"])
    assert not dataclasses.replace(outputs, written=frozenset({"x"})).proven_apart()
    assert not dataclasses.replace(
        outputs, written=frozenset({"out", "y"})
    ).proven_apart(["out"])
    every = MemoryFacts(
        tensors=tensors, disjoint=[x_out, y_out, x_y], written=frozenset()
    )
    assert dataclasses.replace(every, written=frozenset({"out", "y"})).proven_apart(
        ["out"]
    )
    for missing in (x_out, y_out):
        some = MemoryFacts(
            tensors=tensors,
            disjoint={x_out, y_out, x_y} - {missing},
            written=frozenset(),
        )
        assert not some.proven_apart(["out"]), missing
        assert not dataclasses.replace(some, written=frozenset({"out"})).proven_apart()
    assert not every.proven_apart(["out", None])
    assert not every.proven_apart(["q"])
    assert not dataclasses.replace(every, written=frozenset({"q"})).proven_apart()
    assert not dataclasses.replace(every, written=None).proven_apart(["out"])
    assert not dataclasses.replace(every, written=None).proven_apart()
    alone = MemoryFacts(tensors=frozenset({"x"}), written=frozenset())
    assert alone.proven_apart(["x"])
    assert MemoryFacts(written=frozenset()).proven_apart()
    assert not MemoryFacts(written=frozenset()).proven_apart(["x"])
    # Facts that were not given the stored tensors prove nothing.
    assert not MemoryFacts(tensors=frozenset({"x"})).proven_apart(["x"])
    assert not MemoryFacts().proven_apart()
    assert not MemoryFacts.of([], frozenset({"x"})).proven_apart(["x"])
    for store, apart in (
        ("(out.iterator + lane).store(v)", True),
        ("_cute_store_u32_vec(out.iterator + lane, kept)", True),
        ("out[i] = v", True),
        ("(out.iterator + lane).store((x.iterator + lane).load())", True),
        ("(x.iterator + lane).store(v)", False),
        ("(out.iterator if t else x.iterator).store(v)", False),
        ("(q + lane).store(v)", False),
        ("_cute_store_u32_vec(q, kept)", False),
        ("cache[i] = v", False),
    ):
        statement = ast.parse(store).body[0]
        assert outputs.stores_proven_apart([statement]) is apart, store


def test_pass_takes_a_store_behind_the_reductions_only_where_stored_tensors_are_apart() -> (
    None
):
    """The store behind the reductions takes its place in the trailing lane
    loop where every tensor the kernel may store through (``written``) is
    proven disjoint from every other tensor argument of the device
    function, whatever the kernel does with that one, and the rule does
    not look through the statements for a load: a tensor named for its
    shape and layout alone, one that no statement names at all.  A tensor
    another statement stores through (a value stored ahead of the tile
    loop) is held like the output, its pair with the input too: the folds
    run every lane's loads ahead of the reductions.  Nor where the
    kernel's stored tensors are not known."""
    source = "(out.iterator + lane_base_1).store(amax)"
    x_out, other_out = frozenset({"x", "out"}), frozenset({"other", "out"})
    x_other = frozenset({"x", "other"})
    for ahead, stored in (
        ("(other.iterator + row * other.layout.stride[0]).store(first)", True),
        ("extent = other.shape[0] * other.layout.stride[0]", False),
        ("pass", False),
    ):
        text = ast.unparse(lane_body(source)).replace("ptr + lane", "x.iterator + lane")
        written = frozenset({"out", "other"} if stored else {"out"})
        for disjoint, known, accepted in (
            ((x_out, x_other), True, False),
            ((other_out, x_other), True, False),
            ((x_out, other_out), True, not stored),
            ((x_out, other_out, x_other), True, True),
            ((x_out, other_out, x_other), False, False),
        ):
            body = [*ast.parse(ahead).body, *ast.parse(text).body]
            memory = MemoryFacts.of(
                body,
                frozenset({"x", "other", "out"}),
                disjoint,
                written if known else None,
            )
            if accepted:
                out = _fold(body, None, memory)
                assert source in ast.unparse(out[1])
            else:
                with pytest.raises(exc.BackendUnsupported, match="not proven disjoint"):
                    _fold(body, None, memory)


_STORED_LANE_BODY = """
for tile_offset_1 in range(0, 16384, 4096):
    for lane_1 in cutlass.range_constexpr(2):
        k = {index}
        lane_base_1 = tile_offset_1 + (cutlass.Int32(lane_1) * 128 + tid) * 16
        vec = cute.arch.load(x.iterator + lane_base_1, ir.VectorType.get([16], cutlass.Uint16.mlir_type))
        strided_lane = cutlass.Int32(cute.arch.thread_idx()[0])
        j = {second}
        acc = cutlass.Float32(float('-inf'))
        for vec_lane_1 in cutlass.range_constexpr(16):
            v_0 = cutlass.Float32(cutlass.Uint16(vec[vec_lane_1]).bitcast(cutlass.BFloat16))
            acc = cute.arch.fmax(acc, v_0, nan=True)
        red = _cute_grouped_reduce_shared_two_stage(acc, 'max', cutlass.Float32(float('-inf')), strided_lane, strided_lane % 128, {operand}, pre=1, group_span=128, group_count=1){beside}
        amax = cutlass.Float32(red)
        v_2 = cute.math.max(cutlass.Float32(m), cutlass.Float32(amax), propagate_nan=True)
        (out.iterator + lane_base_1).store(cutlass.Uint16(vec[0]))
        m = v_2
"""  # noqa: B950
_ATOMIC = "cutlass.Int32(cute.arch.atomic_add(res.iterator + 1, cutlass.Int32(1)))"


def _fold_stored_lane_body(
    index: str = "cutlass.Int32(0)",
    operand: str = "k",
    beside: str = "",
    second: str = "cutlass.Int32(0)",
) -> str:
    """``index`` is bound by the lane body's first statement and ``second``
    behind the lane's load."""
    text = _STORED_LANE_BODY.format(
        index=index, operand=operand, beside=beside, second=second
    )
    body = ast.parse(text).body
    tensors = frozenset({"x", "out", "res"})
    pairs = [frozenset(pair) for pair in itertools.combinations(sorted(tensors), 2)]
    memory = MemoryFacts.of(body, tensors, pairs, frozenset({"out", "res"}))
    folded = fold_lane_reductions(
        body, fold_sites(body), new_var_factory(), None, memory
    )
    return ast.unparse(ast.Module(body=folded, type_ignores=[]))


@pytest.mark.parametrize(
    "place",
    [
        # an effect: the atomic would run once a tile where the body runs it
        # once a lane; as the lane body's first statement, and behind others
        {"index": _ATOMIC},
        {"second": _ATOMIC},
        # a call that is not known
        {"index": "helper(tid)"},
        # an append, which a store behind the reductions may hold and an
        # assignment ahead of it may not
        {"second": "seen.append(strided_lane)"},
    ],
)
def test_pass_rejects_a_store_beside_an_assignment_for_all_lanes_with_an_effect(
    place: dict[str, str],
) -> None:
    """The fold runs an assignment for all lanes once, ahead of the lane
    loops.  With a store behind the reductions that is of register work and
    loads alone: such a body was rejected whole before the stores had a
    place.  The twins: a constant, and a load of a tensor that nothing
    stores to."""
    with pytest.raises(exc.BackendUnsupported, match="runs once a lane ahead of"):
        _fold_stored_lane_body(**place)
    for twin in ("cutlass.Int32(0)", "cutlass.Int32((x.iterator + 0).load())"):
        code = _fold_stored_lane_body(twin)
        assert code.count("for lane_1 in cutlass.range_constexpr(2)") == 2


@pytest.mark.parametrize(
    "place",
    [
        # among the reduction's arguments
        {"operand": _ATOMIC},
        # beside the reduction's call
        {"beside": f" + cutlass.Float32({_ATOMIC})"},
    ],
)
def test_pass_rejects_a_store_beside_a_reduction_whose_statement_has_an_effect(
    place: dict[str, str],
) -> None:
    """The fold runs a reduction's statement once behind the lane loops,
    with its own call over the folded lanes.  What stands among the call's
    arguments and beside the call runs once as well, so with a store behind
    the reductions it is register work like every other assignment for all
    lanes.  The twin: a cast beside the call."""
    with pytest.raises(exc.BackendUnsupported, match="runs once a lane ahead of"):
        _fold_stored_lane_body(**place)
    code = _fold_stored_lane_body(beside=" + cutlass.Float32(k)")
    assert code.count("for lane_1 in cutlass.range_constexpr(2)") == 2
