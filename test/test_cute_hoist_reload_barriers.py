"""A reload's read-after-write barrier, run once ahead of the loops that
store nothing it orders (``helion/_compiler/cute/hoist_reload_barriers.py``).

CPU: the pass on AST snippets (which barriers move, how far, and which
stay), and the render of a kernel whose second sweep reloads the output its
first sweep stored.
"""

from __future__ import annotations

import ast
import textwrap

import pytest
import torch

import helion
from helion._compiler.ast_read_writes import HELION_RAW_BARRIER_TENSORS_ATTR
from helion._compiler.cute.hoist_reload_barriers import hoist_reload_barriers
from helion._compiler.cute.lane_loops.barriers import is_barrier
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import codes_not_held_to_the_storage_facts
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_native_compile
from helion._testing.cute_codegen import mock_cuda_unavailable
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]

_TENSORS = {"x", "out", "other", "bias"}
# ``out`` is a tensor the kernel allocated: apart from every other one.
_DISJOINT = {frozenset({"out", name}) for name in ("x", "other", "bias")}


def _run(
    source: str,
    *,
    tagged: frozenset[str] | None = frozenset({"out"}),
    disjoint: set[frozenset[str]] | None = None,
    renames: dict[str, str] | None = None,
) -> str:
    body = ast.parse(textwrap.dedent(source)).body
    if tagged is not None:
        for node in ast.walk(ast.Module(body=body, type_ignores=[])):
            if is_barrier(node):
                setattr(node, HELION_RAW_BARRIER_TENSORS_ATTR, tagged)
    body = hoist_reload_barriers(
        body,
        tensor_names=_TENSORS,
        proven_disjoint_tensor_pairs=_DISJOINT if disjoint is None else disjoint,
        renames=renames or {},
    )
    return ast.unparse(ast.Module(body=body, type_ignores=[]))


def _same(source: str) -> str:
    return ast.unparse(ast.parse(textwrap.dedent(source)))


_SWEEP = """\
for offset in range(cutlass.Int32(0), cutlass.Int32(2048), cutlass.Int32(64)):
    packets = []
    for lane in cutlass.range_constexpr(8):
        packets.append(cute.arch.load(bias.iterator + offset + lane, kind))
    for lane in cutlass.range_constexpr(8):
        values = []
        for vec in cutlass.range_constexpr(8):
            cute.arch.sync_threads()
            stored = (out.iterator + row * cutlass.Int32(out.layout.stride[0]) + offset + lane + vec).load()
            values.append(stored * scale)
        _cute_store_u32_vec(other.iterator + offset + lane, values)
"""


def test_a_reloads_barrier_runs_once_ahead_of_its_sweep() -> None:
    expected = _SWEEP.replace("            cute.arch.sync_threads()\n", "")
    assert _run(_SWEEP) == _same("cute.arch.sync_threads()\n" + expected)


def test_the_moved_barrier_keeps_its_tag() -> None:
    body = ast.parse(textwrap.dedent(_SWEEP)).body
    barrier = next(
        node
        for node in ast.walk(ast.Module(body=body, type_ignores=[]))
        if is_barrier(node)
    )
    setattr(barrier, HELION_RAW_BARRIER_TENSORS_ATTR, frozenset({"out"}))
    body = hoist_reload_barriers(
        body, tensor_names=_TENSORS, proven_disjoint_tensor_pairs=_DISJOINT, renames={}
    )
    assert body[0] is barrier
    assert getattr(barrier, HELION_RAW_BARRIER_TENSORS_ATTR) == frozenset({"out"})


def test_a_store_of_the_tensor_in_a_loop_keeps_the_barrier_inside_it() -> None:
    # The lane loop stores ``out``: the barrier leaves the vector loop, which
    # stores nothing, and stays in the lane loop, ahead of the vector loop.
    source = _SWEEP.replace(
        "_cute_store_u32_vec(other.iterator", "_cute_store_u32_vec(out.iterator"
    )
    expected = source.replace("            cute.arch.sync_threads()\n", "").replace(
        "        for vec in cutlass.range_constexpr(8):\n",
        "        cute.arch.sync_threads()\n        for vec in cutlass.range_constexpr(8):\n",
    )
    assert _run(source) == _same(expected)


@pytest.mark.parametrize(
    "store",
    [
        # Each in the vector loop itself, behind the load.
        "(out.iterator + offset).store(stored)",
        "_cute_store_u32_vec(out.iterator + offset, [stored])",
        "pointer = out.iterator + offset",
        "helper(out, offset)",
        "out[offset] = stored",
    ],
)
def test_any_other_use_of_the_tensor_keeps_the_barrier(store: str) -> None:
    source = _SWEEP.replace(
        "            values.append(stored * scale)\n",
        f"            values.append(stored * scale)\n            {store}\n",
    )
    assert _run(source) == _same(source)


def test_a_store_through_an_address_bound_elsewhere_keeps_the_barrier() -> None:
    # The loop does not name ``out`` where it stores it: the address was
    # bound ahead of the loop.
    source = "pointer = out.iterator + row\n" + _SWEEP.replace(
        "            values.append(stored * scale)\n",
        "            values.append(stored * scale)\n"
        "            (pointer + offset).store(stored)\n",
    )
    assert _run(source) == _same(source)
    # An address of another tensor, bound the same way, is no store of it.
    other = source.replace("pointer = out.iterator", "pointer = other.iterator")
    moved = _run(other)
    assert moved.splitlines()[1] == "cute.arch.sync_threads()"
    assert moved.count("cute.arch.sync_threads()") == 1


@pytest.mark.parametrize(
    "call",
    [
        # What these write, the pass cannot tell from the call.
        "_cute_resident_store_vector(descriptor, values)",
        "_cute_atomic_max_float32(slot, stored)",
        "helper()",
        "(local + offset).store(stored)",
    ],
)
def test_a_call_the_pass_does_not_know_keeps_the_barrier(call: str) -> None:
    source = _SWEEP.replace(
        "            values.append(stored * scale)\n",
        f"            values.append(stored * scale)\n            {call}\n",
    )
    assert _run(source) == _same(source)


def test_a_store_of_a_tensor_that_may_alias_keeps_the_barrier() -> None:
    # ``other`` is not known to be apart from ``out``: its store may be one
    # the barrier orders.
    disjoint = {frozenset({"out", "x"}), frozenset({"out", "bias"})}
    expected = _SWEEP.replace("            cute.arch.sync_threads()\n", "").replace(
        "        for vec in cutlass.range_constexpr(8):\n",
        "        cute.arch.sync_threads()\n        for vec in cutlass.range_constexpr(8):\n",
    )
    assert _run(_SWEEP, disjoint=disjoint) == _same(expected)


def test_a_tag_names_the_tensor_by_its_name_before_the_renames() -> None:
    renamed = _SWEEP.replace("out.", "out_1.")
    # Unknown to the pass, ``out_1`` is no tensor of the kernel: nothing of
    # it is a store, and the barrier moves.  Under its rename the tag's
    # tensor is ``other``, which the lane loop stores.
    kept = renamed.replace("            cute.arch.sync_threads()\n", "").replace(
        "        for vec in cutlass.range_constexpr(8):\n",
        "        cute.arch.sync_threads()\n        for vec in cutlass.range_constexpr(8):\n",
    )
    assert _run(renamed, renames={"out": "other"}) == _same(kept)


def test_a_barrier_without_a_tag_stays() -> None:
    # The barrier pass counts on it for another pair of accesses.
    assert _run(_SWEEP, tagged=None) == _same(_SWEEP)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        # A branch, a ``while`` and a loop that can end early: not every
        # thread runs the list the barrier would move to, or as often.
        (
            "        for vec in cutlass.range_constexpr(8):\n",
            "        if keep:\n",
        ),
        (
            "        for vec in cutlass.range_constexpr(8):\n",
            "        while more:\n",
        ),
        (
            "        for vec in cutlass.range_constexpr(8):\n",
            "        for vec in pending:\n",
        ),
    ],
)
def test_only_counted_loops_are_left(old: str, new: str) -> None:
    source = _SWEEP.replace(old, new)
    assert _run(source) == _same(source)


def test_a_loop_that_can_end_early_keeps_the_barrier() -> None:
    source = _SWEEP.replace(
        "            values.append(stored * scale)\n",
        "            values.append(stored * scale)\n            if done:\n                break\n",
    )
    assert _run(source) == _same(source)


def test_a_barrier_stays_in_the_loop_that_the_row_lookahead_staged() -> None:
    """The statements of ``cute_row_lookahead_stages=1`` in a sweep's trip
    (its pass runs ahead of this one): the wait for the trip's copies, the
    slot's load, the guarded copies of the next trip and their commit are
    calls this pass does not know, so the barrier leaves the lane loops and
    stays in the trip, ahead of the lanes that reload; they stay as they are."""
    trip = (
        "    cute.arch.cp_async_wait_group(0)\n"
        "    packet = _cute_row_slot_load16(slots + cutlass.Int32(0), kind)\n"
        "    if cutlass.Int32(offset) + cutlass.Int32(64) < cutlass.Int32(2048):\n"
        "        _cute_row_slot_copy16(slots + cutlass.Int32(0), bias.iterator + offset + 64)\n"
        "    cute.arch.cp_async_commit_group()\n"
    )
    source = _SWEEP.replace("    packets = []\n", trip + "    packets = []\n")
    assert source != _SWEEP
    lanes = "    for lane in cutlass.range_constexpr(8):\n        values = []\n"
    expected = source.replace("            cute.arch.sync_threads()\n", "").replace(
        lanes, "    cute.arch.sync_threads()\n" + lanes
    )
    assert _run(source) == _same(expected)


def test_two_reloads_of_a_sweep_share_one_barrier() -> None:
    source = _SWEEP.replace(
        "            values.append(stored * scale)\n",
        "            values.append(stored * scale)\n"
        "            cute.arch.sync_threads()\n"
        "            again = (out.iterator + offset + vec).load()\n",
    )
    expected = source.replace("            cute.arch.sync_threads()\n", "")
    assert _run(source) == _same("cute.arch.sync_threads()\n" + expected)


@helion.kernel(static_shapes=True)
def _normalize_stored(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A row's values stored, then read back from the output and scaled by
    the row's sum (the reload of a looped two-pass normalization)."""
    rows, columns = x.shape
    stored_out = torch.empty([rows, columns], dtype=torch.float32, device=x.device)
    scaled_out = torch.empty([rows, columns], dtype=torch.float32, device=x.device)
    for tile_r in hl.tile(rows):
        values = x[tile_r, :] + 1.0
        stored_out[tile_r, :] = values
        total = torch.sum(values, dim=-1)
        stored = stored_out[tile_r, :]
        scaled_out[tile_r, :] = stored * total[:, None]
    return stored_out, scaled_out


def test_a_rolled_sweeps_reload_has_its_barrier_ahead_of_the_sweep() -> None:
    config = helion.Config(block_sizes=[1], num_threads=[1, 32], reduction_loops=[256])
    args = (torch.empty(64, 2048, dtype=torch.float32),)
    with mock_cuda_unavailable(), forbid_native_compile():
        code = cpu_bind(_normalize_stored, args).to_code(config)
    kernel = next(
        node
        for node in ast.parse(code).body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    )
    # The reload is still there, one barrier orders it, and that barrier is a
    # statement of the kernel's body, ahead of the sweep that reloads.
    assert "stored_out.iterator" in code and ".load()" in code
    barriers = [node for node in ast.walk(kernel) if is_barrier(node)]
    assert len(barriers) == 1
    position = kernel.body.index(barriers[0])
    sweep = kernel.body[position + 1]
    assert isinstance(sweep, ast.For)
    assert "stored_out.iterator" in ast.unparse(sweep)
    assert "sync_threads" not in ast.unparse(sweep)


@helion.kernel(static_shapes=True)
def _normalize_handed(
    x: torch.Tensor, stored_out: torch.Tensor, scaled_out: torch.Tensor
) -> None:
    """``_normalize_stored`` with both outputs the caller's."""
    rows, _columns = x.shape
    for tile_r in hl.tile(rows):
        values = x[tile_r, :] + 1.0
        stored_out[tile_r, :] = values
        total = torch.sum(values, dim=-1)
        stored = stored_out[tile_r, :]
        scaled_out[tile_r, :] = stored * total[:, None]


def test_a_callers_reloaded_tensor_keeps_the_barrier_where_calls_may_overlap() -> None:
    """The pass goes by the pairs that are proven for every call the code
    serves (``pairs_proven_for_the_calls``).  The binding's own calls are
    held to the storage facts of its key, by which the two outputs are
    apart: its barrier leaves the sweep.  A module exported without those
    facts and an Inductor graph's calls may hand the kernel one memory for
    both, where a trip's store through ``scaled_out`` is ordered ahead of
    the next trip's reload of ``stored_out`` by the barrier in the loop: it
    stays there.  The kernel that allocates its outputs keeps the hoist in
    all of them."""
    config = helion.Config(block_sizes=[1], num_threads=[1, 32], reduction_loops=[256])
    x = torch.empty(64, 2048, dtype=torch.float32)

    def hoisted(code: str) -> bool:
        kernel = next(
            node
            for node in ast.parse(code).body
            if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
        )
        (barrier,) = (node for node in ast.walk(kernel) if is_barrier(node))
        return barrier in kernel.body

    with mock_cuda_unavailable(), forbid_native_compile():
        handed = cpu_bind(
            _normalize_handed, (x, torch.empty_like(x), torch.empty_like(x))
        )
        own = cpu_bind(_normalize_stored, (x,))
        assert hoisted(handed.to_code(config)) and hoisted(own.to_code(config))
        unheld = codes_not_held_to_the_storage_facts(handed)
        assert len(unheld) == 3
        for name, context in unheld.items():
            with context():
                assert not hoisted(handed.to_code(config)), name
        for name, context in codes_not_held_to_the_storage_facts(own).items():
            with context():
                assert hoisted(own.to_code(config)), name
