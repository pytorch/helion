"""Run a barrier between the accesses of a packet's lanes once, not once a lane.

The lanes of a packet are one loop, which the trace unrolls.  A barrier between two
accesses of a tile stands in it, and the threads wait for each other in every lane::

    for vec_lane_1 in cutlass.range_constexpr(8):
        load = (x.iterator + ... + v_0 * ...).load()
        cute.arch.sync_threads()
        (x.iterator + ... + indices_0 * ...).store(cutlass.BFloat16(load))

The program runs a statement for the whole tile ahead of the next one, so all lanes may
load first.  What they have computed waits in a list, as the lanes of a packet store do::

    load_by_lane = []
    for vec_lane_1 in cutlass.range_constexpr(8):
        load = (x.iterator + ... + v_0 * ...).load()
        load_by_lane.append(load)
    cute.arch.sync_threads()
    for vec_lane_1 in cutlass.range_constexpr(8):
        load = load_by_lane[vec_lane_1]
        (x.iterator + ... + indices_0 * ...).store(cutlass.BFloat16(load))

Such a loop is also cut ahead of a store of what its lanes have loaded.  Otherwise, in the
first loop of::

    for vec_lane_2 in cutlass.range_constexpr(16):
        load = (x.iterator + ...).load()
        (z.iterator + ...).store(load)
    cute.arch.sync_threads()
    for vec_lane_2 in cutlass.range_constexpr(16):
        load_1 = (z.iterator + ... + v_1 * ...).load()
        acc = acc + load_1

a thread would wait for memory sixteen times in a row: each lane loads behind the store of
the lane before it, as nothing tells ptxas that ``x`` and ``z`` are two tensors, and that
store waits for its own load.

A loop stays as it is where

- a tensor that the kernel stores to may share memory with another one, or overlap
  itself.  A barrier stands for two accesses of one element, as their names and
  subscripts tell, but it orders all accesses.  With
  ``x = buffer[254::2]`` and ``y = buffer[:256:2]``, of 64 threads with two lanes each, in::

      x[i] = 1
      y[i] = 2
      hl.atomic_add(done, [i], 1, sem="release")

  the first lane's barrier alone parts one thread's store to ``x[0]`` from another one's
  to ``y[127]``, the same element;
- no lane accesses memory ahead of a barrier: ``unroll_lane_loads`` has put the loads
  ahead of the loop, and the barrier parts them from the stores in it.  Cut, such loops
  were slower in four of four shifts of 4,096 x 256 fp32 elements (102 to 108 us, and 112
  to 128 with the cut, on an H100);
- a lane may read ahead of the barrier what the lane before it wrote behind it, such as
  a running sum that each lane stores;
- it writes to anything but the kernel's tensors: a scan's lanes pass their totals to the
  other threads in one shared buffer, one lane behind the other, and a tile that is kept
  in registers has an element a lane (``acc_frag[vec_lane_1] = ...``);
- it holds another loop, or a call whose effects are not known."""

from __future__ import annotations

import ast
import itertools
import re
from typing import TYPE_CHECKING

from ..ast_extension import statement_from_string
from ._ast_pass_utils import _is_proven_relocatable_call
from ._ast_pass_utils import assigned_name
from ._ast_pass_utils import call_path_str
from ._ast_pass_utils import loop_extent
from ._ast_pass_utils import names_read
from ._ast_pass_utils import names_written
from ._ast_pass_utils import statement_lists
from .affine_vector_io import _LANE
from .cache_policy_loads import PACKET_LOAD_HELPERS
from .fold_lane_reductions import _appended_lists
from .fold_lane_reductions import _is_list_append
from .hoist_reload_barriers import _is_load_call as _is_plain_load
from .lane_loops.statements import is_barrier
from .lane_memory_order import MemoryFacts
from .lane_statements import emitted_forms_only
from .packet_access import is_store_call
from .row_carry_terms import empty_loop

if TYPE_CHECKING:
    from collections.abc import Callable

# The lanes of a packet, and those of a packet of a whole row, ``x[r, :]``
# (``reduction_emitter.py``).
_LANE_OF_A_PACKET = re.compile(rf"{_LANE.pattern}|reduction_vec_lane_\d+(?:_\d+)*")
_LOADS = frozenset(helper.name for helper in PACKET_LOAD_HELPERS)


def split_lanes_at_barriers(
    body: list[ast.stmt],
    tensors: frozenset[str],
    *,
    stores_are_apart: Callable[[], bool],
    new_var: Callable[[str], str],
) -> None:
    """Cut each loop over the lanes of a packet in ``body`` at its barriers, in place.
    ``tensors``: the names of the kernel's tensors in ``body``.  ``stores_are_apart``:
    whether an element that the kernel stores to has one name and one index
    (``MemoryFacts.elements_proven_apart``)."""
    memory = MemoryFacts(tensors)
    cuts = {
        stmt: places
        for block in statement_lists(body)
        for stmt in block
        if (places := _cuts_of(stmt, memory))
    }
    if not cuts or not stores_are_apart():
        return
    # (Not every pass registers the names that it makes.)
    taken = set().union(*map(_names, body))

    def fresh(name: str) -> str:
        while (found := new_var(name)) in taken:
            pass
        return found

    for block in statement_lists(body):
        block[:] = [
            new
            for old in block
            for new in (_split(old, cuts[old], fresh) if old in cuts else [old])
        ]


def _cuts_of(loop: ast.stmt, memory: MemoryFacts) -> list[int]:
    """The statements of ``loop`` that it is cut ahead of; none where it stays."""
    if loop_extent(loop, kinds=("constexpr",), minimum=2) is None:
        return []
    assert isinstance(loop, ast.For) and isinstance(loop.target, ast.Name)
    lane = loop.target.id
    barriers = [number for number, stmt in enumerate(loop.body) if is_barrier(stmt)]
    if (
        not barriers
        or not any(_accesses(stmt, memory) for stmt in loop.body[: barriers[-1]])
        or _LANE_OF_A_PACKET.fullmatch(lane) is None
        or not emitted_forms_only([loop])
        or not all(_is_plain(statement, memory) for statement in loop.body)
    ):
        return []
    return _cuts(loop.body, lane, _appended_lists(loop), memory) or []


def _split(
    loop: ast.stmt, cuts: list[int], new_var: Callable[[str], str]
) -> list[ast.stmt]:
    """The loops and the barriers that ``loop`` becomes."""
    assert isinstance(loop, ast.For) and isinstance(loop.target, ast.Name)
    lane = loop.target.id
    parts = [
        loop.body[start:stop]
        for start, stop in itertools.pairwise([0, *cuts, len(loop.body)])
        if start < stop
    ]
    writes = [set().union(*map(names_written, part)) for part in parts]
    uses = [set().union(*map(_names, part)) for part in parts]
    result: list[ast.stmt] = []
    lists: dict[str, str] = {}
    for number, part in enumerate(parts):
        if is_barrier(part[0]):
            if not result or not is_barrier(result[-1]):
                result.append(part[0])
            continue
        cut = empty_loop(f"for {lane} in {ast.unparse(loop.iter)}")
        for name in sorted(lists.keys() & uses[number]):
            cut.body.append(statement_from_string(f"{name} = {lists[name]}[{lane}]"))
        cut.body += part
        for name in sorted(writes[number] & set().union(*uses[number + 1 :])):
            lists[name] = new_var(f"{name}_by_lane")
            result.append(statement_from_string(f"{lists[name]} = []"))
            cut.body.append(statement_from_string(f"{lists[name]}.append({name})"))
        result.append(ast.copy_location(cut, loop))
    return result


def _cuts(
    body: list[ast.stmt], lane: str, lists: set[str], memory: MemoryFacts
) -> list[int] | None:
    """Where all lanes of ``body`` come together: ahead of these statements, a barrier and
    the one behind it among them.  None where the lanes may not do so at a barrier.
    ``lists``: what the lanes append to."""
    # The names that every lane binds ahead of its reads.  Another one may hold what the
    # lane before has left.
    fresh: set[str] = set()
    used = [{lane}]
    for statement in body:
        name = assigned_name(statement)
        if name is not None and name not in used[-1] | names_read(statement):
            fresh.add(name)
        used.append(used[-1] | _names(statement))

    def may_cut(index: int) -> bool:
        """Whether all lanes may run ``body[:index]`` ahead of the rest."""
        written = set().union(*map(names_written, body[index:])) - fresh
        appended = lists & set().union(*map(_names, body[index:]))
        return used[index].isdisjoint(written | appended)

    cuts: list[int] = []
    # The names that hold what the lanes have loaded since the last cut.
    loaded: set[str] = set()
    for index, statement in enumerate(body):
        if is_barrier(statement):
            if not may_cut(index):
                return None
            cuts += [index, index + 1]
            loaded = set()
            continue
        waits = not loaded.isdisjoint(names_read(statement))
        if waits and memory.stores(statement) and may_cut(index):
            cuts.append(index)
            loaded = set()
            waits = False
        if waits or _accesses(statement, memory):
            loaded |= names_written(statement)
    return cuts


def _accesses(statement: ast.stmt, memory: MemoryFacts) -> bool:
    """Whether ``statement`` loads from a tensor or writes to one."""
    return bool(memory.stores(statement)) or any(
        _is_load(node)
        if isinstance(node, ast.Call)
        # (``torch.gather``: ``x[index, lane]``.)
        else isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and node.value.id in memory.tensors
        for node in ast.walk(statement)
    )


def _names(statement: ast.stmt) -> set[str]:
    return names_read(statement) | names_written(statement)


def _is_load(call: ast.Call) -> bool:
    return _is_plain_load(call) or call_path_str(call.func) in _LOADS


def _is_plain(statement: ast.stmt, memory: MemoryFacts) -> bool:
    """Whether ``statement`` is a barrier, or an assignment, a call or a branch of those
    that loads, writes to a tensor, appends to a list or computes in registers."""
    if is_barrier(statement):
        return True
    return (
        all(
            isinstance(node, (ast.Assign, ast.Expr, ast.If, ast.Pass))
            and not is_barrier(node)
            for node in ast.walk(statement)
            if isinstance(node, ast.stmt)
        )
        and None not in memory.stores(statement)
        and all(
            is_store_call(call)
            or _is_load(call)
            or _is_list_append(call)
            # (The address of an atomic.)
            or call_path_str(call.func) == "cute.crd2idx"
            or _is_proven_relocatable_call(call, allow_load=True)
            for call in ast.walk(statement)
            if isinstance(call, ast.Call)
        )
    )
