"""Symbols of the access regions the CuTe memory-op codegen records.

``helion/language/memory_ops.py`` tags every load and store call it emits
with the elements the tile program's access covers, per tensor dimension, as
``[begin, end)`` bounds over sympy symbols (``HELION_ACCESS_REGIONS_ATTR``);
the barrier pass (``lane_loops.barriers.add_thread_barriers``) decides
from them whether two accesses can meet.  Both sides build the symbols here,
so they agree on what a symbol stands for, and both find the address of a
load or store call the same way (``access_address``).
"""

from __future__ import annotations

import ast
import math
from typing import TYPE_CHECKING
from typing import Protocol

import sympy

from .packet_access import PERSISTENT_BRANCH_VEC_LOAD
from .packet_access import PERSISTENT_BRANCH_VEC_STORE

if TYPE_CHECKING:
    from ..device_function import DeviceFunction

# The DSL's own load and store, whose address is their first argument.
_ARCH_ACCESS_CALLS = ("cute.arch.load", "cute.arch.store")
# The accesses that become packets later, and where their address is.
_MARKER_ADDRESSES = {PERSISTENT_BRANCH_VEC_LOAD: 4, PERSISTENT_BRANCH_VEC_STORE: 3}


def access_address(call: ast.Call) -> ast.AST | None:
    """The addressed operand of a load or store call.

    The receiver of a pointer's ``.load()`` / ``.store()``; the pointer of a
    marker that the persistent vectorizer turns into packets; the first
    argument of ``cute.arch.load`` / ``cute.arch.store`` (a vector packet, a
    cache-hinted scalar) and of any other call (a store flush, a load
    helper).  None for a call without arguments.
    """
    if isinstance(call.func, ast.Name) and call.func.id in _MARKER_ADDRESSES:
        return call.args[_MARKER_ADDRESSES[call.func.id]]
    if (
        isinstance(call.func, ast.Attribute)
        and call.func.attr in ("load", "store")
        and ast.unparse(call.func) not in _ARCH_ACCESS_CALLS
    ):
        return call.func.value
    return call.args[0] if call.args else None


class LoopInstance(Protocol):
    """A device loop or grid state: its serial names its tiles' begins."""

    region_instance: int


def tile_begin_symbol(block_id: int, loop: LoopInstance | None) -> sympy.Symbol:
    """The begin of the tile over ``block_id`` that ``loop`` iterates.

    The value is one on every thread of the block, so two accesses of one
    loop instance cancel it.  Two device loops over one block id (a
    registered block size reused) have unrelated begins at any point of the
    program, so the symbol names the loop instance (the ``DeviceLoopState``
    or ``DeviceGridState`` active for the block when the access is emitted)
    by its serial, which no later state reuses (an address would be, once
    the state is collected); None stands for a block no loop is active for.
    """
    suffix = "" if loop is None else f"_{loop.region_instance}"
    return sympy.Symbol(f"_helion_tile_begin_{block_id}{suffix}", integer=True)


def block_size_constants(fn: DeviceFunction) -> dict[str, int]:
    """The values of the constants ``_BLOCK_SIZE_...`` of ``fn`` that its config fixes, by
    name.  A flattened tile has one constant for the elements of all its blocks, which each
    of them names as its own in ``block_size_var_cache``."""
    names = fn.block_size_var_cache
    of_tiles = {name for blocks, name in names.items() if len(blocks) > 1}
    constants = {}
    for blocks, name in names.items():
        if len(blocks) == 1 and name in of_tiles:
            continue
        sizes = [fn.resolved_block_size(block) for block in blocks]
        known = [size for size in sizes if isinstance(size, int)]
        if len(known) == len(sizes):
            constants[name] = math.prod(known)
    return constants


def block_size_symbol(var: str | None) -> sympy.Expr:
    """The block size named ``var``, a positive integer; 1 without a variable."""
    if var is None:
        return sympy.Integer(1)
    return sympy.Symbol(var, integer=True, positive=True)
