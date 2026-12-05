"""Owner-checked row placement of a grouped tcgen05 worklist's output rows.

A device-offset worklist (``offsets[g] + tile_m.index`` rows of ``A`` against
``weights[g]``) normally stores row ``offsets[g] + m`` of its output.  A
kernel may instead send every row to a destination row it reads from a table,
in this form::

    code = hl.load(routes, [group, tile_m.index], extra_mask=valid)
    slots = dest0.size(0)
    offset = code % slots
    tag = group * routes.size(1) + tile_m.index
    for peer in hl.static_range(2):
        dest = dest0 if peer == 0 else dest1
        belongs = (code // slots == peer) & (owners[peer, offset] == tag)
        hl.store(dest, [offset, tile_n], value, extra_mask=(valid & belongs)[:, None])

``routes[g, m]`` names the destination of row ``m`` of group ``g`` as
``peer * slots + slot`` (anything outside ``[0, 2 * slots)`` is no
destination) and ``owners[peer, slot]`` names the one row allowed to write
that slot, ``g * routes.size(1) + m``.  A cell of ``owners`` holds one
value: while no store changes the tables, at most one row passes for a slot
of a destination, whatever the two tables contain.  No table value is used
as an address.

The table holds every row a group can have: ``routes.size(1)`` is at least
the rows of the row tile's loop, the rows of ``A``.  A narrower table is
another program and keeps its generic lowering (a table of one column, for
one, is read at that column for every row).

The stores do not race while the two destinations are disjoint from each
other and from the five tensors the form reads: ``A``, the weights, the
layout tensor (the groups' offsets or sizes; the store epilogue reads it
again where the source does not clamp its start) and the two tables.  Under
the launch guard the bind proves that for its operands and the launch keeps
it for later ones.  A config without the guard accepts destinations that
overlap each other, as the kernel's generic lowering does, and they can
then race: a slot of each destination can be one memory row with two
owners.  (That holds of a kernel without the alias check below: the
check compares every stored span with every other span, the two
destinations' with each other too.)  A destination that overlaps a read
(a table cell, a group's start, an input row) is another matter.  A
grouped worklist whose bind does not prove its stored tensor apart from
the tensors it loads carries the alias check
(``_grouped_worklist_alias_plan``), whose launch refuses such a
destination, and the generic lowering runs the call.  So a kernel is
placed only where the bind proves each destination apart from every
tensor the kernel loads (``cute_mma._placed_destinations_lie_apart``): a
destination in the allocation of a loaded tensor keeps the generic
lowering, whether or not their bytes overlap, since a kernel's key holds
the span of an argument's allocation and not the tensor's own.  What a
later launch of a placed kernel is asked then depends on how it is
launched:

- A call through the kernel, or through a binding that the kernel's cache
  manages, with tensors that overlap has another key: it gets a bind of
  its own, which is not placed.
- A placed config behind the launch guard
  (``tcgen05_grouped_full_allocation_a``, the default and the seeds of a
  bind that proves its destinations apart from each other too) carries
  the alias check, which names ``A``, the weights, the layout, both
  tables and both destinations: its launch refuses a destination that
  overlaps any of them, whoever launches it.
- A placed config without the guard carries no alias check (but in a
  module that asks no call which of its arguments share memory).
  Launched again with other tensors through the function that
  ``compile_config`` returns, or through a binding that no cache manages,
  it is not checked: a destination that overlaps a read then stores into
  what another row reads, as the generic lowering of the source does.

A destination or a table on another device than the packed rows is not
placed (the launch takes none): the supported form of peer memory is a
tensor of the launch's device that maps it.  Whether the packed rows, the
tables and the destinations of a call are on one device is a fact of the
kernel's key (``PlacedRowsOneDevice``), so a call of either kind has a
bind of its own; the fact reads the call's arguments, and a bind with a
table or a destination that the kernel's host code allocates is not
placed.

Nor is a kernel placed whose K loop stands in a loop of the tile loop:
the worklist's proof plans none for it.

:func:`match_row_placement` proves that shape on the FX graph;
``GroupedRowPlacement`` is the fact the planner and the store epilogue read.
The epilogue then stores each row itself at the row's destination
(``tcgen05/row_placement_store.py``), in place of the TMA store of the tile.
"""

from __future__ import annotations

from dataclasses import dataclass
import operator
from typing import TYPE_CHECKING

import torch
from torch.fx import Node

from ...language import _tracing_ops
from ...language import memory_ops
from ...language import view_ops

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

# Capability marker: kernels outside this repository read it by module and
# name before they write a worklist in the form above, and keep their own
# store when it is missing or not 1.
GROUPED_ROW_PLACEMENT_ABI = 1

# A second marker of the same kind: the M,N worklist that places rows takes
# weights whose output dimension is the contiguous one (the transposed view
# of stored weights, which an input gradient contracts) as its MN-major B.
# Its launch refused that layout before the marker existed, so a kernel
# outside the repository places the rows of such a contraction only where it
# reads 1 and keeps its N,M worklist and its own scatter elsewhere.
GROUPED_ROW_PLACEMENT_MN_MAJOR_B = 1

# Element types the placed store writes: the 16-bit outputs of the worklist.
PLACED_DTYPES = (torch.bfloat16, torch.float16)

# The key of the fact below among a bind's runtime input specializations.
PLACED_ROWS_ONE_DEVICE_KEY = "cute_placed_rows_one_device_v1"


@dataclass(frozen=True)
class PlacedRowsOneDevice:
    """Whether a call's packed rows, tables and destinations are on one
    device, the first of the values being the packed rows.

    A kernel's key holds the type and the capability of one device of a
    call and no tensor's device index, so a bind made of tensors on one
    device would serve a call with a destination on another, whose launch
    a placed worklist refuses.  With this fact in the key
    (``RuntimeInputSpecialization``) each kind of call has a bind of its
    own: the placed worklist on one device, the generic lowering
    otherwise."""

    def __call__(self, values: Sequence[object]) -> bool:
        devices = {value.device for value in values if isinstance(value, torch.Tensor)}
        return len(devices) <= 1


@dataclass(frozen=True)
class GroupedRowPlacement:
    """The proved placement of a worklist's rows.

    ``stores`` are the two stores in peer order; the first one stands for the
    pair in the worklist's store protocol.  ``loads`` are the table loads the
    epilogue reads itself and ``nodes`` every node of the idiom it replaces
    (the loads included), none of which feeds anything but the two stores.
    """

    stores: tuple[Node, Node]
    routes: torch.Tensor
    owners: torch.Tensor
    destinations: tuple[torch.Tensor, torch.Tensor]
    slots: int
    tag_stride: int
    loads: tuple[Node, ...]
    nodes: tuple[Node, ...]

    @property
    def primary(self) -> Node:
        return self.stores[0]

    @property
    def secondary(self) -> Node:
        return self.stores[1]


def _call(
    node: object,
    targets: tuple[object, ...],
    count: int,
    kwargs: dict[str, str] | None = None,
) -> tuple | None:
    """The ``count`` positional arguments of a call of one of ``targets``
    whose keyword arguments are exactly ``kwargs`` (none when omitted)."""
    if (
        not isinstance(node, Node)
        or node.op != "call_function"
        or node.target not in targets
        or len(node.args) != count
        or node.kwargs != (kwargs or {})
    ):
        return None
    return node.args


def _host_tensor(node: object) -> torch.Tensor | None:
    if _call(node, (_tracing_ops._host_tensor,), 1) is None:
        return None
    value = node.meta.get("val")  # type: ignore[union-attr]
    return value if isinstance(value, torch.Tensor) else None


def _table(node: object) -> torch.Tensor | None:
    """A contiguous rank-2 int32 host table."""
    value = _host_tensor(node)
    if (
        value is None
        or value.dtype is not torch.int32
        or value.ndim != 2
        or not all(type(size) is int for size in value.shape)
        or not value.is_contiguous()
    ):
        return None
    return value


_AND = (torch.ops.aten.bitwise_and.Tensor, torch.ops.aten.logical_and.default)
_ADD = (torch.ops.aten.add.Tensor, operator.add)
_MUL = (torch.ops.aten.mul.Tensor, operator.mul)
_COLUMN = [slice(None), None]


def _column(node: object) -> Node | None:
    """``x`` of ``x[:, None]``."""
    args = _call(node, (view_ops.subscript,), 2)
    if args is None or not isinstance(args[0], Node) or list(args[1]) != _COLUMN:
        return None
    return args[0]


def _narrow_integer(node: object) -> bool:
    """Whether ``node`` is a tensor value of fewer than 32 bits or of no
    integer type (a host integer is as wide as the kernel's index type)."""
    value = node.meta.get("val") if isinstance(node, Node) else None
    return isinstance(value, torch.Tensor) and value.dtype not in (
        torch.int32,
        torch.int64,
    )


def _either(args: tuple, test: Callable[[object], bool]) -> tuple | None:
    """``args`` ordered so that the first passes ``test``."""
    first, second = args
    if test(first):
        return first, second
    if test(second):
        return second, first
    return None


def match_row_placement(
    stores: Sequence[Node],
    *,
    resolve: Callable[[Node], Node],
    group_index: Node,
    groups: int,
    rows: int,
    valid_m: Node,
    is_m_tile: Callable[[Node], bool],
    is_m_tile_index: Callable[[Node], bool],
    is_n_tile: Callable[[Node], bool],
) -> GroupedRowPlacement | None:
    """Match the two placed stores of one value.

    ``stores`` are the accumulator's stores in graph order, ``group_index``
    and ``valid_m`` the worklist's group and row-validity nodes, ``resolve``
    follows a node to the graph that defines it and the ``is_*`` predicates
    recognize the worklist's row tile, its index and its column tile.
    ``groups`` is the worklist's group count: ``routes`` has a row for each
    (rows past them are never read, and the launch asks for the same).
    ``rows`` is the extent of the row tile's loop, the most rows a group has:
    ``routes`` has a column for each, so the placed store reads the table
    wherever the source does.

    The values of the idiom feed the two stores alone, the tile's index
    among them: a kernel that binds ``tile_m.index`` to a name and uses it
    elsewhere as well is not matched.  Two conditions of the placed store
    are not judged here but by the worklist's output-store analysis, without
    which there is no worklist (``cute_mma``,
    ``_analyze_packed_split_mma_output_store``): the stored value is the
    accumulator's cast, and both destinations have the contraction's
    columns.  A kernel that fails one keeps its generic lowering.
    """
    if len(stores) != 2:
        return None
    aten = torch.ops.aten
    owned: dict[Node, None] = {}
    shared: tuple[object, ...] | None = None
    destinations: list[torch.Tensor] = []
    loads: dict[Node, None] = {}
    for peer, store in enumerate(stores):
        args = _call(store, (memory_ops.store,), 4)
        if (
            args is None
            or store.kwargs
            or not isinstance(args[1], (list, tuple))
            or len(args[1]) != 2
        ):
            return None
        dest = _host_tensor(args[0])
        offset, column = args[1]
        if (
            dest is None
            or dest.dtype not in PLACED_DTYPES
            or dest.ndim != 2
            or not all(type(size) is int for size in dest.shape)
            or not dest.is_contiguous()
            or not isinstance(column, Node)
            or not is_n_tile(column)
            or not isinstance(args[2], Node)
        ):
            return None
        remainder = _call(offset, (aten.remainder.Scalar,), 2)
        if remainder is None or offset.kwargs:  # type: ignore[union-attr]
            return None
        code, slots = remainder
        if type(slots) is not int or not 0 < slots < (1 << 30):
            return None
        # ``(valid & belongs)[:, None]`` or ``valid[:, None] & belongs[:, None]``.
        mask_nodes: list[Node] = [args[3]] if isinstance(args[3], Node) else []
        if (inner := _column(args[3])) is not None:
            both = _call(inner, _AND, 2)
            mask_nodes.append(inner)
            operands = None if both is None else (both[0], both[1])
        else:
            both = _call(args[3], _AND, 2)
            if both is None:
                return None
            columns = (_column(both[0]), _column(both[1]))
            if columns[0] is None or columns[1] is None:
                return None
            mask_nodes.extend(node for node in both if isinstance(node, Node))
            operands = columns
        if operands is None or not all(isinstance(node, Node) for node in operands):
            return None
        ordered = _either(
            operands, lambda node: isinstance(node, Node) and resolve(node) is valid_m
        )
        if ordered is None:
            return None
        belongs = ordered[1]
        terms = _call(belongs, _AND, 2)
        if terms is None:
            return None
        ordered = _either(
            (terms[0], terms[1]),
            lambda node: _call(node, (aten.eq.Scalar,), 2) is not None,
        )
        if ordered is None:
            return None
        which, owner = ordered
        which_args = _call(which, (aten.eq.Scalar,), 2)
        owner_args = _call(owner, (aten.eq.Tensor,), 2)
        if (
            which_args is None
            or owner_args is None
            or type(which_args[1]) is not int
            or which_args[1] != peer
        ):
            return None
        div = which_args[0]
        floor = {"rounding_mode": "floor"}
        if _call(div, (aten.div.Tensor_mode,), 2, floor) != (code, slots):
            return None
        ordered = _call_load_first(owner_args)
        if ordered is None:
            return None
        reverse, tag = ordered
        reverse_args = reverse.args
        owners = _table(reverse_args[0])
        if (
            owners is None
            or not isinstance(reverse_args[1], (list, tuple))
            or list(reverse_args[1]) != [peer, offset]
            or tuple(reverse_args[2:]) != (None, None)
        ):
            return None
        tag_args = _call(tag, _ADD, 2)
        if tag_args is None:
            return None
        ordered = _either(
            (tag_args[0], tag_args[1]),
            lambda node: isinstance(node, Node) and is_m_tile_index(node),
        )
        if ordered is None:
            return None
        row_index, scaled = ordered
        scaled_args = _call(scaled, _MUL, 2)
        if scaled_args is None:
            return None
        ordered = _either(
            (scaled_args[0], scaled_args[1]),
            lambda node: isinstance(node, Node) and resolve(node) is group_index,
        )
        if ordered is None or type(ordered[1]) is not int:
            return None
        tag_stride = ordered[1]
        # The placed store computes the tag in 32 bits: the source's product
        # and sum are of that width or wider, so neither wraps where the
        # store's does not.
        if any(_narrow_integer(node) for node in (ordered[0], scaled, tag)):
            return None
        forward = _call(code, (memory_ops.load,), 4)
        if forward is None or code.kwargs:  # type: ignore[union-attr]
            return None
        routes = _table(forward[0])
        if (
            routes is None
            or not isinstance(forward[1], (list, tuple))
            or len(forward[1]) != 2
            or not isinstance(forward[1][0], Node)
            or resolve(forward[1][0]) is not group_index
            or not isinstance(forward[1][1], Node)
            or not is_m_tile(forward[1][1])
            or forward[3] is not None
            or not (
                forward[2] is None
                or (isinstance(forward[2], Node) and resolve(forward[2]) is valid_m)
            )
        ):
            return None
        if (
            tuple(owners.shape) != (2, slots)
            or dest.shape[0] != slots
            or routes.shape[1] != tag_stride
            or routes.shape[0] < groups
            or tag_stride < rows
            or not 0 < tag_stride < (1 << 31)
            or routes.shape[0] * tag_stride >= (1 << 31)
        ):
            return None
        match = (routes, owners, slots, tag_stride, code, offset, column, args[2])
        if shared is None:
            shared = match
        elif not all(a is b for a, b in zip(shared, match, strict=True)):
            return None
        if any(dest is other for other in destinations):
            return None
        destinations.append(dest)
        loads.update(dict.fromkeys((code, reverse)))
        for node in (
            code,
            offset,
            div,
            which,
            reverse,
            owner,
            belongs,
            *mask_nodes,
            scaled,
            row_index,
            tag,
        ):
            assert isinstance(node, Node)
            owned[node] = None
    assert shared is not None
    # Nothing but the two stores reads the idiom's values: the epilogue
    # computes them itself and the scalar lowering's copies are dropped.
    allowed = {*owned, *stores}
    if any(user not in allowed for node in owned for user in node.users):
        return None
    routes, owners, slots, tag_stride = shared[:4]
    assert isinstance(routes, torch.Tensor) and isinstance(owners, torch.Tensor)
    assert isinstance(slots, int) and isinstance(tag_stride, int)
    return GroupedRowPlacement(
        stores=(stores[0], stores[1]),
        routes=routes,
        owners=owners,
        destinations=(destinations[0], destinations[1]),
        slots=slots,
        tag_stride=tag_stride,
        loads=tuple(loads),
        nodes=tuple(owned),
    )


def _call_load_first(args: tuple) -> tuple[Node, Node] | None:
    """``(load, other)`` of an equality between a table load and a value."""
    first, second = args
    for load, other in ((first, second), (second, first)):
        if (
            _call(load, (memory_ops.load,), 4) is not None
            and isinstance(other, Node)
            and not load.kwargs
        ):
            return load, other
    return None
