# pyrefly: ignore-errors
"""The registers in which a thread adds up its relaxed atomic adds
(``atomic_add_slots.py`` generates the calls)."""

from __future__ import annotations

import dataclasses

import cutlass
from cutlass import BFloat16
from cutlass import Boolean
from cutlass import Float32
from cutlass import Float64
from cutlass import Int32
from cutlass import Int64
import cutlass.cute as cute

from .atomic_helpers import atomic_add_bf16
from .vec_utils import red_add_bf16_vec
from .vec_utils import red_add_f32_vec

# The offset of a slot that holds no sum. No element of a tensor has it.
_EMPTY = -(2**31)


@dataclasses.dataclass(frozen=True)
class AtomicAddSlots:
    """The sums that a thread holds back of one ``hl.atomic_add`` into ``table``.

    All but the last of its slots stay with the first element that they get, or the
    first packet of elements. The last one takes every other element: its sum goes to the
    table as soon as the next add is for another one. So of rows that are added to

        table[7], table[7], table[3], table[7], table[9], table[9], table[5]

    two slots hold the sums for 7 and 3, and the third one adds up both rows for 9, adds
    them to the table, and then holds the one for 5.

    (Frozen, and with tensors alone: of another object, the DSL takes ``slots.add(...)``
    in a loop for a change of the object and refuses the loop, and it makes a run-time
    value of a number in it.)
    """

    table: cute.Tensor
    # [slot, copy]: where in the table the elements of a slot lie. An add in a loop that
    # the trace unrolls has slots of its own for each copy of it.
    offsets: cute.Tensor
    # [lane, slot, copy]: the sums, for each element of a packet.
    sums: cute.Tensor

    def clear(self) -> None:
        # -0.0 and not 0.0: ``-0.0 + x`` is ``x`` for each ``x``, -0.0 included.
        zero = -0.0 if self.sums.element_type in (Float32, Float64) else 0
        for slot in range(cute.size(self.offsets)):
            self.offsets[slot] = self.offsets.element_type(_EMPTY)
        for lane in range(cute.size(self.sums)):
            self.sums[lane] = self.sums.element_type(zero)

    def add(self, copy: int, offset: object, values: list) -> None:
        """Add ``values`` to the elements of the table from ``offset`` on."""
        slots, _ = self.offsets.shape
        _add_to_slots(
            self.table,
            self.offsets,
            self.sums,
            copy * slots,
            (copy + 1) * slots - 1,
            self.offsets.element_type(offset),
            [self.sums.element_type(value) for value in values],
        )

    def flush(self) -> None:
        """Add what the slots hold to the table."""
        _add_slots_to_table(self.table, self.offsets, self.sums)


def atomic_add_slots(
    table: cute.Tensor,
    *,
    slots: int,
    copies: int = 1,
    width: int = 1,
    wide_offsets: bool = False,
) -> AtomicAddSlots:
    """``slots`` that stay with their elements and one that does not, for an add of
    ``width`` elements that the kernel has ``copies`` of. The sums for a bf16 table are
    fp32, all others have the table's type."""
    offset_type = Int64 if wide_offsets else Int32
    sum_type = Float32 if table.element_type is BFloat16 else table.element_type
    return AtomicAddSlots(
        table,
        cute.make_rmem_tensor((slots + 1, copies), offset_type),
        cute.make_rmem_tensor((width, slots + 1, copies), sum_type),
    )


def _sum(sums: cute.Tensor, slot: int) -> list:
    width = sums.shape[0]
    return [sums[slot * width + lane] for lane in range(width)]


def _set_sum(sums: cute.Tensor, slot: int, values: list) -> None:
    for lane, value in enumerate(values):
        sums[slot * len(values) + lane] = value


def _add_to_sum(sums: cute.Tensor, slot: int, values: list) -> None:
    held = _sum(sums, slot)
    _set_sum(sums, slot, [a + b for a, b in zip(held, values, strict=True)])


def _add_to_table(table: cute.Tensor, offset: object, values: list) -> None:
    pointer = (table.iterator + offset).llvm_ptr
    half = table.element_type is BFloat16
    if len(values) > 1:
        (red_add_bf16_vec if half else red_add_f32_vec)(pointer, values)
    elif half:
        atomic_add_bf16(pointer, BFloat16(values[0]), sem="relaxed")
    else:
        cute.arch.atomic_add(pointer, values[0], sem="relaxed")


@cute.jit
def _add_to_slots(
    table: cute.Tensor,
    offsets: cute.Tensor,
    sums: cute.Tensor,
    first: int,
    last: int,
    offset: object,
    values: list,
) -> None:
    free = Boolean(True)
    for slot in cutlass.range_constexpr(first, last):
        held = offsets[slot]
        mine = free & ((held == offset) | (held == _EMPTY))
        free = free & (mine == False)  # noqa: E712 (a value of the kernel)
        if mine:
            offsets[slot] = offset
            _add_to_sum(sums, slot, values)
    if free:
        if offsets[last] == offset:
            _add_to_sum(sums, last, values)
        else:
            if offsets[last] != _EMPTY:
                _add_to_table(table, offsets[last], _sum(sums, last))
            offsets[last] = offset
            _set_sum(sums, last, values)


@cute.jit
def _add_slots_to_table(
    table: cute.Tensor, offsets: cute.Tensor, sums: cute.Tensor
) -> None:
    for slot in cutlass.range_constexpr(cute.size(offsets)):
        if offsets[slot] != _EMPTY:
            _add_to_table(table, offsets[slot], _sum(sums, slot))
