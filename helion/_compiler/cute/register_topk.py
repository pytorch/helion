"""Select the largest values of a row that one thread holds in registers."""

from __future__ import annotations

from typing import TYPE_CHECKING

from cutlass import Float32
from cutlass import Int32
from cutlass import select_
import cutlass.cute as cute

from .selection.sorting_networks import COMPACT_SORT_LAYERS

if TYPE_CHECKING:
    from collections.abc import Sequence

# Below the key of -inf. Empty ranks and padded columns hold it.
EMPTY_KEY = -(1 << 31)
_NAN_KEY = 0x7FC00000


class Candidates:
    """Values in the order of their keys, with their columns.

    The keys of FP32 values are their bits, inverted below zero, so signed
    integers compare like the values. A 16-bit value leaves the low 13 bits
    zero. Its column fits there, and one maximum moves both:

        key = bits(-1.5) ^ 0x7fffff00 | 255 - column

    Otherwise the columns follow the keys in registers of their own.
    """

    def __init__(self, keys: Sequence[Int32], columns: Sequence[Int32]) -> None:
        self.keys = list(keys)
        self.columns = list(columns)

    def exchange(self, high: int, low: int) -> None:
        """Order two entries, the larger one first."""
        a, b = self.keys[high], self.keys[low]
        larger = a > b
        self.keys[high] = Int32(select_(larger, a, b))
        self.keys[low] = Int32(select_(larger, b, a))
        if self.columns:
            c, d = self.columns[high], self.columns[low]
            self.columns[high] = Int32(select_(larger, c, d))
            self.columns[low] = Int32(select_(larger, d, c))

    def sort(self) -> None:
        for layer in COMPACT_SORT_LAYERS.get(len(self.keys), ()):
            for high, low in layer:
                self.exchange(high, low)

    def merge(self, other: Candidates) -> None:
        """Keep the largest entries of two sorted lists of one length.

        For [9, 7, 4, 1] and [8, 3, 2, 0] compare 9 with 0, 7 with 2, 4 with 3
        and 1 with 8. The larger ones fall, then rise: [9, 7, 4, 8]. Exchanges
        at distance two and one sort them.
        """
        size = len(self.keys)
        for i in range(size):
            a, b = self.keys[i], other.keys[size - 1 - i]
            larger = a > b
            self.keys[i] = Int32(select_(larger, a, b))
            if self.columns:
                self.columns[i] = Int32(
                    select_(larger, self.columns[i], other.columns[size - 1 - i])
                )
        distance = size // 2
        while distance:
            for i in range(size):
                if not i & distance:
                    self.exchange(i, i + distance)
            distance //= 2


def _key(value: Float32, column: Int32 | None, *, nans: bool) -> Int32:
    bits = value.bitcast(Int32)
    inverted = 0x7FFFFFFF if column is None else 0x7FFFFF00
    # pyrefly: ignore [unsupported-operation]
    key = bits ^ ((bits >> Int32(31)) & Int32(inverted))
    if nans or column is None:
        # They rank first, whatever their sign and payload. Without this
        # the FP32 bits 0xffffffff would have the key of an empty rank.
        key = Int32(select_(value == value, key, Int32(_NAN_KEY)))
    else:
        key = key & Int32(-256)
    return key if column is None else key | (Int32(255) - column)


def topk_insert(
    keys: Sequence[Int32],
    columns: Sequence[Int32],
    fragment: cute.Tensor,
    coordinates: cute.Tensor,
    extent: int,
    *,
    padded: bool,
    nans: bool,
) -> tuple[Int32, ...]:
    """Add the values of a fragment to the largest ones so far.

    Sort them in groups as long as the list, then merge each group. For eight
    ranks that takes 39 comparisons per eight values. Inserting the values one
    by one takes 64, each waiting for the last.

    `padded` fragments reach past the last of `extent` columns. Without `nans`
    a NaN may rank anywhere. In topk(softmax(x)) one makes all columns tie.
    """
    top = Candidates(keys, columns)
    size = len(keys)
    count = cute.size(fragment)
    for start in range(0, count, size):
        group = Candidates((), ())
        for i in range(start, start + size):
            if i < count:
                # pyrefly: ignore [bad-index]
                column = Int32(coordinates[i][1])
                # pyrefly: ignore [bad-argument-type]
                key = _key(fragment[i], None if columns else column, nans=nans)
                if padded:
                    key = Int32(select_(column < Int32(extent), key, Int32(EMPTY_KEY)))
            else:
                column, key = Int32(extent), Int32(EMPTY_KEY)
            group.keys.append(key)
            if columns:
                group.columns.append(column)
        group.sort()
        top.merge(group)
    return (*top.keys, *top.columns)


def topk_merge(
    keys: Sequence[Int32],
    columns: Sequence[Int32],
    other_keys: Sequence[Int32],
    other_columns: Sequence[Int32],
) -> tuple[Int32, ...]:
    """Combine the largest values of the two halves of a row."""
    pad = len(keys) - len(other_keys)
    top = Candidates(keys, columns)
    top.merge(
        Candidates(
            [*other_keys, *[Int32(EMPTY_KEY)] * pad],
            [*other_columns, *[Int32(0)] * pad] if columns else (),
        )
    )
    return (*top.keys, *top.columns)


def topk_value(key: Int32, *, packed: bool) -> Float32:
    """The value of a key, bit for bit unless it is a NaN."""
    bits = key & Int32(-256) if packed else key
    inverted = 0x7FFFFF00 if packed else 0x7FFFFFFF
    return (bits ^ ((bits >> Int32(31)) & Int32(inverted))).bitcast(Float32)
