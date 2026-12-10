"""The fetch window of a large-class TensorMap that a kernel rewrites on the
device, and the rewrites that keep it.

A lowering that reads every group's rows through one TensorMap rewrites the
map's base and extents for the group, and a group's last tile sticks out of
its map wherever the group is not whole tiles.  The device does not simply
clip such a box.  For the box rows outside the map it issues memory requests
at addresses it generates from the map's base, and where they fall depends on
the map's allocation class (``tensormap_alloc_class``): inside the fetch
window, the first bytes behind the map's base, in the large class, whether or
not the map reaches that far.  Measured on a GB300 with two-byte elements: the
first 2**17 bytes, for a map built for an operand of at least that size (one
of 128 x 512 elements, exactly 2**17 bytes, among them); maps built for
smaller operands read nothing outside them in the cases measured (128 x 256,
192 x 256 and 16 x 3584 elements).  Four-byte elements read the same byte
counts (the row map of the flat grouped FP32 template): maps built for
128 x 256 elements (2**17 bytes) and more read behind a last group of 68 or
100 rows of 256 elements, a map built for 100 x 256 elements did not, and
groups of 126 rows (129,024 bytes) and more read nothing outside their
operand.  Behind a short group at the end of an operand the window is memory
the caller does not own.

A template that is rewritten to another extent therefore takes the small
class, which asks for no mapped memory behind a map
(``tensormap_alloc_class.select_small_alloc_class``), unless the kernel can
show that every map cut from it holds the window.  The large class is worth
keeping where that can be shown: a small-class box that sticks out of its
map costs time, and a group that does not fill its tiles has one in every
tile.  Measured on a GB300 on grouped GEMMs whose groups hold 56 rows under
128-row tiles: with the rows' template in the small class a launch of
14.3 us takes 16.5 us, and on a second device one of 16.0 us takes 17.9 us.
The class of the weights' template was measured beside it and is worth no
such time (0.2 us at most on those launches), so that template takes the
small class like the rest.

Where the operand holds contiguous rows in front of a group, the group's map
starts ``shift`` rows in front of it: far enough to hold the window, but
never in front of the operand's first row.  The tile's row coordinate starts
at ``shift`` and the map still ends at the group's last row, so the box rows
behind the group are filled with zeros as before; the window is the
operand's own memory, and the map keeps the large class.  CuTe DSL 4.8.1
states the same rule for its own rewrite (``tensormap_replace`` of
``cutlass.experimental.primitives.nvvm_wrapper``): keeping the window
(``keep_oob_fetch_window``) is "only legal when at least 128 KiB of mapped
memory follows the descriptor's global address after the replacement".
A placed group that begins before the operand and crosses row zero uses its
signed first row as the shift. Its map begins at the operand's base and ends
at the group's last row. Its negative box coordinates read as zeros.
Where the window cannot be shown to lie inside the operand (rows whose
strides the kernel learns at launch, a map rewritten to a part of the tensor
it was built for, pointer tables the caller builds, an operand smaller than
the window), or where it does not fit behind the base the shift leaves
(``window_overrun_expr``), the template takes the small class.

The shift is counted when the kernel is compiled, for the operand it is
compiled for: rows of that operand's length, and at least the window's rows
of them.  An ordinary call binds anew for operands of other sizes.  A caller
may hand a compiled worklist kernel another count of rows of that length.
An operand of fewer rows than the window is smaller than the window, and
keeps the small class the encoder gave it: the host encodes the rows'
template from the launch's own tensor, ``cuTensorMapEncodeTiled`` picks the
large class only once the tensor holds 128 KiB (``tensormap_alloc_class``),
and the kernel leaves the class of that template as it was encoded.  The
maps cut from it ask for nothing behind them, and the shift, which is never
more than the rows in front of a group, keeps each inside the operand.  The
rows are counted with the compiled element size: the launcher refuses a
launch on rows of another element type
(``launcher._validate_compiled_dtypes``).  The flat grouped template's host
views its operand at the compiled extents.

The proof rests on the window's size: a large-class map asks for the 128 KiB
behind its address and for nothing else (``tensormap_alloc_class`` gives the
source).  The 2**17 bytes above are that size as measured, on a GB300.
"""

from __future__ import annotations


def fetch_window_elements(itemsize: int) -> int:
    """Elements behind the base of a large-class TensorMap that the device may
    fetch for a box sticking out of the map.

    Measured with two-byte and with four-byte elements: 2**17 bytes at both.
    Other element sizes were not measured and take the same byte count.
    """
    return (1 << 17) // itemsize


def fetch_window_rows(
    itemsize: int, row_elements: int, operand_elements: int
) -> int | None:
    """Rows that hold the fetch window, for an operand whose rows lie
    ``row_elements`` elements apart, or None for one whose map the host
    built over fewer than the window's elements (``operand_elements``): no
    shift makes a map of that operand hold the window, so its template
    takes the small class and each group keeps the map of its own rows.

    The caller vouches for both numbers.  Each row lies at least
    ``row_elements`` elements behind the one in front of it, so that the
    window counted in such rows is never short; rows that overlap have no
    such count.  ``operand_elements`` spans the memory the map was built
    over, which for contiguous rows is their elements.
    """
    window = fetch_window_elements(itemsize)
    if operand_elements < window:
        return None
    return -(-window // row_elements)


def row_shift_expr(window_rows: int, group_rows: str, rows_in_front: str) -> str:
    """The rows a group's map starts in front of the group, as a 32-bit device
    expression: the window's rows less the group's own, but at most the rows
    the operand holds in front of the group. A group crossing row zero has
    a signed first row in ``rows_in_front``: this returns that row, putting
    the map at the operand's base and its missing prefix before coordinate 0."""
    return (
        f"min(max(cutlass.Int32({window_rows}) - {group_rows}, cutlass.Int32(0)), "
        f"cutlass.Int32({rows_in_front}))"
    )


def window_overrun_expr(itemsize: int, map_base: str, operand_elements: int) -> str:
    """Whether the fetch window behind a map's base leaves the operand, as a
    64-bit device expression: ``map_base`` is the operand's element the map
    starts at, ``operand_elements`` what the operand holds.

    A map that starts at a row of its operand never does: its shift holds the
    window, or the map starts at the operand's first row. A base inside a row
    can (the flat grouped template, where a 32-bit wrap of the offsets may put
    a group there): the shift counts whole rows, so the map then starts
    inside the operand's first row, and the window behind it can end behind
    the operand.
    """
    return (
        f"cutlass.Int64({map_base}) + cutlass.Int64({fetch_window_elements(itemsize)}) "
        f"> cutlass.Int64({operand_elements})"
    )
