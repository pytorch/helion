"""The ``packed`` layout of the exact fp32 GEMM (``cute_simt_mma_layout``).

The other two layouts (``simt_gemm.py``) do one multiply-add an instruction
and stage their operands element by element.  From sm_100 on, one instruction
does two exact multiply-adds that share a factor (``fma.rn.f32x2``), and this
layout is built around it:

* A thread's register block is at least 4x4.  Each multiply-add takes one
  element of the left operand and a pair of neighbouring columns of the right
  one.
* Both operand tiles are staged by k step, in 16-byte packets of four
  neighbouring rows (columns of the right operand), and have two buffers: the
  next k step's tiles arrive while the current ones are multiplied, and the
  loop has one barrier a step.
* An operand that is stored that way in global memory (``b`` of a row-major
  ``a @ b``) goes straight to shared memory by ``cp.async``.  One that is
  stored along k (``a`` of it) is turned around on the way: a thread loads a
  block of 4x4 elements, holds it in registers during a part of the
  multiply-adds and stores it by packets of rows.  Elements that are not in
  aligned packets are copied one by one.
* Neighbouring threads read few and distinct packets.  A shared-memory load of
  16 bytes takes 2.7 cycles of an SM when, of every four neighbouring lanes,
  at most two read different packets, and 4.2 otherwise (GB300).  So the bits
  of the thread number go to the row and to the column by turns.
* The k steps of a tile can be divided over groups of threads
  (``cute_simt_mma_k_groups``).  Each group sums its own k steps over the
  whole output tile, so a thread's register block is as many times larger
  and a load serves more multiply-adds; the groups' tiles are added at the
  end.  That is another order of the additions and nothing else.  With one
  group every element is the same chain of fused multiply-adds, in the order
  of k, as in the other layouts.

The generated program, 64x64 tiles and 64 k steps over 128 threads (``runtime``
is ``_simt_gemm_runtime``)::

    packed_smem = cute.arch.alloc_smem(cutlass.Float32, 16384, alignment=128)
    ...                                              # the first step's tiles
    for tile_offset_2 in range(0, K, 64):
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        packed_next = cutlass.Int32(1) - packed_buffer
        if tile_offset_2 + 64 < K:                   # the next step's tiles
            for packed_e in cutlass.range_constexpr(8):
                runtime.cp_async_16(packed_b_dst + ..., packed_b_src + ...)
            cute.arch.cp_async_commit_group()
            for packed_w in cutlass.range_constexpr(4):
                (packed_a_hold[...], ...) = runtime.ldg_v4_f32(...)
        runtime.accumulate_products(..., steps=range(0, 32))
        if tile_offset_2 + 64 < K:
            for packed_j in cutlass.range_constexpr(4):
                runtime.sts_v4_f32(packed_a_dst + ..., packed_a_hold[...], ...)
        ...                                          # the second half alike
        packed_buffer = packed_next
    cute.arch.sync_threads()
    runtime.store_block(packed_acc, ...)             # the finished tiles
    cute.arch.sync_threads()

and the scalar program behind it reads the finished tile from shared memory,
as it does with the other layouts.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

    import torch

    from ..compile_environment import CompileEnvironment

# (``CuteBackend.library_imports``)
RUNTIME = "_cute_simt_gemm_runtime"
MAX_PACKED_REGISTER_BLOCK = 128
_MAX_BLOCK_ROWS = 16
# A 128-byte line of shared memory holds eight packets.
_LINE_PACKETS = 8


# Everything a program defines: its prefix, "_" and one of these.
_NAMES = (
    *("smem", "base", "tid", "row", "column", "group", "end", "acc", "buffer"),
    *("next", "out", "e", "i", "j", "w"),
    *(
        f"{side}_{name}"
        for side in ("a", "b")
        for name in ("fast", "slow", "tile", "src", "dst", "hold")
    ),
)


def reserve_prefix(new_var: Callable[[str], str]) -> str:
    """What the names of one program start with, all of them reserved."""
    while True:
        prefix = new_var("packed")
        names = [f"{prefix}_{name}" for name in _NAMES]
        if all([new_var(name) == name for name in names]):
            return prefix


@dataclass(frozen=True)
class StepRange:
    """What is known at compile time of the steps of a k loop.

    ``multiple`` divides the first index of every step, and the last index of the
    loop plus one.  ``whole`` says that no step passes the loop's end, ``some``
    that there is a step at all.
    """

    multiple: int
    whole: bool
    some: bool


def step_range(bounds: Sequence[int], *, whole: bool, some: bool) -> StepRange:
    """The facts of steps whose bounds are sums of ``bounds``."""
    return StepRange(multiple=math.gcd(*bounds, 1 << 30), whole=whole, some=some)


@dataclass(frozen=True)
class OperandTile:
    """One operand's tile and the source it is copied from.

    A *row* of the tile is an index of the output axis the operand carries
    (M of the left operand, N of the right one).
    """

    # The source element at (row, k), and the element strides of the source
    # in its own dimension order: None where only the launch knows them.
    access: Callable[[str, str], str]
    strides: tuple[int | None, ...]
    extent: int
    offset_var: str
    # The comparisons that keep a row inside the operand (``>= 0``, ``< size``),
    # without those that every tile is known to pass.
    row_tests: tuple[str, ...]
    # The source stores the k steps of a row side by side, not the rows of a
    # k step.
    k_contiguous: bool
    # Four neighbours of the source are one aligned 16-byte packet, inside the
    # operand as a whole or not at all; else the elements are copied singly.
    whole_packets: bool

    @property
    def turned(self) -> bool:
        """Whether the tile passes through registers, by 4x4 blocks that are
        stored turned around."""
        return self.k_contiguous and self.whole_packets


@dataclass(frozen=True)
class PackedBlock:
    """How the threads divide the output tile and the k steps of a tile."""

    rows: int
    columns: int
    row_threads: int
    column_threads: int
    groups: int

    @property
    def threads(self) -> int:
        return self.row_threads * self.column_threads * self.groups


@dataclass(frozen=True)
class PackedGemm:
    """One GEMM of the packed layout."""

    lhs: OperandTile
    rhs: OperandTile
    block: PackedBlock
    bk: int
    steps: StepRange
    # Those that keep a k step inside the operands: none for a loop that starts at 0.
    k_tests: tuple[str, ...]

    @property
    def tile_words(self) -> int:
        return self.lhs.extent * self.rhs.extent

    @property
    def shared_words(self) -> int:
        """Two buffers of both operands, whose place the finished tiles take."""
        staged = 2 * self.bk * (self.lhs.extent + self.rhs.extent)
        return max(staged, self.block.groups * self.tile_words)


def operand_whole_packets(
    env: CompileEnvironment,
    source: torch.Tensor,
    *,
    dims: tuple[int, int],
    k_contiguous: bool,
    multiple: int,
) -> bool:
    """Whether an operand is copied by aligned 16-byte packets.

    ``dims`` are the source's row and k dimensions.  The elements of a packet
    are neighbours in the source, its first one is 16-byte aligned (the base,
    the stride of the other dimension and the tile's first index along the
    packets are whole packets), and it does not straddle an end of the operand:
    ``multiple`` divides the tiles' first index along the packets and the ends.
    """
    from .memory_ops import cute_tensor_base_is_aligned

    along, across = reversed(dims) if k_contiguous else dims
    stride = source.stride(across)
    if source.stride(along) != 1 or not isinstance(stride, int) or stride % 4:
        return False
    return multiple % 4 == 0 and cute_tensor_base_is_aligned(env, source, 16)


def packed_block(
    m_extent: int, n_extent: int, total_threads: int, groups: int
) -> PackedBlock | None:
    """The register block with the fewest operand loads, or None.

    Of the blocks of the right size (a thread's share of the tile, times
    ``groups``) in whole packets, the squarest: a k step loads ``rows +
    columns`` elements.  Between two of them the wider one, which reads 2%
    faster (GB300, 2048 x 2048 x 2048, 4x8 against 8x4).
    """
    blocks = []
    rows = 4
    while rows <= _MAX_BLOCK_ROWS:
        row_threads = m_extent // rows
        column_threads = total_threads // (row_threads * groups) if row_threads else 0
        columns = n_extent // column_threads if column_threads else 0
        block = PackedBlock(rows, columns, row_threads, column_threads, groups)
        if (
            columns
            and rows * row_threads == m_extent
            and columns * column_threads == n_extent
            and block.threads == total_threads
            and columns % 4 == 0
            and rows * columns <= MAX_PACKED_REGISTER_BLOCK
            and row_threads.bit_count() == 1
            and column_threads.bit_count() == 1
        ):
            blocks.append(block)
        rows *= 2
    if not blocks:
        return None
    return min(blocks, key=lambda block: (block.rows + block.columns, -block.columns))


def packets_divide(
    extent: int, bk: int, total_threads: int, *, k_contiguous: bool
) -> bool:
    """Whether the threads copy an operand tile in whole passes: a packet (or a
    turned block of four rows) each, over whole k steps (or rows of blocks)."""
    packets = extent // 4
    fast, slow = (bk // 4, packets) if k_contiguous else (packets, bk)
    return total_threads % fast == 0 and slow % (total_threads // fast) == 0


def packed_gemm(
    *,
    lhs: OperandTile,
    rhs: OperandTile,
    bk: int,
    steps: StepRange,
    k_tests: tuple[str, ...],
    total_threads: int,
    groups: int,
    shared_capacity: int = 0,
) -> PackedGemm | str:
    """The program of a GEMM, or why it has none.  ``shared_capacity`` is the
    shared memory of a CTA in bytes, 0 where it is not known."""
    if bk % (4 * groups):
        return f"a k step of {bk} is not whole packets for {groups} k groups"
    if total_threads.bit_count() != 1:
        return f"{total_threads} threads are not a power of two"
    block = packed_block(lhs.extent, rhs.extent, total_threads, groups)
    if block is None:
        return (
            f"no register block of whole packets covers the {lhs.extent}x{rhs.extent} "
            f"tile over {total_threads} threads and {groups} k groups"
        )
    for operand in (lhs, rhs):
        if not packets_divide(
            operand.extent, bk, total_threads, k_contiguous=operand.k_contiguous
        ):
            return (
                f"{total_threads} threads do not divide the packets of the "
                f"{operand.extent}x{bk} operand tile"
            )
        # A thread holds one block of an operand at a time, behind at least one
        # k step of its multiply-adds.
        blocks = operand.extent * bk // (16 * total_threads)
        if operand.turned and blocks > bk // groups:
            return (
                f"a thread turns {blocks} blocks of an operand around during "
                f"{bk // groups} k steps"
            )
    gemm = PackedGemm(
        lhs=lhs, rhs=rhs, block=block, bk=bk, steps=steps, k_tests=k_tests
    )
    if 0 < shared_capacity < 4 * gemm.shared_words:
        return (
            f"its tiles take {4 * gemm.shared_words} bytes of shared memory, and a "
            f"CTA has {shared_capacity}"
        )
    return gemm


def _int32(value: int | str) -> str:
    return f"cutlass.Int32({value})"


def _int64(value: int | str) -> str:
    return f"cutlass.Int64({value})"


def _bits(value: str, positions: Sequence[int]) -> str:
    """The number whose bits are those of ``value`` at ``positions``."""
    return " | ".join(
        f"((({value} >> {_int32(position)}) & {_int32(1)}) << {_int32(index)})"
        for index, position in enumerate(positions)
    ) or _int32(0)


def _thread_bits(block: PackedBlock) -> tuple[list[int], list[int], int]:
    """The bits of the thread number that make up the row's and the column's
    part, by turns, and the first bit of the group's."""
    row_bits = block.row_threads.bit_length() - 1
    column_bits = block.column_threads.bit_length() - 1
    rows: list[int] = []
    columns: list[int] = []
    position = 0
    while len(rows) < row_bits or len(columns) < column_bits:
        for bits, count in ((rows, row_bits), (columns, column_bits)):
            if len(bits) < count:
                bits.append(position)
                position += 1
    return rows, columns, position


def _quads(axis_threads: int, count: int) -> tuple[int, ...]:
    """The byte offsets of the packets a thread owns of a line: ``count``
    elements in packets that are ``axis_threads`` packets apart."""
    return tuple(index * axis_threads * 16 for index in range(count // 4))


@dataclass(frozen=True)
class _Staging:
    """The copies of one operand's tile to shared memory.

    A pass is one *unit* per thread.  Of a source that stores rows side by
    side a unit is a packet, and neighbouring threads copy neighbouring
    packets of a k step: eight of them fill 128 aligned bytes.  Of one that
    stores k steps side by side it is a block of four rows and four k steps:
    a thread loads its four packets, holds them in registers during a part of
    the current tile's multiply-adds, and stores them turned around.
    """

    tile: OperandTile
    prefix: str
    program: str
    bk: int
    threads: int
    axis_threads: int
    first_byte: int
    k_tests: tuple[str, ...]

    @property
    def line_packets(self) -> int:
        return self.tile.extent // 4

    @property
    def step_bytes(self) -> int:
        return self.tile.extent * 4

    @property
    def tile_bytes(self) -> int:
        return self.bk * self.step_bytes

    @property
    def fast_units(self) -> int:
        """The units side by side in the source: neighbouring threads'."""
        return self.bk // 4 if self.tile.k_contiguous else self.line_packets

    @property
    def slow_per_pass(self) -> int:
        """The k steps, or the quads of rows, that a pass covers."""
        return self.threads // self.fast_units

    @property
    def passes(self) -> int:
        slow = self.line_packets if self.tile.k_contiguous else self.bk
        return slow // self.slow_per_pass

    @property
    def permutations(self) -> int:
        """In how many ways the packets of a k step are permuted.

        Neighbouring threads store blocks of different k steps and the same
        rows, which would fall on the same bytes of different lines.
        """
        if not self.tile.k_contiguous:
            return 1
        return min(_LINE_PACKETS, self.slow_per_pass, self.axis_threads)

    def _source(self) -> tuple[str, int | str, int | str]:
        """The source's name and its strides along rows and k, in elements."""
        element = ast.parse(self.tile.access("row", "step"), mode="eval").body
        assert isinstance(element, ast.Subscript)
        assert isinstance(element.slice, ast.Tuple)
        dims = [ast.unparse(index) for index in element.slice.elts]
        assert sorted(dims) == ["row", "step"], dims
        source = ast.unparse(element.value)

        def stride(index: str) -> int | str:
            known = self.tile.strides[dims.index(index)]
            return (
                f"{source}.layout.stride[{dims.index(index)}]"
                if known is None
                else known
            )

        return source, stride("row"), stride("step")

    def _first(self) -> tuple[str, str]:
        """The row and the k step (of the tile) where a thread's first unit
        starts."""
        fast, slow = f"{self.prefix}_fast", f"{self.prefix}_slow"
        if self.tile.k_contiguous:
            return f"{slow} * {_int32(4)}", f"{fast} * {_int32(4)}"
        return f"{fast} * {_int32(4)}", slow

    def setup(self) -> list[str]:
        """What of the thread's addresses does not change with k."""
        source, row_stride, step_stride = self._source()
        name, tid = self.prefix, f"{self.program}_tid"
        row, step = self._first()
        packet = f"{name}_slow" if self.tile.k_contiguous else f"{name}_fast"
        if self.permutations > 1:
            packet = f"({packet} ^ ({name}_fast & {_int32(self.permutations - 1)}))"
        first = (
            f"{_int64(f'{self.tile.offset_var} + {row}')} * {_int64(row_stride)} + "
            f"{_int64(step)} * {_int64(step_stride)}"
        )
        into = f"{step} * {_int32(self.step_bytes)} + {packet} * {_int32(16)}"
        base = _int64(f"{source}.iterator.toint()")
        lines = [
            f"{name}_fast = {tid} % {_int32(self.fast_units)}",
            f"{name}_slow = {tid} // {_int32(self.fast_units)}",
            f"{name}_tile = {self.program}_base + {_int32(self.first_byte)}",
            f"{name}_src = {base} + ({first}) * {_int64(4)}",
            f"{name}_dst = {name}_tile + {into}",
        ]
        if self.tile.turned:
            lines.append(f"{name}_hold = cute.make_rmem_tensor(16, cutlass.Float32)")
        return lines

    def _loop(self, name: str) -> str:
        """A loop variable of the program."""
        return f"{self.program}_{name}"

    def _unit(
        self, step: str, number: int | str
    ) -> tuple[str, Callable[[int | str, int, str], str], str]:
        """The source address of the unit of pass ``number`` at k = ``step``,
        a function for the bytes from there to an element (``index``,
        ``factor``, axis), and the shared-memory offset of the unit."""
        _source, row_stride, step_stride = self._source()

        def scaled(index: int | str, factor: int, axis: str) -> str:
            stride = row_stride if axis == "row" else step_stride
            if isinstance(stride, int):
                return _int64(f"{index} * {factor * stride * 4}")
            return f"{_int64(f'{index} * {factor * 4}')} * {_int64(stride)}"

        if self.tile.k_contiguous:
            advance = scaled(number, self.slow_per_pass * 4, "row")
            into = self.slow_per_pass * 16
        else:
            advance = scaled(number, self.slow_per_pass, "step")
            into = self.slow_per_pass * self.step_bytes
        src = (
            f"{self.prefix}_src + {_int64(step)} * {_int64(step_stride)} * {_int64(4)} "
            f"+ {advance}"
        )
        return src, scaled, f"{self.prefix}_dst + {_int32(f'{number} * {into}')}"

    def _inside(
        self, step: str, row_word: str, step_word: str, number: int | str
    ) -> str:
        """The test that an element of the unit is inside the operand and the
        k loop, or nothing where every one is."""
        row, at = self._first()
        if self.tile.k_contiguous:
            row += f" + {_int32(f'{number} * {self.slow_per_pass * 4}')}"
        else:
            at += f" + {_int32(f'{number} * {self.slow_per_pass}')}"
        row = f"{self.tile.offset_var} + {row}{row_word}"
        at = f"{step} + {at}{step_word}"
        tests = [
            *(f"{row} {test}" for test in self.tile.row_tests),
            *(f"{at} {test}" for test in self.k_tests),
        ]
        return " and ".join(tests)

    def copies(self, step: str, buffer: str) -> list[str]:
        """The copies of the tile at k = ``step`` straight into one of its
        shared buffers."""
        if self.tile.turned:
            return []
        number, word, k_word = self._loop("e"), self._loop("w"), self._loop("j")
        src, scaled, unit = self._unit(step, number)
        dst = f"{unit} + ({buffer}) * {_int32(self.tile_bytes)}"
        lines = [f"for {number} in cutlass.range_constexpr({self.passes}):"]
        indent = "    "
        if self.tile.whole_packets:
            inside = self._inside(step, "", "", number)
            nbytes = 16
            copy, copy_zfill = f"{RUNTIME}.cp_async_16", f"{RUNTIME}.cp_async_16_zfill"
        else:
            lines.append(f"{indent}for {word} in cutlass.range_constexpr(4):")
            indent += "    "
            src += f" + {scaled(word, 1, 'row')}"
            dst += f" + cutlass.Int32({word} * 4)"
            step_word = ""
            if self.tile.k_contiguous:
                lines.append(f"{indent}for {k_word} in cutlass.range_constexpr(4):")
                indent += "    "
                src += f" + {scaled(k_word, 1, 'step')}"
                dst += f" + cutlass.Int32({k_word} * {self.step_bytes})"
                step_word = f" + cutlass.Int32({k_word})"
            inside = self._inside(step, f" + cutlass.Int32({word})", step_word, number)
            nbytes = 4
            copy, copy_zfill = f"{RUNTIME}.cp_async_4", f"{RUNTIME}.cp_async_4_zfill"
        if inside:
            read = f"{_int32(nbytes)} if {inside} else {_int32(0)}"
            lines.append(f"{indent}{copy_zfill}({dst}, {src}, {read})")
        else:
            lines.append(f"{indent}{copy}({dst}, {src})")
        return lines

    def load_held(self, step: str, number: int) -> list[str]:
        """Load the block of pass ``number`` of the tile at k = ``step``."""
        word = self._loop("w")
        src, scaled, _unit = self._unit(step, number)
        inside = self._inside(step, f" + cutlass.Int32({word})", "", number)
        source = f"{src} + {scaled(word, 1, 'row')}"
        words = ", ".join(f"{self.prefix}_hold[{word} * 4 + {j}]" for j in range(4))
        read = f"{_int32(1)} if {inside} else {_int32(0)}"
        load = (
            f"{RUNTIME}.ldg_v4_f32_pred({source}, {read})"
            if inside
            else f"{RUNTIME}.ldg_v4_f32({source})"
        )
        return [
            f"for {word} in cutlass.range_constexpr(4):",
            f"    ({words}) = {load}",
        ]

    def store_held(self, buffer: str, number: int) -> list[str]:
        """Store the block of pass ``number`` turned around: a packet of four
        rows for each of its k steps."""
        k_word = self._loop("j")
        _src, _scaled, unit = self._unit(_int32(0), number)
        words = ", ".join(f"{self.prefix}_hold[{4 * w} + {k_word}]" for w in range(4))
        dst = (
            f"{unit} + ({buffer}) * {_int32(self.tile_bytes)} + "
            f"cutlass.Int32({k_word} * {self.step_bytes})"
        )
        return [
            f"for {k_word} in cutlass.range_constexpr(4):",
            f"    {RUNTIME}.sts_v4_f32({dst}, {words})",
        ]

    def reader(self, coordinate: str, count: int, steps: int, group: str | None) -> str:
        """The packets a thread reads of a tile: its ``count`` rows, at the
        ``steps`` k steps its group takes."""
        base = f"{self.prefix}_tile + {self.program}_buffer * {_int32(self.tile_bytes)}"
        first = _int32(0)
        if group is not None:
            base += f" + {group} * {_int32(steps * self.step_bytes)}"
            first = f"{group} * {_int32(steps // 4)}"
        return (
            f"{RUNTIME}.StagedTile({base}, {self.step_bytes}, {coordinate} * "
            f"{_int32(16)}, {_quads(self.axis_threads, count)}, {first}, "
            f"{self.permutations})"
        )


def packed_program(
    gemm: PackedGemm,
    prefix: str,
    *,
    linear_tid: str,
    k_offset_var: str,
    k_iter: ast.expr,
    k_end_expr: str,
) -> list[ast.stmt]:
    """The whole GEMM: the staged k loop and the finished tiles, which
    ``finished_element`` reads.  ``prefix`` (``reserve_prefix``) starts every
    name it defines."""
    assert isinstance(k_iter, ast.Call) and k_iter.args
    begin = ast.unparse(k_iter.args[0]) if len(k_iter.args) > 1 else _int32(0)
    block = gemm.block
    steps = gemm.bk // block.groups
    group = f"{prefix}_group" if block.groups > 1 else None

    def staging(tile: OperandTile, side: str, axis_threads: int, at: int) -> _Staging:
        return _Staging(
            tile=tile,
            prefix=f"{prefix}_{side}",
            program=prefix,
            bk=gemm.bk,
            threads=block.threads,
            axis_threads=axis_threads,
            first_byte=at,
            k_tests=(
                *gemm.k_tests,
                *([] if gemm.steps.whole else [f"< {prefix}_end"]),
            ),
        )

    lhs = staging(gemm.lhs, "a", block.row_threads, 0)
    rhs = staging(gemm.rhs, "b", block.column_threads, 2 * lhs.tile_bytes)
    row_bits, column_bits, group_bit = _thread_bits(block)
    area = block.rows * block.columns
    shared = f"cutlass.Float32, {gemm.shared_words}, alignment=128"
    lines = [
        # A CTA can run the program again for its next tile (a persistent launch,
        # a loop around the product): every thread has read its elements of the
        # last finished tile before the operands take its place.
        "cute.arch.sync_threads()",
        f"{prefix}_smem = cute.arch.alloc_smem({shared})",
        f"{prefix}_base = {_int32(f'{prefix}_smem.toint()')}",
        f"{prefix}_tid = {linear_tid}",
        f"{prefix}_row = {_bits(f'{prefix}_tid', row_bits)}",
        f"{prefix}_column = {_bits(f'{prefix}_tid', column_bits)}",
    ]
    if group is not None:
        lines.append(f"{group} = {prefix}_tid >> {_int32(group_bit)}")
    if not gemm.steps.whole:
        lines.append(f"{prefix}_end = {_int32(k_end_expr)}")
    lines += [
        f"{prefix}_acc = cute.make_rmem_tensor({area}, cutlass.Float32)",
        f"for {prefix}_i in cutlass.range_constexpr({area}):",
        f"    {prefix}_acc[{prefix}_i] = cutlass.Float32(0.0)",
        *lhs.setup(),
        *rhs.setup(),
        f"{prefix}_buffer = {_int32(0)}",
    ]
    first_tiles = [
        *lhs.copies(begin, f"{prefix}_buffer"),
        *rhs.copies(begin, f"{prefix}_buffer"),
        "cute.arch.cp_async_commit_group()",
        *(
            line
            for side in (lhs, rhs)
            if side.tile.turned
            for number in range(side.passes)
            for line in (
                *side.load_held(begin, number),
                *side.store_held(f"{prefix}_buffer", number),
            )
        ),
    ]
    if not gemm.steps.some:
        # Without a k step no thread waits for a copy.
        first_tiles = [
            f"if {_int32(begin)} < {_int32(k_end_expr)}:",
            *(f"    {line}" for line in first_tiles),
        ]
    lines += first_tiles
    following = f"{k_offset_var} + {_int32(gemm.bk)}"
    more = f"if {following} < {_int32(k_end_expr)}:"
    # A block is loaded ahead of a part of the multiply-adds and stored behind
    # it, so a thread holds one of an operand at a time.
    held = [side for side in (lhs, rhs) if side.tile.turned]
    parts = min(steps, max((side.passes for side in held), default=1))
    products = []
    for part in range(parts):
        before, behind = [], []
        for side in held:
            for number in range(side.passes):
                first = number * parts // side.passes
                last = max(first, (number + 1) * parts // side.passes - 1)
                if part == first:
                    before += side.load_held(following, number)
                if part == last:
                    behind += side.store_held(f"{prefix}_next", number)
        if part == 0:
            before = [
                *lhs.copies(following, f"{prefix}_next"),
                *rhs.copies(following, f"{prefix}_next"),
                "cute.arch.cp_async_commit_group()",
                *before,
            ]
        if before:
            products += [more, *(f"    {line}" for line in before)]
        products.append(
            f"{RUNTIME}.accumulate_products({prefix}_acc, "
            f"{lhs.reader(f'{prefix}_row', block.rows, steps, group)}, "
            f"{rhs.reader(f'{prefix}_column', block.columns, steps, group)}, "
            f"rows={block.rows}, columns={block.columns}, "
            f"steps=range({part * steps // parts}, {(part + 1) * steps // parts}))"
        )
        if behind:
            products += [more, *(f"    {line}" for line in behind)]
    body = [
        # This step's tiles have arrived, and no thread reads the last step's.
        "cute.arch.cp_async_wait_group(0)",
        "cute.arch.sync_threads()",
        f"{prefix}_next = {_int32(1)} - {prefix}_buffer",
        *products,
        f"{prefix}_buffer = {prefix}_next",
    ]
    k_loop = ast.For(
        target=ast.Name(id=k_offset_var, ctx=ast.Store()),
        iter=k_iter,
        body=ast.parse("\n".join(body)).body,
        orelse=[],
    )
    m_tile, n_tile = gemm.lhs.extent, gemm.rhs.extent
    own_tile = "" if group is None else f" + {group} * {_int32(gemm.tile_words * 4)}"
    rows = tuple(
        (index // 4 * block.row_threads * 4 + index % 4) * n_tile * 4
        for index in range(block.rows)
    )
    own_block = (
        f"{prefix}_base{own_tile} + {prefix}_row * {_int32(n_tile * 16)} + "
        f"{prefix}_column * {_int32(16)}"
    )
    quads = _quads(block.column_threads, block.columns)
    layout = (
        f"({block.groups}, {m_tile}, {n_tile}), stride=({gemm.tile_words}, {n_tile}, 1)"
    )
    finish = [
        # The finished tiles take the operands' place.
        "cute.arch.sync_threads()",
        f"{RUNTIME}.store_block({prefix}_acc, {own_block}, {rows}, {quads})",
        f"{prefix}_out = cute.make_tensor({prefix}_smem, cute.make_layout({layout}))",
        "cute.arch.sync_threads()",
    ]
    return [
        *ast.parse("\n".join(lines)).body,
        k_loop,
        *ast.parse("\n".join(finish)).body,
    ]


def finished_element(gemm: PackedGemm, prefix: str, m_local: str, n_local: str) -> str:
    """An element of the product: the sum of the k groups' tiles, by halves."""
    terms = [
        f"{prefix}_out[{group}, {m_local}, {n_local}]"
        for group in range(gemm.block.groups)
    ]
    while len(terms) > 1:
        terms = [
            f"({left} + {right})"
            for left, right in zip(terms[::2], terms[1::2], strict=True)
        ]
    return terms[0]
