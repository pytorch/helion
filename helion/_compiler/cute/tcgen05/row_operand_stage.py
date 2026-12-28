"""Shared-memory copies of the matrices a staged epilogue reads by row.

In a normalization followed by a rotary embedding,

    y = (x @ w).view(m, h, d)
    y = y * torch.rsqrt((y * y).mean(-1, keepdim=True))
    out = y[..., ::2] * cos[:, None, :] - y[..., 1::2] * sin[:, None, :]

each of the 128 epilogue threads owns one row of the tile. If a thread loads
its own part of ``cos[row, :]``,

    for s in subtiles:                          # 32 columns of cos each
        fragment = acc[row, s]
        cos_r = cos[row, 32 * s : 32 * s + 32]  # eight 16-byte loads

one load of a warp touches 32 cache lines and moves 16 bytes of each. The A/B
ring leaves little of the L1 cache, so later loads miss the same lines again.
On GB300 a 2304x4608x1152 kernel takes 36.2 us with these loads and 19.8 us
with constants in their place.

The epilogue has nothing else to do while the K loop runs. Before it waits
for the accumulator it copies the operands of the tile to shared memory, with
neighboring threads on neighboring packets:

    for i in range(packets):
        cp.async(stage[thread % packets, row], cos[first_row + row, thread % packets])
        row += 128 / packets
    cp_async_commit_group()
    acc_pipeline.consumer_wait(...)
    cp_async_wait_group(0)
    ...
        cos_r = stage[packets of s, own row]

A group with more columns than fit keeps two subtiles in a ring and loads the
next one after every thread has read the last.
"""

from __future__ import annotations

import dataclasses
import textwrap
from typing import NamedTuple

from ..pipeline_smem import tcgen05_bookkeeping_smem_bytes
from ..tcgen05_constants import tcgen05_ab_smem_bytes_per_cta
from ..tcgen05_constants import tcgen05_round_up_smem_bytes

# One CTA's rows, which are also its epilogue threads.
ROWS = 128
# The widest copy of one thread.
PACKET_BYTES = 16
# stage[p, row] is packet 129 * p + row. Eight threads that write one row and
# eight threads that read one p then use eight different memory banks. With
# 128 the writers would share one.
PACKET_PITCH = ROWS + 1
# A ring holds the subtile being read and the one after it.
RING_SUBTILES = 2


@dataclasses.dataclass(frozen=True)
class RowOperand:
    """One matrix with a row per output row, whose rows start on a packet."""

    tensor: str
    dtype: str
    itemsize: int
    pitch: int  # elements between rows
    buffer: str

    @property
    def packet(self) -> int:
        return PACKET_BYTES // self.itemsize


@dataclasses.dataclass(frozen=True)
class RowOperandStage:
    """``slots`` subtiles of every operand, for the 128 rows of one CTA."""

    operands: tuple[RowOperand, ...]
    rows: int  # of the whole matrix
    columns: int  # of the operands that one group of output columns reads
    subtile: int  # of the operands that one output subtile reads
    slots: int
    clipped: bool  # whether the last tile has fewer rows
    thread: str
    row: str
    first_row: str
    local_row: str

    @property
    def is_ring(self) -> bool:
        return self.slots * self.subtile < self.columns

    def allocations(self) -> list[str]:
        lines = []
        for o in self.operands:
            packets = self.slots * self.subtile // o.packet
            lines.append(
                f"{o.buffer} = cute.make_tensor(cute.arch.alloc_smem({o.dtype}, "
                f"{packets * PACKET_PITCH * o.packet}, alignment=128), "
                f"cute.make_layout(({o.packet}, {packets}, {ROWS}), "
                f"stride=(1, {PACKET_PITCH * o.packet}, {o.packet})))"
            )
        return lines

    def rows_of_tile(self) -> list[str]:
        return [
            f"{self.local_row} = {self.row} % cutlass.Int32({ROWS})",
            f"{self.first_row} = {self.row} - {self.local_row}",
        ]

    def _staged(self, operand: RowOperand, packet: str, row: str) -> str:
        if self.is_ring:
            held = self.slots * self.subtile // operand.packet
            packet = f"({packet}) % cutlass.Int32({held})"
        return f"{operand.buffer}[(None, {packet}, {row})]"

    def _copies(self, first: str, count: int) -> str:
        """Start copying ``count`` subtiles from subtile ``first`` on."""
        lines = []
        for o in self.operands:
            per_subtile = self.subtile // o.packet
            packets = count * per_subtile
            # Thread t copies packets t, t + 128, ... of the rows in order.
            # Where 128 is a multiple of the packets of a row they are one
            # column of packets, and only constants separate the addresses.
            step = ROWS // packets if ROWS % packets == 0 else 0
            packet = self.thread if step else "_st_xg"
            address = (
                f"_st_xm = {packet} // cutlass.Int32({packets})\n"
                f"_st_xp = ({first}) * cutlass.Int32({per_subtile}) + "
                f"{packet} % cutlass.Int32({packets})\n"
                f"_st_xs = cute.make_tensor({o.tensor}.iterator, cute.make_layout("
                f"({o.packet}, {self.columns // o.packet}, {self.rows}), "
                f"stride=(1, {o.packet}, {o.pitch})))"
                f"[(None, _st_xp, {self.first_row} + _st_xm)]\n"
                f"_st_xd = {self._staged(o, '_st_xp', '_st_xm')}"
            )
            # cp.async.ca, through the L1 cache. With LoadCacheMode.GLOBAL
            # (cp.async.cg) a 3328x4864x896 kernel with 64 FP32 columns of cos
            # and sin takes 27.8 us instead of 24.6, a 2304x4608x1152 kernel
            # with a ring of 128 columns 32.4 us instead of 24.6 (GB300).
            copy = (
                "cute.copy(cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(), "
                f"{o.dtype}, num_bits_per_copy=128), "
                f"cute.make_tensor(_st_xs.iterator + {step * o.pitch} * _st_xi, _st_xs.layout), "
                f"cute.make_tensor(_st_xd.iterator + {step * o.packet} * _st_xi, _st_xd.layout))"
            )
            if self.clipped:
                copy = (
                    f"if {self.first_row} + _st_xm + cutlass.Int32({step} * _st_xi) "
                    f"< cutlass.Int32({self.rows}):\n    {copy}"
                )
            if step:
                lines.append(address)
            else:
                copy = (
                    f"_st_xg = {self.thread} + cutlass.Int32({ROWS} * _st_xi)\n"
                    f"{address}\n{copy}"
                )
            lines.append(
                f"for _st_xi in cutlass.range_constexpr({packets}):\n"
                + textwrap.indent(copy, "    ")
            )
        return "\n".join(lines)

    def start(self) -> list[str]:
        """Fill every slot, before the wait for the accumulator."""
        commit = "cute.arch.cp_async_commit_group()"
        if not self.is_ring:
            return [self._copies("cutlass.Int32(0)", self.slots), commit]
        return [
            line
            for s in range(self.slots)
            for line in (self._copies(f"cutlass.Int32({s})", 1), commit)
        ]

    def wait(self, barrier: str) -> list[str]:
        """Until the next subtile is there: the ring still loads the later ones."""
        pending = self.slots - 1 if self.is_ring else 0
        return [
            f"cute.arch.cp_async_wait_group({pending})",
            f"{barrier}.arrive_and_wait()",
        ]

    def refill(self, subtile: str) -> list[str]:
        """Load the subtile that takes the slot every thread has just read.

        Past the last subtile the group stays empty. Each thread then always
        has ``slots`` groups in flight, so ``wait`` can name a constant."""
        if not self.is_ring:
            return []
        following = f"{subtile} + cutlass.Int32({self.slots})"
        return [
            f"if {following} < cutlass.Int32({self.columns // self.subtile}):\n"
            + textwrap.indent(self._copies(following, 1), "    "),
            "cute.arch.cp_async_commit_group()",
        ]

    def read(self, tensor: str, subtile: str, fragment: str) -> str | None:
        """Copy this thread's part of one output subtile to ``fragment``."""
        o = next((o for o in self.operands if o.tensor == tensor), None)
        if o is None:
            return None
        packets = self.subtile // o.packet
        packet = f"({subtile}) * cutlass.Int32({packets}) + cutlass.Int32(_st_xp)"
        return (
            f"for _st_xp in cutlass.range_constexpr({packets}):\n"
            f"    cute.autovec_copy({self._staged(o, packet, self.local_row)}, "
            f"cute.make_tensor({fragment}.iterator + {o.packet} * _st_xp, "
            f"cute.make_layout({o.packet})))"
        )


def stages_rows(columns: int, block_n: int, row_bytes: int, aligned: bool) -> bool:
    """Can tiles of ``block_n`` columns stage the rows of a matrix that an
    epilogue reads, such as r in addmm(r, x, w).float().sum(-1)?

    The stage copies 16-byte packets of whole column tiles. Without it each
    thread loads the values of its own row one by one, and the 32 lanes of a
    warp read 32 rows:

        rcaux_r[i] = r[row, cutlass.select_(col < 3001, col, 0)]

    ``aligned`` tells whether the matrix starts at a packet.
    """
    return columns % block_n == 0 and row_bytes % PACKET_BYTES == 0 and aligned


class RowOperandFacts(NamedTuple):
    """The matrices an epilogue reads by row, as the search prices them."""

    columns: int  # of each matrix that one group of output columns reads
    lanes: int  # interleaved outputs that share a column
    itemsizes: tuple[int, ...]
    output_itemsize: int
    ring: bool  # whether one pass over a single group reads them


def subtile_columns(output_itemsize: int, columns: int, minimum: int = 32) -> int:
    """The columns an epilogue thread loads from the accumulator at once."""
    if columns % 64 == 0 and (
        output_itemsize == 1 or (output_itemsize == 2 and columns >= 256)
    ):
        return 64
    return min(columns, max(32, minimum))


def row_stage_smem_bytes(slots: int, subtile: int, itemsizes: tuple[int, ...]) -> int:
    return PACKET_PITCH * slots * subtile * sum(itemsizes)


def row_stage_slots(
    columns: int, subtile: int, itemsizes: tuple[int, ...], free: int, *, ring: bool
) -> int:
    """The subtiles to hold in ``free`` bytes: a whole group, a ring or none."""
    group = columns // subtile
    for slots in (group, RING_SUBTILES) if ring else (group,):
        if slots <= group and row_stage_smem_bytes(slots, subtile, itemsizes) <= free:
            return slots
    return 0


def row_stage_room(
    capacity: int,
    *,
    bm: int,
    bn: int,
    bk: int,
    input_itemsize: int,
    ab_stages: int,
    acc_stages: int,
    two_ctas: bool,
    store_bytes: int,
) -> int:
    """Shared memory of one CTA beside the A/B ring and the output ring."""
    return (
        capacity
        - tcgen05_ab_smem_bytes_per_cta(
            bm=bm,
            bn=bn,
            bk=bk,
            dtype_bytes=input_itemsize,
            ab_stages=ab_stages,
            cluster_m=2 if two_ctas else 1,
        )
        - tcgen05_round_up_smem_bytes(store_bytes, 1024)
        - tcgen05_bookkeeping_smem_bytes(ab_stages=ab_stages, acc_stages=acc_stages)
    )


def reloads_rows(
    facts: RowOperandFacts, capacity: int, *, bn: int, input_itemsize: int
) -> bool:
    """Whether the rows of one group take more than three A/B stages leave.

    A ring of 256 x 256 x 64 pairs then holds 96 KB and the output 32. For 128
    FP32 columns of cos and sin each CTA needs another 129, so its epilogue
    waits for the last subtiles after every K loop."""
    width = subtile_columns(facts.output_itemsize, bn)
    needed = row_stage_smem_bytes(1, facts.columns, facts.itemsizes)
    return needed > row_stage_room(
        capacity,
        bm=2 * ROWS,
        bn=bn,
        bk=64,
        input_itemsize=input_itemsize,
        ab_stages=3,
        acc_stages=2,
        two_ctas=True,
        store_bytes=2 * ROWS * width * facts.output_itemsize,
    )


def row_stage_rings(
    facts: RowOperandFacts,
    capacity: int,
    *,
    bm: int,
    bn: int,
    bk: int,
    input_itemsize: int,
    two_ctas: bool,
    deepest: int,
) -> list[int]:
    """The deepest A/B rings beside a whole group and beside a ring of it.

    Six stages of a 256 x 256 x 64 pair fill the shared memory, and every
    thread loads its row of cos and sin directly. Four leave room for 64 FP32
    columns of both."""
    if bm // (2 if two_ctas else 1) != ROWS:
        return []
    width = subtile_columns(facts.output_itemsize, bn)
    subtile = width // facts.lanes
    if facts.columns % subtile:
        return []
    group = facts.columns // subtile
    choices = [group]
    if facts.ring and facts.columns * facts.lanes == bn and group > RING_SUBTILES:
        choices.append(RING_SUBTILES)
    rings: list[int] = []
    for slots in choices:
        needed = row_stage_smem_bytes(slots, subtile, facts.itemsizes)
        fits = (
            ab_stages
            for ab_stages in range(deepest, 1, -1)
            if needed
            <= row_stage_room(
                capacity,
                bm=bm,
                bn=bn,
                bk=bk,
                input_itemsize=input_itemsize,
                ab_stages=ab_stages,
                acc_stages=2,
                two_ctas=two_ctas,
                store_bytes=2 * ROWS * width * facts.output_itemsize,
            )
        )
        if (ab_stages := next(fits, None)) is not None and ab_stages not in rings:
            rings.append(ab_stages)
    return rings
