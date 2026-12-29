# Runtime support of the ``packed`` layout of the exact fp32 GEMM (see
# ``simt_gemm_packed.py``).  The generated module imports it, and the kernel
# traces every helper inline.
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import cast

import cutlass
import cutlass.cute as cute

from ._warp_mma_runtime import ldg_v4_f32  # noqa: F401
from ._warp_mma_runtime import ldg_v4_f32_pred  # noqa: F401
from .device.ptx import cp_async_4  # noqa: F401
from .device.ptx import cp_async_4_zfill  # noqa: F401
from .device.ptx import cp_async_16  # noqa: F401
from .device.ptx import cp_async_16_zfill  # noqa: F401
from .device.ptx import lds_v4_f32
from .device.ptx import sts_v4_f32

if TYPE_CHECKING:
    from collections.abc import Sequence


@dataclass(frozen=True)
class StagedTile:
    """One thread's part of an operand tile in shared memory.

    The tile is ``[k step][packet]``, and a packet holds four neighbouring
    rows of one k step.  ``base`` is the address of the thread's first k step,
    ``packet`` the byte offset of its first packet in a k step and ``quads``
    the distances of all of them from it.  The packets of a k step are
    permuted by the number of its group of four k steps, counted from
    ``first_group``: offset ``o`` stands at ``o ^ 16 * (group % permutations)``.
    """

    base: cutlass.Int32
    step_bytes: int
    packet: cutlass.Int32
    quads: Sequence[int]
    first_group: cutlass.Int32
    permutations: int

    def load(self, step: int, quad: int) -> tuple[cutlass.Float32, ...]:
        packet = self.packet
        if self.permutations > 1:
            group = self.first_group + cutlass.Int32(step // 4)
            packet = packet ^ (
                (group & cutlass.Int32(self.permutations - 1)) * cutlass.Int32(16)
            )
        own = cutlass.Int32(step * self.step_bytes + self.quads[quad])
        words = lds_v4_f32(self.base + packet + own)
        return cast("tuple[cutlass.Float32, ...]", words)


def accumulate_products(
    acc: cute.Tensor,
    lhs: StagedTile,
    rhs: StagedTile,
    *,
    rows: int,
    columns: int,
    steps: Sequence[int],
) -> None:
    """Add the k steps ``steps`` to a thread's ``rows x columns`` register block.

    ``acc[row * columns + column]`` takes ``lhs[row] * rhs[column]`` of every
    k step in turn, each a fused multiply-add rounded once, two columns by one
    ``fma.rn.f32x2``.  The multiply-adds that share a pair of ``rhs`` stand
    together: ptxas then reads the pair from the register file once for
    several of them.
    """
    for step in steps:
        factors = [x for quad in range(rows // 4) for x in lhs.load(step, quad)]
        pairs = [x for quad in range(columns // 4) for x in rhs.load(step, quad)]
        for column in range(0, columns, 2):
            for row in range(rows):
                at = row * columns + column
                acc[at], acc[at + 1] = cute.arch.fma_packed_f32x2(
                    (factors[row], factors[row]),
                    (pairs[column], pairs[column + 1]),
                    (acc[at], acc[at + 1]),
                    rnd="rn",
                    ftz=False,
                )


def store_block(
    acc: cute.Tensor, base: cutlass.Int32, rows: Sequence[int], quads: Sequence[int]
) -> None:
    """Store a thread's register block to shared memory, four columns at a time.

    ``rows`` and ``quads`` are the byte offsets of its rows, and of its packets
    within a row, from ``base``.
    """
    at = 0
    for row in rows:
        for quad in quads:
            sts_v4_f32(
                base + cutlass.Int32(row + quad), *(acc[at + word] for word in range(4))
            )
            at += 4
