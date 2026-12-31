# pyrefly: ignore-errors
"""Device helper of ``cute_lane_quotients`` (``lane_quotients.py`` has the
rewrite and the argument): two fp64 quotients of values that every thread of
a reduction's thread group holds, taken by one division.

The lower half of the group's lanes divides the first pair of operands and
the upper half the second; one shuffle across the halves hands every lane
the quotient the other half took.  Each quotient is the division the kernel
wrote, of the same operands, so its bits are the same.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute


@cute.jit
def lane_quotients(
    numerator_0: object,
    denominator_0: object,
    numerator_1: object,
    denominator_1: object,
    threads_in_group: cutlass.Constexpr[int],
) -> tuple[cutlass.Float64, cutlass.Float64]:
    """``(numerator_0 / denominator_0, numerator_1 / denominator_1)`` in
    fp64, of operands that the ``threads_in_group`` lanes of the caller's
    thread group all hold (a power of two, at least two; the group is the
    one ``cute.arch.warp_reduction`` folds, a run of lanes that starts at a
    multiple of its size)."""
    half = threads_in_group // 2
    upper = (
        cutlass.Int32(cute.arch.lane_idx()) & cutlass.Int32(half)
    ) != cutlass.Int32(0)
    numerator = cutlass.Float64(numerator_1) if upper else cutlass.Float64(numerator_0)
    denominator = (
        cutlass.Float64(denominator_1) if upper else cutlass.Float64(denominator_0)
    )
    quotient = numerator / denominator
    other = cute.arch.shuffle_sync_bfly(
        quotient, offset=half, mask=-1, mask_and_clamp=31
    )
    return (other if upper else quotient), (quotient if upper else other)
