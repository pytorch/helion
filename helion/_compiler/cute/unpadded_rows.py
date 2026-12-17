"""The layout ``cute_unpadded_rows`` runs a persistent reduction row in.

CuTe pads a persistent reduction row whose static length is not a power of
two to the next one and masks the padding, and a masked row stays on one warp
walking scalar lanes.  The knob instead runs such a row unpadded when the
config gives it a whole number of warps that one vector per thread covers
exactly: 768 columns as 96 threads of 8 elements is the multi-warp vector row,
combined across warps through shared memory.  The config normalization and the
reduction emitter decide it with the same predicate.

A resident reduction (``resident_reductions``) keeps a row in each thread's
registers, ``threads x lanes`` elements, and so runs a row of any static
length unpadded that its threads tile, whatever the knob says: 2560 columns
as 160 threads of 16 lanes (``resident_row_layout``).  Its sum over the CTA
reduces whole warps, or one power-of-two subgroup of a warp.
"""

from __future__ import annotations

from .reduction_lanes import WARP_THREADS


def unpadded_row_layout(threads: object, vec: object, numel: int) -> bool:
    """Whether ``threads`` threads of ``vec`` elements each cover a row of
    ``numel`` elements exactly, in whole warps."""
    return (
        isinstance(threads, int)
        and isinstance(vec, int)
        and vec > 1
        and threads > 0
        and threads % WARP_THREADS == 0
        and threads * vec == numel
    )


def resident_row_layout(threads: object, numel: int) -> bool:
    """Whether ``threads`` threads hold a resident row of ``numel`` elements
    in whole lanes each, and the row's sum over the CTA can combine them:
    whole warps, or a power of two of at most one warp."""
    return (
        isinstance(threads, int)
        and threads > 0
        and numel % threads == 0
        and (
            threads % WARP_THREADS == 0
            if threads > WARP_THREADS
            else threads & (threads - 1) == 0
        )
    )
