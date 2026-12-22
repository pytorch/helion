"""Inductor's random ops that Helion has no language op for, written as the
torch ops Helion compiles, for HelionKernel to call from a kernel."""

from __future__ import annotations

import torch

from ...language.random_ops import _philox_randn_from_seed_and_offset
from ...language.random_ops import _philox_words


def randn(seed: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    """Inductor's tl.randn(seed, offset.to(tl.uint32)) draws a normal float32
    from the first two words of Philox at the element's flat index. Use
    Helion's Box-Muller transform with Inductor's explicit seed and counter:
        tmp0 = in0[()]                          # seeds[i] (ops.load_seed)
        tmp1 = (tile_x.index).to(torch.int32)
        tmp2 = randn(tmp0, tmp1)
    torch.randn inside the kernel would draw a new seed. Zero-extend the
    counter as for HelionKernel.rand(). With seed 1234567890123, offset -1
    sign-extended to int64 draws 0.4739 instead of 1.7454 at 2**32 - 1.
    """
    return _philox_randn_from_seed_and_offset(seed, offset.to(torch.int64) & 0xFFFFFFFF)


def randint64(
    seed: torch.Tensor, offset: torch.Tensor, low: int, high: int
) -> torch.Tensor:
    """Inductor's ops.randint64, as its Triton kernels draw it
    (triton_helpers.randint64): the first two words r0 and r1 of Philox at
    the counter (offset as uint32, 0, 0, 0) with the key seed, read as the
    uint64 r0 | r1 << 32, taken modulo high - low and offset by low. A kernel
    calls it on the seed and the element's flat index,
        tmp0 = in0[()]                          # seeds[i] (ops.load_seed)
        tmp1 = (tile_x.index).to(torch.int32)   # offset
        tmp2 = randint64(tmp0, tmp1, 0, 44100)
    and Helion draws the two words in the kernel (``tl.randint4x`` where the
    backend lowers them natively, ``Backend.lowers_philox_words``, the ten
    Philox rounds inlined elsewhere). The uint64
    remainder is computed in int64 as (r1 * 2**32 + r0) mod size, from the
    remainders of r1 and r0, whose products stay below 2**63 for a size of up
    to 2**31 (HelionKernel.randint64() declines larger ones)."""
    c0, c1 = _philox_words(seed, offset.to(torch.int64) & 0xFFFFFFFF, 2)
    size = high - low
    return (c1 % size * (2**32 % size) + c0 % size) % size + low
