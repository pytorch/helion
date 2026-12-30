"""Inductor's ops.bucketize as a helper Helion inlines into the kernel."""

from __future__ import annotations

import torch
from torch._inductor.runtime.hints import DeviceProperties

from ... import language as hl


def wave_of_threads(device: torch.device) -> int:
    """The threads that `device` can hold at once, 0 if it does not say."""
    props = DeviceProperties.create(device)
    return (props.max_threads_per_multi_processor or 0) * props.multi_processor_count


def search_lookahead(device: torch.device, queries: int) -> bool:
    """Whether each probe also issues both that can follow it.

    For 15 edges, read edges[7], edges[3] and edges[11] together instead of
    edges[7] and then edges[where(left, 3, 11)]. That halves the chain of loads
    that a query waits for, and costs three loads for two decisions instead of
    two. It pays while the threads issue no more loads that way than a whole wave of
    them does without it, that is for up to two thirds of a wave of queries. Beyond
    that the third load can cost more than the wait: on a B200 a wave of int64
    queries less 1% over 65,535 edges takes 19.3 us with it and 14.7 without.
    """
    return 3 * queries <= 2 * wave_of_threads(device)


def probes_wait(n: int, lookahead: bool) -> bool:
    """Whether a probe of binary_search() over `n` edges waits for another.

    The first step does not. It reads edges[n // 2], and with `lookahead` both that
    can follow. That is all of one edge, and of three with `lookahead`.
    """
    return n.bit_length() > (2 if lookahead else 1)


def binary_search(
    values: torch.Tensor,
    edges: torch.Tensor,
    n: int,
    stride: int,
    base: torch.Tensor | int,
    right: bool,
    dtype: torch.dtype,
    lookahead: bool = False,
) -> torch.Tensor:
    """Return insertion positions in the last dim of a sorted tensor.

    A bf16 or fp16 value that the kernel computes is compared as computed, in fp32,
    like in Inductor's Triton kernels. An op beside the search takes the same value.
    For fp16 x = 1, y = x + 2**-12 and edges [1, 2]
        tmp2 = tmp0 + tmp1
        tmp3 = binary_search(tmp2, in1, 2, 1, 0, False, torch.int64)
        ...
        tmp7 = tmp6 - tmp2
    is 1 + 1 - y. With y rounded for the search alone it would be 1 + 0 - y, below
    zero. The comparisons that decide are eager's, even for NaNs in the boundaries;
    ``lookahead`` reads more edges and ignores half of them. For left
    insertion the test is ``value <= edge`` rather than ``value > edge``
    with the arms exchanged: an unordered comparison must advance lo.
    """
    if n == 0:
        return torch.zeros_like(values, dtype=dtype)

    # hi + lo and the strided address must both fit. An int64 output does
    # not by itself require int64 throughout the search.
    index = torch.int32 if max(2 * n, edges.numel()) < 2**31 else torch.int64
    lo = torch.zeros_like(values, dtype=index)
    hi = torch.full_like(lo, n)

    def below(i: torch.Tensor | int) -> torch.Tensor:
        # In the dtype of the values. Beside rows of fp16 edges, a computed value
        # without dims, in fp32, would be compared in fp16.
        pivot = hl.load(edges, [base + i * stride]).to(values.dtype)
        return values < pivot if right else values <= pivot

    # Only the last of ceil(log2(n+1)) steps can start with lo == hi.
    # Re-probing that upper bound keeps lo: it previously compared left.
    # For lo == n, probe n-1 instead (it previously compared right). With
    # [1, 2] and value 3, edges[lo] here would read edges[2].
    depth = n.bit_length()
    for level in range(0, depth - 1, 2 if lookahead else 1):
        mid = (lo + hi) >> 1
        left = below(mid)
        if lookahead:
            lower = (lo + mid) >> 1
            upper = (mid + 1 + hi) >> 1
            if level + 2 == depth:
                upper = torch.clamp_max(upper, n - 1)
            before_lower = below(lower)
            before_upper = below(upper)
            lo = torch.where(
                left,
                torch.where(before_lower, lo, lower + 1),
                torch.where(before_upper, mid + 1, upper + 1),
            )
            hi = torch.where(
                left,
                torch.where(before_lower, lower, mid),
                torch.where(before_upper, upper, hi),
            )
        else:
            lo = torch.where(left, lo, mid + 1)
            hi = torch.where(left, mid, hi)
    if not lookahead or depth % 2:
        mid = torch.clamp_max(lo, n - 1)
        lo = torch.where(below(mid), mid, mid + 1)
    return lo.to(dtype)
