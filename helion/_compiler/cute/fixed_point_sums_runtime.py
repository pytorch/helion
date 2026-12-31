# pyrefly: ignore-errors
"""Device helpers of ``cute_fixed_point_sums`` (``fixed_point_sums.py`` has
the rewrite and the argument): the fp64 sums of the deviations of 16-bit
floats from a pivot, and of their squares, taken in integers (``fx_*``),
and the same sums of fp32 elements, taken in limbs (``fxw_*``, further
down).

A thread holds ``sx = sum(X)`` and ``sxx = sum(X * X)`` of ``X = x * 2**k``
over the ``n`` elements that are in its window: ``x * 2**k`` is an integer
below ``2**27``.  ``fx_group`` adds a group of lanes: one conversion a
lane, and two tests of the scaled values a group.  An element is at or
past the window's top when ``|x * 2**k| >= 2**27``, and on the grid when
``x * 2**k`` is zero or at least ``2**p`` in magnitude, ``p`` the fraction
bits of its type: its significand is an integer times ``2**-p``.  (A
smaller value that is an integer all the same, by its trailing zeros,
counts as off the grid.)

The exponent ``k`` only falls (the window only rises), and never below
what holds the pivot, so ``P = pivot * 2**k`` stays below
``2**(27 - _MARGIN)`` and the moments about it fit 64 bits for
``_MAX_COUNT`` elements.  The fp64 accumulators the kernel declared take
what the integers cannot: the elements outside the window, through the
statements the kernel wrote, and the integer sums whenever they are full
or the window moves by a step they are no multiple of.

What a group seldom needs stays out of its straight path, which takes
care: the compilers turn a branch around statements without a loop into
selects and predicated instructions, however many (and a predicated fp64
instruction costs what an executed one costs).  So such a path either
holds a loop, or is a loop itself, one that repeats on ``_opaque_false()``
and so runs once, with what it computes hanging on its counter, so that
nothing of it is hoisted ahead of the loop, where every group would run it.
"""

from __future__ import annotations

import operator

import cutlass
import cutlass.cute as cute

from .fixed_point_fold import FOLD_WORDS
from .reduce_helpers import _cute_tree_fold

# An element is in the window when ``|x * 2**k| < 2**_WINDOW_BITS``.
_WINDOW_BITS = 27
_LIMIT = float(1 << _WINDOW_BITS)
# A raised window tops out this many binades above the largest element seen.
_MARGIN = 4
# ``n`` stays at or below this: 255 squares, each below 2**54 (``|X|`` is
# below 2**27), sum to less than 2**62 and fit a signed 64-bit integer.
_MAX_COUNT = 255
# ``2**k`` and ``2**-k`` are normal fp32 numbers, and ``x * 2**k`` is exact
# for every bf16 and fp16 ``x`` (no fp32 subnormal loses a bit of it).
_MIN_K = -16
_MAX_K = 127
# The largest finite fp32 number.
_FLT_MAX = 3.4028234663852886e38
# One mask word of the lanes a group sends to fp64.
_MASK_LANES = 32
# The lanes whose integers a 32-bit sum holds: 16 values below 2**27.
_SUM_LANES = 16


def _layout(value: object) -> tuple[int, int, int]:
    """``(shift, k0, first_nonfinite)`` of a 16-bit float type: the exponent
    field starts at bit ``shift`` of the magnitude's bits; a value of field
    ``e`` is below ``2**(e + _WINDOW_BITS - k0)``, so ``k0 - e`` is the
    largest ``k`` that keeps it in the window; and a magnitude pattern from
    ``first_nonfinite`` on is an infinity or a NaN."""
    kind = type(value)
    if kind is cutlass.BFloat16:
        return 7, _WINDOW_BITS + 126, 0x7F80
    if kind is cutlass.Float16:
        return 10, _WINDOW_BITS + 14, 0x7C00
    raise TypeError(f"cute_fixed_point_sums takes bf16 and fp16 elements, not {kind}")


def _magnitude_bits(value: object) -> cutlass.Int32:
    return cutlass.Int32(cutlass.Uint32(value.bitcast(cutlass.Uint16))) & cutlass.Int32(
        0x7FFF
    )


def _pow2_f64(exponent: cutlass.Int32) -> cutlass.Float64:
    return (
        cutlass.Uint64(cutlass.Int64(exponent) + cutlass.Int64(1023))
        << cutlass.Uint64(52)
    ).bitcast(cutlass.Float64)


def _opaque_false() -> cutlass.Boolean:
    """False, which no compiler can tell: a running thread is in its warp's
    active mask.  A loop that repeats on it runs once and stays a branch."""
    return cute.arch.activemask() == cutlass.Uint32(0)


def fx_scale(k: cutlass.Int32) -> cutlass.Float32:
    """``2**k`` in fp32."""
    return (cutlass.Uint32(k + cutlass.Int32(127)) << cutlass.Uint32(23)).bitcast(
        cutlass.Float32
    )


@cute.jit
def _unclamped_k(
    magnitude: cutlass.Int32,
    shift: cutlass.Constexpr[int],
    k0: cutlass.Constexpr[int],
) -> cutlass.Int32:
    return cutlass.Int32(k0 - _MARGIN) - (magnitude >> cutlass.Int32(shift))


@cute.jit
def _window_k(
    magnitude: cutlass.Int32,
    shift: cutlass.Constexpr[int],
    k0: cutlass.Constexpr[int],
) -> cutlass.Int32:
    k = _unclamped_k(magnitude, shift, k0)
    k = cute.math.max(k, cutlass.Int32(_MIN_K))
    return cute.math.min(k, cutlass.Int32(_MAX_K))


@cute.jit
def _top(lanes: list, nonfinite: cutlass.Constexpr[int]) -> cutlass.Int32:
    """The largest magnitude pattern among the finite elements of a group."""
    top = cutlass.Int32(0)
    for lane in cutlass.range_constexpr(len(lanes)):
        magnitude = _magnitude_bits(lanes[lane])
        finite = magnitude < cutlass.Int32(nonfinite)
        top = cute.math.max(top, magnitude if finite else cutlass.Int32(0))
    return top


def _max_u32(a: cutlass.Uint32, b: cutlass.Uint32) -> cutlass.Uint32:
    return cute.arch.inline_ptx(
        "max.u32 {$w0}, {$r0}, {$r1};",
        write_only_types=[cutlass.Uint32],
        read_only_args=[a, b],
    )


def _again(value: object, one: cutlass.Int32) -> object:
    """``value`` once more, for a path few groups take: by its bits times
    ``one``, a one that no compiler knows (a loop's counter, an opaque
    test), so that its conversions are not shared with the straight
    path's, whose results would then stay in registers from there on."""
    bits = cutlass.Uint32(value.bitcast(cutlass.Uint16)) * cutlass.Uint32(one)
    return cutlass.Uint16(bits).bitcast(type(value))


def _on_grid(scaled: cutlass.Float32, shift: int) -> cutlass.Boolean:
    """``scaled = x * 2**k`` is an integer, by its magnitude: zero, or at
    least ``2**shift`` (a NaN is neither)."""
    return (scaled == cutlass.Float32(0.0)) | (
        cute.math.absf(scaled) >= cutlass.Float32(float(1 << shift))
    )


@cute.jit
def fx_begin(pivot: object) -> tuple[cute.Numeric, ...]:
    """``(k, forced)`` of a thread that has met no element: its window holds
    the pivot alone (``fx_group`` places it over the thread's first group).
    ``forced`` sends every group through ``fx_slow``: the pivot is an
    infinity, a NaN or too large for any window."""
    k = cutlass.Int32(_MAX_K)
    forced = cutlass.Boolean(False)
    if cutlass.const_expr(pivot is not None):
        shift, k0, nonfinite = _layout(pivot)
        magnitude = _magnitude_bits(pivot)
        forced = (magnitude >= cutlass.Int32(nonfinite)) | (
            _unclamped_k(magnitude, shift, k0) < cutlass.Int32(_MIN_K)
        )
        k = _window_k(magnitude, shift, k0)
    return k, forced


def _floor(scaled: cutlass.Float32) -> cutlass.Int32:
    """``scaled`` as an integer, rounded down, in one instruction (it
    saturates, and gives zero for a NaN)."""
    return cute.arch.inline_ptx(
        "cvt.rmi.s32.f32 {$w0}, {$r0};",
        write_only_types=[cutlass.Int32],
        read_only_args=[scaled],
    )


@cute.jit
def _scaled_f64(
    value: cutlass.Float64, nonzero: cutlass.Boolean, exponent: cutlass.Int32
) -> cutlass.Float64:
    """``value * 2**exponent`` of a converted integer, by its exponent field
    (no fp64 instruction; no result leaves the normal range)."""
    # (the 12 bits that stay in the word: an exponent the trace knows, as
    # that of a site without a pivot outside every loop, is shifted in
    # Python, where a negative one's upper bits would pass 64 bits)
    bits = value.bitcast(cutlass.Uint64) + (
        (cutlass.Uint64(cutlass.Int64(exponent)) & cutlass.Uint64(0xFFF))
        << cutlass.Uint64(52)
    )
    return bits.bitcast(cutlass.Float64) if nonzero else cutlass.Float64(0.0)


@cute.jit
def _moments(
    sx: cutlass.Int64,
    sxx: cutlass.Int64,
    n: cutlass.Int32,
    k: cutlass.Int32,
    pivot: object,
) -> tuple[cutlass.Float64, cutlass.Float64]:
    """The fp64 sums of ``x - pivot`` and of its square over the ``n``
    elements in the integer sums."""
    first = sx
    second = sxx
    remainder = cutlass.Float32(0.0)
    if cutlass.const_expr(pivot is not None):
        # pivot * 2**k = whole + remainder, both exact; |whole| < 2**23.
        scaled = cutlass.Float32(pivot) * fx_scale(k)
        whole = cutlass.Int32(scaled)
        remainder = scaled - cutlass.Float32(whole)
        count = cutlass.Int64(n)
        offset = cutlass.Int64(whole)
        first = sx - count * offset
        second = sxx - cutlass.Int64(2) * offset * sx + count * offset * offset
    minus_k = cutlass.Int32(0) - k
    c1 = _scaled_f64(cutlass.Float64(first), first != cutlass.Int64(0), minus_k)
    c2 = _scaled_f64(
        cutlass.Float64(cutlass.Uint64(second)),
        second != cutlass.Int64(0),
        minus_k - k,
    )
    if cutlass.const_expr(pivot is not None):
        # The pivot's part below the grid, in fp64 and out of line.  The loop
        # runs once; its operands hang on its own counter, so none of its
        # fp64 instructions is hoisted ahead of it.
        todo = (
            cutlass.Int32(1)
            if (remainder != cutlass.Float32(0.0)) & (n != cutlass.Int32(0))
            else cutlass.Int32(0)
        )
        while todo != cutlass.Int32(0):
            below = cutlass.Float64(remainder * cutlass.Float32(todo)) * _pow2_f64(
                minus_k
            )
            count_f64 = cutlass.Float64(n * todo)
            c2 = c2 - cutlass.Float64(2.0) * below * c1 + count_f64 * below * below
            c1 = c1 - count_f64 * below
            todo = cutlass.Int32(1) if _opaque_false() else cutlass.Int32(0)
    return c1, c2


@cute.jit
def _drain(
    acc1: cutlass.Float64,
    acc2: cutlass.Float64,
    sx: cutlass.Int64,
    sxx: cutlass.Int64,
    n: cutlass.Int32,
    k: cutlass.Int32,
    pivot: object,
) -> tuple[cutlass.Float64, cutlass.Float64]:
    c1, c2 = _moments(sx, sxx, n, k, pivot)
    return acc1 + c1, acc2 + c2


@cute.jit
def fx_finish(
    acc1: cutlass.Float64,
    acc2: cutlass.Float64,
    used: cutlass.Boolean,
    sx: cutlass.Int64,
    sxx: cutlass.Int64,
    n: cutlass.Int32,
    k: cutlass.Int32,
    pivot: object,
) -> tuple[cutlass.Float64, cutlass.Float64]:
    """The thread's two fp64 sums: the integer sums' moments, with the fp64
    accumulators added where the thread ``used`` them (out of line)."""
    c1, c2 = _moments(sx, sxx, n, k, pivot)
    todo = cutlass.Int32(1) if used else cutlass.Int32(0)
    while todo != cutlass.Int32(0):
        c1 = c1 + acc1
        c2 = c2 + acc2
        todo = cutlass.Int32(1) if _opaque_false() else cutlass.Int32(0)
    return c1, c2


@cute.jit
def fx_slow(
    acc1: cutlass.Float64,
    acc2: cutlass.Float64,
    used: cutlass.Boolean,
    sx: cutlass.Int64,
    sxx: cutlass.Int64,
    n: cutlass.Int32,
    k: cutlass.Int32,
    forced: cutlass.Boolean,
    pivot: object,
    lanes: list,
    valids: list,
    filled: cutlass.Constexpr[bool],
) -> tuple[cute.Numeric, ...]:
    """Sum a group that holds an element at or past the window's top (or
    an infinity or a NaN, or follows such a pivot), from the integer sums
    the group started with (``sx``, ``sxx``, ``n``); returns ``(acc1, acc2,
    used, sx, sxx, n, k)``.

    The window rises over the group's largest finite element; the integer
    sums follow it when they are multiples of the new quantum and are
    drained into ``acc1`` and ``acc2`` otherwise.  The elements still
    outside go through the kernel's own fp64 statements, one loop trip
    each.  ``filled`` (``fx_group``): the lanes that are not counted hold
    the pivot and count like the others, except behind a ``forced`` pivot,
    where they stay out (an infinite pivot's deviation from itself is a
    NaN)."""
    lane_count = len(lanes)
    shift, k0, nonfinite = _layout(lanes[0])
    # The integer sums take a mask word of lanes at a time, each with room
    # for it.
    if n > cutlass.Int32(_MAX_COUNT - min(lane_count, _MASK_LANES)):
        acc1, acc2 = _drain(acc1, acc2, sx, sxx, n, k, pivot)
        sx = cutlass.Int64(0)
        sxx = cutlass.Int64(0)
        n = cutlass.Int32(0)
        used = cutlass.Boolean(True)
    raised = _window_k(_top(lanes, nonfinite), shift, k0)
    if raised < k:
        delta = k - raised
        step = cute.math.min(delta, cutlass.Int32(31))
        low1 = (cutlass.Int64(1) << cutlass.Int64(step)) - cutlass.Int64(1)
        low2 = (cutlass.Int64(1) << cutlass.Int64(step + step)) - cutlass.Int64(1)
        whole = (
            (delta < cutlass.Int32(31))
            & ((sx & low1) == cutlass.Int64(0))
            & ((sxx & low2) == cutlass.Int64(0))
        )
        if whole | (sxx == cutlass.Int64(0)):
            sx = sx >> cutlass.Int64(step)
            sxx = cutlass.Int64(cutlass.Uint64(sxx) >> cutlass.Uint64(step + step))
        else:
            acc1, acc2 = _drain(acc1, acc2, sx, sxx, n, k, pivot)
            sx = cutlass.Int64(0)
            sxx = cutlass.Int64(0)
            n = cutlass.Int32(0)
            used = cutlass.Boolean(True)
        k = raised
    scale = fx_scale(k)
    for base in cutlass.range_constexpr(0, lane_count, _MASK_LANES):
        chunk = min(_MASK_LANES, lane_count - base)
        if cutlass.const_expr(base > 0):
            if n > cutlass.Int32(_MAX_COUNT - chunk):
                acc1, acc2 = _drain(acc1, acc2, sx, sxx, n, k, pivot)
                sx = cutlass.Int64(0)
                sxx = cutlass.Int64(0)
                n = cutlass.Int32(0)
                used = cutlass.Boolean(True)
        escaped = cutlass.Uint32(0)
        for lane in cutlass.range_constexpr(chunk):
            scaled = cutlass.Float32(lanes[base + lane]) * scale
            integer = cutlass.Int32(scaled)
            inside = (
                _on_grid(scaled, shift)
                & (cute.math.absf(scaled) < cutlass.Float32(_LIMIT))
                & (forced == cutlass.Boolean(False))
            )
            leaves = inside == cutlass.Boolean(False)
            if cutlass.const_expr(valids[base + lane] is not None):
                # A lane that is not counted is a zero, and stays out of ``n``
                # (``filled``: it is the pivot, and stays out behind a pivot
                # that is ``forced`` alone).
                counted = valids[base + lane] != cutlass.Int32(0)
                if cutlass.const_expr(filled):
                    counted = counted | (forced == cutlass.Boolean(False))
                inside = inside & counted
                leaves = leaves & counted
            taken = integer if inside else cutlass.Int32(0)
            sx = sx + cutlass.Int64(taken)
            sxx = sxx + cute.arch.mul_wide(taken, taken)
            n = n + (cutlass.Int32(1) if inside else cutlass.Int32(0))
            escaped = escaped | (
                cutlass.Uint32(1 << lane) if leaves else cutlass.Uint32(0)
            )
        while escaped != cutlass.Uint32(0):
            lowest = escaped & (cutlass.Uint32(0) - escaped)
            x = lanes[base]
            for lane in cutlass.range_constexpr(1, chunk):
                x = lanes[base + lane] if lowest == cutlass.Uint32(1 << lane) else x
            deviation = cutlass.Float64(x)
            if cutlass.const_expr(pivot is not None):
                deviation = deviation - cutlass.Float64(pivot)
            acc1 = acc1 + deviation
            acc2 = acc2 + deviation * deviation
            escaped = escaped ^ lowest
            used = cutlass.Boolean(True)
    return acc1, acc2, used, sx, sxx, n, k


@cute.jit
def fx_group(
    acc1: cutlass.Float64,
    acc2: cutlass.Float64,
    used: cutlass.Boolean,
    sx: cutlass.Int64,
    sxx: cutlass.Int64,
    n: cutlass.Int32,
    k: cutlass.Int32,
    forced: cutlass.Boolean,
    pivot: object,
    lanes: list,
    valids: list,
    filled: cutlass.Constexpr[bool],
) -> tuple[cute.Numeric, ...]:
    """Add a group of lanes to the thread's sums; returns ``(acc1, acc2,
    used, sx, sxx, n, k)``.  ``lanes`` holds the elements and ``valids``,
    per lane, None or the lane's count: one, or zero for a lane that is not
    counted, whose element is then a zero.  ``filled``: the element of a
    lane that is not counted is the pivot instead.  Such a lane adds nothing
    to either sum of deviations, so the straight path counts every lane (a
    constant a group, where a counted validity costs each lane a compare, a
    select and adds) and ``valids`` is read out of line alone, by
    ``fx_slow`` behind a ``forced`` pivot.

    The straight path is one conversion, one 32-bit add, one ``mul.wide``
    and the two tests' updates a lane.  Out of line: a thread whose integer
    sums are empty places its window over the group first, and behind the
    lanes one branch takes the rest: sums without room for the group drain
    into ``acc1`` and ``acc2``; the elements off the grid leave the integer
    sums again for the kernel's fp64 statements, one loop trip each; and a
    group with an element at or past the window's top is summed again by
    ``fx_slow``."""
    lane_count = len(lanes)
    shift, k0, nonfinite = _layout(lanes[0])
    if cutlass.const_expr(lane_count > _MAX_COUNT):
        # More lanes than the integer sums hold: ``fx_slow`` takes them a
        # mask word at a time.
        acc1, acc2, used, sx, sxx, n, k = fx_slow(
            acc1, acc2, used, sx, sxx, n, k, forced, pivot, lanes, valids, filled
        )
    else:
        # The window, by the fp32 exponent field of the group's largest
        # finite magnitude (``_window_k`` of its pattern, for either type).
        todo = cutlass.Int32(1) if n == cutlass.Int32(0) else cutlass.Int32(0)
        while todo != cutlass.Int32(0):
            top = cutlass.Float32(0.0)
            for lane in cutlass.range_constexpr(lane_count):
                size = cute.math.absf(cutlass.Float32(_again(lanes[lane], todo)))
                finite = size <= cutlass.Float32(_FLT_MAX)
                top = cute.math.max(top, size if finite else cutlass.Float32(0.0))
            field = cutlass.Int32(top.bitcast(cutlass.Uint32) >> cutlass.Uint32(23))
            raised = cutlass.Int32(_WINDOW_BITS + 126 - _MARGIN) - field
            raised = cute.math.max(raised, cutlass.Int32(_MIN_K))
            k = cute.math.min(k, raised)
            todo = cutlass.Int32(1) if _opaque_false() else cutlass.Int32(0)
        scale = fx_scale(k)
        start_sx = sx
        start_sxx = sxx
        start_n = n
        low = cutlass.Int32(0)
        tiny = cutlass.Uint32(0)
        past = forced
        for lane in cutlass.range_constexpr(lane_count):
            scaled = cutlass.Float32(lanes[lane]) * scale
            if cutlass.const_expr(filled or valids[lane] is None):
                n = n + cutlass.Int32(1)
            else:
                n = n + valids[lane]
            whole = _floor(scaled)
            low = low + whole
            sxx = sxx + cute.arch.mul_wide(whole, whole)
            past = past | (
                (cute.math.absf(scaled) < cutlass.Float32(_LIMIT))
                == cutlass.Boolean(False)
            )
            # 2**32 less twice the bits of ``scaled`` (its sign shifts out),
            # zero for a zero: the maximum is of the smallest nonzero
            # magnitude.
            tiny = _max_u32(
                tiny,
                cutlass.Uint32(0)
                - (scaled.bitcast(cutlass.Uint32) << cutlass.Uint32(1)),
            )
            if cutlass.const_expr(
                (lane + 1) % _SUM_LANES == 0 or lane + 1 == lane_count
            ):
                sx = sx + cutlass.Int64(low)
                low = cutlass.Int32(0)
        # Some nonzero ``scaled`` is below ``2**shift``, whose fp32 bits are
        # ``(127 + shift) << 23``: off the grid.
        off = tiny > cutlass.Uint32((1 << 32) - ((127 + shift) << 24))
        full = start_n > cutlass.Int32(_MAX_COUNT - lane_count)
        if past | full | off:
            # One branch a group for all of it; its loops keep it one.  The
            # elements again, by an opaque one: the conversions here are
            # then not the straight path's.
            one = cutlass.Int32(0) if _opaque_false() else cutlass.Int32(1)
            elements = [_again(lanes[lane], one) for lane in range(lane_count)]
            center = None
            if cutlass.const_expr(pivot is not None):
                center = _again(pivot, one)
            if past:
                acc1, acc2, used, sx, sxx, n, k = fx_slow(
                    acc1,
                    acc2,
                    used,
                    start_sx,
                    start_sxx,
                    start_n,
                    k,
                    forced,
                    center,
                    elements,
                    valids,
                    filled,
                )
            else:
                if full:
                    # The sums the group started from leave for the fp64
                    # accumulators; the group's own stay.
                    acc1, acc2 = _drain(
                        acc1, acc2, start_sx, start_sxx, start_n, k, center
                    )
                    sx = sx - start_sx
                    sxx = sxx - start_sxx
                    n = n - start_n
                    used = cutlass.Boolean(True)
                for base in cutlass.range_constexpr(0, lane_count, _MASK_LANES):
                    chunk = min(_MASK_LANES, lane_count - base)
                    escaped = cutlass.Uint32(0)
                    for lane in cutlass.range_constexpr(chunk):
                        scaled = cutlass.Float32(elements[base + lane]) * scale
                        leaves = _on_grid(scaled, shift) == cutlass.Boolean(False)
                        escaped = escaped | (
                            cutlass.Uint32(1 << lane) if leaves else cutlass.Uint32(0)
                        )
                    while escaped != cutlass.Uint32(0):
                        lowest = escaped & (cutlass.Uint32(0) - escaped)
                        x = elements[base]
                        for lane in cutlass.range_constexpr(1, chunk):
                            x = (
                                elements[base + lane]
                                if lowest == cutlass.Uint32(1 << lane)
                                else x
                            )
                        # What the straight path added for it.
                        whole = _floor(cutlass.Float32(x) * scale)
                        sx = sx - cutlass.Int64(whole)
                        sxx = sxx - cute.arch.mul_wide(whole, whole)
                        n = n - cutlass.Int32(1)
                        deviation = cutlass.Float64(x)
                        if cutlass.const_expr(pivot is not None):
                            deviation = deviation - cutlass.Float64(center)
                        acc1 = acc1 + deviation
                        acc2 = acc2 + deviation * deviation
                        escaped = escaped ^ lowest
                        used = cutlass.Boolean(True)
    return acc1, acc2, used, sx, sxx, n, k


# ---------------------------------------------------------------------------
# fp32 elements (and an fp32 pivot): the same sums, in limbs.
#
# An fp32 value is ``m * 2**(e - 150)``, ``m`` its 24-bit significand and
# ``e`` its exponent field.  A thread's window is the ``_WIDE_SPAN + 1``
# fields from ``base`` up: an element there is ``X * 2**(base - 150)`` with
# ``X = m << (e - base)`` an integer below ``2**55``.  ``X`` is ``high *
# 2**27 + low``, ``low`` below ``2**27`` and ``high`` below ``2**28``, and a
# thread holds
#
#   ``xh = sum(+-high)``, ``xl = sum(+-low)``           (``sum(X)``)
#   ``hh = sum(high * high)``, ``hl = sum(high * low)``, ``ll = sum(low * low)``
#
# (``sum(X * X) = hh * 2**54 + hl * 2**28 + ll``): 64-bit sums, none of
# which overflows for ``_WIDE_COUNT`` elements.  The pivot enters once, when
# a thread converts: with ``P`` the pivot on the grid, ``sum(X - P) = sum(X)
# - n * P`` and ``sum((X - P)**2) = sum(X * X) - P * sum(X) - P * sum(X -
# P)``, the second in 128 bits, each rounded once.
#
# The straight path splits an element into its limbs on the fp32 unit and
# leaves the integer unit the sums: ``t = x * 2**(123 - base)`` is ``X *
# 2**-27`` exactly, its integer part is ``+-high`` and its fraction times
# ``2**27`` is ``+-low`` (two conversions, both exact: ``X`` is an integer
# of 24 significant bits), so the two limbs carry the element's sign, their
# two sums are 32-bit adds (flushed into the 64-bit ones every 8 and 16
# lanes) and their three products one ``mul.wide`` each.  An element is in
# the window when ``2**-4 <= |t| < 2**28`` (``X`` from ``2**23``, a
# significand on the grid, to below ``2**55``).  ``t`` is replaced by zero
# where it is not, so an element outside the window adds nothing to the
# sums, and neither does a zero.  One flag a group (a lane outside the
# window that is no zero) sends a group that holds such an element to
# ``fxw_escape``, out of line, which hands it to the kernel's fp64
# statements and raises the window over a finite element above it (the limb
# sums drain into the fp64 accumulators then).  A subnormal is below every
# window, an infinity or a NaN above every one.
#
# (The same limbs by integer instructions on the element's bits, a
# ``mul.wide`` by ``1 << (e - base)`` and five more into the sums, are 18
# integer instructions a lane and bind a kernel whose elements are in L2: on
# a GB300 the row partials of a BatchNorm over [512, 196, 192] fp32 read
# 29.5 us that way and 22.4 this way, the same bits.)
# ---------------------------------------------------------------------------

# The fields above ``base`` that the window holds: the shift counts that
# ``shl.b32`` does not clamp.
_WIDE_SPAN = 31
_WIDE_LIMB = 27
# ``n`` stays at or below this.  ``high`` is below ``2**28``: 240 of its
# squares sum to less than ``2**64``; ``sum(X)`` is below ``240 * 2**55`` and
# ``n * P`` below ``240 * 2**51`` (the pivot stays ``_MARGIN`` fields below
# the window's top), so their difference fits a signed 64-bit integer.
_WIDE_COUNT = 240
# ``base`` stays within these: field one is the smallest normal binade, and
# the window's top field stays finite.
_WIDE_MIN_BASE = 1
_WIDE_MAX_BASE = 254 - _WIDE_SPAN
_WIDE_NONFINITE = 0x7F800000
_WIDE_SIZE = 0x7FFFFFFF
_WIDE_FRACTION = 0x7FFFFF
# ``x = X * 2**(base - _WIDE_BIAS)``.
_WIDE_BIAS = 150
# The lanes a thread whose sums are empty reads to place its window.
_WIDE_SAMPLES = 4
# The lanes whose upper limbs a 32-bit sum holds: 8 values below 2**28.
_HIGH_LANES = 8
# The ``base`` of a thread behind a ``forced`` pivot: every count wraps or
# is past 31, so the limb sums take nothing.
_WIDE_NO_WINDOW = 512


def _min_u32(a: cutlass.Uint32, b: cutlass.Uint32) -> cutlass.Uint32:
    return cute.arch.inline_ptx(
        "min.u32 {$w0}, {$r0}, {$r1};",
        write_only_types=[cutlass.Uint32],
        read_only_args=[a, b],
    )


def _trunc(value: cutlass.Float32) -> cutlass.Int32:
    """``value`` as an integer, rounded towards zero, in one instruction (it
    saturates, and gives zero for a NaN)."""
    return cute.arch.inline_ptx(
        "cvt.rzi.s32.f32 {$w0}, {$r0};",
        write_only_types=[cutlass.Int32],
        read_only_args=[value],
    )


def _wide_bits(value: object) -> cutlass.Uint32:
    """The fp32 bits of an element (a 16-bit float widens exactly)."""
    return cutlass.Float32(value).bitcast(cutlass.Uint32)


@cute.jit
def _wide_base(field: cutlass.Int32) -> cutlass.Int32:
    """The window whose top is ``_MARGIN`` fields above ``field``."""
    base = field + cutlass.Int32(_MARGIN - _WIDE_SPAN)
    base = cute.math.max(base, cutlass.Int32(_WIDE_MIN_BASE))
    return cute.math.min(base, cutlass.Int32(_WIDE_MAX_BASE))


@cute.jit
def _wide_top(bits: list) -> cutlass.Uint32:
    """The largest magnitude pattern among the finite elements of ``bits``."""
    top = cutlass.Uint32(0)
    for lane in cutlass.range_constexpr(len(bits)):
        size = bits[lane] & cutlass.Uint32(_WIDE_SIZE)
        finite = size < cutlass.Uint32(_WIDE_NONFINITE)
        top = _max_u32(top, size if finite else cutlass.Uint32(0))
    return top


@cute.jit
def _add128(
    top: cutlass.Uint64,
    bottom: cutlass.Uint64,
    top2: cutlass.Uint64,
    bottom2: cutlass.Uint64,
) -> tuple[cutlass.Uint64, cutlass.Uint64]:
    total = bottom + bottom2
    carry = cutlass.Uint64(1) if total < bottom else cutlass.Uint64(0)
    return top + top2 + carry, total


@cute.jit
def _sub128(
    top: cutlass.Uint64,
    bottom: cutlass.Uint64,
    top2: cutlass.Uint64,
    bottom2: cutlass.Uint64,
) -> tuple[cutlass.Uint64, cutlass.Uint64]:
    borrow = cutlass.Uint64(1) if bottom < bottom2 else cutlass.Uint64(0)
    return top - top2 - borrow, bottom - bottom2


def _mul128(
    a: cutlass.Int64, b: cutlass.Int64
) -> tuple[cutlass.Uint64, cutlass.Uint64]:
    """``a * b`` in 128 bits (two's complement)."""
    return (
        cutlass.Uint64(cute.arch.mul_hi(a, b)),
        cutlass.Uint64(a) * cutlass.Uint64(b),
    )


@cute.jit
def _u128_f64(
    top: cutlass.Uint64, bottom: cutlass.Uint64, exponent: cutlass.Int32
) -> cutlass.Float64:
    """``(top * 2**64 + bottom) * 2**exponent``, rounded once: its leading 64
    bits with the rest folded into the last of them (a sticky bit, far below
    the 53 that fp64 keeps), one conversion, and the exponent by its field."""
    wide = top != cutlass.Uint64(0)
    zeros = cutlass.Int32(cute.arch.clz(top)) & cutlass.Int32(63)
    left = cutlass.Uint64(zeros)
    lead = (top << left) | (
        (bottom >> cutlass.Uint64(1)) >> (cutlass.Uint64(63) - left)
    )
    sticky = (
        cutlass.Uint64(1)
        if (bottom << left) != cutlass.Uint64(0)
        else cutlass.Uint64(0)
    )
    bits = (lead | sticky) if wide else bottom
    shift = (cutlass.Int32(64) - zeros) if wide else cutlass.Int32(0)
    return _scaled_f64(
        cutlass.Float64(bits), bits != cutlass.Uint64(0), exponent + shift
    )


@cute.jit
def _wide_about_pivot(
    xh: cutlass.Int64,
    xl: cutlass.Int64,
    hh: cutlass.Uint64,
    hl: cutlass.Uint64,
    ll: cutlass.Uint64,
    n: cutlass.Int32,
    base: cutlass.Int32,
    pivot: object,
) -> tuple[cute.Numeric, ...]:
    """The limb sums about the pivot on their grid: ``(first, top, bottom,
    rest, field, negative)`` with ``first = sum(X - P)`` and ``top * 2**64 +
    bottom = sum((X - P)**2)`` for ``P`` the pivot's part on the grid; the
    part below it is ``rest * 2**(field - _WIDE_BIAS)``, of the sign
    ``negative``.  ``pivot`` is the pivot's fp32 bits (None: ``P`` is zero)."""
    first = (xh << cutlass.Int64(_WIDE_LIMB)) + xl
    top = hh >> cutlass.Uint64(64 - 2 * _WIDE_LIMB)
    bottom = hh << cutlass.Uint64(2 * _WIDE_LIMB)
    top, bottom = _add128(
        top,
        bottom,
        hl >> cutlass.Uint64(64 - _WIDE_LIMB - 1),
        hl << cutlass.Uint64(_WIDE_LIMB + 1),
    )
    top, bottom = _add128(top, bottom, cutlass.Uint64(0), ll)
    rest = cutlass.Uint32(0)
    field = cutlass.Int32(0)
    negative = cutlass.Boolean(False)
    if cutlass.const_expr(pivot is not None):
        # The pivot on the grid, ``offset``, and its part below it, ``rest *
        # 2**(field - _WIDE_BIAS)`` (a pivot below the window's ``base``).
        size = pivot & cutlass.Uint32(_WIDE_SIZE)
        raw = size >> cutlass.Uint32(23)
        normal = _min_u32(raw, cutlass.Uint32(1))
        # (a subnormal's exponent is field one's)
        field = cutlass.Int32(_max_u32(raw, cutlass.Uint32(1)))
        significand = (size & cutlass.Uint32(_WIDE_FRACTION)) | (
            normal << cutlass.Uint32(23)
        )
        up = field - base
        left = cutlass.Uint64(cute.math.max(up, cutlass.Int32(0)))
        right = cutlass.Uint32(
            cute.math.min(
                cute.math.max(cutlass.Int32(0) - up, cutlass.Int32(0)),
                cutlass.Int32(31),
            )
        )
        whole = significand >> right
        rest = significand - (whole << right)
        negative = (pivot >> cutlass.Uint32(31)) != cutlass.Uint32(0)
        magnitude = cutlass.Int64(cutlass.Uint64(whole) << left)
        offset = (cutlass.Int64(0) - magnitude) if negative else magnitude
        total = first
        first = total - cutlass.Int64(n) * offset
        high, low = _mul128(offset, total)
        top, bottom = _sub128(top, bottom, high, low)
        high, low = _mul128(offset, first)
        top, bottom = _sub128(top, bottom, high, low)
    return first, top, bottom, rest, field, negative


@cute.jit
def _wide_moments(
    xh: cutlass.Int64,
    xl: cutlass.Int64,
    hh: cutlass.Uint64,
    hl: cutlass.Uint64,
    ll: cutlass.Uint64,
    n: cutlass.Int32,
    base: cutlass.Int32,
    pivot: object,
) -> tuple[cutlass.Float64, cutlass.Float64]:
    """The fp64 sums of ``x - pivot`` and of its square over the ``n``
    elements in the limb sums; ``pivot`` is the pivot's fp32 bits."""
    first, top, bottom, rest, field, negative = _wide_about_pivot(
        xh, xl, hh, hl, ll, n, base, pivot
    )
    minus_k = base - cutlass.Int32(_WIDE_BIAS)
    c1 = _scaled_f64(cutlass.Float64(first), first != cutlass.Int64(0), minus_k)
    c2 = _u128_f64(top, bottom, minus_k + minus_k)
    if cutlass.const_expr(pivot is not None):
        # The pivot's part below the grid, in fp64 and out of line (as in
        # ``_moments``).
        todo = (
            cutlass.Int32(1)
            if (rest != cutlass.Uint32(0)) & (n != cutlass.Int32(0))
            else cutlass.Int32(0)
        )
        while todo != cutlass.Int32(0):
            below = cutlass.Float64(cutlass.Int32(rest) * todo) * _pow2_f64(
                field - cutlass.Int32(_WIDE_BIAS)
            )
            below = (cutlass.Float64(0.0) - below) if negative else below
            count_f64 = cutlass.Float64(n * todo)
            c2 = c2 - cutlass.Float64(2.0) * below * c1 + count_f64 * below * below
            c1 = c1 - count_f64 * below
            todo = cutlass.Int32(1) if _opaque_false() else cutlass.Int32(0)
    return c1, c2


@cute.jit
def fxw_begin(pivot: object) -> tuple[cute.Numeric, ...]:
    """``(base, forced)`` of a thread that has met no element: its window
    holds the pivot alone (``fxw_group`` places it over the thread's first
    group).  ``forced`` sends every element to the kernel's fp64 statements
    and none to the limb sums (``_WIDE_NO_WINDOW``): the pivot is an
    infinity or a NaN, or within ``_MARGIN`` fields of the largest finite
    one, where no window holds it with that room."""
    base = cutlass.Int32(_WIDE_MIN_BASE)
    forced = cutlass.Boolean(False)
    if cutlass.const_expr(pivot is not None):
        size = _wide_bits(pivot) & cutlass.Uint32(_WIDE_SIZE)
        field = cutlass.Int32(size >> cutlass.Uint32(23))
        forced = field > cutlass.Int32(_WIDE_MAX_BASE + _WIDE_SPAN - _MARGIN)
        base = cutlass.Int32(_WIDE_NO_WINDOW) if forced else _wide_base(field)
    return base, forced


@cute.jit
def fxw_finish(
    acc1: cutlass.Float64,
    acc2: cutlass.Float64,
    used: cutlass.Boolean,
    xh: cutlass.Int64,
    xl: cutlass.Int64,
    hh: cutlass.Uint64,
    hl: cutlass.Uint64,
    ll: cutlass.Uint64,
    n: cutlass.Int32,
    base: cutlass.Int32,
    pivot: object,
) -> tuple[cutlass.Float64, cutlass.Float64]:
    """The thread's two fp64 sums: the limb sums' moments, with the fp64
    accumulators added where the thread ``used`` them (out of line)."""
    center = None
    if cutlass.const_expr(pivot is not None):
        center = _wide_bits(pivot)
    c1, c2 = _wide_moments(xh, xl, hh, hl, ll, n, base, center)
    todo = cutlass.Int32(1) if used else cutlass.Int32(0)
    while todo != cutlass.Int32(0):
        c1 = c1 + acc1
        c2 = c2 + acc2
        todo = cutlass.Int32(1) if _opaque_false() else cutlass.Int32(0)
    return c1, c2


@cute.jit
def _wide_drain(
    acc1: cutlass.Float64,
    acc2: cutlass.Float64,
    xh: cutlass.Int64,
    xl: cutlass.Int64,
    hh: cutlass.Uint64,
    hl: cutlass.Uint64,
    ll: cutlass.Uint64,
    n: cutlass.Int32,
    base: cutlass.Int32,
    pivot: object,
) -> tuple[cutlass.Float64, cutlass.Float64]:
    c1, c2 = _wide_moments(xh, xl, hh, hl, ll, n, base, pivot)
    return acc1 + c1, acc2 + c2


@cute.jit
def fxw_escape(
    acc1: cutlass.Float64,
    acc2: cutlass.Float64,
    used: cutlass.Boolean,
    xh: cutlass.Int64,
    xl: cutlass.Int64,
    hh: cutlass.Uint64,
    hl: cutlass.Uint64,
    ll: cutlass.Uint64,
    n: cutlass.Int32,
    base: cutlass.Int32,
    forced: cutlass.Boolean,
    pivot: object,
    lanes: list,
    valids: list,
) -> tuple[cute.Numeric, ...]:
    """Behind a group that holds an element outside the window (or follows
    a ``forced`` pivot): returns ``(acc1, acc2, used, xh, xl, hh, hl, ll,
    n, base)``.  ``lanes`` holds the elements' fp32 bits and ``pivot`` the
    pivot's (or None).

    The straight path added nothing for such an element and counted it in
    ``n``: each leaves ``n`` again and goes through the kernel's own fp64
    statements, one loop trip each (behind a ``forced`` pivot every element
    does, the zeros included, and the limb sums stay empty).  When a finite
    one is above the window, the window rises over the largest for the
    groups to come, and the limb sums, which are on the old grid, drain into
    ``acc1`` and ``acc2``."""
    lane_count = len(lanes)
    top = cutlass.Uint32(0)
    for first in cutlass.range_constexpr(0, lane_count, _MASK_LANES):
        chunk = min(_MASK_LANES, lane_count - first)
        escaped = cutlass.Uint32(0)
        for lane in cutlass.range_constexpr(chunk):
            bits = lanes[first + lane]
            size = bits & cutlass.Uint32(_WIDE_SIZE)
            some = _min_u32(size, cutlass.Uint32(1))
            steps = cutlass.Uint32(cutlass.Int32(size >> cutlass.Uint32(23)) - base)
            leaves = ((steps * some) > cutlass.Uint32(_WIDE_SPAN)) | forced
            if cutlass.const_expr(valids[first + lane] is not None):
                # A lane that is not counted is a zero, and stays out of ``n``.
                leaves = leaves & (valids[first + lane] != cutlass.Int32(0))
            n = n - (cutlass.Int32(1) if leaves else cutlass.Int32(0))
            escaped = escaped | (
                cutlass.Uint32(1 << lane) if leaves else cutlass.Uint32(0)
            )
            finite = size < cutlass.Uint32(_WIDE_NONFINITE)
            top = _max_u32(top, size if finite else cutlass.Uint32(0))
        while escaped != cutlass.Uint32(0):
            lowest = escaped & (cutlass.Uint32(0) - escaped)
            bits = lanes[first]
            for lane in cutlass.range_constexpr(1, chunk):
                bits = (
                    lanes[first + lane] if lowest == cutlass.Uint32(1 << lane) else bits
                )
            deviation = cutlass.Float64(bits.bitcast(cutlass.Float32))
            if cutlass.const_expr(pivot is not None):
                deviation = deviation - cutlass.Float64(pivot.bitcast(cutlass.Float32))
            acc1 = acc1 + deviation
            acc2 = acc2 + deviation * deviation
            escaped = escaped ^ lowest
            used = cutlass.Boolean(True)
    above = cutlass.Int32(top >> cutlass.Uint32(23))
    if above > base + cutlass.Int32(_WIDE_SPAN):
        acc1, acc2 = _wide_drain(acc1, acc2, xh, xl, hh, hl, ll, n, base, pivot)
        xh = cutlass.Int64(0)
        xl = cutlass.Int64(0)
        hh = cutlass.Uint64(0)
        hl = cutlass.Uint64(0)
        ll = cutlass.Uint64(0)
        n = cutlass.Int32(0)
        used = cutlass.Boolean(True)
        base = _wide_base(above)
    return acc1, acc2, used, xh, xl, hh, hl, ll, n, base


@cute.jit
def _wide_group(
    acc1: cutlass.Float64,
    acc2: cutlass.Float64,
    used: cutlass.Boolean,
    xh: cutlass.Int64,
    xl: cutlass.Int64,
    hh: cutlass.Uint64,
    hl: cutlass.Uint64,
    ll: cutlass.Uint64,
    n: cutlass.Int32,
    base: cutlass.Int32,
    forced: cutlass.Boolean,
    pivot: object,
    lanes: list,
    valids: list,
) -> tuple[cute.Numeric, ...]:
    """``fxw_group`` for at most ``_WIDE_COUNT`` lanes.

    The straight path a lane: the element scaled to ``X * 2**-27`` (a zero
    in its place where it is outside the window), its two limbs by two
    conversions, two 32-bit adds and three ``mul.wide`` into the sums.  Out
    of line, ahead of the lanes: sums without room for the group drain into
    ``acc1`` and ``acc2``, and a thread whose sums are empty places its
    window over the largest of a few of the group's lanes (of all of them
    where those are zeros).  Behind the lanes one branch hands a group that
    holds an element outside the window to ``fxw_escape``."""
    lane_count = len(lanes)
    count = min(lane_count, _WIDE_SAMPLES)
    picks = sorted(
        {(index * (lane_count - 1)) // max(count - 1, 1) for index in range(count)}
    )
    # Room for the group.  The loop runs once; the sums it converts hang
    # on its own counter, so none of its fp64 instructions is hoisted
    # ahead of it.
    todo = (
        cutlass.Int32(1)
        if n > cutlass.Int32(_WIDE_COUNT - lane_count)
        else cutlass.Int32(0)
    )
    while todo != cutlass.Int32(0):
        center = None
        if cutlass.const_expr(pivot is not None):
            center = _wide_bits(pivot) * cutlass.Uint32(todo)
        acc1, acc2 = _wide_drain(
            acc1,
            acc2,
            xh * cutlass.Int64(todo),
            xl * cutlass.Int64(todo),
            hh * cutlass.Uint64(todo),
            hl * cutlass.Uint64(todo),
            ll * cutlass.Uint64(todo),
            n * todo,
            base,
            center,
        )
        xh = cutlass.Int64(0)
        xl = cutlass.Int64(0)
        hh = cutlass.Uint64(0)
        hl = cutlass.Uint64(0)
        ll = cutlass.Uint64(0)
        n = cutlass.Int32(0)
        used = cutlass.Boolean(True)
        todo = cutlass.Int32(1) if _opaque_false() else cutlass.Int32(0)
    # The window of a thread whose sums are empty, by a few lanes spread
    # over the group (their bits again, by the loop's counter: no part of
    # this is shared with the straight path, or hoisted ahead of it).
    todo = cutlass.Int32(1) if n == cutlass.Int32(0) else cutlass.Int32(0)
    while todo != cutlass.Int32(0):
        top = _wide_top(
            [_wide_bits(lanes[lane]) * cutlass.Uint32(todo) for lane in picks]
        )
        if cutlass.const_expr(lane_count > len(picks)):
            # Zeros alone among them: the largest of all the lanes.
            more = cutlass.Int32(1) if top == cutlass.Uint32(0) else cutlass.Int32(0)
            while more != cutlass.Int32(0):
                top = _wide_top(
                    [
                        _wide_bits(lanes[lane]) * cutlass.Uint32(more)
                        for lane in range(lane_count)
                    ]
                )
                more = cutlass.Int32(1) if _opaque_false() else cutlass.Int32(0)
        base = cute.math.max(base, _wide_base(cutlass.Int32(top >> cutlass.Uint32(23))))
        todo = cutlass.Int32(1) if _opaque_false() else cutlass.Int32(0)
    # ``2**(123 - base)``: ``X * 2**-27`` of an element.  (Behind a ``forced``
    # pivot the window is ``_WIDE_NO_WINDOW``: a zero, which takes every
    # element out of the sums.)
    scale = (
        cutlass.Uint32(
            cute.math.max(
                cutlass.Int32(_WIDE_BIAS - _WIDE_LIMB + 127) - base, cutlass.Int32(0)
            )
        )
        << cutlass.Uint32(23)
    ).bitcast(cutlass.Float32)
    high = cutlass.Int32(0)
    low = cutlass.Int32(0)
    outside = forced
    for lane in cutlass.range_constexpr(lane_count):
        value = cutlass.Float32(lanes[lane])
        scaled = value * scale
        size = cute.math.absf(scaled)
        # (a NaN is in neither range)
        inside = (size >= cutlass.Float32(2.0 ** (23 - _WIDE_LIMB))) & (
            size < cutlass.Float32(2.0 ** (_WIDE_SPAN + 24 - _WIDE_LIMB))
        )
        # A zero is in every window (and adds nothing).
        outside = outside | (
            (inside == cutlass.Boolean(False)) & (value != cutlass.Float32(0.0))
        )
        scaled = scaled if inside else cutlass.Float32(0.0)
        upper = _trunc(scaled)
        lower = _trunc(
            (scaled - cutlass.Float32(upper)) * cutlass.Float32(float(1 << _WIDE_LIMB))
        )
        high = high + upper
        low = low + lower
        hh = hh + cutlass.Uint64(cute.arch.mul_wide(upper, upper))
        hl = hl + cutlass.Uint64(cute.arch.mul_wide(upper, lower))
        ll = ll + cutlass.Uint64(cute.arch.mul_wide(lower, lower))
        if cutlass.const_expr(valids[lane] is None):
            n = n + cutlass.Int32(1)
        else:
            n = n + valids[lane]
        # (32-bit sums of ``_HIGH_LANES`` limbs below ``2**28`` and of
        # ``_SUM_LANES`` below ``2**27``)
        if cutlass.const_expr((lane + 1) % _HIGH_LANES == 0 or lane + 1 == lane_count):
            xh = xh + cutlass.Int64(high)
            high = cutlass.Int32(0)
        if cutlass.const_expr((lane + 1) % _SUM_LANES == 0 or lane + 1 == lane_count):
            xl = xl + cutlass.Int64(low)
            low = cutlass.Int32(0)
    if outside:
        # One branch a group; ``fxw_escape``'s loops keep it one.  The
        # elements again, by an opaque one (``_again``).
        one = cutlass.Uint32(0) if _opaque_false() else cutlass.Uint32(1)
        elements = [_wide_bits(lanes[lane]) * one for lane in range(lane_count)]
        center = None
        if cutlass.const_expr(pivot is not None):
            center = _wide_bits(pivot) * one
        acc1, acc2, used, xh, xl, hh, hl, ll, n, base = fxw_escape(
            acc1,
            acc2,
            used,
            xh,
            xl,
            hh,
            hl,
            ll,
            n,
            base,
            forced,
            center,
            elements,
            valids,
        )
    return acc1, acc2, used, xh, xl, hh, hl, ll, n, base


@cute.jit
def fxw_group(
    acc1: cutlass.Float64,
    acc2: cutlass.Float64,
    used: cutlass.Boolean,
    xh: cutlass.Int64,
    xl: cutlass.Int64,
    hh: cutlass.Uint64,
    hl: cutlass.Uint64,
    ll: cutlass.Uint64,
    n: cutlass.Int32,
    base: cutlass.Int32,
    forced: cutlass.Boolean,
    pivot: object,
    lanes: list,
    valids: list,
) -> tuple[cute.Numeric, ...]:
    """Add a group of lanes to the thread's limb sums; returns ``(acc1,
    acc2, used, xh, xl, hh, hl, ll, n, base)``.  ``lanes`` holds the
    elements (fp32, or 16-bit floats beside an fp32 pivot) and ``valids``,
    per lane, None or the lane's count: one, or zero for a lane that is not
    counted, whose element is then a zero.  More lanes than the limb sums
    hold are as many groups (``_wide_group``)."""
    for first in cutlass.range_constexpr(0, len(lanes), _WIDE_COUNT):
        acc1, acc2, used, xh, xl, hh, hl, ll, n, base = _wide_group(
            acc1,
            acc2,
            used,
            xh,
            xl,
            hh,
            hl,
            ll,
            n,
            base,
            forced,
            pivot,
            lanes[first : first + _WIDE_COUNT],
            valids[first : first + _WIDE_COUNT],
        )
    return acc1, acc2, used, xh, xl, hh, hl, ll, n, base


# ---------------------------------------------------------------------------
# The fold of a cell's limb sums, in integers (``cute_fixed_point_fold``).
#
# Each thread of a cell converts its limb sums to fp64 (``fxw_finish``) and
# the kernel folds the two fp64 sums over the cell's threads.  On a GPU whose
# fp64 unit runs one warp instruction at a time, every warp of the cell pays
# the conversions and the ten fp64 adds of its two butterflies, whatever its
# lanes hold.  Limb sums on one grid add exactly, so a warp adds them in
# integers and the cell's total is converted once, rounded once.
#
# - A thread takes its pivot out of its own sums first (``_wide_about_pivot``,
#   as its conversion does): ``sum(X - P)`` in 64 bits and ``sum((X - P)**2)``
#   in 128.  What the threads of a cell must share is the grid alone.
# - The cells are whole warps.  A thread's sums fold when its fp64
#   accumulators are empty (no element outside its window, no drain), its
#   pivot is on its grid and its squares leave the cell's total its room
#   (``_FOLD_TOP``), and the sums of a warp's threads fold when all of
#   theirs do, in one window: two ``redux.sync`` over the threads' windows
#   say so.  Otherwise the warp does what the kernel does without the fold
#   (out of line): each thread converts its own sums into its fp64
#   accumulators, as ``fxw_finish`` does, and the warp folds those in fp64.
# - The sums are added as digits of ``_FOLD_DIGIT`` bits, one ``redux.sync``
#   a digit: 32 lanes' digits sum to less than ``2**31``.
# - Across the warps of a cell (``fxw_shared_fold``) each warp hands its
#   total and its window, or its two fp64 sums, to the cell's first warp
#   through shared memory, which adds the totals and converts once.  Where
#   some warp did not fold, or the warps hold other windows, each warp's
#   two sums (its total converted alone, or its fp64 sums) are added in
#   fp64 in the order of the kernel's own fold of the warps' partials
#   (``_cute_tree_fold``), out of line.
#
# So a cell whose threads all fold has its sums rounded once, and a cell
# none of whose warps folds is summed as the kernel sums it without the
# fold, thread by thread and warp by warp, from the window below; in
# between, a warp's partial is rounded once where the kernel's is rounded
# at every thread.
# - The threads of a cell start in one window where they share their pivot:
#   ``fxw_fold_begin`` places it with ``_FOLD_MARGIN`` binades of room above
#   the pivot where ``fxw_begin`` leaves ``_MARGIN``, so that a thread seldom
#   raises it over its own elements (``_wide_group`` does for one more than
#   ``2**(_FOLD_MARGIN - _MARGIN)`` times the pivot among its samples).
#   The room is taken from below: the window is ``_WIDE_SPAN + 1`` binades
#   either way, so it ends ``_FOLD_MARGIN - _MARGIN`` binades higher at its
#   low end too.  An element in those binades (2**-27 to 2**-20 of the
#   pivot's binade) is on the grid of ``fxw_begin``'s window and below this
#   one: with the fold it takes the kernel's fp64 statements
#   (``fxw_escape``: the element alone, the other lanes of its group stay
#   in the limb sums; its thread's fp64 accumulators are then in use and
#   its warp does not fold), where the limb sums without the fold take it
#   exactly.  Such a cell has the accuracy of the fp64 statements for those
#   elements, not the bits of the limb sums without the fold; a cell whose
#   elements lie in both windows or in neither, and none of whose warps
#   folds, has those bits (but for the sign of a zero sum).
#
# The sums of 16-bit elements keep their conversions and their fp64 folds:
# their windows are 19 binades wide and follow each thread's elements, so
# most cells hold threads on different grids.
# ---------------------------------------------------------------------------

# The room above the pivot in a window the threads of a cell start with.
_FOLD_MARGIN = 12
_FOLD_DIGIT = 26
_FOLD_DIGIT_MASK = (1 << _FOLD_DIGIT) - 1
# A thread's ``sum((X - P)**2)`` stays below ``_FOLD_TOP * 2**64`` in the
# fold: the 1024 threads of a CTA sum to less than ``2**127``.
_FOLD_TOP = 1 << 53
# The word of a thread or a warp whose sums do not fold, above every window.
_FOLD_UNFIT = 1 << 20


def _f64_bits(value: cutlass.Float64) -> cutlass.Int64:
    return cutlass.Int64(value.bitcast(cutlass.Uint64))


def _bits_f64(bits: cutlass.Int64) -> cutlass.Float64:
    return cutlass.Uint64(bits).bitcast(cutlass.Float64)


@cute.jit
def _i128_f64(
    top: cutlass.Int64, bottom: cutlass.Uint64, exponent: cutlass.Int32
) -> cutlass.Float64:
    """``(top * 2**64 + bottom) * 2**exponent`` of a signed 128-bit integer,
    rounded once (``_u128_f64`` of its magnitude)."""
    negative = top < cutlass.Int64(0)
    minus_top, minus_bottom = _sub128(
        cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(top), bottom
    )
    value = _u128_f64(
        minus_top if negative else cutlass.Uint64(top),
        minus_bottom if negative else bottom,
        exponent,
    )
    sign = (cutlass.Uint64(1) << cutlass.Uint64(63)) if negative else cutlass.Uint64(0)
    return (value.bitcast(cutlass.Uint64) | sign).bitcast(cutlass.Float64)


@cute.jit
def fxw_fold_begin(pivot: object) -> tuple[cute.Numeric, ...]:
    """``fxw_begin`` for a site whose cells fold their limb sums in integers
    (``fxw_warp_fold``, ``fxw_shared_fold``): the window with
    ``_FOLD_MARGIN`` binades of room above the pivot, which the threads of a
    cell that share the pivot share.  It is as wide as ``fxw_begin``'s, so
    it gives up as many binades below (the comment above says what an
    element there is summed by)."""
    size = _wide_bits(pivot) & cutlass.Uint32(_WIDE_SIZE)
    field = cutlass.Int32(size >> cutlass.Uint32(23))
    forced = field > cutlass.Int32(_WIDE_MAX_BASE + _WIDE_SPAN - _MARGIN)
    base = cute.math.max(
        field + cutlass.Int32(_FOLD_MARGIN - _WIDE_SPAN), cutlass.Int32(_WIDE_MIN_BASE)
    )
    base = cute.math.min(base, cutlass.Int32(_WIDE_MAX_BASE))
    return cutlass.Int32(_WIDE_NO_WINDOW) if forced else base, forced


@cute.jit
def _fold_convert(
    top: cutlass.Uint64,
    bottom: cutlass.Uint64,
    first_top: cutlass.Int64,
    first_bottom: cutlass.Uint64,
    base: cutlass.Int32,
) -> tuple[cutlass.Float64, cutlass.Float64]:
    """The fp64 sums of a total on the grid of the window ``base``, each
    rounded once."""
    minus_k = base - cutlass.Int32(_WIDE_BIAS)
    return (
        _i128_f64(first_top, first_bottom, minus_k),
        _u128_f64(top, bottom, minus_k + minus_k),
    )


@cute.jit
def _fold_warp(
    acc1: cutlass.Float64,
    acc2: cutlass.Float64,
    used: cutlass.Boolean,
    xh: cutlass.Int64,
    xl: cutlass.Int64,
    hh: cutlass.Uint64,
    hl: cutlass.Uint64,
    ll: cutlass.Uint64,
    n: cutlass.Int32,
    base: cutlass.Int32,
    pivot: object,
) -> tuple[cute.Numeric, ...]:
    """The total of the thread's warp: ``(top, bottom, first_top,
    first_bottom, word, extra1, extra2)``.  ``sum((X - P)**2)`` and ``sum(X
    - P)`` in 128 bits each, on the grid of the window ``word``; where the
    warp's threads do not fold, ``word`` is ``_FOLD_UNFIT``, the total is
    empty and ``extra1`` and ``extra2`` are the warp's two sums as the
    kernel takes them without the fold (``fxw_finish`` on each thread and
    ``cute.arch.warp_reduction_sum`` over the warp)."""
    center = _wide_bits(pivot)
    first, top, bottom, rest, _field, _negative = _wide_about_pivot(
        xh, xl, hh, hl, ll, n, base, center
    )
    # (a thread whose fp64 accumulators hold something adds them to its
    # converted sums, as ``fxw_finish`` does: with its integers in the
    # cell's total its part would round once more than the kernel's)
    fits = (
        (rest == cutlass.Uint32(0))
        & (top < cutlass.Uint64(_FOLD_TOP))
        & (used == cutlass.Boolean(False))
    )
    own = cutlass.Uint32(base) | (
        cutlass.Uint32(0) if fits else cutlass.Uint32(_FOLD_UNFIT)
    )
    every = cute.arch.warp_redux_sync(own, "and")
    some = cute.arch.warp_redux_sync(own, "or")
    fine = (some == every) & (every < cutlass.Uint32(_FOLD_UNFIT))
    # Out of line, the warp's threads together: their own
    # conversions into their fp64 accumulators, and an empty total.  (The
    # sums by the loop's counter, so that no fp64 instruction of the
    # conversion is hoisted ahead of the loop.)
    todo = cutlass.Int32(0) if fine else cutlass.Int32(1)
    while todo != cutlass.Int32(0):
        acc1, acc2 = _wide_drain(
            acc1,
            acc2,
            xh * cutlass.Int64(todo),
            xl * cutlass.Int64(todo),
            hh * cutlass.Uint64(todo),
            hl * cutlass.Uint64(todo),
            ll * cutlass.Uint64(todo),
            n * todo,
            base,
            center * cutlass.Uint32(todo),
        )
        used = cutlass.Boolean(True)
        first = cutlass.Int64(0)
        top = cutlass.Uint64(0)
        bottom = cutlass.Uint64(0)
        todo = cutlass.Int32(1) if _opaque_false() else cutlass.Int32(0)
    digit = cutlass.Uint64(_FOLD_DIGIT_MASK)
    bits = cutlass.Uint64(first)
    squares = [
        cutlass.Uint32(bottom & digit),
        cutlass.Uint32((bottom >> cutlass.Uint64(_FOLD_DIGIT)) & digit),
        cutlass.Uint32(
            (
                (bottom >> cutlass.Uint64(2 * _FOLD_DIGIT))
                | (top << cutlass.Uint64(64 - 2 * _FOLD_DIGIT))
            )
            & digit
        ),
        cutlass.Uint32((top >> cutlass.Uint64(3 * _FOLD_DIGIT - 64)) & digit),
        # (below ``2**13``: ``_FOLD_TOP``)
        cutlass.Uint32(top >> cutlass.Uint64(4 * _FOLD_DIGIT - 64)),
    ]
    firsts = [
        cutlass.Uint32(bits & digit),
        cutlass.Uint32((bits >> cutlass.Uint64(_FOLD_DIGIT)) & digit),
    ]
    s0, s1, s2, s3, s4 = [
        cutlass.Uint64(cute.arch.warp_redux_sync(value, "add")) for value in squares
    ]
    f0, f1 = [
        cutlass.Uint64(cute.arch.warp_redux_sync(value, "add")) for value in firsts
    ]
    # (the digit above them is signed)
    f2 = cutlass.Int64(
        cute.arch.warp_redux_sync(
            cutlass.Int32(first >> cutlass.Int64(2 * _FOLD_DIGIT)), "add"
        )
    )
    top, bottom = _add128(
        (s2 >> cutlass.Uint64(64 - 2 * _FOLD_DIGIT))
        + (s3 << cutlass.Uint64(3 * _FOLD_DIGIT - 64))
        + (s4 << cutlass.Uint64(4 * _FOLD_DIGIT - 64)),
        s2 << cutlass.Uint64(2 * _FOLD_DIGIT),
        cutlass.Uint64(0),
        s0 + (s1 << cutlass.Uint64(_FOLD_DIGIT)),
    )
    first_top, first_bottom = _add128(
        cutlass.Uint64(f2 >> cutlass.Int64(64 - 2 * _FOLD_DIGIT)),
        cutlass.Uint64(f2) << cutlass.Uint64(2 * _FOLD_DIGIT),
        cutlass.Uint64(0),
        f0 + (f1 << cutlass.Uint64(_FOLD_DIGIT)),
    )
    word = cutlass.Int64(every) if fine else cutlass.Int64(_FOLD_UNFIT)
    # Out of line: the fp64 sums of a warp that does not fold, folded as the
    # kernel folds them (every thread has converted into its accumulators).
    extra1 = cutlass.Float64(0.0)
    extra2 = cutlass.Float64(0.0)
    more = cutlass.Int32(0) if fine else cutlass.Int32(1)
    while more != cutlass.Int32(0):
        extra1 = cute.arch.warp_reduction_sum(acc1, threads_in_group=32)
        extra2 = cute.arch.warp_reduction_sum(acc2, threads_in_group=32)
        more = cutlass.Int32(1) if _opaque_false() else cutlass.Int32(0)
    return top, bottom, cutlass.Int64(first_top), first_bottom, word, extra1, extra2


@cute.jit
def fxw_warp_fold(
    acc1: cutlass.Float64,
    acc2: cutlass.Float64,
    used: cutlass.Boolean,
    xh: cutlass.Int64,
    xl: cutlass.Int64,
    hh: cutlass.Uint64,
    hl: cutlass.Uint64,
    ll: cutlass.Uint64,
    n: cutlass.Int32,
    base: cutlass.Int32,
    pivot: object,
) -> tuple[cutlass.Float64, cutlass.Float64]:
    """``fxw_finish`` and the fold of its two sums over a cell of one warp
    (``cute.arch.warp_reduction_sum`` of each), in integers where the warp's
    threads fold: the cell's sums on each of its threads, rounded once
    there; the kernel's own two sums where they do not."""
    top, bottom, first_top, first_bottom, word, extra1, extra2 = _fold_warp(
        acc1, acc2, used, xh, xl, hh, hl, ll, n, base, pivot
    )
    c1, c2 = _fold_convert(
        top,
        bottom,
        first_top,
        first_bottom,
        cutlass.Int32(word & cutlass.Int64(_FOLD_UNFIT - 1)),
    )
    more = cutlass.Int32(1) if word >= cutlass.Int64(_FOLD_UNFIT) else cutlass.Int32(0)
    while more != cutlass.Int32(0):
        c1 = extra1
        c2 = extra2
        more = cutlass.Int32(1) if _opaque_false() else cutlass.Int32(0)
    return c1, c2


@cute.jit
def fxw_shared_fold(
    acc1: cutlass.Float64,
    acc2: cutlass.Float64,
    used: cutlass.Boolean,
    xh: cutlass.Int64,
    xl: cutlass.Int64,
    hh: cutlass.Uint64,
    hl: cutlass.Uint64,
    ll: cutlass.Uint64,
    n: cutlass.Int32,
    base: cutlass.Int32,
    pivot: object,
    smem: cute.Tensor,
    lane: cutlass.Int32,
    group_span: cutlass.Constexpr[int],
    owner_fold: cutlass.Constexpr[bool],
) -> tuple[cutlass.Float64, cutlass.Float64]:
    """``fxw_finish`` and the fold of its two sums over a cell of
    ``group_span`` consecutive threads of the CTA (whole warps), in integers
    where the cell's threads fold in one window: the cell's sums, rounded
    once, on its first thread under ``owner_fold`` and on every thread
    otherwise.  A cell with a warp that does not fold, or with warps in
    other windows, adds its warps' sums in fp64 in the order of the
    kernel's own fold.  ``smem``: ``fold_words`` 64-bit words; ``lane``:
    the thread's index in the CTA."""
    warps = group_span // 32
    lane_in_warp = lane % cutlass.Int32(32)
    group = lane // cutlass.Int32(group_span)
    mine = (lane // cutlass.Int32(32)) * cutlass.Int32(FOLD_WORDS)
    first = group * cutlass.Int32(warps * FOLD_WORDS)
    results = cute.size(smem) - cutlass.Int32(2) * (group + cutlass.Int32(1))
    top, bottom, first_top, first_bottom, word, extra1, extra2 = _fold_warp(
        acc1, acc2, used, xh, xl, hh, hl, ll, n, base, pivot
    )
    if lane_in_warp == cutlass.Int32(0):
        smem[mine] = cutlass.Int64(top)
        smem[mine + cutlass.Int32(1)] = cutlass.Int64(bottom)
        smem[mine + cutlass.Int32(2)] = first_top
        smem[mine + cutlass.Int32(3)] = cutlass.Int64(first_bottom)
        smem[mine + cutlass.Int32(4)] = word
        smem[mine + cutlass.Int32(5)] = _f64_bits(extra1)
        smem[mine + cutlass.Int32(6)] = _f64_bits(extra2)
    cute.arch.sync_threads()
    # The cell's first warp: the warps' totals added and converted once.
    # (A loop that runs once, so that the other warps skip it; the words by
    # its counter, so that nothing of it is hoisted ahead of it.)
    result1 = cutlass.Float64(0.0)
    result2 = cutlass.Float64(0.0)
    window_bits = cutlass.Int64(_FOLD_UNFIT - 1)
    todo = (
        cutlass.Int32(1)
        if (lane % cutlass.Int32(group_span)) < cutlass.Int32(32)
        else cutlass.Int32(0)
    )
    while todo != cutlass.Int32(0):
        top = cutlass.Uint64(0)
        bottom = cutlass.Uint64(0)
        first_top = cutlass.Int64(0)
        first_bottom = cutlass.Uint64(0)
        # (the word of a warp that does not fold is above every window)
        lowest = cutlass.Int64(_FOLD_UNFIT)
        highest = cutlass.Int64(0)
        for warp in cutlass.range_constexpr(warps):
            at = first * todo + cutlass.Int32(warp * FOLD_WORDS)
            other = cutlass.Int64(smem[at + cutlass.Int32(4)])
            lowest = cute.math.min(lowest, other)
            highest = cute.math.max(highest, other)
            top, bottom = _add128(
                top,
                bottom,
                cutlass.Uint64(cutlass.Int64(smem[at])),
                cutlass.Uint64(cutlass.Int64(smem[at + cutlass.Int32(1)])),
            )
            moved_top, first_bottom = _add128(
                cutlass.Uint64(first_top),
                first_bottom,
                cutlass.Uint64(cutlass.Int64(smem[at + cutlass.Int32(2)])),
                cutlass.Uint64(cutlass.Int64(smem[at + cutlass.Int32(3)])),
            )
            first_top = cutlass.Int64(moved_top)
        c1, c2 = _fold_convert(
            top, bottom, first_top, first_bottom, cutlass.Int32(lowest & window_bits)
        )
        # Out of line: a warp that did not fold, or warps in other windows.
        # Each warp's two sums (its total converted alone, or the fp64 sums
        # it handed over) take the place of its fp64 words, and are added
        # in the order of the kernel's own fold of the warps' partials.
        redo = (
            cutlass.Int32(0)
            if (highest == lowest) & (lowest < cutlass.Int64(_FOLD_UNFIT))
            else cutlass.Int32(1)
        )
        while redo != cutlass.Int32(0):
            warp = cutlass.Int32(0)
            while warp < cutlass.Int32(warps):
                at = first + warp * cutlass.Int32(FOLD_WORDS)
                word = cutlass.Int64(smem[at + cutlass.Int32(4)])
                part1, part2 = _fold_convert(
                    cutlass.Uint64(cutlass.Int64(smem[at])),
                    cutlass.Uint64(cutlass.Int64(smem[at + cutlass.Int32(1)])),
                    cutlass.Int64(smem[at + cutlass.Int32(2)]),
                    cutlass.Uint64(cutlass.Int64(smem[at + cutlass.Int32(3)])),
                    cutlass.Int32(word & window_bits),
                )
                folded = word < cutlass.Int64(_FOLD_UNFIT)
                # (every lane of the first warp stores the same bits)
                smem[at + cutlass.Int32(5)] = (
                    _f64_bits(part1)
                    if folded
                    else cutlass.Int64(smem[at + cutlass.Int32(5)])
                )
                smem[at + cutlass.Int32(6)] = (
                    _f64_bits(part2)
                    if folded
                    else cutlass.Int64(smem[at + cutlass.Int32(6)])
                )
                warp = warp + cutlass.Int32(1)
            c1 = _cute_tree_fold(
                [
                    _bits_f64(
                        cutlass.Int64(
                            smem[first * redo + cutlass.Int32(w * FOLD_WORDS + 5)]
                        )
                    )
                    for w in range(warps)
                ],
                operator.add,
            )
            c2 = _cute_tree_fold(
                [
                    _bits_f64(
                        cutlass.Int64(
                            smem[first * redo + cutlass.Int32(w * FOLD_WORDS + 6)]
                        )
                    )
                    for w in range(warps)
                ],
                operator.add,
            )
            redo = cutlass.Int32(1) if _opaque_false() else cutlass.Int32(0)
        result1 = c1
        result2 = c2
        todo = cutlass.Int32(1) if _opaque_false() else cutlass.Int32(0)
    if cutlass.const_expr(owner_fold):
        # (a later trip's warps write the words this one's first warp reads)
        cute.arch.sync_threads()
    else:
        if (lane % cutlass.Int32(group_span)) == cutlass.Int32(0):
            smem[results] = _f64_bits(result1)
            smem[results + cutlass.Int32(1)] = _f64_bits(result2)
        cute.arch.sync_threads()
        result1 = _bits_f64(cutlass.Int64(smem[results]))
        result2 = _bits_f64(cutlass.Int64(smem[results + cutlass.Int32(1)]))
        cute.arch.sync_threads()
    return result1, result2
