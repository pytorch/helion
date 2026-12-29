# pyrefly: ignore-errors
"""Device helpers of ``cute_fixed_point_sums`` (``fixed_point_sums.py`` has
the rewrite and the argument): the fp64 sums of the deviations of 16-bit
floats from a pivot, and of their squares, taken in integers.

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

import cutlass
import cutlass.cute as cute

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
    bits = value.bitcast(cutlass.Uint64) + (
        cutlass.Uint64(cutlass.Int64(exponent)) << cutlass.Uint64(52)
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
) -> tuple[cute.Numeric, ...]:
    """Sum a group that holds an element at or past the window's top (or
    an infinity or a NaN, or follows such a pivot), from the integer sums
    the group started with (``sx``, ``sxx``, ``n``); returns ``(acc1, acc2,
    used, sx, sxx, n, k)``.

    The window rises over the group's largest finite element; the integer
    sums follow it when they are multiples of the new quantum and are
    drained into ``acc1`` and ``acc2`` otherwise.  The elements still
    outside go through the kernel's own fp64 statements, one loop trip
    each."""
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
                # A lane that is not counted is a zero, and stays out of ``n``.
                counted = valids[base + lane] != cutlass.Int32(0)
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
) -> tuple[cute.Numeric, ...]:
    """Add a group of lanes to the thread's sums; returns ``(acc1, acc2,
    used, sx, sxx, n, k)``.  ``lanes`` holds the elements and ``valids``,
    per lane, None or the lane's count: one, or zero for a lane that is not
    counted, whose element is then a zero.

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
            acc1, acc2, used, sx, sxx, n, k, forced, pivot, lanes, valids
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
            if cutlass.const_expr(valids[lane] is None):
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
