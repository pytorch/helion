"""Device half of ``cute_host_paired_sum="epilogue"``: a kernel sums its own partial rows.

``helion._compiler.cute.host_partial_sums`` appends these statements to the
end of a kernel whose host tail is ``partial.sum(0)``::

    first = _cute_partial_sum_helper(ticket, flag, K, polls)
    if first >= 0:
        done = _cute_partial_sum_done(ticket)
        last = _cute_partial_sum_last(flag)
        _cute_partial_column_sum_vector(
            partial, out, first, last, K, s, S
        )  # sum s of S
        _cute_partial_sum_release(ticket, done, K)

Every thread of every CTA runs them once, after all of the CTA's stores.
``flag`` is two int32 of the kernel's static shared memory.  ``ticket`` is
two int32 in global memory that hold zero between launches
(``helion.runtime.cute.partial_sums``): the CTAs that arrived, and the
helpers that are past their wait for them.

A launch whose host sums the rows itself (its statements run as written) is
given counters of its own that start below zero.  Its CTAs count their
arrivals there and none is a helper: no sum runs, no output is written, and
nothing depends on the tensors that such a launch was given being those the
kernel was built for.

Each CTA publishes its rows and adds one to the arrivals.  The last
``min(CTAs, K)`` to arrive are the helpers.  The columns are split into as
many chunks, one a helper in the order of arrival: a helper waits until the
arrivals show every CTA, counts itself as past the wait, and sums its chunk
over all rows.  The helper that is counted last returns both counters to
zero: no helper reads the arrivals after its own count.  A column's sum is
the same adds in the same order whichever helper computes it, so the result
does not depend on the order in which the CTAs arrive, nor on how often a
column is summed.

A waiting helper holds its slot of the device, and the CTAs it waits for
need slots to start.  One launch leaves them enough: at most ``K - 1`` of
its helpers wait (the last arrival never does), and the caller keeps ``K``
below the CTAs the device runs at once.  Launches that run at the same time
(other streams, other processes that share the device) can hold every slot
between them with waiting helpers, so the wait is bounded: a helper that
has polled ``polls`` times gives up.  It adds ``1 << 24`` to the arrivals,
the word that the CTAs count themselves in, and unless that answer shows
that every CTA has arrived meanwhile, it leaves without its sums.  The last
CTA to arrive reads the same word with its own count: where a helper gave
up before it, it sums every chunk itself, serially and after all rows are
there.  A helper's giving up and the last arrival are two atomic updates of
one word, so either the last arrival sees the helper's mark or the helper
sees the last arrival, and every chunk is summed by its helper, by the last
arrival, or by both to the same values.  The word has room for both: the
caller admits launches of fewer than ``1 << 24`` CTAs
(``host_partial_sums.check_partial_sum_grid``), and at most ``K`` helpers
mark it once each.

What the device spends on the sums is round trips to global memory, each
about as long as tens of thousands of adds, so the helpers keep the trips
that wait for one another few: a helper counts itself before it loads (the
count's answer, which only the zeroing needs, returns with the rows), a
thread has the rows of two blocks in flight at once, and the sums of one
launch start on different threads where the helper has threads to spare.

Shapes and strides come from the tensor arguments, and the thread and grid
geometry from the launch, so the helpers hold no kernel-specific constant but
``K`` and the position of a sum among the launch's sums.  Every DSL value a
staged loop uses is formed ahead of the loop (a Python scalar captured in a
staged ``while`` body would be staged with it).
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import CopyUniversalOp

from .device.ptx import ldcg_f32
from .device.ptx import ldcg_v4_f32

# A helper that gives up waiting adds this to the word of the arrivals: the
# arrivals count below it, the helpers that gave up above.
_GAVE_UP_SHIFT = 24


@cute.jit
def _cute_partial_sum_helpers(helpers: cutlass.Constexpr[int]) -> cutlass.Int32:
    """The helpers of this launch: ``min(CTAs, helpers)``."""
    gdx, gdy, gdz = cute.arch.grid_dim()
    ctas = cutlass.Int32(gdx) * cutlass.Int32(gdy) * cutlass.Int32(gdz)
    limit = cutlass.Int32(helpers)
    return min(limit, ctas)


@cute.jit
def _cute_partial_sum_helper(
    ticket: cute.Tensor,
    shared: cute.Tensor,
    helpers: cutlass.Constexpr[int],
    polls: cutlass.Constexpr[int],
) -> cutlass.Int32:
    """The first chunk of the columns that this CTA sums, on every one of its
    threads, and -1 for a CTA that is no helper (the CTAs ahead of the
    launch's last ``K`` arrivals).  ``shared[1]`` then holds the chunk past
    its last one (:func:`_cute_partial_sum_last`).  Helper ``i`` in the order
    of arrival sums chunk ``i``, once every CTA of the launch has published
    its rows; one that gave up the wait sums none (an empty run at ``K``),
    and the last arrival sums all of them where a helper gave up before it.

    A fence in the leader alone would not publish the other threads' stores,
    so every thread fences before the CTA-wide barrier that precedes the
    leader's arrival (as the fragment atomics do).  The leader's answer
    reaches the other threads through ``shared``, two words of shared memory,
    behind a second barrier.  The helpers then read the rows from L2
    (:func:`_cute_partial_load4`): the arrivals say that every row is there,
    and a line of an SM's L1 would not show another CTA's stores.
    """
    cute.arch.fence_acq_rel_gpu()
    cute.arch.sync_threads()
    tx, ty, tz = cute.arch.thread_idx()
    if (tx == 0) and (ty == 0) and (tz == 0):
        gdx, gdy, gdz = cute.arch.grid_dim()
        ctas = cutlass.Int32(gdx) * cutlass.Int32(gdy) * cutlass.Int32(gdz)
        count = _cute_partial_sum_helpers(helpers)
        zero = cutlass.Int32(0)
        one = cutlass.Int32(1)
        limit = cutlass.Int32(polls)
        gave_up = cutlass.Int32(1 << _GAVE_UP_SHIFT)
        # The arrivals count below the marks: the caller admits no launch of
        # ``1 << 24`` CTAs or more.
        mask = gave_up - one
        taken = cute.arch.atomic_add(
            ticket.iterator,  # pyrefly: ignore[bad-argument-type]
            one,
            sem="acq_rel",
            scope="gpu",
        )
        arrived = (taken & mask) + one
        index = arrived - one - (ctas - count)
        first = cutlass.Int32(-1)
        last = cutlass.Int32(-1)
        # Arrivals that started below zero are those of a launch without
        # helpers: fewer than ``1 << 24`` CTAs leave them there.
        if (taken >= zero) and (index >= zero):
            first = index
            last = index + one
            if arrived == ctas:
                # The last arrival: every row is there.  The chunks of the
                # helpers that gave up before it are its own to sum.  The
                # word holds fewer than 2**24 arrivals and at most one mark
                # per helper, so it is at least one mark once any is set.
                if taken >= gave_up:
                    first = zero
                    last = count
            else:
                # The arrivals stay at ``ctas`` until every helper is done.
                waited = zero
                while (arrived < ctas) and (waited < limit):
                    arrived = (
                        cute.arch.atomic_add(
                            ticket.iterator,  # pyrefly: ignore[bad-argument-type]
                            zero,
                            sem="acquire",
                            scope="gpu",
                        )
                        & mask
                    )
                    waited = waited + one
                if arrived < ctas:
                    # Give up, in the word of the arrivals: the last arrival
                    # reads the mark, unless this answer shows it arrived.
                    arrived = (
                        cute.arch.atomic_add(
                            ticket.iterator,  # pyrefly: ignore[bad-argument-type]
                            gave_up,
                            sem="acq_rel",
                            scope="gpu",
                        )
                        & mask
                    )
                    if arrived < ctas:
                        first = count
                        last = count
        shared[0] = first
        shared[1] = last
    cute.arch.sync_threads()
    return shared[0]  # pyrefly: ignore[bad-return]


@cute.jit
def _cute_partial_sum_last(shared: cute.Tensor) -> cutlass.Int32:
    """The chunk past the last one of this helper's run, which
    :func:`_cute_partial_sum_helper` left in ``shared``."""
    return shared[1]  # pyrefly: ignore[bad-return]


@cute.jit
def _cute_partial_sum_done(ticket: cute.Tensor) -> cutlass.Int32:
    """Count this helper as past its wait for the arrivals: on the CTA's
    first thread, the helpers counted before it; -1 on the others.  The
    helper issues the count ahead of its loads, and reads the answer after
    its sums (:func:`_cute_partial_sum_release`)."""
    done = cutlass.Int32(-1)
    tx, ty, tz = cute.arch.thread_idx()
    if (tx == 0) and (ty == 0) and (tz == 0):
        done = cute.arch.atomic_add(
            ticket.iterator + cutlass.Int32(1),
            cutlass.Int32(1),
            sem="acq_rel",
            scope="gpu",
        )
    return done  # pyrefly: ignore[bad-return]


@cute.jit
def _cute_partial_sum_release(
    ticket: cute.Tensor, done: cutlass.Int32, helpers: cutlass.Constexpr[int]
) -> None:
    """The helper that :func:`_cute_partial_sum_done` counted last returns
    the counters to zero for the stream's next launch: every helper is past
    its wait, and none reads the arrivals again."""
    count = _cute_partial_sum_helpers(helpers)
    if done == count - cutlass.Int32(1):
        (ticket.iterator + cutlass.Int32(1)).store(cutlass.Int32(0))
        (ticket.iterator + cutlass.Int32(0)).store(cutlass.Int32(0))


@cute.jit
def _cute_partial_load4(
    tensor: cute.Tensor, offset: cutlass.Int32, value: cute.Tensor
) -> None:
    """Four consecutive elements of ``tensor`` from L2 (``ld.global.cg``),
    into ``value``.  The elements are other CTAs' stores, which reached L2
    ahead of their arrivals; a line that this SM's L1 holds from an earlier
    load of the tensor would not show them."""
    first, second, third, fourth = ldcg_v4_f32(  # pyrefly: ignore[not-iterable]
        (tensor.iterator + cute.assume(offset, divby=4)).toint()  # pyrefly: ignore[missing-attribute]
    )
    value[0] = first
    value[1] = second
    value[2] = third
    value[3] = fourth


@cute.jit
def _cute_partial_store4(
    tensor: cute.Tensor, offset: cutlass.Int32, value: cute.Tensor
) -> None:
    atom = cute.make_copy_atom(
        CopyUniversalOp(), cutlass.Float32, num_bits_per_copy=128
    )
    destination = cute.make_tensor(
        tensor.iterator + cute.assume(offset, divby=4), cute.make_layout(4)
    )
    cute.copy(atom, value, destination)


@cute.jit
def _cute_partial_run(
    items: cutlass.Int32, helpers: cutlass.Constexpr[int]
) -> cutlass.Int32:
    """The items of a chunk, when ``items`` are split into one equal chunk a
    helper of the launch: ``ceil(items / min(CTAs, helpers))``.  A launch of
    at least ``helpers`` CTAs divides by that constant; one of fewer divides
    by their count, which costs it about as much as the loads of a sum."""
    count = _cute_partial_sum_helpers(helpers)
    run = (items + (helpers - 1)) // helpers
    if count < cutlass.Int32(helpers):
        run = (items + count - 1) // count
    return run


@cute.jit
def _cute_partial_turned(
    index: cutlass.Int32,
    count: cutlass.Int32,
    turn: cutlass.Constexpr[int],
    turns: cutlass.Constexpr[int],
) -> cutlass.Int32:
    """``index`` of ``count`` workers (threads, or groups of them), counted
    from where sum ``turn`` of ``turns`` starts: ``turn / turns`` of the
    workers further, so that the sums of one launch begin on different
    workers and a short run of each loads at the same time."""
    turned = index - (count * turn) // turns
    return turned + count if turned < cutlass.Int32(0) else turned


@cute.jit
def _cute_partial_lane_sum(
    value: cutlass.Float32, mask: cutlass.Int32
) -> cutlass.Float32:
    """``((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7))`` of the values
    ``v`` that the eight lanes named by ``mask`` hold, on each of them: lane 0
    computes it as written, and the others with the operands of an add in the
    other order, which gives the same value."""
    value = value + cutlass.Float32(
        cute.arch.shuffle_sync_bfly(value, 1, mask=mask, mask_and_clamp=31)
    )
    value = value + cutlass.Float32(
        cute.arch.shuffle_sync_bfly(value, 2, mask=mask, mask_and_clamp=31)
    )
    return value + cutlass.Float32(
        cute.arch.shuffle_sync_bfly(value, 4, mask=mask, mask_and_clamp=31)
    )


@cute.jit
def _cute_partial_lane_block(
    values: list,
    start: cutlass.Constexpr[int],
    keep: cutlass.Boolean,
    mask: cutlass.Int32,
    mine: cute.Tensor,
) -> None:
    """Add the block whose rows the group's lanes hold in ``values[start]``
    to ``values[start + 7]`` to the block accumulator of the lane that keeps
    it."""
    zero = cutlass.Float32(0)
    for index in cutlass.range_constexpr(4):
        total = zero
        for k in cutlass.range_constexpr(8):
            total = total + values[start + k][index]
        total = _cute_partial_lane_sum(total, mask)
        mine[index] = mine[index] + total if keep else mine[index]


@cute.jit
def _cute_partial_column_sum_lanes(
    partial: cute.Tensor,
    out: cute.Tensor,
    first: cutlass.Int32,
    last: cutlass.Int32,
    thread: cutlass.Int32,
    threads: cutlass.Int32,
    turn: cutlass.Constexpr[int],
    turns: cutlass.Constexpr[int],
) -> None:
    """The sums of columns ``first`` to ``last`` by a CTA whose threads are
    whole groups of eight lanes of a warp.

    Group ``g`` of ``G`` sums the columns of vectors ``g, g + G, ...`` of the
    run; sum ``turn`` of the launch's ``turns`` starts ``turn / turns`` of the
    groups further, so that the sums of a short run load at once.  Lane ``j``
    of a group holds accumulator ``j`` of the order of the adds: it loads
    rows ``j, j + 8, ...`` of a block of 64, for two blocks at once, and
    keeps block accumulator ``j``.  The lanes combine their values through
    shuffles, and lane 0 stores the vector.  A shuffle names the lanes of its
    group alone, so that groups whose runs differ in length need not agree on
    the shuffles they execute.
    """
    rows = cutlass.Int32(partial.shape[0])  # pyrefly: ignore[bad-index]
    columns = cutlass.Int32(partial.shape[1])  # pyrefly: ignore[bad-index]
    # Shifts and masks of counts that are not negative: a division by a value
    # of the launch costs the helper more than its loads.
    groups = threads >> 3
    group = _cute_partial_turned(thread >> 3, groups, turn, turns)
    lane = thread & 7
    step = groups << 2
    column = first + (group << 2)
    mask = cutlass.Int32(255) << (((thread >> 3) & 3) << 3)
    pairs = (rows >> 7) << 7
    whole = (rows >> 6) << 6
    zero = cutlass.Float32(0)
    values = []
    for _ in cutlass.range_constexpr(16):
        values.append(cute.make_rmem_tensor(4, cutlass.Float32))
    tail = cute.make_rmem_tensor(4, cutlass.Float32)
    mine = cute.make_rmem_tensor(4, cutlass.Float32)
    while column < last:
        for index in cutlass.range_constexpr(4):
            mine[index] = zero
        row = cutlass.Int32(0)
        block = cutlass.Int32(0)
        while row < pairs:
            for k in cutlass.range_constexpr(16):
                _cute_partial_load4(
                    partial, (row + lane + k * 8) * columns + column, values[k]
                )
            _cute_partial_lane_block(values, 0, (block & 7) == lane, mask, mine)
            _cute_partial_lane_block(values, 8, ((block + 1) & 7) == lane, mask, mine)
            row = row + 128
            block = block + 2
        if pairs < whole:
            # The whole block past the pairs.
            for k in cutlass.range_constexpr(8):
                _cute_partial_load4(
                    partial, (pairs + lane + k * 8) * columns + column, values[k]
                )
            _cute_partial_lane_block(values, 0, ((pairs >> 6) & 7) == lane, mask, mine)
        if whole < rows:
            # The rows past the last whole block.
            for index in cutlass.range_constexpr(4):
                tail[index] = zero
            for k in cutlass.range_constexpr(8):
                if whole + lane + k * 8 < rows:
                    _cute_partial_load4(
                        partial, (whole + lane + k * 8) * columns + column, values[0]
                    )
                    for index in cutlass.range_constexpr(4):
                        tail[index] = tail[index] + values[0][index]
            last_keep = ((whole >> 6) & 7) == lane
            for index in cutlass.range_constexpr(4):
                last_total = _cute_partial_lane_sum(tail[index], mask)
                mine[index] = mine[index] + last_total if last_keep else mine[index]
        for index in cutlass.range_constexpr(4):
            tail[index] = _cute_partial_lane_sum(mine[index], mask)
        if lane == 0:
            _cute_partial_store4(out, column, tail)
        column = column + step


@cute.jit
def _cute_partial_column_sum_serial(
    partial: cute.Tensor,
    out: cute.Tensor,
    first: cutlass.Int32,
    last: cutlass.Int32,
    thread: cutlass.Int32,
    threads: cutlass.Int32,
    turn: cutlass.Constexpr[int],
    turns: cutlass.Constexpr[int],
) -> None:
    """The sums of columns ``first`` to ``last`` by a CTA of any thread count:
    thread ``t`` of ``T`` sums the columns of vectors ``t, t + T, ...`` of the
    run (sum ``turn`` of ``turns`` starts ``turn / turns`` of the threads
    further), with every accumulator of the order of the adds in its
    registers."""
    rows = cutlass.Int32(partial.shape[0])  # pyrefly: ignore[bad-index]
    columns = cutlass.Int32(partial.shape[1])  # pyrefly: ignore[bad-index]
    step = threads << 2
    column = first + (_cute_partial_turned(thread, threads, turn, turns) << 2)
    zero = cutlass.Float32(0)
    acc = cute.make_rmem_tensor(32, cutlass.Float32)
    blocks = cute.make_rmem_tensor(32, cutlass.Float32)
    value = cute.make_rmem_tensor(4, cutlass.Float32)
    while column < last:
        for index in cutlass.range_constexpr(32):
            blocks[index] = zero
        row = cutlass.Int32(0)
        block = cutlass.Int32(0)
        while row < rows:
            stop = min(rows, row + 64)
            whole = row + ((stop - row) // 8) * 8
            for index in cutlass.range_constexpr(32):
                acc[index] = zero
            while row < whole:
                for k in cutlass.range_constexpr(8):
                    _cute_partial_load4(partial, (row + k) * columns + column, value)
                    for lane in cutlass.range_constexpr(4):
                        acc[k * 4 + lane] = acc[k * 4 + lane] + value[lane]
                row = row + 8
            # The rows past the block's last eight, one accumulator each.
            for k in cutlass.range_constexpr(7):
                if row + k < stop:
                    _cute_partial_load4(partial, (row + k) * columns + column, value)
                    for lane in cutlass.range_constexpr(4):
                        acc[k * 4 + lane] = acc[k * 4 + lane] + value[lane]
            row = stop
            slot = block & 7
            for lane in cutlass.range_constexpr(4):
                total = (
                    (acc[lane] + acc[4 + lane]) + (acc[8 + lane] + acc[12 + lane])
                ) + (
                    (acc[16 + lane] + acc[20 + lane])
                    + (acc[24 + lane] + acc[28 + lane])
                )
                for k in cutlass.range_constexpr(8):
                    blocks[k * 4 + lane] = (
                        blocks[k * 4 + lane] + total
                        if slot == k
                        else blocks[k * 4 + lane]
                    )
            block = block + 1
        for lane in cutlass.range_constexpr(4):
            value[lane] = (
                (blocks[lane] + blocks[4 + lane])
                + (blocks[8 + lane] + blocks[12 + lane])
            ) + (
                (blocks[16 + lane] + blocks[20 + lane])
                + (blocks[24 + lane] + blocks[28 + lane])
            )
        _cute_partial_store4(out, column, value)
        column = column + step


@cute.jit
def _cute_partial_column_sum_vector(
    partial: cute.Tensor,
    out: cute.Tensor,
    first_chunk: cutlass.Int32,
    last_chunk: cutlass.Int32,
    helpers: cutlass.Constexpr[int],
    turn: cutlass.Constexpr[int],
    turns: cutlass.Constexpr[int],
) -> None:
    """``out[c] = sum(partial[:, c])`` over the columns of chunks
    ``first_chunk`` to ``last_chunk`` (exclusive), for FP32 rows of whole
    16-byte vectors: sum ``turn`` of the launch's ``turns``.

    The caller proves that both tensors are contiguous, that the row length
    is a multiple of 4, that element offsets fit Int32 and that the rows are
    at most 4096.  The chunks are equal runs of the row's vectors, one a
    helper of the launch.

    The order of the adds, which :func:`_cute_partial_column_sum_scalar`
    shares: the rows are taken in blocks of 64; row ``r`` of a block goes to
    accumulator ``r % 8`` of eight, which are combined pairwise; block ``b``
    goes to accumulator ``b % 8`` of eight more, combined pairwise at the
    end.  No value passes more than 22 adds.  A CTA whose thread count is a
    multiple of 8 spreads the eight accumulators of a vector over the lanes
    of a warp (:func:`_cute_partial_column_sum_lanes`), and any other keeps
    them in one thread (:func:`_cute_partial_column_sum_serial`): the adds
    and their order are the same.
    """
    columns = cutlass.Int32(partial.shape[1])  # pyrefly: ignore[bad-index]
    run = _cute_partial_run(columns >> 2, helpers) << 2
    first = min(columns, first_chunk * run)
    last = min(columns, last_chunk * run)
    tx, ty, tz = cute.arch.thread_idx()
    bdx, bdy, bdz = cute.arch.block_dim()
    threads = cutlass.Int32(bdx) * cutlass.Int32(bdy) * cutlass.Int32(bdz)
    thread = (
        cutlass.Int32(tx)
        + cutlass.Int32(ty) * cutlass.Int32(bdx)
        + cutlass.Int32(tz) * cutlass.Int32(bdx) * cutlass.Int32(bdy)
    )
    if (threads & 7) == 0:
        _cute_partial_column_sum_lanes(
            partial, out, first, last, thread, threads, turn, turns
        )
    else:
        _cute_partial_column_sum_serial(
            partial, out, first, last, thread, threads, turn, turns
        )


@cute.jit
def _cute_partial_column_sum_scalar(
    partial: cute.Tensor,
    out: cute.Tensor,
    first_chunk: cutlass.Int32,
    last_chunk: cutlass.Int32,
    helpers: cutlass.Constexpr[int],
    turn: cutlass.Constexpr[int],
    turns: cutlass.Constexpr[int],
) -> None:
    """``out[c] = sum(partial[:, c])`` over the columns of chunks
    ``first_chunk`` to ``last_chunk`` (exclusive), for FP32 tensors of any
    strides and row length: one column a thread at a time, in the order of
    :func:`_cute_partial_column_sum_vector`.  The caller proves that element
    offsets fit Int32 and that the rows are at most 4096."""
    rows = cutlass.Int32(partial.shape[0])  # pyrefly: ignore[bad-index]
    columns = cutlass.Int32(partial.shape[1])  # pyrefly: ignore[bad-index]
    row_stride = cutlass.Int32(partial.stride[0])  # pyrefly: ignore[bad-index, missing-attribute]
    column_stride = cutlass.Int32(partial.stride[1])  # pyrefly: ignore[bad-index, missing-attribute]
    out_stride = cutlass.Int32(out.stride[0])  # pyrefly: ignore[bad-index, missing-attribute]
    run = _cute_partial_run(columns, helpers)
    first = min(columns, first_chunk * run)
    last = min(columns, last_chunk * run)
    tx, ty, tz = cute.arch.thread_idx()
    bdx, bdy, bdz = cute.arch.block_dim()
    step = cutlass.Int32(bdx) * cutlass.Int32(bdy) * cutlass.Int32(bdz)
    thread = (
        cutlass.Int32(tx)
        + cutlass.Int32(ty) * cutlass.Int32(bdx)
        + cutlass.Int32(tz) * cutlass.Int32(bdx) * cutlass.Int32(bdy)
    )
    column = first + _cute_partial_turned(thread, step, turn, turns)
    zero = cutlass.Float32(0)
    acc = cute.make_rmem_tensor(8, cutlass.Float32)
    blocks = cute.make_rmem_tensor(8, cutlass.Float32)
    while column < last:
        for index in cutlass.range_constexpr(8):
            blocks[index] = zero
        base = column * column_stride
        row = cutlass.Int32(0)
        block = cutlass.Int32(0)
        while row < rows:
            stop = min(rows, row + 64)
            whole = row + ((stop - row) // 8) * 8
            for index in cutlass.range_constexpr(8):
                acc[index] = zero
            while row < whole:
                for k in cutlass.range_constexpr(8):
                    acc[k] = acc[k] + ldcg_f32(
                        (partial.iterator + (row + k) * row_stride + base).toint()  # pyrefly: ignore[missing-attribute]
                    )
                row = row + 8
            for k in cutlass.range_constexpr(7):
                if row + k < stop:
                    acc[k] = acc[k] + ldcg_f32(
                        (partial.iterator + (row + k) * row_stride + base).toint()  # pyrefly: ignore[missing-attribute]
                    )
            row = stop
            slot = block & 7
            total = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + (
                (acc[4] + acc[5]) + (acc[6] + acc[7])
            )
            for k in cutlass.range_constexpr(8):
                blocks[k] = blocks[k] + total if slot == k else blocks[k]
            block = block + 1
        (out.iterator + column * out_stride).store(  # pyrefly: ignore[missing-attribute]
            ((blocks[0] + blocks[1]) + (blocks[2] + blocks[3]))
            + ((blocks[4] + blocks[5]) + (blocks[6] + blocks[7]))
        )
        column = column + step
