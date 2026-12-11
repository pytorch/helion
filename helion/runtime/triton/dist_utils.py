from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language import core

_IS_HIP = torch.version.hip is not None
# The same flag @triton.jit bodies can read (Triton resolves jit globals only
# as constexpr).
_IS_HIP_C = tl.constexpr(_IS_HIP)


@triton.jit
def _local_copy_block(dest, source, nelems):  # noqa: ANN001, ANN202
    for offset in range(0, nelems, 256):
        offsets = offset + tl.arange(0, 256)
        mask = offsets < nelems
        values = tl.load(source + offsets, mask=mask)
        tl.store(dest + offsets, values, mask=mask)
    tl.debug_barrier()


@triton.jit
def _nvshmem_put_nbi_block(  # noqa: ANN202
    dest,  # noqa: ANN001
    source,  # noqa: ANN001
    nelems,  # noqa: ANN001
    pe,  # noqa: ANN001
    my_pe,  # noqa: ANN001
):
    """Issue a block-scoped put whose local completion is deferred to quiet."""
    tl.static_assert(dest.type == source.type)
    if pe == my_pe:
        _local_copy_block(dest, source, nelems)
    else:
        nbytes = nelems * dest.type.element_ty.itemsize
        _nvshmem_putmem_nbi_block(
            dest.to(tl.int64),
            source.to(tl.int64),
            nbytes.to(tl.int64),
            pe,
        )


@core.extern
def _nvshmem_putmem_nbi_block(  # noqa: ANN202
    dest,  # noqa: ANN001
    source,  # noqa: ANN001
    size_bytes,  # noqa: ANN001
    pe,  # noqa: ANN001
    _semantic=None,  # noqa: ANN001
):
    return core.extern_elementwise(
        "",
        "",
        [dest, source, size_bytes, pe],
        {
            (
                core.dtype("int64"),
                core.dtype("int64"),
                core.dtype("int64"),
                core.dtype("int32"),
            ): ("nvshmemx_putmem_nbi_block", core.dtype("int32"))
        },
        is_pure=False,
        _semantic=_semantic,
    )


@triton.jit
def _nvshmem_put_signal_nbi_block(  # noqa: ANN202
    dest,  # noqa: ANN001
    source,  # noqa: ANN001
    nelems,  # noqa: ANN001
    signal,  # noqa: ANN001
    signal_value,  # noqa: ANN001
    signal_op,  # noqa: ANN001
    pe,  # noqa: ANN001
    my_pe,  # noqa: ANN001
):
    """Issue a block-scoped NBI put with an ordered completion signal."""
    tl.static_assert(dest.type == source.type)
    nbytes = nelems * dest.type.element_ty.itemsize
    if pe == my_pe:
        _local_copy_block(dest, source, nelems)
        tl.atomic_add(
            signal,
            signal_value,
            sem="release",
            scope="sys",
        )
        tl.debug_barrier()
    else:
        _nvshmem_putmem_signal_nbi_block(
            dest.to(tl.int64),
            source.to(tl.int64),
            nbytes.to(tl.int64),
            signal.to(tl.int64),
            signal_value.to(tl.uint64),
            signal_op,
            pe,
        )


@core.extern
def _nvshmem_putmem_signal_nbi_block(  # noqa: ANN202
    dest,  # noqa: ANN001
    source,  # noqa: ANN001
    size_bytes,  # noqa: ANN001
    signal,  # noqa: ANN001
    signal_value,  # noqa: ANN001
    signal_op,  # noqa: ANN001
    pe,  # noqa: ANN001
    _semantic=None,  # noqa: ANN001
):
    return core.extern_elementwise(
        "",
        "",
        [dest, source, size_bytes, signal, signal_value, signal_op, pe],
        {
            (
                core.dtype("int64"),
                core.dtype("int64"),
                core.dtype("int64"),
                core.dtype("int64"),
                core.dtype("uint64"),
                core.dtype("int32"),
                core.dtype("int32"),
            ): ("nvshmemx_putmem_signal_nbi_block", core.dtype("int32"))
        },
        is_pure=False,
        _semantic=_semantic,
    )


@triton.jit
def _publish_signal(  # noqa: ANN202
    signal,  # noqa: ANN001
    value,  # noqa: ANN001
    signal_op,  # noqa: ANN001
    pe,  # noqa: ANN001
    my_pe,  # noqa: ANN001
):
    """Publish a counted signal to a local or remote PE."""
    if pe == my_pe:
        tl.atomic_add(signal, value, sem="release", scope="sys")
    else:
        _nvshmem_signal_op(
            signal.to(tl.int64),
            value.to(tl.int64),
            signal_op,
            pe,
        )


@core.extern
def _nvshmem_signal_op(  # noqa: ANN202
    signal,  # noqa: ANN001
    value,  # noqa: ANN001
    signal_op,  # noqa: ANN001
    pe,  # noqa: ANN001
    _semantic=None,  # noqa: ANN001
):
    return core.extern_elementwise(
        "",
        "",
        [signal, value, signal_op, pe],
        {
            (
                core.dtype("int64"),
                core.dtype("int64"),
                core.dtype("int32"),
                core.dtype("int32"),
            ): ("nvshmemx_signal_op", core.dtype("int32"))
        },
        is_pure=False,
        _semantic=_semantic,
    )


@triton.jit
def _wait_and_consume_signal(signal, count):  # noqa: ANN001, ANN202
    """Acquire and consume counted completions from CUDA or NVSHMEM atomics."""
    value = tl.atomic_cas(
        signal,
        tl.cast(0, tl.int64),
        tl.cast(0, tl.int64),
        sem="acquire",
        scope="sys",
    )
    while value < count:
        value = tl.atomic_cas(
            signal,
            tl.cast(0, tl.int64),
            tl.cast(0, tl.int64),
            sem="acquire",
            scope="sys",
        )
    tl.atomic_add(signal, -count, sem="relaxed", scope="sys")


@triton.jit
def _add_on_every_rank(  # noqa: ANN202
    buffer_ptrs,  # noqa: ANN001
    offset,  # noqa: ANN001
    world_size: tl.constexpr,
    lanes: tl.constexpr,
    sem: tl.constexpr = "release",  # pyrefly: ignore[bad-function-definition]
):
    """Add 1 at system scope to one uint64 word on every rank.

    The caller syncs the CTA first, so a release covers all of its stores.
    """
    ranks = tl.arange(0, lanes)
    bases = tl.load(
        buffer_ptrs.to(tl.pointer_type(tl.uint64)) + ranks,
        mask=ranks < world_size,
        other=0,
    )
    tl.atomic_add(
        bases.to(tl.pointer_type(tl.uint64)) + offset,
        tl.cast(1, tl.uint64),
        mask=ranks < world_size,
        sem=sem,
        scope="sys",
    )


@triton.jit
def _claim(counter, claims, first, end):  # noqa: ANN001, ANN202
    """A root's next claimed task index after the ``first`` static ones, or
    ``end`` (the root's static task count, which stops a reader of the ticket)
    once none of the ``claims`` live tasks is left; the launch's last claim
    resets the counter."""
    ticket = tl.atomic_add(counter, 1, sem="relaxed", scope="gpu")
    if ticket == claims - 1:
        tl.atomic_xchg(counter, 0, sem="relaxed", scope="gpu")
    task = (ticket + first).to(tl.int32)
    return tl.where(task < claims, task, end).to(tl.uint64)  # a task-channel ticket


@triton.jit
def _group_total(live, key_tasks: tl.constexpr):  # noqa: ANN001, ANN202
    """A claim group's tickets: each root's whole keys of live tasks."""
    total = live[0] * 0
    for i in tl.static_range(len(live)):
        total += live[i] // key_tasks[i] * key_tasks[i]
    return total


@triton.jit
def _group_tickets_before(  # noqa: ANN202
    r,  # noqa: ANN001
    live,  # noqa: ANN001
    key_tasks: tl.constexpr,
    rounds,  # noqa: ANN001
):
    """The tickets of a claim group's rounds before round ``r`` (``_group_ticket``)."""
    tickets = r * 0
    for i in tl.static_range(len(live)):
        tickets += key_tasks[i] * tl.minimum(
            tl.maximum(r - rounds[i], 0), live[i] // key_tasks[i]
        )
    return tickets


@triton.jit
def _group_ticket(  # noqa: ANN202
    ticket,  # noqa: ANN001
    live,  # noqa: ANN001
    key_tasks: tl.constexpr,
    rounds,  # noqa: ANN001
    end: tl.constexpr,
):
    """A claim group's ticket as ``root << 32 | task`` (``end`` past its last).

    Root ``i`` of the group has ``live[i]`` live tasks, ``key_tasks[i]`` a key
    (its slowest task axis); round ``r`` holds root ``i``'s tasks of key
    ``r - rounds[i]``, the roots in order, so a consumer's key comes
    ``rounds[i]`` rounds after its producers' (``rounds[i]`` may follow the
    live keys)."""
    t = ticket.to(tl.int32)
    # The round of the ticket: the last one starting at or before it.
    lo = t * 0
    hi = t * 0
    for i in tl.static_range(len(live)):
        hi = tl.maximum(hi, rounds[i] + live[i] // key_tasks[i])
    while hi - lo > 1:
        mid = (lo + hi) // 2
        below = _group_tickets_before(mid, live, key_tasks, rounds) <= t
        lo = tl.where(below, mid, lo)
        hi = tl.where(below, hi, mid)
    u = t - _group_tickets_before(lo, live, key_tasks, rounds)
    root = t * 0 + len(live)
    task = t * 0
    for i in tl.static_range(len(live)):
        j = lo - rounds[i]
        on = (j >= 0) & (j < live[i] // key_tasks[i])
        hit = on & (u < key_tasks[i]) & (root == len(live))
        task = tl.where(hit, j * key_tasks[i] + u, task)
        root = tl.where(hit, i, root)
        u = tl.where(on & (root == len(live)), u - key_tasks[i], u)
    coded = (root.to(tl.uint64) << 32) | task.to(tl.uint64)
    return tl.where(t < _group_total(live, key_tasks), coded, tl.cast(end, tl.uint64))


@triton.jit
def _group_claim(  # noqa: ANN202
    counter,  # noqa: ANN001
    first,  # noqa: ANN001
    live,  # noqa: ANN001
    key_tasks: tl.constexpr,
    rounds,  # noqa: ANN001
    end: tl.constexpr,
):
    """A claim group's next claimed ticket (``_group_ticket``) after the
    ``first`` static ones; the launch's last claim resets the counter."""
    ticket = tl.atomic_add(counter, 1, sem="relaxed", scope="gpu")
    if ticket == _group_total(live, key_tasks) - 1:
        tl.atomic_xchg(counter, 0, sem="relaxed", scope="gpu")
    return _group_ticket(ticket + first, live, key_tasks, rounds, end)


@triton.jit
def _hold_after_fallback(  # noqa: ANN202
    state,  # noqa: ANN001
    started,  # noqa: ANN001
    world_size: tl.constexpr,
    epoch,  # noqa: ANN001
    held,  # noqa: ANN001
):
    """If the last launch read rows of this rank's buffer that no task wrote
    (``held``), wait until every rank has started this launch, so none still
    reads them."""
    if held:
        for rank in tl.static_range(world_size):
            _wait_at_least(state + started + rank, epoch)


@triton.jit
def _sync_threads(threads: tl.constexpr):  # noqa: ANN202
    """Barrier 0 over the first ``threads`` threads, ordering their memory ops."""
    if _IS_HIP_C:
        # No named-barrier PTX on AMD, and none is needed: the named barrier
        # exists so parked warp-specialized worker warps stay out of a
        # full-CTA barrier, and ROCm configs never warp-specialize.
        tl.debug_barrier()
    else:
        tl.inline_asm_elementwise(
            f"bar.sync 0, {threads}; mov.u32 $0, 0;",
            "=r",
            [],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )


@triton.jit
def _shared_capture_cuda(value):  # noqa: ANN001, ANN202
    """Identity that a warp-specialized loop captures through shared memory; a pure
    tensor capture is instead recomputed from its producers in every partition."""
    if value.type.is_block() and not value.dtype.is_ptr():
        if value.dtype.primitive_bitwidth == 64:
            value = tl.inline_asm_elementwise(
                "mov.b64 $0, $1;",
                "=l,l",
                [value.to(tl.int64, bitcast=True)],
                dtype=tl.int64,
                is_pure=False,
                pack=1,
            ).to(value.dtype, bitcast=True)
        elif value.dtype.primitive_bitwidth == 32:
            value = tl.inline_asm_elementwise(
                "mov.b32 $0, $1;",
                "=r,r",
                [value.to(tl.int32, bitcast=True)],
                dtype=tl.int32,
                is_pure=False,
                pack=1,
            ).to(value.dtype, bitcast=True)
    return value


@triton.jit
def _shared_capture_plain(value):  # noqa: ANN001, ANN202
    """Plain identity where nothing warp-specializes: the impure asm above
    only exists to survive the warp-partitioning pass, which never runs on
    this target."""
    return value


_shared_capture = _shared_capture_plain if _IS_HIP else _shared_capture_cuda


# Inlined: Triton 3.8 rejects non-inlined calls inside warp-specialized loops.
# No reductions: their full-CTA barriers deadlock on parked WS worker warps.
@triton.jit
def _scatter_cover(  # noqa: ANN202
    state,  # noqa: ANN001
    ptrs,  # noqa: ANN001
    source,  # noqa: ANN001
    epoch,  # noqa: ANN001
    records,  # noqa: ANN001
    done,  # noqa: ANN001
    cover,  # noqa: ANN001
    votes,  # noqa: ANN001
    tasks,  # noqa: ANN001
    lanes,  # noqa: ANN001
    keys,  # noqa: ANN001
    world_size: tl.constexpr,
    threads: tl.constexpr,
):
    """Mark the keys ``source``'s scatter tasks wrote this launch in the local
    cover table. 1 on every thread once each task recorded its rows or was
    skipped, so an unmarked key is one no task wrote. The layout arguments may
    be runtime values: a reader loops over its sources with one copy of this."""
    parity = tl.cast(epoch & 1, tl.int64)
    tag = tl.cast(epoch, tl.uint32)
    remote = tl.load(ptrs.to(tl.pointer_type(tl.uint64)) + source)
    remote = remote.to(tl.pointer_type(tl.uint64)) + records + parity * tasks * lanes
    marks = state + done + parity * world_size * tasks + source * tasks
    # Lanes that see a missing task bump this CTA's vote word past ``seen``.
    vote = state + votes + tl.program_id(0)
    seen = tl.load(vote, volatile=True)
    _sync_threads(threads)
    block: tl.constexpr = 8 * threads
    for start in range(0, tasks * lanes, block):
        index = start + tl.arange(0, block)
        valid = index < tasks * lanes
        if _IS_HIP_C:
            # The done marks and records are written by peer GPUs; a volatile
            # load is not guaranteed current across GPUs, so read with a
            # zero-add sys-scope acquire atomic (tl.where keeps tl.load's
            # masked-read-as-zero: an atomic's masked lanes are undefined).
            mark = tl.where(
                valid,
                tl.atomic_add(
                    marks + index // lanes, 0, mask=valid, sem="acquire", scope="sys"
                ),
                0,
            )
            record = tl.where(
                valid,
                tl.atomic_add(
                    remote + index, 0, mask=valid, sem="acquire", scope="sys"
                ),
                0,
            )
        else:
            mark = tl.load(marks + index // lanes, mask=valid, other=0, volatile=True)
            record = tl.load(remote + index, mask=valid, other=0, volatile=True)
        live = tl.cast(mark >> 32, tl.uint32) == tag
        skipped = (mark & 0xFFFFFFFF) == 0xFFFFFFFF
        written = tl.cast(record >> 32, tl.uint32) == tag
        tl.store(vote + index * 0, seen + 1, mask=valid & ~(live & (skipped | written)))
        key = tl.cast((record >> 1) & 0x7FFFFFFF, tl.int64)
        tl.store(
            state + cover + source * keys + key,
            epoch,
            mask=valid & written & ((record & 1) != 0) & (key < keys),
        )
    # Also orders the cover stores before every thread's reads.
    _sync_threads(threads)
    return (tl.load(vote, volatile=True) == seen).to(tl.int32)


@triton.jit
def _sys_xchg(ptr, value, mask, has_mask: tl.constexpr):  # noqa: ANN001, ANN202
    """Elementwise release-sys store of ``value`` to ``ptr`` with the operand
    broadcasting the PTX inline-asm push it replaces: ``tl.atomic_xchg``
    demands one shape for pointer, value and mask, while the asm broadcast
    them.  The broadcast center is ``mask`` against ``value``; the pointer
    must broadcast onto it (true of every push: addresses collapse axes,
    while a predicate spans its store's tile).  Returns the old word, which
    callers discard like the asm's ``mov.u32 $0, 0``."""
    if has_mask:
        value = tl.where(mask, value, value)  # broadcast value over the mask
    # (tl.broadcast is what the asm broadcast: value onto ptr, one shape
    # for the atomic; callers pass word-typed values, tl.cast(0, ...) at
    # the re-arms, since tl.broadcast takes tensors, not Python ints)
    ptr, value = tl.broadcast(ptr, value)
    if has_mask:
        return tl.atomic_xchg(
            ptr,
            value,
            mask=tl.broadcast_to(mask, value.shape),
            sem="release",
            scope="sys",
        )
    return tl.atomic_xchg(ptr, value, sem="release", scope="sys")


@triton.jit
def _sys_poll(ptr, mask, other, has_mask: tl.constexpr):  # noqa: ANN001, ANN202
    """Zero-add acquire-sys atomic read with ``tl.load``'s ``other`` (masked
    lanes of ``tl.atomic_add`` are undefined where a masked volatile load
    returned ``other``) and the same operand broadcasting; returns the word.
    The broadcast center is ``mask``/``other`` (true of every poll: a scalar
    mailbox base read through a full-tile mask)."""
    if has_mask:
        offsets = tl.where(mask, other * 0, 0)  # broadcast zero, mask's shape
        ptr = ptr + offsets.to(tl.int32)
        return tl.where(
            mask,
            tl.atomic_add(ptr, 0, mask=mask, sem="acquire", scope="sys"),
            other,
        )
    return tl.atomic_add(ptr, 0, sem="acquire", scope="sys")


@triton.jit
def _wait_at_least_ptx(counter, target):  # noqa: ANN001, ANN202
    """Spin in every thread with system-scope acquire loads until counter >= target."""
    value = tl.inline_asm_elementwise(
        "ld.acquire.sys.global.u64 $0, [$1];",
        "=l,l",
        [counter],
        dtype=tl.uint64,
        is_pure=False,
        pack=1,
    )
    while value < target:
        value = tl.inline_asm_elementwise(
            "ld.acquire.sys.global.u64 $0, [$1];",
            "=l,l",
            [counter],
            dtype=tl.uint64,
            is_pure=False,
            pack=1,
        )


@triton.jit
def _wait_at_least_sys_atomic(counter, target):  # noqa: ANN001, ANN202
    """Spin in every thread until counter >= target with system-scope
    acquire reads.  AMD has no PTX acquire load: a zero-add acquire atomic
    is the portable read, and the scope must be ``sys`` because the store
    this waits for comes from a peer GPU (a plain or volatile load is not
    guaranteed current across GPUs and hangs the protocols built on it)."""
    value = tl.atomic_add(counter, 0, sem="acquire", scope="sys")
    while value < target:
        value = tl.atomic_add(counter, 0, sem="acquire", scope="sys")


_wait_at_least = _wait_at_least_sys_atomic if _IS_HIP else _wait_at_least_ptx


@triton.jit
def _get_tid():  # noqa: ANN202
    return tl.inline_asm_elementwise(
        """
        mov.u32 $0, %tid.x;
        mov.u32 $1, %tid.y;
        mov.u32 $2, %tid.z;
        """,
        "=r,=r,=r",
        [],
        dtype=(tl.uint32, tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def _get_ntid():  # noqa: ANN202
    return tl.inline_asm_elementwise(
        """
        mov.u32 $0, %ntid.x;
        mov.u32 $1, %ntid.y;
        mov.u32 $2, %ntid.z;
        """,
        "=r,=r,=r",
        [],
        dtype=(tl.uint32, tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def _get_flat_tid():  # noqa: ANN202
    tid_x, tid_y, tid_z = _get_tid()
    ntid_x, ntid_y, _ = _get_ntid()
    return tid_z * ntid_y * ntid_x + tid_y * ntid_x + tid_x


@triton.jit
def _get_flat_bid():  # noqa: ANN202
    return (
        tl.program_id(2) * tl.num_programs(1) * tl.num_programs(0)
        + tl.program_id(1) * tl.num_programs(0)
        + tl.program_id(0)
    )


@triton.jit
def _send_signal(addrs, sem: tl.constexpr) -> None:  # noqa: ANN001
    tl.inline_asm_elementwise(
        f"""
        {{
            .reg .u32   %tmp32_<1>;
            .reg .pred  %p<1>;

            send_signal:
                atom.global.{sem}.sys.cas.b32 %tmp32_0, [$1], 0, 1;
                setp.eq.u32 %p0, %tmp32_0, 0;
                @!%p0 bra send_signal;
        }}
        """,
        "=r, l",
        [addrs],
        dtype=addrs.dtype,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _wait_signal(addrs, sem: tl.constexpr) -> None:  # noqa: ANN001
    tl.inline_asm_elementwise(
        f"""
        {{
            .reg .u32   %tmp32_<1>;
            .reg .pred  %p<1>;

            wait_signal:
                atom.global.sys.{sem}.cas.b32 %tmp32_0, [$1], 1, 0;
                setp.eq.u32 %p0, %tmp32_0, 1;
                @!%p0 bra wait_signal;
        }}
        """,
        "=r, l",
        [addrs],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _symm_mem_sync_cuda(
    signal_pad_ptrs,  # noqa: ANN001
    block_id,  # noqa: ANN001
    rank: tl.constexpr,
    world_size: tl.constexpr,
    hasPreviousMemAccess: tl.constexpr = False,  # pyrefly: ignore[bad-function-definition]
    hasSubsequentMemAccess: tl.constexpr = False,  # pyrefly: ignore[bad-function-definition]
) -> None:
    """
    Synchronizes blocks with matching block_id across participating devices.

    Note: the function itself is not a system level barrier/fence. It is a
    building block for expressing different synchronization patterns.

    Pattern 0: Ensures that all writes to symm_mem buffers from previous
    kernels across all devices are visible to the current kernel:

        symm_mem_sync(..., hasPreviousMemAccess=False, hasSubsequentMemAccess=True)

    Pattern 1: Ensures that all writes to symm_mem buffers from the current
    block are visible to all remote blocks with matching blockIdx:

        symm_mem_sync(..., hasPreviousMemAccess=True, hasSubsequentMemAccess=True)

    Pattern 2: Ensures that symm_mem buffers read by the current kernel are safe
    for writing by subsequent kernels across all devices.

        symm_mem_sync(..., hasPreviousMemAccess=True, hasSubsequentMemAccess=False)

    CUDA graph friendliness:

        This barrier operates through atomic operations on a zero-filled signal
        pad, which resets to a zero-filled state after each successful
        synchronization. This design eliminates the need for incrementing a
        flag from host.
    """
    if block_id is None:
        block_id = _get_flat_bid()
    flat_tid = _get_flat_tid()

    remote_ranks = tl.arange(0, world_size)
    signal_pad_ptrs = signal_pad_ptrs.to(tl.pointer_type(tl.uint64))
    remote_signal_pad_addrs = tl.load(signal_pad_ptrs + remote_ranks).to(
        tl.pointer_type(tl.uint32)
    )
    send_addrs = remote_signal_pad_addrs + block_id * world_size + rank

    local_signal_pad_addr = tl.load(signal_pad_ptrs + rank).to(
        tl.pointer_type(tl.uint32)
    )
    wait_addrs = local_signal_pad_addr + block_id * world_size + remote_ranks

    if hasPreviousMemAccess:
        tl.debug_barrier()

    if flat_tid < world_size:
        _send_signal(send_addrs, "release" if hasPreviousMemAccess else "relaxed")  # pyrefly: ignore [bad-argument-type]
        _wait_signal(wait_addrs, "acquire" if hasSubsequentMemAccess else "relaxed")  # pyrefly: ignore [bad-argument-type]

    if hasSubsequentMemAccess:
        tl.debug_barrier()


@triton.jit
def _symm_mem_sync_rocm(
    signal_pad_ptrs,  # noqa: ANN001
    block_id,  # noqa: ANN001
    rank: tl.constexpr,
    world_size: tl.constexpr,
    hasPreviousMemAccess: tl.constexpr = False,  # pyrefly: ignore[bad-function-definition]
    hasSubsequentMemAccess: tl.constexpr = False,  # pyrefly: ignore[bad-function-definition]
) -> None:
    """
    ROCm fallback for symmetric-memory barrier synchronization.

    This avoids CUDA inline PTX asm and relies on Triton atomics.
    """
    if block_id is None:
        block_id = _get_flat_bid()
    signal_pad_ptrs = signal_pad_ptrs.to(tl.pointer_type(tl.uint64))
    local_signal_pad_addr = tl.load(signal_pad_ptrs + rank).to(
        tl.pointer_type(tl.uint32)
    )

    if hasPreviousMemAccess:
        tl.debug_barrier()

    for remote_rank in tl.static_range(0, world_size):
        remote_signal_pad_addr = tl.load(signal_pad_ptrs + remote_rank).to(
            tl.pointer_type(tl.uint32)
        )
        send_addr = remote_signal_pad_addr + block_id * world_size + rank
        if hasPreviousMemAccess:
            while tl.atomic_cas(send_addr, 0, 1, sem="release", scope="sys") != 0:
                pass
        else:
            while tl.atomic_cas(send_addr, 0, 1, sem="relaxed", scope="sys") != 0:
                pass
    for remote_rank in tl.static_range(0, world_size):
        wait_addr = local_signal_pad_addr + block_id * world_size + remote_rank
        if hasSubsequentMemAccess:
            while tl.atomic_cas(wait_addr, 1, 0, sem="acquire", scope="sys") != 1:
                pass
        else:
            while tl.atomic_cas(wait_addr, 1, 0, sem="relaxed", scope="sys") != 1:
                pass

    if hasSubsequentMemAccess:
        tl.debug_barrier()


SYMM_MEM_SYNC_IMPL = (
    "rocm_atomic" if torch.version.hip is not None else "cuda_inline_asm"
)
symm_mem_sync = (
    _symm_mem_sync_rocm if torch.version.hip is not None else _symm_mem_sync_cuda
)
