"""Host-side helpers of the FlexAttention envelope's CuTe flash plan.

``flex_item_table`` builds the work-item order of the persistent list walk:
the pair items sorted longest-first by the size of their KV tile union, so
the static strided scheduler hands the longest walks to the CTAs dispatched
first and the short ones fill the tail (report 02 §6.9; the per-item trip
count of a BlockMask varies with the mask, and a plain strided order over
``(bh, pair)`` was measured 6-8% behind the non-persistent grid at 15-40%
density).

``flex_item_words`` packs every pair item's BlockMask rows into tile
bitmask words (``cute_flash_flex_item_words``) so the device roles load a
few words per item instead of rebuilding the masks from the index lists.

``flex_split_workspace`` allocates the split-KV walk's partial-output
workspace and arrival counters (``cute_flash_kv_split``).
"""

from __future__ import annotations

import functools
import struct
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import cast
import weakref

import torch
from torch.utils.weak import WeakIdKeyDictionary

from ..triton.launcher import stream_queue
from .stream_capture import stream_capturing

if TYPE_CHECKING:
    from collections.abc import Callable

# Cached per ``kv_num_blocks`` tensor behind the four tables' storage pointers
# and version counters, for the very tensors it was built from
# (``_same_tables``), one set of tables per CUDA stream; rebuilt (never
# cached) while the current stream is capturing a CUDA graph so a replay
# recomputes it from the tables it reads, exactly like
# ``document_tile_bounds`` / ``row_bound_work_table``. Inference tensors carry
# no version counter and are never cached.
#
# Per stream: the tables are built by device operations on the current stream
# of the mask tensors' device, and the launch that asked for them runs on that
# stream, after them.  A launch on another stream is not ordered after them,
# so it gets tables of its own, built on its stream, as it gets a workspace of
# its own (``flex_split_workspace``); the host read of the flag bits is on
# the stream that wrote them for the same reason.  A stream is its queue here
# and in the workspace keys (the launcher's ``stream_queue``): CUDA's
# per-thread default stream is one handle for a queue of its own in every host
# thread, and each thread on it gets tables and workspaces of its own.
_FLEX_ITEM_TABLE_CACHE: WeakIdKeyDictionary = WeakIdKeyDictionary()
# The last lookup of ``_flex_item_tables``: the launch's three host calls (the
# item order, the words, the flags) ask for the same tables with the same
# geometry back to back, and a steady workload asks again on the next call.
# Weak references to the four tables (an identity test, never a dead id
# reuse), their version counters, the geometry and the stream decide; a miss
# falls back to the keyed cache below.  Tables that are rebuilt on every call
# (inference tensors, graph capture) are not recorded here, and a capture is
# not served what was.
_FLEX_LAST_LOOKUP: list[
    tuple[
        tuple[weakref.ref, ...],
        tuple[int, ...],
        tuple[object, ...],
        object,
        object,
    ]
    | None
] = [None]


def _table_refs(tables: tuple[torch.Tensor, ...]) -> tuple[weakref.ref, ...]:
    """Weak references to the three mask tables beside the key tensor of a
    keyed table cache's entry (``_same_tables``)."""
    _part_cnt, part_idx, full_cnt, full_idx = tables
    return (weakref.ref(part_idx), weakref.ref(full_cnt), weakref.ref(full_idx))


def _same_tables(
    refs: tuple[weakref.ref, ...], tables: tuple[torch.Tensor, ...]
) -> bool:
    """Whether ``tables`` are the very tensors that an entry of a keyed table
    cache was built from (``refs``, of the three beside its key tensor).

    The entry's key knows those three by address and version counter, which
    do not say what a tensor holds.  A tensor that is gone, or that ``set_``
    has moved to another storage, leaves its address to the allocator, and
    the tensor that gets it starts at version zero as well.  A view of
    another layout has the table's address, shape and counter and other
    elements.  A second storage over the same memory (``torch.from_numpy``
    twice) counts its own versions.  The entry would be served for tables
    of other contents.  So any other tensor than the one that the entry was
    built from, a view or a ``detach()`` of it included, gets tables of its
    own, as it does from the last lookup: built on the calling stream, and
    kept for it.  (A write that reaches a table's memory past its version
    counter, through another storage or outside Torch, is not seen, as by
    any cache behind the counters.)"""
    part_idx, full_cnt, full_idx = refs
    return (
        part_idx() is tables[1] and full_cnt() is tables[2] and full_idx() is tables[3]
    )


# Split-KV workspaces per (device, stream, items, splits, head dim): the
# partial buffers are never cleared (every split writes its rows before any
# merge reads them), the arrival counters reset themselves (the last arriver
# zeroes its counter) and the tail split's other banks keep what a launch
# wrote (generations that only count up, ranks that carry their generation),
# so one allocation serves every launch on a stream.
_FLEX_SPLIT_WORKSPACE_CACHE: dict[tuple[object, ...], torch.Tensor] = {}

# The 2-CTA flex backward's walk scratch per (device, stream, CTAs, stride):
# every CTA writes its own merged walk before it reads it back, so the buffer
# is never cleared and one allocation serves every launch on a stream.
_FLEX_BWD_WALK_SCRATCH_CACHE: dict[tuple[object, ...], torch.Tensor] = {}


def flex_bwd_walk_scratch(
    like: torch.Tensor, *, ctas: int, stride: int
) -> torch.Tensor:
    """Scratch of the 2-CTA flex backward's merged pair walk
    (``cute_flash_bwd_flex_2cta``): ``ctas`` regions of ``stride`` int32 step
    entries on ``like``'s device, one per CTA of the launch (the CTA's
    linear block index picks its region). The prologue writes the CTA's
    whole walk there and every chunk of the step table is a copy of a window
    of it, so a long walk never rebuilds its membership bitmaps.

    Never cleared: a region is read only by the CTA that wrote it, after
    the CTA-wide barrier that follows the writes. Re-entrancy as for
    :func:`flex_split_workspace`: cached per device and CUDA stream, so
    ordered launches on one stream share it and other streams get their
    own; allocated afresh (uncached) under CUDA-graph capture.
    """

    def build() -> torch.Tensor:
        return torch.empty(ctas * stride, dtype=torch.int32, device=like.device)

    if like.is_cuda:
        # The stream of the key is the one that is asked: the current stream
        # of ``like``'s device, which need not be the thread's current device.
        index = like.device.index
        stream = torch._C._cuda_getCurrentRawStream(index)
        if stream:
            if stream_capturing(index, stream):
                return build()
            stream = stream_queue(stream)
    else:
        stream = None
    key = (like.device, stream, ctas, stride)
    cached = _FLEX_BWD_WALK_SCRATCH_CACHE.get(key)
    if cached is None:
        cached = build()
        _FLEX_BWD_WALK_SCRATCH_CACHE[key] = cached
    return cached


def flex_tail_base(
    total_tiles: int, num_sm: int, tail_split: int, tail_items_ws: int
) -> int:
    """The first tail unit of the tail split (``cute_flash_flex_tail_split``)
    for a grid of ``total_tiles`` one-item units on a device of ``num_sm``
    SMs: the full waves' ``waves * num_sm`` units run unsplit, the last
    partial wave's items as ``tail_split`` units each, when there is at
    least one full wave, the tail is not empty, the workspace holds the tail
    (``tail_items_ws`` items) and the split tail fits one wave of SMs.
    Otherwise ``total_tiles``: no unit is split.  Launch-time arithmetic
    (the launcher passes the result as a runtime argument), so the same
    compiled kernel follows the device it runs on."""
    if num_sm <= 0 or tail_split <= 1:
        return total_tiles
    waves_full, tail_items = divmod(total_tiles, num_sm)
    if (
        waves_full >= 1
        and 0 < tail_items <= tail_items_ws
        and tail_items * tail_split <= num_sm
    ):
        return waves_full * num_sm
    return total_tiles


def flex_split_workspace_elems(
    items: int, splits: int, head_dim_v: int, banks: int = 1
) -> tuple[int, int, int]:
    """Element counts of the three regions of the split-KV workspace: the
    fp32 partial output tiles, the fp32 row-statistics tiles and the int32
    arrival counters (in that order, all 4-byte elements); ``banks`` counter
    banks (the tail split keeps its generation words in a second one)."""
    return (
        items * splits * 2 * 128 * head_dim_v,
        items * splits * 2 * 128 * 2,
        items * 2 * 4 * banks,
    )


def flex_split_workspace(
    like: torch.Tensor, *, items: int, splits: int, head_dim_v: int, banks: int = 1
) -> torch.Tensor:
    """Workspace of the split-KV list walk (``cute_flash_kv_split``).

    One flat fp32 buffer on ``like``'s device: ``items * splits * 2``
    unnormalized (128, head_dim_v) output tiles, then as many (128, 2)
    row-statistics tiles (row max, row sum), then ``items * 2 * 4`` arrival
    counters (per item, 128-row stage and 32-row warp group; int32 bits in
    fp32 slots, the device recasts them), zero between launches, and the
    tail split's ``banks - 1`` further banks of that size (its generation
    words and arrival ranks, which are not). One tensor, so a launch pays
    one host lookup and one kernel argument.

    Re-entrancy: the buffer is cached per device and CUDA stream, so
    launches on one stream (ordered) share it and launches on different
    streams get their own; two concurrent launches of the kernel on the
    SAME stream are impossible, and a launch on another stream never sees
    another stream's buffer. (A stream is its queue, ``stream_queue``: on
    CUDA's per-thread default stream every host thread has its own.) Under
    CUDA-graph capture the buffer is
    allocated inside the capture (the graph's private pool; the counters'
    zeroing becomes a memset node) and is not cached. The partial region
    holds no state across launches (uninitialized memory is only ever read
    after the writing split's release), the counters do (each returns to
    zero before its launch ends; the tail split's generation words, a
    second bank, only ever count up and are compared for a change, and its
    arrival ranks, the banks after that, are never reset: a rank carries
    the generation of the launch that wrote it and is read under that one).
    """
    partial_elems, stat_elems, counter_elems = flex_split_workspace_elems(
        items, splits, head_dim_v, banks
    )

    def build() -> torch.Tensor:
        workspace = torch.empty(
            partial_elems + stat_elems + counter_elems,
            dtype=torch.float32,
            device=like.device,
        )
        # Only the counters need a value (an fp32 zero is an int32 zero).
        workspace[partial_elems + stat_elems :].zero_()
        return workspace

    if like.is_cuda:
        # The raw stream handle: the Stream object constructor costs 2.5 us
        # per launch; this is the accessor inductor's wrappers use.  The
        # stream of the key is the one that is asked: the current stream of
        # ``like``'s device, which need not be the thread's current device.
        index = like.device.index
        stream = torch._C._cuda_getCurrentRawStream(index)
        if stream:
            if stream_capturing(index, stream):
                return build()
            stream = stream_queue(stream)
    else:
        stream = None
    key = (like.device, stream, items, splits, head_dim_v, banks)
    cached = _FLEX_SPLIT_WORKSPACE_CACHE.get(key)
    if cached is None:
        cached = build()
        _FLEX_SPLIT_WORKSPACE_CACHE[key] = cached
    return cached


def flex_mask_words(num_kv: int) -> int:
    """32-bit words of a KV tile bitmask over ``num_kv`` tiles."""
    return -(-num_kv // 32)


# Per-item header of the words table when the device walks the words with a
# cursor (two words or more): ``[union popcount, highest non-empty union
# word, lowest non-empty union word, stage presence flags]``. A one-word
# mask keeps the header-less rows (the words are registers there).
FLEX_WORDS_HEADER = 4

# The host flags of the list walk's tables (``flex_item_flags``), a runtime
# kernel scalar: bit 0, every list is full (no partial tile, every KV tile in
# every row's full list: torch's noop / full BlockMask); bit 1, the item
# order is the identity.
FLEX_FLAG_ALL_FULL = 1
FLEX_FLAG_IDENTITY_ORDER = 2


def flex_words_header(num_kv: int) -> int:
    """Length of the per-item header of ``flex_item_words`` rows (0 or
    ``FLEX_WORDS_HEADER``); the device body applies the same rule."""
    return FLEX_WORDS_HEADER if flex_mask_words(num_kv) >= 2 else 0


# Transient budget of the row-chunked table builds (the int64 scatter
# targets of ``_dense_tiles``): a long sequence with many heads would
# otherwise materialise gigabytes at once.
_FLEX_BUILD_CHUNK_BYTES = 64 << 20


def _dense_tiles(count: torch.Tensor, index: torch.Tensor, num_kv: int) -> torch.Tensor:
    """``(Bm, Hm, R, num_kv)`` int8 membership of one BlockMask list."""
    length = index.shape[-1]
    flat_index = index.reshape(-1, length)
    flat_count = count.reshape(-1)
    dense = torch.zeros(
        (flat_index.shape[0], num_kv + 1), dtype=torch.int8, device=index.device
    )
    rows_per_chunk = max(1, _FLEX_BUILD_CHUNK_BYTES // (8 * max(length, 1)))
    for start in range(0, flat_index.shape[0], rows_per_chunk):
        stop = min(start + rows_per_chunk, flat_index.shape[0])
        chunk = flat_index[start:stop]
        valid = (
            torch.arange(length, device=index.device, dtype=torch.int64)
            < flat_count[start:stop].to(torch.int64)[:, None]
        )
        # Out-of-range entries past the count (and any stray id) land in a
        # scratch column that is dropped.
        target = torch.where(valid, chunk.to(torch.int64).clamp_(0, num_kv), num_kv)
        dense[start:stop].scatter_(-1, target, 1)
    return dense[:, :num_kv].reshape(*index.shape[:-1], num_kv)


def _pack_tile_words(dense: torch.Tensor, num_kv: int) -> torch.Tensor:
    """``(..., words)`` int32 bitmask words of a ``(..., num_kv)`` 0/1
    membership: tile ``t`` is bit ``t & 31`` of word ``t >> 5`` (the device
    walk's ``_flash_flex_mask_build`` layout). Packed a byte at a time (one
    transient byte per tile) and viewed as little-endian int32 words."""
    words = flex_mask_words(num_kv)
    padded = torch.nn.functional.pad(dense.to(torch.uint8), (0, words * 32 - num_kv))
    # The bit weights are built on the device (``arange`` is a kernel): a
    # host-side constant would be a pageable copy with a stream sync, which
    # is not permitted while a CUDA graph is being captured (the tables are
    # rebuilt on every call under capture).
    shifts = torch.arange(8, device=dense.device, dtype=torch.uint8)
    bits = torch.ones((), device=dense.device, dtype=torch.uint8) << shifts
    packed = (padded.reshape(*dense.shape[:-1], words * 4, 8) * bits).sum(
        dim=-1, dtype=torch.uint8
    )
    return packed.contiguous().view(torch.int32)


def _words_header(
    words: torch.Tensor, count: torch.Tensor, stage_lists: int
) -> torch.Tensor:
    """``(..., FLEX_WORDS_HEADER)`` int32 header of ``(..., lists, W)`` words:
    the union popcount (``count``), the highest and lowest non-empty union
    word (``-1`` / ``0`` for an empty item) and a bit per stage that has
    any tile (``stage_lists`` lists per stage)."""
    union = words[..., 0, :]
    for index in range(1, words.shape[-2]):
        union = union | words[..., index, :]
    nonzero = union != 0
    any_word = nonzero.any(dim=-1)
    num_words = nonzero.shape[-1]
    lowest = nonzero.to(torch.int32).argmax(dim=-1).to(torch.int32)
    highest = (
        num_words - 1 - nonzero.flip(-1).to(torch.int32).argmax(dim=-1).to(torch.int32)
    )
    stages = words.shape[-2] // stage_lists
    flags = torch.zeros(count.shape, dtype=torch.int32, device=count.device)
    for stage in range(stages):
        lists = words[..., stage * stage_lists : (stage + 1) * stage_lists, :]
        present = (lists != 0).any(dim=-1).any(dim=-1)
        flags = flags | (present.to(torch.int32) << stage)
    return torch.stack(
        [
            count.to(torch.int32),
            torch.where(any_word, highest, torch.full_like(highest, -1)),
            torch.where(any_word, lowest, torch.zeros_like(lowest)),
            flags,
        ],
        dim=-1,
    ).to(torch.int32)


def _build_flex_item_tables(
    part_cnt: torch.Tensor,
    part_idx: torch.Tensor,
    full_cnt: torch.Tensor,
    full_idx: torch.Tensor,
    *,
    q_block: int,
    batch: int,
    heads: int,
    num_pairs: int,
    num_kv: int,
    group: int = 0,
    flag_bits: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """The item order, the per-item bitmask words and the flag bits (see
    ``flex_item_table``, ``flex_item_words`` and ``flex_item_flags``), built
    together from one pass over the tables.
    ``group`` > 0 orders the items longest-first within groups of that many
    consecutive batch-heads (the launch group whose K/V stay in L2), the
    groups in order; 0 is one group over every batch-head.  ``flag_bits``
    adds the two-element device tensor the host flags are read from (no
    sync here: ``flex_item_flags`` reads it back lazily); False leaves it
    None (the table path).  Every op below allows a CUDA-graph capture."""
    # Every op below has a static shape (no ``nonzero`` / ``.item()``), so
    # the build is legal inside a CUDA-graph capture.
    assert q_block in (128, 256)
    table_batch, table_heads, rows = part_cnt.shape
    assert batch % table_batch == 0 and heads % table_heads == 0
    part = _dense_tiles(part_cnt, part_idx, num_kv)
    full = _dense_tiles(full_cnt, full_idx, num_kv)
    if q_block == 256:
        assert rows >= num_pairs
        part = part[:, :, :num_pairs]
        full = full[:, :, :num_pairs]
        # The rows the walk reads (the flags are theirs).
        real_part, real_full = part, full
        pair_union = torch.maximum(part, full)
        # One row per pair: [partial words, full words].
        per_pair = torch.stack([part, full], dim=3)
    else:
        # Rows ``2p`` and ``2p + 1`` form pair ``p``; a ragged query length
        # leaves the last pair with a single row (its second stage: no tiles).
        assert num_pairs * 2 >= rows >= num_pairs * 2 - 1
        real_part, real_full = part, full
        if rows < num_pairs * 2:
            pad = (0, 0, 0, num_pairs * 2 - rows)
            part = torch.nn.functional.pad(part, pad)
            full = torch.nn.functional.pad(full, pad)
        part = part.reshape(table_batch, table_heads, num_pairs, 2, num_kv)
        full = full.reshape(table_batch, table_heads, num_pairs, 2, num_kv)
        pair_union = torch.maximum(part, full).amax(dim=3)
        # Per pair: [stage-0 partial, stage-0 full, stage-1 partial, stage-1 full].
        per_pair = torch.stack(
            [part[:, :, :, 0], full[:, :, :, 0], part[:, :, :, 1], full[:, :, :, 1]],
            dim=3,
        )
    count = pair_union.to(torch.int32).sum(dim=-1)
    words = _pack_tile_words(per_pair, num_kv)  # (Bm, Hm, pairs, lists, W)
    lists = words.shape[-2]
    rows = words.reshape(*words.shape[:-2], lists * words.shape[-1])
    if flex_words_header(num_kv):
        # The cursor walk's per-item header ahead of the words (two lists,
        # partial and full, per stage).
        header = _words_header(words, count, 2)
        rows = torch.cat([header, rows], dim=-1)
    # Broadcast tables (``Bm`` / ``Hm`` of 1, or any divisor) index with
    # ``b % Bm`` / ``h % Hm`` like the device body.
    b_index = torch.arange(batch, device=count.device) % table_batch
    h_index = torch.arange(heads, device=count.device) % table_heads
    count = count[b_index][:, h_index].reshape(-1)
    # Flat: the device indexes it linearly (``item * stride + word``); a 2-D
    # CuTe tensor would resolve a linear index through its column-major
    # layout instead.
    words = rows[b_index][:, h_index].reshape(-1)
    # Longest-first, stable: equal counts keep the ``(bh, pair)`` order.
    order = torch.sort(count, descending=True, stable=True).indices
    if group > 0:
        # Then by launch group of ``group`` batch-heads (stable: the
        # longest-first order holds within each group).
        groups = torch.div(order, num_pairs * group, rounding_mode="floor")
        order = order[torch.sort(groups, stable=True).indices]
    order = order.to(torch.int32)
    bits = _flex_flag_bits(real_part, real_full, order) if flag_bits else None
    return order, words.contiguous(), bits


def _flex_flag_bits(
    part: torch.Tensor, full: torch.Tensor, order: torch.Tensor
) -> torch.Tensor:
    """The two device booleans behind the host flags: no row has a partial
    tile and every row's full list holds every KV tile (``part`` / ``full``
    the dense membership of the rows the walk reads), and ``order`` is the
    identity.  Built with the tables (two tiny reductions, no sync)."""
    all_full = torch.logical_and(torch.all(part == 0), torch.all(full != 0))
    identity = torch.all(
        order == torch.arange(order.numel(), device=order.device, dtype=order.dtype)
    )
    return torch.stack([all_full, identity])


def _flex_flags_from_bits(bits: torch.Tensor) -> int:
    """``FLEX_FLAG_ALL_FULL`` / ``FLEX_FLAG_IDENTITY_ORDER`` from the flag
    bits: the one device-to-host read of the host flags."""
    all_full, identity = bits.tolist()
    return (FLEX_FLAG_ALL_FULL if all_full else 0) | (
        FLEX_FLAG_IDENTITY_ORDER if identity else 0
    )


class _FlexItemTables:
    """One cache entry of the list walk's host tables: the item order, the
    words and the flag bits, whose host read (``flags``) happens at most
    once, when ``flex_item_flags`` first asks for it (the ws body, the
    cooperative pair and the cursor walk bind no flags and never sync)."""

    __slots__ = ("flag_bits", "flags", "order", "words")

    def __init__(
        self, order: torch.Tensor, words: torch.Tensor, flag_bits: torch.Tensor | None
    ) -> None:
        self.order = order
        self.words = words
        self.flag_bits = flag_bits
        self.flags: int | None = None


def _flex_tables_uncached(tables: tuple[torch.Tensor, ...]) -> bool:
    """Whether the tables are rebuilt on every call: inference tensors
    (no version counter) and a CUDA-graph capture on the current stream of
    the tables' device (the replay must recompute them from the tables it
    reads)."""
    return any(table.is_inference() for table in tables) or (
        tables[0].is_cuda and stream_capturing(tables[0].device.index)
    )


def _flex_table_versions(
    tables: tuple[torch.Tensor, ...],
) -> tuple[int, ...] | None:
    """The tables' version counters, None for inference tensors (which
    track none and are rebuilt on every call)."""
    try:
        return tuple(table._version for table in tables)
    except RuntimeError:
        return None


def _flex_last_lookup(
    tables: tuple[torch.Tensor, ...], geometry: tuple[object, ...]
) -> tuple[tuple[int, ...], _FlexItemTables] | None:
    """The last lookup's entry when it is these very tables (identity),
    unchanged (versions), this geometry and the stream that built the entry,
    outside a graph capture; the launch's three host calls (order, words,
    flags) take it back to back."""
    last = _FLEX_LAST_LOOKUP[0]
    if last is None or last[2] != geometry:
        return None
    refs = last[0]
    if (
        refs[0]() is not tables[0]
        or refs[1]() is not tables[1]
        or refs[2]() is not tables[2]
        or refs[3]() is not tables[3]
    ):
        return None
    versions = _flex_table_versions(tables)
    if versions is None or versions != last[1]:
        return None
    if tables[0].is_cuda:
        index = tables[0].device.index
        stream = torch._C._cuda_getCurrentRawStream(index)
        if stream:
            if stream_capturing(index, stream):
                return None
            stream = stream_queue(stream)
        if stream != last[4]:
            return None
    return versions, cast("_FlexItemTables", last[3])


def _flex_item_tables(
    part_cnt: torch.Tensor,
    part_idx: torch.Tensor,
    full_cnt: torch.Tensor,
    full_idx: torch.Tensor,
    *,
    q_block: int,
    batch: int,
    heads: int,
    num_pairs: int,
    num_kv: int,
    group: int = 0,
) -> _FlexItemTables:
    """``_build_flex_item_tables`` cached per ``part_cnt`` tensor and CUDA
    stream behind the four tables' pointers and version counters (rebuilt on
    every call under CUDA-graph capture and for inference tensors, without
    the flag bits)."""
    tables = (part_cnt, part_idx, full_cnt, full_idx)
    # The last lookup, before anything else: four identity tests, four version
    # reads and the geometry (a graph capture is checked first: its replay
    # must rebuild from the tables it reads, never serve a cached entry).
    geometry = (q_block, batch, heads, num_pairs, num_kv, group)
    hit = _flex_last_lookup(tables, geometry)
    if hit is not None:
        return hit[1]
    versions = _flex_table_versions(tables)
    if versions is None:
        # Inference tensors track no version counter: rebuilt on every call,
        # without the flag bits, as ``_flex_tables_uncached`` says.
        return _FlexItemTables(
            *_build_flex_item_tables(
                *tables,
                q_block=q_block,
                batch=batch,
                heads=heads,
                num_pairs=num_pairs,
                num_kv=num_kv,
                group=group,
            )
        )
    kwargs = {
        "q_block": q_block,
        "batch": batch,
        "heads": heads,
        "num_pairs": num_pairs,
        "num_kv": num_kv,
        "group": group,
    }
    if part_cnt.is_cuda:
        # The stream of the key is the one that is asked: the current stream
        # of the tables' device, which need not be the thread's current device.
        index = part_cnt.device.index
        stream = torch._C._cuda_getCurrentRawStream(index)
        if stream:
            if stream_capturing(index, stream):
                return _FlexItemTables(*_build_flex_item_tables(*tables, **kwargs))
            stream = stream_queue(stream)
    else:
        stream = None
    key = (
        tuple(sorted(kwargs.items())),
        tuple((table.data_ptr(), table._version) for table in tables),
    )
    # One entry per stream and geometry under the tables' version (the item
    # order's launch group differs from the words table's call): a single
    # slot thrashed between the two calls of one launch and rebuilt both
    # tables every call.
    cached: (
        tuple[object, dict[object, _FlexItemTables], tuple[weakref.ref, ...]] | None
    ) = _FLEX_ITEM_TABLE_CACHE.get(part_cnt)
    if cached is None or cached[0] != key[1] or not _same_tables(cached[2], tables):
        cached = (key[1], {}, _table_refs(tables))
        _FLEX_ITEM_TABLE_CACHE[part_cnt] = cached
    built = cached[1].get((stream, key[0]))
    if built is None:
        built = _FlexItemTables(
            *_build_flex_item_tables(*tables, flag_bits=True, **kwargs)
        )
        cached[1][(stream, key[0])] = built
    _FLEX_LAST_LOOKUP[0] = (
        tuple(weakref.ref(table) for table in tables),
        versions,
        geometry,
        built,
        stream,
    )
    return built


def flex_item_words(
    part_cnt: torch.Tensor,
    part_idx: torch.Tensor,
    full_cnt: torch.Tensor,
    full_idx: torch.Tensor,
    *,
    q_block: int,
    batch: int,
    heads: int,
    num_pairs: int,
    num_kv: int,
    guard: FlexDerivedGuard | None = None,
) -> torch.Tensor:
    """Per-item KV tile bitmasks of the flex list walk
    (``cute_flash_flex_item_words``).

    A flat ``int32`` table of ``batch * heads * num_pairs`` rows of
    ``flex_words_header(num_kv) + lists * words`` entries (row ``bh *
    num_pairs + pair``; the header, present from two words on, is the
    cursor walk's ``[union popcount, highest word, lowest word, stage
    flags]``); ``words = ceil(num_kv / 32)``; the lists are
    ``[partial, full]`` of the pair's row for a 256-row BlockMask and
    ``[partial(2p), full(2p), partial(2p+1), full(2p+1)]`` for a 128-row one
    (a ragged last pair's missing row: zero words).  Tile ``t`` is bit
    ``t & 31`` of word ``t >> 5``, the layout the device walk builds from the
    index lists; every walking role reads its words instead of walking the
    lists (one load per word, no dependent chain).  Broadcast tables are
    expanded per ``(b, h)``.  Cached and rebuilt like ``flex_item_table``.

    ``guard`` (a derived walk's, ``flex_derived_tables``): the words the
    device reads are these while the guard's tensors hold what the tables
    were derived from and the all-partial words otherwise, selected on the
    device (``FlexDerivedGuard``).
    """
    geometry = {
        "q_block": q_block,
        "batch": batch,
        "heads": heads,
        "num_pairs": num_pairs,
        "num_kv": num_kv,
    }
    words = _flex_item_tables(part_cnt, part_idx, full_cnt, full_idx, **geometry).words
    if guard is None:
        return words
    return torch.where(guard.stale, guard.fallback.item_words(**geometry), words)


def flex_item_table(
    part_cnt: torch.Tensor,
    part_idx: torch.Tensor,
    full_cnt: torch.Tensor,
    full_idx: torch.Tensor,
    *,
    q_block: int,
    batch: int,
    heads: int,
    num_pairs: int,
    num_kv: int,
    group: int = 0,
) -> torch.Tensor:
    """Work-item order of the persistent flex list walk (and of the
    single-tile body's cooperative pair: ``group`` batch-heads per launch
    group, longest-first inside each).

    The tables are the BlockMask's ``(Bm, Hm, R)`` counts and ``(Bm, Hm, R,
    L)`` tile-id lists (partial and full).  The result is an ``int32``
    ``(batch * heads * num_pairs,)`` tensor of item ids ``bh * num_pairs +
    pair`` sorted by the pair's KV tile union longest-first (stable); the
    device body's strided loop reads ``item = table[tile_id]`` and decodes
    ``(bh, pair)`` from it.  The order changes nothing numerically: every item
    computes exactly the rows it owns.

    Cached per ``part_cnt`` tensor and CUDA stream behind the four tables'
    pointers and version counters; rebuilt on every call under CUDA-graph
    capture.  (A derived walk's guard, ``FlexDerivedGuard``, leaves the order
    alone: any permutation of the items is a correct order, also for the
    all-partial words a launch may read instead of these tables'.)
    """
    return _flex_item_tables(
        part_cnt,
        part_idx,
        full_cnt,
        full_idx,
        q_block=q_block,
        batch=batch,
        heads=heads,
        num_pairs=num_pairs,
        num_kv=num_kv,
        group=group,
    ).order


# The backward's derived KV-side lists, cached per ``part_cnt`` tensor and CUDA
# stream like the forward's item tables.
_FLEX_BWD_KV_TABLE_CACHE: WeakIdKeyDictionary = WeakIdKeyDictionary()


def _build_flex_bwd_kv_tables(
    part_cnt: torch.Tensor,
    part_idx: torch.Tensor,
    full_cnt: torch.Tensor,
    full_idx: torch.Tensor,
    *,
    q_blocks: int,
    kv_blocks: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The transposed lists of the backward BlockMask tables: from the Q-side
    ``(Bm, Hm, >= kv_blocks)`` counts / ``(Bm, Hm, >= kv_blocks, L)`` Q block
    lists (partial, full; the matcher admits tables with more KV columns than
    N needs, only the first ``kv_blocks`` are KV blocks of the sequence) to
    per-Q-block KV block lists ``(Bm, Hm, q_blocks)`` / ``(Bm, Hm, q_blocks,
    kv_blocks)`` in ascending KV order. Every op has a static shape
    (``argsort`` over the dense membership, no ``nonzero``), so the build is
    legal inside a CUDA-graph capture."""
    tables = []
    for count, index in ((part_cnt, part_idx), (full_cnt, full_idx)):
        count = count[..., :kv_blocks]
        index = index[..., :kv_blocks, :]
        # (Bm, Hm, kv_blocks, q_blocks) membership -> (Bm, Hm, q_blocks, kv_blocks)
        dense = _dense_tiles(count, index, q_blocks).transpose(-1, -2).contiguous()
        kv_count = dense.sum(dim=-1, dtype=torch.int32)
        # Members first, stable: ascending KV block order among the members.
        order = torch.argsort(dense, dim=-1, descending=True, stable=True)
        tables.extend((kv_count.contiguous(), order.to(torch.int32).contiguous()))
    return (tables[0], tables[1], tables[2], tables[3])


def flex_bwd_kv_tables(
    part_cnt: torch.Tensor,
    part_idx: torch.Tensor,
    full_cnt: torch.Tensor,
    full_idx: torch.Tensor,
    *,
    q_blocks: int,
    kv_blocks: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(kv_part_cnt, kv_part_idx, kv_full_cnt, kv_full_idx)``: the KV block
    lists per Q block the fused backward's dQ clusters walk, derived on the
    device from the Q-side tables the kernel receives (the BlockMask's
    ``q_num_blocks`` / ``q_indices`` and full variants). Cached the way the
    forward's item tables are (``_FLEX_ITEM_TABLE_CACHE``): a weak entry per
    ``part_cnt`` tensor identity whose key is every table's ``data_ptr`` and
    ``_version`` plus the block counts, served for the very tensors it was
    built from (``_same_tables``), so a BlockMask rebuilt in place or a new
    mask at a freed address misses, with one set of lists for each CUDA
    stream that asked (the stream whose launches read them runs the build
    first); rebuilt on every call under CUDA-graph capture (the lists must
    live in the graph's pool) and for inference tensors (no version
    counter)."""
    tables = (part_cnt, part_idx, full_cnt, full_idx)
    kwargs = {"q_blocks": q_blocks, "kv_blocks": kv_blocks}
    if any(table.is_inference() for table in tables):
        return _build_flex_bwd_kv_tables(*tables, **kwargs)
    if part_cnt.is_cuda:
        # The stream of the key is the one that is asked: the current stream
        # of the tables' device, which need not be the thread's current device.
        index = part_cnt.device.index
        stream = torch._C._cuda_getCurrentRawStream(index)
        if stream:
            if stream_capturing(index, stream):
                return _build_flex_bwd_kv_tables(*tables, **kwargs)
            stream = stream_queue(stream)
    else:
        stream = None
    key = (
        tuple(sorted(kwargs.items())),
        tuple((table.data_ptr(), table._version) for table in tables),
    )
    cached = _FLEX_BWD_KV_TABLE_CACHE.get(part_cnt)
    if cached is None or cached[0] != key or not _same_tables(cached[2], tables):
        cached = (key, {}, _table_refs(tables))
        _FLEX_BWD_KV_TABLE_CACHE[part_cnt] = cached
    built = cached[1].get(stream)
    if built is None:
        built = _build_flex_bwd_kv_tables(*tables, **kwargs)
        cached[1][stream] = built
    return built


def flex_item_flags(
    part_cnt: torch.Tensor,
    part_idx: torch.Tensor,
    full_cnt: torch.Tensor,
    full_idx: torch.Tensor,
    *,
    q_block: int,
    batch: int,
    heads: int,
    num_pairs: int,
    num_kv: int,
    group: int = 0,
    guard: FlexDerivedGuard | None = None,
) -> int:
    """Host flags of the flex list walk's tables, a runtime kernel scalar
    (a plain ``int`` argument: no recompile, the compiled kernel branches
    on it).

    ``FLEX_FLAG_ALL_FULL`` (bit 0): no row has a partial tile and every row's
    full list holds every KV tile (torch's noop / full BlockMask).  The
    device then takes the words of ``flex_item_words`` as constants without
    loading them, so every step runs the full path, exactly as the table
    would have made it (a full tile never runs the mask hook).  A ragged
    query length's dead second stage (no row) is excluded on both sides.

    ``FLEX_FLAG_IDENTITY_ORDER`` (bit 1): the item order of
    ``flex_item_table`` (with this ``group``) is the identity (every pair has
    the same tile count, e.g. every non-causal full walk), so the device
    decodes the pair item from its work-item id without the table load.

    Built with the tables and cached like them; the flags are read back to
    the host once per cached entry, here (one stream sync, only for the
    renders that bind them).  0 under CUDA-graph capture and for inference
    tensors, without touching the tables (they are rebuilt on every call
    there, by the words and order arguments): the device loads the tables.

    ``guard`` (a derived walk's): the host cannot know which words the
    device will select, so the all-full bit is never set (the device loads
    the words); the identity bit stands (the guard leaves the item order
    alone).
    """
    flags = _flex_item_flags(
        part_cnt,
        part_idx,
        full_cnt,
        full_idx,
        q_block=q_block,
        batch=batch,
        heads=heads,
        num_pairs=num_pairs,
        num_kv=num_kv,
        group=group,
    )
    return flags if guard is None else flags & FLEX_FLAG_IDENTITY_ORDER


def _flex_item_flags(
    part_cnt: torch.Tensor,
    part_idx: torch.Tensor,
    full_cnt: torch.Tensor,
    full_idx: torch.Tensor,
    *,
    q_block: int,
    batch: int,
    heads: int,
    num_pairs: int,
    num_kv: int,
    group: int,
) -> int:
    tables = (part_cnt, part_idx, full_cnt, full_idx)
    hit = _flex_last_lookup(tables, (q_block, batch, heads, num_pairs, num_kv, group))
    if hit is not None:
        entry = hit[1]
    elif _flex_tables_uncached(tables):
        return 0
    else:
        entry = _flex_item_tables(
            *tables,
            q_block=q_block,
            batch=batch,
            heads=heads,
            num_pairs=num_pairs,
            num_kv=num_kv,
            group=group,
        )
    if entry.flags is None:
        assert entry.flag_bits is not None
        entry.flags = _flex_flags_from_bits(entry.flag_bits)
    return entry.flags


# The derived KV walk (``FlexKvWalk.derived``): BlockMask-format tables built
# on the host from the kernel's mask predicate.  One entry per predicate
# ``key``, geometry and CUDA stream, holding the tables of the last tensors
# and scalars the predicate was evaluated on (``_FlexDerivedEntry``).  The
# tables decide which KV tiles the kernel visits, so tables that no longer
# describe the tensors would silently drop or admit keys.  Two things keep
# that from happening: the identities, storage pointers and version
# counters of the tensors decide on the host whether the tables are built
# again, and a comparison of the tensors with the copies the tables were
# built from decides on the device whether a launch reads them
# (``FlexDerivedGuard``).  Per stream because an entry is published when
# its build is enqueued: a launch on another stream could read tables the
# first stream has not finished writing.  (A stream is its queue, as for the
# item tables above: the launcher's ``stream_queue`` of the current stream
# of the tensors' device, which is also the stream that is asked whether it
# captures, ``stream_capturing``.)  An entry derived from tensors is
# dropped when one of them dies (``_flex_derived_forget``).  An entry of the
# coordinates alone has one answer per geometry and stays, since a
# CUDA-graph capture may have recorded its tables; an entry of host scalars
# (never recorded by a capture, which evaluates such a predicate itself)
# is replaced when their values change.
_FLEX_DERIVED_CACHE: dict[tuple[object, ...], _FlexDerivedEntry] = {}
# Mask elements evaluated at once (the predicate's int32 temporaries are a
# few times this many bytes times four).
_FLEX_DERIVED_CHUNK_ELEMS = 1 << 24
_FLEX_DERIVED_TILE = 128


class _FlexDerivedFallback:
    """The tables of one geometry that list every tile as partial (the walk
    visits every tile and the mask hook decides every element from the
    tensors as they are), with the item words built from them
    (``flex_item_words``), one table per item geometry."""

    __slots__ = ("tables", "words")

    def __init__(
        self, tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> None:
        self.tables = tables
        self.words: dict[tuple[int, ...], torch.Tensor] = {}

    def item_words(
        self, *, q_block: int, batch: int, heads: int, num_pairs: int, num_kv: int
    ) -> torch.Tensor:
        key = (q_block, batch, heads, num_pairs, num_kv)
        words = self.words.get(key)
        if words is None:
            _order, words, _bits = _build_flex_item_tables(
                *self.tables,
                q_block=q_block,
                batch=batch,
                heads=heads,
                num_pairs=num_pairs,
                num_kv=num_kv,
            )
            self.words[key] = words
        return words


class FlexDerivedGuard(NamedTuple):
    """What one launch of a derived walk needs to read tables that were
    built earlier: ``stale``, a 0-d boolean on the device that is true when
    a tensor the mask predicate loads no longer holds what the tables were
    derived from, and the all-partial tables to read then.

    The tables are cached behind the tensors' version counters, which a
    write through torch bumps.  Other writes do not: a CUDA-graph replay of
    whatever produces the tensor, a store through its raw pointer, a store
    by a Helion kernel.  So every launch that takes cached tables compares
    the tensors with the copies taken when the tables were built, on the
    device, in the launch's stream order, and hands the kernel
    ``torch.where(stale, all-partial, cached)`` for each table that says
    which tiles a row reads (``flex_item_words``, ``flex_guarded_table``;
    the item order is only an order).  No value is read back to the host.
    A launch whose tensors changed that
    way is correct and slower (the hook runs on every tile), and stays so
    until a write through torch, or
    ``torch.autograd.graph.increment_version``, has the tables built again.
    """

    stale: torch.Tensor
    fallback: _FlexDerivedFallback


class _FlexDerivedEntry(NamedTuple):
    """One cache entry of ``flex_derived_tables``: weak references to the
    tensors the predicate loads, their ``(versions, pointers)``, the scalar
    values, the tables, the tensors' contents when the tables were built
    (``_flex_table_bytes``) and the all-partial tables (the last two None
    without such tensors)."""

    refs: tuple[weakref.ref, ...]
    state: tuple[object, object]
    scalars: tuple[object, ...]
    tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    snapshot: torch.Tensor | None
    fallback: _FlexDerivedFallback | None


def _flex_derived_forget(geometry: tuple[object, ...], ref: weakref.ref) -> None:
    """Drop the cache entry of ``geometry`` when ``ref``, a tensor it was
    derived from, has died (a later entry of the same geometry, built from
    other tensors, is left alone)."""
    entry = _FLEX_DERIVED_CACHE.get(geometry)
    if entry is not None and any(held is ref for held in entry.refs):
        del _FLEX_DERIVED_CACHE[geometry]


def _flex_table_bytes(
    tables: tuple[torch.Tensor, ...], *, copy: bool = False
) -> torch.Tensor:
    """The contents of ``tables`` as one flat byte tensor: what a snapshot
    holds (``copy``: a tensor of its own) and what a launch compares with
    it (a view of a single unit-stride table, else a new tensor).  By
    bytes, so a NaN entry equals itself and 0.0 differs from -0.0, and the
    tables of one comparison need not share a dtype."""
    flat = []
    for table in tables:
        elements = table.detach().reshape(-1)
        # A dtype view needs a unit stride.  ``reshape`` gives one unless it
        # returned a view of a strided, expanded or one-element table (which
        # torch calls contiguous whatever its stride); such a view, and a
        # view of the one table the caller wants a copy of, is copied.
        if elements.stride(0) != 1 or (
            copy
            and len(tables) == 1
            and elements.untyped_storage().data_ptr()
            == table.untyped_storage().data_ptr()
        ):
            # (A plain ``clone`` keeps the strides of such a tensor.)
            elements = elements.clone(memory_format=torch.contiguous_format)
        flat.append(elements.view(torch.uint8))
    return flat[0] if len(flat) == 1 else torch.cat(flat)


def _flex_tables_changed(
    tables: tuple[torch.Tensor, ...], snapshot: torch.Tensor
) -> torch.Tensor:
    """A 0-d boolean, true when ``tables`` no longer hold ``snapshot``
    (device operations only: nothing is read back)."""
    return torch.ne(_flex_table_bytes(tables), snapshot).any()


def flex_guarded_table(
    derived: tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, FlexDerivedGuard | None
    ],
    index: int,
) -> torch.Tensor:
    """Table ``index`` of a derived walk (``flex_derived_tables``) as the
    device reads it: the all-partial table when the launch's guard finds
    the walk's tensors changed.  For the renders whose device body reads
    the four tables themselves (the register bitmasks,
    ``cute_flash_flex_item_words=False``); the others read the item tables,
    which take the guard."""
    table, guard = derived[index], derived[4]
    assert isinstance(table, torch.Tensor)
    if guard is None:
        return table
    return torch.where(guard.stale, guard.fallback.tables[index], table)


def _flex_tables_from_membership(
    dense: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """BlockMask-format ``(Bm, 1, R)`` counts and ``(Bm, 1, R, num_kv)`` tile
    ids (ascending, the members first) of a ``(Bm, R, num_kv)`` boolean
    membership; static shapes only (legal inside a CUDA-graph capture)."""
    count = dense.sum(dim=-1, dtype=torch.int32)
    order = torch.argsort(dense.to(torch.int8), dim=-1, descending=True, stable=True)
    return (
        count.unsqueeze(1).contiguous(),
        order.to(torch.int32).unsqueeze(1).contiguous(),
    )


def _build_flex_derived_tables(
    mask_fn: Callable[..., torch.Tensor] | None,
    aux: tuple[torch.Tensor, ...],
    scalars: tuple[object, ...],
    *,
    q_seq: int,
    kv_seq: int,
    batch: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate the mask predicate over every (query row, key) pair, a few
    query tiles at a time, and reduce it to tile membership: a 128 x 128
    tile pair with no kept element is in neither list, one with every
    element kept is in the full list and any other in the partial list (a
    ragged last tile is never full).  ``mask_fn`` None (a predicate the host
    cannot evaluate: it reads the scores, or holds a float) lists every
    tile as partial."""
    tile = _FLEX_DERIVED_TILE
    rows = -(-q_seq // tile)
    num_kv = -(-kv_seq // tile)
    if mask_fn is None:
        part = torch.ones((batch, rows, num_kv), dtype=torch.bool, device=device)
        full = torch.zeros_like(part)
    else:
        part = torch.empty((batch, rows, num_kv), dtype=torch.bool, device=device)
        full = torch.empty_like(part)
        kv_idx = torch.arange(kv_seq, dtype=torch.int32, device=device).view(1, 1, -1)
        h_idx = torch.zeros((1, 1, 1), dtype=torch.int32, device=device)
        per_tile = tile * kv_seq
        batch_step = max(1, min(batch, _FLEX_DERIVED_CHUNK_ELEMS // per_tile))
        tile_step = max(1, _FLEX_DERIVED_CHUNK_ELEMS // (batch_step * per_tile))
        for b0 in range(0, batch, batch_step):
            b1 = min(batch, b0 + batch_step)
            b_idx = torch.arange(b0, b1, dtype=torch.int32, device=device).view(
                -1, 1, 1
            )
            for t0 in range(0, rows, tile_step):
                t1 = min(rows, t0 + tile_step)
                q_idx = torch.arange(
                    t0 * tile, min(t1 * tile, q_seq), dtype=torch.int32, device=device
                ).view(1, -1, 1)
                keep = mask_fn(b_idx, h_idx, q_idx, kv_idx, *aux, *scalars)
                if keep.dtype != torch.bool:
                    keep = keep != 0
                keep = torch.broadcast_to(keep, (b1 - b0, q_idx.shape[1], kv_seq))
                pad_rows = (t1 - t0) * tile - q_idx.shape[1]
                pad_cols = num_kv * tile - kv_seq
                if pad_rows or pad_cols:
                    keep = torch.nn.functional.pad(keep, (0, pad_cols, 0, pad_rows))
                kept = keep.reshape(b1 - b0, t1 - t0, tile, num_kv, tile).sum(
                    dim=(2, 4), dtype=torch.int32
                )
                part[b0:b1, t0:t1] = (kept > 0) & (kept < tile * tile)
                full[b0:b1, t0:t1] = kept == tile * tile
    return (
        *_flex_tables_from_membership(part),
        *_flex_tables_from_membership(full),
    )


def flex_derived_tables(
    like: torch.Tensor,
    mask_fn: Callable[..., torch.Tensor] | None,
    aux: tuple[torch.Tensor, ...] = (),
    scalars: tuple[object, ...] = (),
    *,
    key: str,
    q_seq: int,
    kv_seq: int,
    batch: int,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, FlexDerivedGuard | None
]:
    """The BlockMask-format tables of a derived KV walk
    (``FlexKvWalk.derived``): ``(partial count, partial index, full count,
    full index, guard)`` with the ``(batch, 1, R)`` / ``(batch, 1, R,
    num_kv)`` int32 geometry the list walk's host tables are built from
    (``flex_item_table``, ``flex_item_words``, ``flex_item_flags``), 128-row
    query blocks and 128-wide KV tiles.

    ``mask_fn(b_idx, h_idx, q_idx, kv_idx, *aux, *scalars)`` is the kernel's
    mask predicate as the generated module renders it (broadcast int32
    coordinate tensors in, a boolean tensor out; None when the predicate
    reads the scores or holds a float, which is left to the device hook);
    ``aux`` are the host tensors it loads, ``scalars``
    its host scalars and ``batch`` the batch-head count it distinguishes (1
    when it does not read ``b``).  ``like`` gives the device.  ``key``
    identifies the predicate across generated modules (the autotuner
    compiles one per config).

    The tables are exact: the predicate is evaluated over every (query row,
    key) pair, like ``torch.nn.attention.flex_attention.create_block_mask``.
    They are cached per predicate, geometry and CUDA stream, and built
    again when ``aux`` holds another tensor, a tensor's version counter
    moved (a write through torch) or a scalar has another value.  Tensors
    without a version counter (inference tensors) build them on every call.

    A cached entry is not trusted on those grounds alone.  ``guard``
    (``FlexDerivedGuard``; None when the tables were built by this call or
    the predicate loads no tensor) compares ``aux`` with the contents the
    tables were derived from, on the device, and the kernel reads the
    all-partial tables when they differ.  A write that leaves the version
    counter alone (a CUDA-graph replay of the tensor's producer, a store
    through its raw pointer or by a Helion kernel) therefore changes which
    tables the next launch reads without the host reading anything back;
    such a launch computes the kernel's statements on every tile, slower,
    until the tables are built again (a write through torch, or
    ``torch.autograd.graph.increment_version(tensor)``).  The comparison
    costs a few device operations per launch over ``aux``.

    Under a CUDA-graph capture a predicate that reads tensors or host
    scalars is evaluated inside the capture and never cached: a replay
    recomputes the tables from the tensors it reads (the scalars are the
    capture's, like the kernel's own), in the graph's memory, and no later
    launch can free tables a graph points to.  A predicate of the
    coordinates alone has one answer per geometry; its entry is never
    replaced, so a capture may record it.
    """
    device = like.device
    capturing = False
    stream: object = None
    if like.is_cuda:
        # The stream of the key is the one that is asked: the current stream
        # of ``like``'s device, which need not be the thread's current
        # device.  The key takes its queue, as the item tables' does.
        index = device.index
        stream = torch._C._cuda_getCurrentRawStream(index)
        if stream:
            capturing = stream_capturing(index, stream)
            stream = stream_queue(stream)
    geometry = (key, q_seq, kv_seq, batch, device, stream)
    versions = _flex_table_versions(aux)
    state = (versions, tuple(table.data_ptr() for table in aux))
    # Floats by their bits: +0.0 and -0.0 compare equal and can give other
    # masks (a division by the scalar), and a NaN is never equal to itself.
    scalar_key = tuple(
        struct.pack("d", scalar) if isinstance(scalar, float) else scalar
        for scalar in scalars
    )
    cacheable = versions is not None and not (capturing and (aux or scalars))
    if cacheable:
        cached = _FLEX_DERIVED_CACHE.get(geometry)
        if (
            cached is not None
            and cached.state == state
            and cached.scalars == scalar_key
            and all(ref() is table for ref, table in zip(cached.refs, aux, strict=True))
        ):
            if cached.fallback is None or cached.snapshot is None:
                return (*cached.tables, None)
            stale = _flex_tables_changed(aux, cached.snapshot)
            return (*cached.tables, FlexDerivedGuard(stale, cached.fallback))

    def build(
        predicate: Callable[..., torch.Tensor] | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return _build_flex_derived_tables(
            predicate,
            aux,
            scalars,
            q_seq=q_seq,
            kv_seq=kv_seq,
            batch=batch,
            device=device,
        )

    # The copy first: on this stream it holds what the build below reads.
    keep = cacheable and not capturing
    snapshot = _flex_table_bytes(aux, copy=True) if keep and aux else None
    built = build(mask_fn)
    if keep:
        # An entry is dropped with the first of its tensors (no later call
        # can match it, and its tables, copy and all-partial tables are
        # device memory).  An entry without tensors stays, one per
        # predicate, geometry and stream: a CUDA graph may have recorded the
        # tables of a predicate of the coordinates alone (and of the
        # all-partial lists), and an entry of host scalars is replaced when
        # they change.
        forget = functools.partial(_flex_derived_forget, geometry)
        _FLEX_DERIVED_CACHE[geometry] = _FlexDerivedEntry(
            tuple(weakref.ref(table, forget) for table in aux),
            state,
            scalar_key,
            built,
            snapshot,
            _FlexDerivedFallback(build(None)) if aux else None,
        )
    return (*built, None)
