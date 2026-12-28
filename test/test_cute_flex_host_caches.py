"""The host caches of the FlexAttention and document-mask launches.

The capture question.  ``torch.cuda.is_current_stream_capturing`` answers for
the thread's current device.  The host helpers that keep a workspace or a
table per device and stream ask ``stream_capture.stream_capturing`` about the
device of their tensor instead.  One GPU cannot tell the two apart, so the
devices here are stand-ins: the CUDA state that the question reads, and
objects with what the helpers read of a CUDA tensor.

The stream of a table.  A table that a launch derives from its mask tensors
is built by device operations on the current stream and kept for that
stream: a launch on another stream is not ordered behind them.  CUDA's
per-thread default stream is one handle for a queue of its own in every host
thread: there a table, like a workspace, is kept for the thread.

The tensors behind an entry.  The table caches know the mask tensors beside
their key tensor by address and version counter, which a new tensor at the
address of one that is gone, or that was moved, has too, and so has a view
of another layout; a second storage over the same memory counts versions of
its own.  An entry is served for the very tensors that it was built from.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import functools
from typing import TYPE_CHECKING
from typing import Any
from unittest.mock import patch
import weakref

import pytest
import torch

from helion._testing import DEVICE
from helion.runtime.cute import flash_document
from helion.runtime.cute import flash_flex
from helion.runtime.cute.stream_capture import stream_capturing

if TYPE_CHECKING:
    from collections.abc import Iterator

pytestmark = pytest.mark.cpu_only


@contextmanager
def _devices(
    *, current: int, streams: dict[int, int], capturing: set[int]
) -> Iterator[list[int]]:
    """Stand-ins for the CUDA state behind the question: the thread's current
    device, the raw handle of each device's current stream, and the devices
    whose current stream captures.  Yields the devices that were current
    when Torch was asked, in order."""
    state = {"current": current}
    asked: list[int] = []

    @contextmanager
    def device(index: int) -> Iterator[None]:
        previous, state["current"] = state["current"], index
        try:
            yield
        finally:
            state["current"] = previous

    def is_capturing() -> bool:
        asked.append(state["current"])
        return state["current"] in capturing

    def current_device() -> int:
        return state["current"]

    # (A build of Torch without CUDA does not define the three questions.)
    with (
        patch.object(torch.cuda, "current_device", current_device),
        patch.object(torch._C, "_cuda_getDevice", current_device, create=True),
        patch.object(torch.cuda, "device", device),
        patch.object(
            torch._C, "_cuda_getCurrentRawStream", streams.__getitem__, create=True
        ),
        patch.object(
            torch._C, "_cuda_isCurrentStreamCapturing", is_capturing, create=True
        ),
    ):
        yield asked


class _OnDevice:
    """What the helpers read of a CUDA tensor before they build anything: its
    device, that it tracks its version, and where it is."""

    is_cuda = True
    _version = 0

    def __init__(self, index: int) -> None:
        self.device = torch.device("cuda", index)

    def is_inference(self) -> bool:
        return False

    def data_ptr(self) -> int:
        return id(self)


def test_the_stream_of_the_named_device_is_asked() -> None:
    """The current device is asked as it is, another device is made current
    for the question and only for it, and a device whose current stream is
    the default one (raw handle 0, which CUDA does not capture) is not asked
    at all."""
    with _devices(current=0, streams={0: 5, 1: 7, 2: 0}, capturing={1}) as asked:
        assert stream_capturing(0) is False
        assert asked == [0]
        assert stream_capturing(1) is True
        assert asked == [0, 1]
        assert torch.cuda.current_device() == 0
        assert stream_capturing(2) is False
        assert asked == [0, 1]
    with _devices(current=1, streams={0: 5, 1: 7}, capturing={1}) as asked:
        assert stream_capturing(1) is True
        assert stream_capturing(0) is False
        assert asked == [1, 0]
        assert torch.cuda.current_device() == 1
        # A caller that has read the handle passes it: the default one says
        # no without a question, another one is asked about.
        assert stream_capturing(1, 0) is False
        assert stream_capturing(1, 7) is True
        assert asked == [1, 0, 1]


def test_the_flex_workspaces_ask_their_tensors_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """While device 1 captures and device 0 is current, a launch on device 1
    gets a workspace of its own at every call (the graph owns it), and a
    launch on device 0 the one that is kept for its stream."""
    empty = torch.empty
    # (The stand-in devices hold no memory.)
    monkeypatch.setattr(
        torch, "empty", lambda *size, dtype, device: empty(*size, dtype=dtype)
    )
    monkeypatch.setattr(flash_flex, "_FLEX_SPLIT_WORKSPACE_CACHE", {})
    monkeypatch.setattr(flash_flex, "_FLEX_BWD_WALK_SCRATCH_CACHE", {})
    workspaces: tuple[Any, ...] = (
        functools.partial(
            flash_flex.flex_split_workspace, items=3, splits=2, head_dim_v=64
        ),
        functools.partial(flash_flex.flex_bwd_walk_scratch, ctas=2, stride=8),
    )
    with _devices(current=0, streams={0: 5, 1: 7}, capturing={1}) as asked:
        for workspace in workspaces:
            idle, captured = _OnDevice(0), _OnDevice(1)
            assert workspace(idle) is workspace(idle)
            assert workspace(captured) is not workspace(captured)
        assert asked == [0, 0, 1, 1] * 2
    assert len(flash_flex._FLEX_SPLIT_WORKSPACE_CACHE) == 1
    assert len(flash_flex._FLEX_BWD_WALK_SCRATCH_CACHE) == 1
    # The reverse: the thread captures on device 0, and a launch on device 1
    # is not part of that capture.  Its workspace is the one kept for its
    # stream.
    with _devices(current=0, streams={0: 5, 1: 7}, capturing={0}) as asked:
        for workspace in workspaces:
            eager = _OnDevice(1)
            assert workspace(eager) is workspace(eager)
        assert asked == [1, 1] * 2


def test_the_flex_and_document_tables_ask_their_tensors_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The tables that a launch derives from its mask tensors are kept
    outside a capture and rebuilt at every call inside one: the capture that
    counts is one on the current stream of the tensors' device."""
    idle = tuple(_OnDevice(0) for _ in range(4))
    captured = tuple(_OnDevice(1) for _ in range(4))
    monkeypatch.setattr(
        flash_flex, "_build_flex_bwd_kv_tables", lambda *tables, **sizes: object()
    )

    def kv_tables(tables: tuple[_OnDevice, ...]) -> object:
        return flash_flex.flex_bwd_kv_tables(*tables, q_blocks=2, kv_blocks=2)  # type: ignore[arg-type]

    document_cache: dict[object, Any] = {}

    def document_table(tables: tuple[_OnDevice, ...]) -> object:
        return flash_document._versioned_table(
            tables[0],  # type: ignore[arg-type]
            4,
            document_cache,  # type: ignore[arg-type]
            lambda source, extent: object(),
        )

    streams = {0: 5, 1: 7}

    def last_lookup(tables: tuple[_OnDevice, ...]) -> object:
        """The entry of the last lookup of these tables, on the stream that
        is current on their device, if it is served."""
        entry = object()
        last = (
            tuple(map(weakref.ref, tables)),
            (0, 0, 0, 0),
            ("geometry",),
            entry,
            streams[tables[0].device.index],
        )
        monkeypatch.setattr(flash_flex, "_FLEX_LAST_LOOKUP", [last])
        hit = flash_flex._flex_last_lookup(tables, ("geometry",))  # type: ignore[arg-type]
        return None if hit is None else (hit[1] is entry)

    with _devices(current=0, streams=streams, capturing={1}) as asked:
        assert flash_flex._flex_tables_uncached(idle) is False  # type: ignore[arg-type]
        assert flash_flex._flex_tables_uncached(captured) is True  # type: ignore[arg-type]
        assert asked == [0, 1]
        del asked[:]
        assert last_lookup(idle) is True
        assert last_lookup(captured) is None
        assert asked == [0, 1]
        del asked[:]
        for table in (kv_tables, document_table):
            assert table(idle) is table(idle)
            assert table(captured) is not table(captured)
        assert asked == [0, 0, 1, 1] * 2
    # The reverse: the thread captures on device 0, and a launch on device 1
    # is not part of that capture.  Its tables are the ones kept for its
    # stream.
    with _devices(current=0, streams=streams, capturing={0}) as asked:
        eager = tuple(_OnDevice(1) for _ in range(4))
        assert flash_flex._flex_tables_uncached(eager) is False  # type: ignore[arg-type]
        assert last_lookup(eager) is True
        for table in (kv_tables, document_table):
            assert table(eager) is table(eager)
        assert asked == [1] * 6


def test_a_table_is_kept_for_the_stream_that_built_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A table is built by device operations on the current stream of its
    tensor's device, and the launch that asked for it runs behind them.  A
    launch on another stream does not, so it gets a table of its own, and
    each stream finds its table again: two streams that take turns build
    nothing."""
    built: list[str] = []

    def build_item_tables(*tables: object, **sizes: object) -> tuple[object, ...]:
        built.append("item")
        return object(), object(), object()

    def build_kv_tables(*tables: object, **sizes: object) -> object:
        built.append("kv")
        return object()

    def build_document_table(source: object, extent: int) -> object:
        built.append("document")
        return object()

    monkeypatch.setattr(flash_flex, "_build_flex_item_tables", build_item_tables)
    monkeypatch.setattr(flash_flex, "_build_flex_bwd_kv_tables", build_kv_tables)
    monkeypatch.setattr(flash_flex, "_FLEX_LAST_LOOKUP", [None])
    tables: Any = tuple(_OnDevice(0) for _ in range(4))
    sizes = {"q_block": 128, "batch": 2, "heads": 4, "num_pairs": 8, "num_kv": 70}
    document_cache: Any = {}
    lookups: tuple[Any, ...] = (
        lambda: flash_flex.flex_item_words(*tables, **sizes),
        # (Another geometry: the last lookup holds one, the keyed cache both.)
        lambda: flash_flex.flex_item_table(*tables, group=2, **sizes),
        lambda: flash_flex.flex_bwd_kv_tables(*tables, q_blocks=2, kv_blocks=2),
        lambda: flash_document._versioned_table(
            tables[0], 4, document_cache, build_document_table
        ),
    )
    streams = {0: 5}
    with _devices(current=0, streams=streams, capturing=set()):
        for lookup in lookups:
            streams[0] = 5
            first = lookup()
            assert lookup() is first
            streams[0] = 7
            second = lookup()
            assert second is not first
            assert lookup() is second
            streams[0] = 5
            assert lookup() is first
            streams[0] = 7
            assert lookup() is second
    assert built == ["item"] * 4 + ["kv"] * 2 + ["document"] * 2
    # The last lookup is one stream's: the other stream is not served it.
    with _devices(current=0, streams=streams, capturing=set()):
        streams[0] = 5
        words = flash_flex.flex_item_words(*tables, **sizes)
        geometry = (128, 2, 4, 8, 70, 0)
        assert flash_flex._flex_last_lookup(tables, geometry) is not None
        streams[0] = 7
        assert flash_flex._flex_last_lookup(tables, geometry) is None
        assert flash_flex.flex_item_words(*tables, **sizes) is not words


def test_the_per_thread_stream_is_a_stream_of_each_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CUDA's per-thread default stream (handle 2) is a queue of its own in
    every host thread under one handle, and no order relates the work of two
    threads on it.  What is kept per stream is kept per thread there
    (``stream_queue``): two threads get a workspace and a table each and
    find them again, and the last lookup of one is not served to the other.
    A thread that starts after another has ended is not handed what the
    ended thread kept.  Two threads on any other stream share what that
    stream keeps."""
    built: list[str] = []

    def build_item_tables(*tables: object, **sizes: object) -> tuple[object, ...]:
        built.append("item")
        return object(), object(), object()

    def build_kv_tables(*tables: object, **sizes: object) -> object:
        built.append("kv")
        return object()

    def build_document_table(source: object, extent: int) -> object:
        built.append("document")
        return object()

    empty = torch.empty
    # (The stand-in devices hold no memory.)
    monkeypatch.setattr(
        torch, "empty", lambda *size, dtype, device: empty(*size, dtype=dtype)
    )
    monkeypatch.setattr(flash_flex, "_FLEX_SPLIT_WORKSPACE_CACHE", {})
    monkeypatch.setattr(flash_flex, "_FLEX_BWD_WALK_SCRATCH_CACHE", {})
    monkeypatch.setattr(flash_flex, "_build_flex_item_tables", build_item_tables)
    monkeypatch.setattr(flash_flex, "_build_flex_bwd_kv_tables", build_kv_tables)
    monkeypatch.setattr(flash_flex, "_FLEX_LAST_LOOKUP", [None])
    tables: Any = tuple(_OnDevice(0) for _ in range(4))
    sizes = {"q_block": 128, "batch": 2, "heads": 4, "num_pairs": 8, "num_kv": 70}
    document_cache: Any = {}
    lookups: tuple[Any, ...] = (
        lambda: flash_flex.flex_split_workspace(
            tables[0], items=3, splits=2, head_dim_v=64
        ),
        lambda: flash_flex.flex_bwd_walk_scratch(tables[0], ctas=2, stride=8),
        lambda: flash_flex.flex_item_words(*tables, **sizes),
        # (Another geometry: the last lookup holds one, the keyed cache both.)
        lambda: flash_flex.flex_item_table(*tables, group=2, **sizes),
        lambda: flash_flex.flex_bwd_kv_tables(*tables, q_blocks=2, kv_blocks=2),
        lambda: flash_document._versioned_table(
            tables[0], 4, document_cache, build_document_table
        ),
    )
    streams = {0: 2}
    # One worker thread, alive beside this one for the whole test.
    with (
        _devices(current=0, streams=streams, capturing=set()),
        ThreadPoolExecutor(max_workers=1) as worker,
    ):
        kept = []
        for lookup in lookups:
            streams[0] = 2
            mine = lookup()
            theirs = worker.submit(lookup).result()
            assert theirs is not mine
            assert lookup() is mine
            assert worker.submit(lookup).result() is theirs
            streams[0] = 7
            shared = lookup()
            assert shared is not mine and shared is not theirs
            assert worker.submit(lookup).result() is shared
            kept.append((mine, theirs))
        assert built == ["item"] * 6 + ["kv"] * 3 + ["document"] * 3
        # The last lookup is one thread's: the other thread is not served it.
        streams[0] = 2
        words = flash_flex.flex_item_words(*tables, **sizes)
        geometry = (128, 2, 4, 8, 70, 0)
        last_lookup = flash_flex._flex_last_lookup
        assert last_lookup(tables, geometry) is not None
        assert worker.submit(last_lookup, tables, geometry).result() is None
        assert worker.submit(lookups[2]).result() is not words
        assert last_lookup(tables, geometry) is None
    # The worker has ended: the thread that starts next often gets its
    # identifier, and is a queue of its own all the same.
    with (
        _devices(current=0, streams=streams, capturing=set()),
        ThreadPoolExecutor(max_workers=1) as successor,
    ):
        for lookup, (mine, theirs) in zip(lookups, kept, strict=True):
            later = successor.submit(lookup).result()
            assert later is not theirs and later is not mine
            assert successor.submit(lookup).result() is later
            assert lookup() is mine
        # (The two workspaces are not built by the stand-ins.)
        assert built[12:] == ["item"] * 2 + ["kv", "document"]
        assert flash_flex.flex_item_words(*tables, **sizes) is words


def _mask_tables(seed: int) -> tuple[torch.Tensor, ...]:
    """BlockMask tables of the list walk on the CPU, one table batch and
    head, 16 rows of 70 KV tiles: the partial counts and tile lists, then
    the full ones."""
    generator = torch.Generator().manual_seed(seed)
    partial = torch.rand(1, 1, 16, 70, generator=generator) < 0.3
    full = (torch.rand(1, 1, 16, 70, generator=generator) < 0.2) & ~partial
    tables = []
    for member in (partial, full):
        order = torch.argsort(
            member.to(torch.int8), dim=-1, descending=True, stable=True
        )
        tables.extend(
            (member.sum(-1).to(torch.int32), order.to(torch.int32).contiguous())
        )
    return tuple(tables)


def test_an_entry_is_served_for_the_tensors_it_was_built_from(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A table cache knows the mask tensors beside its key tensor by address
    and version counter, which do not say what a tensor holds: an entry is
    served for the very tensors that it was built from.  Any other tensor
    gets tables of its own: a view or a ``detach()`` of one of them, a
    tensor that the allocator put at the address of one that is gone or
    that ``set_`` moved away (version zero as well), and a tensor of a
    second storage over the same memory, whose version counter is its own.
    Two tensors over one NumPy buffer are two storages at one address."""
    part_cnt, part_idx, full_cnt, full_idx = _mask_tables(seed=1)
    sizes = {"q_block": 128, "batch": 2, "heads": 4, "num_pairs": 8, "num_kv": 70}
    buffer = full_idx.numpy().copy()

    def words(index: torch.Tensor) -> torch.Tensor:
        return flash_flex.flex_item_words(part_cnt, part_idx, full_cnt, index, **sizes)

    def fresh_words(index: torch.Tensor) -> torch.Tensor:
        return flash_flex.flex_item_words(
            part_cnt.clone(), part_idx.clone(), full_cnt.clone(), index.clone(), **sizes
        )

    first = torch.from_numpy(buffer)
    built = words(first)
    assert words(first) is built
    # Another tensor of the same storage is another tensor: a view, and a
    # ``detach()``.  Each gets words of its own, which here are equal.
    view = first.view_as(first)
    of_view = words(view)
    assert of_view is not built and torch.equal(of_view, built)
    assert words(view) is of_view
    alias = first.detach()
    of_alias = words(alias)
    assert of_alias is not of_view and torch.equal(of_alias, built)
    address = first.data_ptr()
    del first, view, alias
    # The members of every full list become the tiles that were not in it.
    buffer[...] = buffer[..., ::-1].copy()
    second = torch.from_numpy(buffer)
    assert second.data_ptr() == address and second._version == 0
    rebuilt = words(second)
    assert rebuilt is not of_alias and not torch.equal(rebuilt, built)
    assert torch.equal(rebuilt, fresh_words(second))
    assert words(second) is rebuilt
    # A tensor that ``set_`` has moved exists still, and its address is free
    # all the same.
    second.set_(torch.empty(0, dtype=second.dtype))
    buffer[...] = buffer[..., ::-1].copy()
    third = torch.from_numpy(buffer)
    assert third.data_ptr() == address and third._version == 0
    moved = words(third)
    assert moved is not rebuilt and not torch.equal(moved, rebuilt)
    assert torch.equal(moved, fresh_words(third))
    # A second storage over the same memory: a write through the first tensor
    # counts in the first tensor's versions alone.
    twin = torch.from_numpy(buffer)
    third.copy_(third.flip(-1))
    assert twin.data_ptr() == address and (third._version, twin._version) == (1, 0)
    of_twin = words(twin)
    assert of_twin is not moved and not torch.equal(of_twin, moved)
    assert torch.equal(of_twin, fresh_words(twin))

    # The backward's KV tables, over a builder that only counts.
    with monkeypatch.context() as counting:
        counting.setattr(
            flash_flex, "_build_flex_bwd_kv_tables", lambda *tables, **sizes: object()
        )

        def kv_tables(index: torch.Tensor) -> object:
            return flash_flex.flex_bwd_kv_tables(
                part_cnt, part_idx, full_cnt, index, q_blocks=2, kv_blocks=2
            )

        first = torch.from_numpy(buffer)
        built_kv = kv_tables(first)
        assert kv_tables(first) is built_kv
        of_view_kv = kv_tables(first.view_as(first))
        assert of_view_kv is not built_kv
        del first
        second = torch.from_numpy(buffer)
        assert second.data_ptr() == address and second._version == 0
        rebuilt_kv = kv_tables(second)
        assert rebuilt_kv is not of_view_kv
        assert kv_tables(second) is rebuilt_kv
        second.set_(torch.empty(0, dtype=second.dtype))
        third = torch.from_numpy(buffer)
        assert third.data_ptr() == address and third._version == 0
        assert kv_tables(third) is not rebuilt_kv

    # A view of another layout: the address, the shape and the version
    # counter of the table, and other elements.  Two KV blocks with one Q
    # block each: both name Q block 0 in the first layout, and Q blocks 0
    # and 1 in the second.
    memory = torch.tensor([0, 1, 0, 1, 0, 1], dtype=torch.int32)
    no_part = torch.zeros(1, 1, 2, dtype=torch.int32)
    no_part_idx = torch.zeros(1, 1, 2, 2, dtype=torch.int32)
    one_full = torch.ones(1, 1, 2, dtype=torch.int32)

    def kv_full_counts(index: torch.Tensor) -> list[int]:
        lists = flash_flex.flex_bwd_kv_tables(
            no_part, no_part_idx, one_full, index, q_blocks=2, kv_blocks=2
        )
        return lists[2].flatten().tolist()

    rows = memory[:4].view(1, 1, 2, 2)
    strided = memory.view(1, 1, 2, 3)[..., :2]
    assert rows.tolist() == [[[[0, 1], [0, 1]]]]
    assert strided.tolist() == [[[[0, 1], [1, 0]]]]
    assert rows.shape == strided.shape and rows.data_ptr() == strided.data_ptr()
    assert rows._version == strided._version
    assert kv_full_counts(rows) == [2, 0]
    assert kv_full_counts(strided) == [1, 1]


def test_the_derived_walk_tables_follow_the_item_tables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The tables of a derived KV walk (``flex_derived_tables``, a collapsed
    kernel's mask evaluated on the host) are kept like the item tables that
    are built from them.  The device of the launch's tensors is asked
    whether it captures: while device 1 captures and device 0 is current, a
    predicate that reads a tensor is evaluated at every call for device 1,
    with no guard (a replay computes it again), and kept for device 0.  And
    a stream is its queue: two threads on the per-thread stream get tables
    each and find them again, two threads on another stream share them."""
    built: list[object] = []

    def build(
        mask_fn: object, aux: object, scalars: object, **geometry: object
    ) -> tuple[torch.Tensor, ...]:
        built.append(mask_fn)
        return tuple(torch.zeros(1, dtype=torch.int32) for _ in range(4))

    def predicate(*coordinates: object) -> torch.Tensor:
        raise AssertionError("the build is a stand-in")

    monkeypatch.setattr(flash_flex, "_build_flex_derived_tables", build)
    monkeypatch.setattr(flash_flex, "_FLEX_DERIVED_CACHE", {})
    read = torch.zeros(4, dtype=torch.int32)

    def lookup(index: int) -> tuple[Any, ...]:
        like: Any = _OnDevice(index)
        return flash_flex.flex_derived_tables(
            like, predicate, (read,), key="mask", q_seq=128, kv_seq=128, batch=1
        )

    with _devices(current=0, streams={0: 5, 1: 7}, capturing={1}) as asked:
        captured = lookup(1)
        assert lookup(1)[0] is not captured[0] and captured[4] is None
        assert asked == [1, 1]
        # (One build inside the capture; outside, the tables and the
        # all-partial ones that a guard falls back to.)
        assert built == [predicate, predicate]
        eager = lookup(0)
        assert built[2:] == [predicate, None] and eager[4] is None
        again = lookup(0)
        assert again[0] is eager[0] and again[4] is not None
        assert len(built) == 4 and asked == [1, 1, 0, 0]
    with _devices(current=0, streams={0: 5, 1: 7}, capturing={0}) as asked:
        kept = lookup(1)
        assert lookup(1)[0] is kept[0]
        assert asked == [1, 1]
    streams = {0: 2}
    with (
        _devices(current=0, streams=streams, capturing=set()),
        ThreadPoolExecutor(max_workers=1) as worker,
    ):
        mine = lookup(0)
        theirs = worker.submit(lookup, 0).result()
        assert theirs[0] is not mine[0]
        assert lookup(0)[0] is mine[0]
        assert worker.submit(lookup, 0).result()[0] is theirs[0]
        streams[0] = 9
        shared = lookup(0)
        assert shared[0] is not mine[0] and shared[0] is not theirs[0]
        assert worker.submit(lookup, 0).result()[0] is shared[0]


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_a_launch_on_another_stream_reads_tables_built_on_its_own() -> None:
    """Two streams of a GPU.  Stream A has work queued in front of its
    builds; stream B is given tables of its own, and what a launch on B
    would read, a copy made on B before A is waited for, is the finished
    table.  (The table of A, read from B at that moment, is memory that A
    has not written yet.)"""
    tables = tuple(table.to(DEVICE) for table in _mask_tables(seed=3))
    ids = torch.arange(4 * 128 * 16, device=DEVICE).reshape(4, -1) // 300
    sizes = {"q_block": 128, "batch": 2, "heads": 4, "num_pairs": 8, "num_kv": 70}
    load = torch.randn(4096, 4096, device=DEVICE)
    stream_a, stream_b = torch.cuda.Stream(), torch.cuda.Stream()
    assert stream_a.cuda_stream != stream_b.cuda_stream

    def lookup() -> list[torch.Tensor]:
        return [
            flash_flex.flex_item_words(*tables, **sizes),
            *flash_flex.flex_bwd_kv_tables(*tables, q_blocks=70, kv_blocks=16),
            flash_document.document_tile_bounds(ids, ids.shape[1] // 128),
        ]

    def same(left: list[torch.Tensor], right: list[torch.Tensor]) -> list[bool]:
        return [a is b for a, b in zip(left, right, strict=True)]

    torch.cuda.synchronize()
    with torch.cuda.stream(stream_a):
        pending = load
        for _ in range(4):
            pending = pending @ load  # queued on A; the host does not wait
        on_a = lookup()
    with torch.cuda.stream(stream_b):
        on_b = lookup()
        seen = [table.clone() for table in on_b]
        assert all(same(lookup(), on_b))
    torch.cuda.synchronize()
    assert not any(same(on_a, on_b))
    for copy, finished in zip(seen, on_a, strict=True):
        assert torch.equal(copy, finished)
    with torch.cuda.stream(stream_a):
        assert all(same(lookup(), on_a))
