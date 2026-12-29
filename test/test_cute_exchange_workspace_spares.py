"""The zeroed spares of the launcher's exchange workspaces
(``helion.runtime.cute.exchange_workspace``).

An exchange workspace (the ``cute_mma_dag`` fixup split, tcgen05 split-K)
is zeroed once where it is allocated.  A capture's own workspace, zeroed on
the capturing stream, would put that fill into the graph for every replay
to repeat, so a ``cute_cuda_graph`` capture begins by zeroing a spare for
each eager workspace size in use, and adopts it.
The bookkeeping is checked with CPU tensors standing in for the buffers;
the CUDA checks capture a fixup kernel and a split-K kernel and read the
counters (the fixup grid's tickets, split-K's arrivals), which grow from
replay to replay only where the graph holds no fill.
"""

from __future__ import annotations

from collections import OrderedDict
import contextlib
import gc
import threading
from types import SimpleNamespace
from typing import TYPE_CHECKING
import weakref

import pytest
import torch

from test._cute_kernels import _gemm

import helion
from helion._testing import skipUnlessBackends
import helion.language as hl
from helion.runtime.cute import exchange_workspace
from helion.runtime.cute import launch_caches
from helion.runtime.cute import launcher as launcher_module
from helion.runtime.cute import paged_partition
from helion.runtime.triton.launcher import PER_THREAD_STREAM

if TYPE_CHECKING:
    from collections.abc import Generator

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]

_GPU = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="tcgen05 needs sm100 / sm103",
)
_DEVICE = torch.device("cuda", 0)
_ATTRIBUTE = "_workspaces"


class _Fakes:
    """CPU buffers for the workspaces and the spares of one test: what was
    allocated with its fill (``fills``: whether a capture was underway), the
    spares that were made and the bytes the others held when each was."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.spares = exchange_workspace._Workspaces()
        self.fills: list[tuple[int, int, bool]] = []
        self.made: list[torch.Tensor] = []
        self.held_at_restore: list[int] = []
        self.tracked: list[torch.Tensor] = []
        self.capturing = False
        self.no_memory = False
        self.sync_debug = 0
        self.kernel = SimpleNamespace()
        monkeypatch.setattr(exchange_workspace, "_SPARES", self.spares)
        monkeypatch.setattr(exchange_workspace, "_USED", OrderedDict())
        monkeypatch.setattr(exchange_workspace, "_restore_spare", self.restore)
        monkeypatch.setattr(exchange_workspace, "new_exchange_workspace", self.new)
        monkeypatch.setattr(
            exchange_workspace,
            "track_cuda_graph_cache_entry",
            lambda owner, attribute, key, value, tensors, capture: self.tracked.append(
                value
            ),
        )
        monkeypatch.setattr(torch.cuda, "get_sync_debug_mode", lambda: self.sync_debug)

    def restore(
        self,
        state: object,
        index: int,
        geometry: tuple[int, int],
        device: torch.device,
    ) -> None:
        if self.no_memory:
            raise torch.OutOfMemoryError
        if self.capturing:
            return
        self.held_at_restore.append(sum(self.held()))
        spare = torch.zeros(geometry[0] * geometry[1], dtype=torch.uint8)
        self.made.append(spare)
        with self.spares.lock:
            self.spares.spares.setdefault((index, geometry), spare)

    def new(self, device: torch.device, nbytes: int, zero_from: int) -> torch.Tensor:
        self.fills.append((nbytes, zero_from, self.capturing))
        return torch.zeros(nbytes, dtype=torch.uint8)

    def workspace(
        self,
        nbytes: int,
        *,
        stream: int = 1,
        capture: int | None = None,
        zero_from: int = 0,
        limit: int = 8,
    ) -> torch.Tensor:
        self.capturing = capture is not None
        try:
            return exchange_workspace.cached_exchange_workspace(
                self.kernel,
                _ATTRIBUTE,
                ("cuda", 0, nbytes, stream, capture),
                device=_DEVICE,
                nbytes=nbytes,
                zero_from=zero_from,
                limit=limit,
            )
        finally:
            self.capturing = False

    def held(self) -> list[int]:
        return [spare.numel() for spare in self.spares.spares.values()]


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch) -> _Fakes:
    return _Fakes(monkeypatch)


def test_a_launch_makes_no_spare_and_a_capture_begins_with_one(fakes: _Fakes) -> None:
    eager = fakes.workspace(4096, zero_from=1024)
    assert fakes.fills == [(4096, 1024, False)]
    # The launch allocated and zeroed its workspace, nothing else.
    assert fakes.made == [] and fakes.workspace(4096, zero_from=1024) is eager
    # ``cute_cuda_graph`` begins: one spare of that size, however many
    # streams hold a workspace of it, and none again while it waits.
    fakes.workspace(4096, stream=2, zero_from=1024)
    exchange_workspace.make_spares()
    exchange_workspace.make_spares()
    assert fakes.held() == [4096] and len(fakes.made) == 1
    captured = fakes.workspace(4096, capture=7)
    assert captured is fakes.made[0] and fakes.workspace(4096, capture=7) is captured
    # (every captured launch tracks the entry: the graph owns it whichever
    # thread launches)
    assert len(fakes.fills) == 2 and fakes.tracked == [captured, captured]
    assert fakes.held() == []
    # The next capture begins with the next one.
    exchange_workspace.make_spares()
    assert fakes.held() == [4096] and fakes.made[1] is not captured


def test_a_raw_capture_adopts_what_a_managed_one_left(fakes: _Fakes) -> None:
    eager = fakes.workspace(4096)
    # No ``cute_cuda_graph`` capture began yet: a raw one fills in its graph.
    first = fakes.workspace(4096, capture=7)
    assert fakes.fills == [(4096, 0, False), (4096, 0, True)] and fakes.made == []
    exchange_workspace.make_spares()
    assert fakes.workspace(4096, capture=8) is fakes.made[0] is not first
    # Nothing saw that capture begin or end and a relaunch looks for
    # nothing: the kernel's next raw capture fills inside its graph again.
    assert fakes.workspace(4096) is eager and fakes.held() == []
    fakes.workspace(4096, capture=9)
    assert fakes.fills[2:] == [(4096, 0, True)] and len(fakes.tracked) == 3


def test_a_first_launch_under_capture_fills_inside_its_graph(fakes: _Fakes) -> None:
    exchange_workspace.make_spares()
    captured = fakes.workspace(4096, capture=7, zero_from=512)
    assert fakes.fills == [(4096, 512, True)] and fakes.made == []
    assert fakes.tracked == [captured]


def test_room_is_made_ahead_of_a_spare(
    fakes: _Fakes, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(exchange_workspace, "SPARE_BYTES", 100)
    for nbytes in (40, 48):
        exchange_workspace.keep_spare(_DEVICE, nbytes)
    assert fakes.held() == [40, 48]
    # The one made first goes for the third, before the third is allocated:
    # the spares never hold more than the bound. A workspace above the bound
    # gets none and costs the others nothing.
    exchange_workspace.keep_spare(_DEVICE, 32)
    assert fakes.held() == [48, 32] and fakes.held_at_restore == [0, 40, 48]
    exchange_workspace.keep_spare(_DEVICE, 101)
    assert fakes.held() == [48, 32] and len(fakes.made) == 3


def test_the_sizes_in_use_are_the_ones_allocated_last(
    fakes: _Fakes, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(exchange_workspace, "USED_SIZES", 2)
    monkeypatch.setattr(exchange_workspace, "SPARE_BYTES", 8192)
    # (a workspace above the bound gets no spare and takes no place)
    for stream, nbytes in enumerate((1024, 2048, 1024, 4096, 16384)):
        fakes.workspace(nbytes, stream=stream)
    exchange_workspace.make_spares()
    assert sorted(fakes.held()) == [1024, 4096]
    # A capture that found no spare zeroed its own: the next begins with one.
    fakes.workspace(512, capture=7)
    exchange_workspace.make_spares()
    assert sorted(fakes.held()) == [512, 1024, 4096]


def test_a_capture_begins_with_the_newest_sizes_that_fit(
    fakes: _Fakes, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(exchange_workspace, "SPARE_BYTES", 100)
    for stream, nbytes in enumerate((40, 48, 32)):
        fakes.workspace(nbytes, stream=stream)
    # The newest two fit (and 40 does not beside them): no spare is made
    # only to make room for the next, and a second capture that begins
    # while they wait fills nothing.
    for _ in range(2):
        exchange_workspace.make_spares()
        assert sorted(fakes.held()) == [32, 48] and len(fakes.made) == 2
    # An older size comes back into use: its spare takes the room of the
    # one that is no longer among the newest that fit.
    fakes.workspace(40, stream=7)
    exchange_workspace.make_spares()
    assert sorted(fakes.held()) == [32, 40] and len(fakes.made) == 3
    assert max(fakes.held_at_restore) + 40 <= 100


def test_a_size_that_does_not_fit_is_passed_over(
    fakes: _Fakes, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(exchange_workspace, "SPARE_BYTES", 100)
    for stream, nbytes in enumerate((24, 48, 60)):
        fakes.workspace(nbytes, stream=stream)
    # 48 does not fit beside the newer 60; the older 24 behind it does.
    exchange_workspace.make_spares()
    assert sorted(fakes.held()) == [24, 60] and len(fakes.made) == 2


def test_one_thread_makes_spares_at_a_time(fakes: _Fakes) -> None:
    fakes.workspace(4096)
    held = threading.Event()
    done = threading.Event()

    def maker() -> None:
        with exchange_workspace._MAKING:
            held.set()
            done.wait(timeout=30)

    thread = threading.Thread(target=maker)
    thread.start()
    try:
        assert held.wait(timeout=30)
        # Beside a thread that makes one this capture begins without: no
        # wait, and no second allocation beside the first one's room.
        exchange_workspace.make_spares()
        assert fakes.made == []
    finally:
        done.set()
        thread.join()
    exchange_workspace.make_spares()
    assert fakes.held() == [4096]


def test_no_spare_beside_a_capture_or_without_memory(
    fakes: _Fakes, monkeypatch: pytest.MonkeyPatch
) -> None:
    fakes.workspace(4096)
    fakes.no_memory = True
    exchange_workspace.make_spares()
    fakes.no_memory = False
    monkeypatch.setattr(exchange_workspace, "capture_may_be_active", lambda: True)
    exchange_workspace.keep_spare(_DEVICE, 32)
    exchange_workspace.make_spares()
    # Neither failed, and the lock is free again.
    assert fakes.made == [] and fakes.held_at_restore == []
    assert exchange_workspace._MAKING.acquire(blocking=False)
    exchange_workspace._MAKING.release()


def test_no_spare_where_synchronizing_calls_are_flagged(fakes: _Fakes) -> None:
    # The fill is waited for, which ``torch.cuda.set_sync_debug_mode`` warns
    # of or refuses: such a process captures as before, with the fill in
    # its graphs.
    fakes.sync_debug = 2
    fakes.workspace(4096)
    exchange_workspace.make_spares()
    assert fakes.made == [] and fakes.held() == []
    fakes.workspace(4096, capture=7)
    assert fakes.fills == [(4096, 0, False), (4096, 0, True)]


def test_a_devices_spares_go_before_a_workspace_fails_for_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spares = exchange_workspace._Workspaces()
    spares.spares[(None, (64, 1))] = torch.zeros(64, dtype=torch.uint8)
    spares.spares[(1, (64, 1))] = torch.zeros(64, dtype=torch.uint8)
    monkeypatch.setattr(exchange_workspace, "_SPARES", spares)
    empty = torch.empty
    held: list[int] = []
    short_by = [1]

    def short(*size: object, **kwargs: object) -> torch.Tensor:
        held.append(len(spares.spares))
        if len(held) <= short_by[0]:
            raise torch.OutOfMemoryError
        return empty(*size, **kwargs)  # type: ignore[call-overload]

    monkeypatch.setattr(torch, "empty", short)
    # (a CPU device stands for the failing one: its index is None)
    cpu = torch.device("cpu")
    workspace = exchange_workspace.new_exchange_workspace(cpu, 256, 128)
    assert held == [2, 1] and not workspace[128:].any()
    assert list(spares.spares) == [(1, (64, 1))]
    # With no spare of that device to give back, the failure is the
    # caller's, and no second attempt is made.
    held.clear()
    with pytest.raises(torch.OutOfMemoryError):
        exchange_workspace.new_exchange_workspace(cpu, 256, 128)
    assert held == [1] and list(spares.spares) == [(1, (64, 1))]


def test_the_eager_entries_stay_bounded(fakes: _Fakes) -> None:
    first = fakes.workspace(4096, stream=1, limit=2)
    for stream in (2, 3):
        fakes.workspace(4096, stream=stream, limit=2)
    assert len(getattr(fakes.kernel, _ATTRIBUTE)) == 2
    assert fakes.workspace(4096, stream=1, limit=2) is not first


def _matmul_layernorm(
    x: torch.Tensor, y: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    # This module's own kernel: a compiled module, and with it the kernel
    # object that owns the workspaces, is shared by every compile of one
    # function at one shape and config in a process, and these tests count
    # what their kernel holds.
    m, k = x.size()
    n = hl.specialize(y.size(1))
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m, n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, :])
        mean = acc.sum(dim=-1, keepdim=True) / n
        centered = acc - mean
        var = (centered * centered).sum(dim=-1, keepdim=True) / n
        normalized = centered * torch.rsqrt(var + 1e-5)
        out[tile_m, :] = (
            normalized * weight[:].to(torch.float32) + bias[:].to(torch.float32)
        ).to(out.dtype)
    return out


# Four row tiles of 64 rows over four column tiles: one ticket per column
# tile, so a launch advances every row tile's counter by the period, 4.  A
# partial is a tagged record of eight bytes.
_ROWS, _TILES, _SLABS, _PERIOD, _RECORD_BYTES = 64, 4, 2, 4, 8
_FIXUP_ATTRIBUTE = "_helion_mma_dag_fixup_workspace_cache"


def test_a_launch_on_the_per_thread_default_stream_holds_what_it_owns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A cache with a limit drops an eager workspace while a launch of its
    # stream may still read it.  Torch's allocator keeps the dropped block
    # for the stream's handle, which is one queue for every stream but
    # CUDA's per-thread default stream: there another thread could be
    # handed the block under the launch.  The launch holds its tensors
    # until an event recorded behind it has passed.
    class _Event:
        made: list[_Event] = []  # noqa: RUF012

        def __init__(self) -> None:
            self.passed = False
            self.stream: object = None
            _Event.made.append(self)

        def record(self, stream: object) -> None:
            self.stream = stream

        def query(self) -> bool:
            # (a call a capture cannot record)
            assert not (underway[0] or own[0])
            return self.passed

    @contextlib.contextmanager
    def outside_captures(*, wait: bool) -> Generator[bool, None, None]:
        yield not underway[0]

    @contextlib.contextmanager
    def other_threads_captures_ignored(mode: int) -> Generator[bool, None, None]:
        # (the mode in which an unseen capture of this thread does not bar
        # the question either)
        assert mode == paged_partition._RELAXED
        yield True

    current = [7]
    capturing = [False]
    # A capture underway somewhere in the process, or on this thread.
    underway = [False]
    own = [False]
    held: list[object] = []
    monkeypatch.setattr(exchange_workspace, "outside_captures", outside_captures)
    monkeypatch.setattr(exchange_workspace, "_capturing_on_any_device", lambda: own[0])
    monkeypatch.setattr(
        exchange_workspace,
        "_other_threads_captures_ignored",
        other_threads_captures_ignored,
    )
    monkeypatch.setattr(exchange_workspace, "_HELD", held)
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(
        torch.cuda, "ExternalStream", lambda handle, device: (handle, device)
    )
    monkeypatch.setattr(torch._C, "_cuda_getCurrentRawStream", lambda index: current[0])
    monkeypatch.setattr(
        exchange_workspace, "stream_capturing", lambda index, raw: capturing[0]
    )

    class _Workspace:
        device = _DEVICE

    def launch() -> weakref.ref[_Workspace]:
        # The launcher's tensor of one launch, dropped by every cache as the
        # launch returns.
        workspace = _Workspace()
        exchange_workspace.hold_through_launch((workspace,))  # type: ignore[arg-type]
        return weakref.ref(workspace)

    # An ordinary stream, and a capture on the per-thread one: nothing held.
    ordinary = launch()
    current[0] = PER_THREAD_STREAM
    capturing[0] = True
    captured = launch()
    gc.collect()
    assert ordinary() is None and captured() is None
    assert not held and not _Event.made
    # The per-thread default stream: held behind an event on that stream ...
    capturing[0] = False
    first = launch()
    gc.collect()
    assert first() is not None
    (event,) = _Event.made
    assert event.stream == (PER_THREAD_STREAM, _DEVICE)
    # ... through later launches, until its event has passed.
    second = launch()
    gc.collect()
    assert first() is not None and second() is not None
    event.passed = True
    third = launch()
    gc.collect()
    assert first() is None
    assert second() is not None and third() is not None
    assert len(held) == 2
    # A program that goes on without that stream keeps nothing: a launch on
    # an ordinary stream lets go of what has passed, unless a capture could
    # be affected by the question (one underway in the process, or this
    # thread's on any device) ...
    current[0] = 7
    _Event.made[1].passed = True
    for flag in (underway, own):
        flag[0] = True
        launch()
        assert exchange_workspace.new_exchange_workspace(
            torch.device("cpu"), 16, 0
        ).numel()
        gc.collect()
        assert second() is not None and len(held) == 2
        flag[0] = False
    launch()
    gc.collect()
    assert second() is None and third() is not None and len(held) == 1
    # ... and so does the next workspace's allocation, also the one that
    # runs out of memory: the retry finds the room of what it let go.
    _Event.made[2].passed = True
    assert exchange_workspace.new_exchange_workspace(torch.device("cpu"), 16, 0).numel()
    gc.collect()
    assert third() is None and not held
    current[0] = PER_THREAD_STREAM
    fourth = launch()
    empty, failed = torch.empty, []

    def out_of_memory_once(*args: object, **kwargs: object) -> torch.Tensor:
        if not failed:
            failed.append(len(held))
            _Event.made[3].passed = True
            raise torch.OutOfMemoryError
        return empty(*args, **kwargs)  # type: ignore[call-overload]

    monkeypatch.setattr(torch, "empty", out_of_memory_once)
    assert exchange_workspace.new_exchange_workspace(torch.device("cpu"), 16, 0).numel()
    gc.collect()
    assert failed == [1] and fourth() is None and not held


class _Fixup:
    """The fixup kernel of this module, compiled and launched once: its
    arguments, its result, the kernel object that owns its workspaces and
    its eager workspace."""

    def __init__(self) -> None:
        torch.manual_seed(0)
        m, k, n = 4 * _ROWS, 256, _TILES * 256
        device = torch.device("cuda")
        self.args = (
            torch.randn((m, k), device=device, dtype=torch.float16),
            torch.randn((k, n), device=device, dtype=torch.float16),
            torch.randn((n,), device=device, dtype=torch.float16),
            torch.randn((n,), device=device, dtype=torch.float16),
        )
        bound = helion.kernel(
            _matmul_layernorm, backend="cute", static_shapes=True
        ).bind(self.args)
        config = helion.Config(
            block_sizes=[_ROWS, 64],
            cute_mma_dag="tcgen05",
            cute_mma_dag_warps=4,
            cute_mma_dag_stages=2,
            cute_mma_dag_cluster=_TILES,
            cute_mma_dag_split="fixup",
        )
        self.fn = bound.compile_config(bound.config_spec.normalized_config(config))
        self.kernel = self.fn.__globals__["_helion__matmul_layernorm"]
        self.expected = self.fn(*self.args).clone()
        torch.cuda.synchronize()
        (self.eager,) = getattr(self.kernel, _FIXUP_ATTRIBUTE).values()
        self.key = _in_use(self.eager)

    def captured(self) -> list[torch.Tensor]:
        return _captured(self.kernel, _FIXUP_ATTRIBUTE)

    def replay_matches(self, graph: torch.cuda.CUDAGraph, out: torch.Tensor) -> None:
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, self.expected)


_FIXUP: list[_Fixup] = []


def _fixup() -> _Fixup:
    if not _FIXUP:
        _FIXUP.append(_Fixup())
    return _FIXUP[0]


def _captured(kernel: object, attribute: str) -> list[torch.Tensor]:
    return [
        workspace
        for key, workspace in getattr(kernel, attribute).items()
        if key[-1] is not None
    ]


def _in_use(eager: torch.Tensor) -> tuple[int | None, tuple[int, int]]:
    """The key of ``eager``'s spare, with its size the newest of those the
    next capture gets spares for: where its launch put it, until the
    launches of other modules' tests in this process came after it."""
    exchange_workspace._use(eager.device, eager.numel())
    return (eager.device.index, (eager.numel(), 1))


def _counters(workspace: torch.Tensor, row_tiles: int = 4) -> list[int]:
    partial_bytes = _SLABS * _TILES * row_tiles * _ROWS * _RECORD_BYTES
    return workspace[partial_bytes:][: row_tiles * 4].view(torch.int32).tolist()


@_GPU
@pytest.mark.cuda
def test_a_managed_capture_begins_with_a_spare_and_replays_no_fill() -> None:
    fixup = _fixup()
    key = _in_use(fixup.eager)
    spares = exchange_workspace._SPARES.spares
    before = len(fixup.captured())
    with launcher_module.cute_cuda_graph() as graph:
        captured = fixup.fn(*fixup.args)
    (owned,) = fixup.captured()[before:]
    # The capture took the spare its start had made.
    assert owned is not fixup.eager and key not in spares
    for replay in range(1, 4):
        fixup.replay_matches(graph, captured)
        # A fill in the graph would put the counters back before each launch.
        assert _counters(owned) == [replay * _PERIOD] * 4
    assert torch.equal(fixup.fn(*fixup.args), fixup.expected)
    # No launch made one; the next capture begins with the next. (Under
    # another name: a graph that dies inside a capture invalidates it, in
    # PyTorch as here.)
    assert key not in spares
    with launcher_module.cute_cuda_graph() as second:
        recaptured = fixup.fn(*fixup.args)
    again = fixup.captured()[-1]
    assert again is not owned
    for replay in range(1, 3):
        fixup.replay_matches(second, recaptured)
        assert _counters(again) == [replay * _PERIOD] * 4
    fixup.replay_matches(graph, captured)


@_GPU
@pytest.mark.cuda
def test_the_holds_go_inside_this_threads_raw_capture_on_another_stream() -> None:
    # A raw capture of this thread on a stream that is no longer current is
    # one the launcher does not see.  Asked in the thread-local mode, the
    # question whether a held launch has passed was refused there and the
    # default-mode capture was lost; it is asked in the relaxed mode.
    fixup = _fixup()
    own = tuple(arg.clone() for arg in fixup.args)
    torch.cuda.current_stream().synchronize()
    with torch.cuda.stream(torch.cuda.ExternalStream(PER_THREAD_STREAM)):
        out = fixup.fn(*own)
        torch.cuda.current_stream().synchronize()
    assert torch.equal(out, fixup.expected)
    assert exchange_workspace._HELD
    capturing, other = torch.cuda.Stream(), torch.cuda.Stream()
    ones = torch.ones(8, device=out.device)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=capturing):
        doubled = ones * 2 + 1
        with torch.cuda.stream(other):
            assert exchange_workspace.release_passed_holds()
        tripled = doubled * 3
    assert not exchange_workspace._HELD
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(tripled, torch.full_like(ones, 9.0))


@_GPU
@pytest.mark.cuda
def test_a_raw_capture_adopts_a_spare_only_where_one_waits() -> None:
    fixup = _fixup()
    key = _in_use(fixup.eager)
    spares = exchange_workspace._SPARES.spares
    # As the start of a ``cute_cuda_graph`` capture leaves one, for a
    # capture it does not see begin.
    exchange_workspace.make_spares()
    spare = spares[key]
    assert spare is not fixup.eager and not spare.any()
    first = torch.cuda.CUDAGraph()
    with torch.cuda.graph(first):
        captured = fixup.fn(*fixup.args)
    assert fixup.captured()[-1] is spare
    for replay in range(1, 3):
        fixup.replay_matches(first, captured)
        assert _counters(spare) == [replay * _PERIOD] * 4
    # Nothing saw that capture, and a relaunch looks for nothing.
    assert torch.equal(fixup.fn(*fixup.args), fixup.expected)
    assert key not in spares
    second = torch.cuda.CUDAGraph()
    with torch.cuda.graph(second):
        again = fixup.fn(*fixup.args)
    filled = fixup.captured()[-1]
    assert filled is not spare
    for _ in range(2):
        fixup.replay_matches(second, again)
        # The graph's fill puts the counters back ahead of every launch.
        assert _counters(filled) == [_PERIOD] * 4
    fixup.replay_matches(first, captured)


@_GPU
@pytest.mark.cuda
def test_a_split_k_capture_begins_with_a_spare() -> None:
    torch.manual_seed(0)
    device = torch.device("cuda")
    a = torch.randn(256, 16384, device=device, dtype=torch.bfloat16)
    b = torch.randn(16384, 256, device=device, dtype=torch.bfloat16)
    expected = (a.float() @ b.float()).to(a.dtype)
    bound = _gemm.bind((a, b))
    bound.set_config(
        helion.Config(
            block_sizes=[128, 128, 64],
            indexing=["tensor_descriptor"] * 3,
            pid_type="flat",
            tcgen05_cluster_m=1,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=4,
            l2_groupings=[1],
            tcgen05_split_k=4,
        )
    )
    for _ in range(2):
        torch.testing.assert_close(bound(a, b), expected, rtol=1e-2, atol=1e-1)
    run = bound._run
    assert run is not None
    kernel = run.__globals__[f"_helion_{bound.kernel.name}"]
    attribute = "_helion_tcgen05_split_k_workspace_cache"
    eager = next(iter(getattr(kernel, attribute).values()))
    key = _in_use(eager)
    before = len(_captured(kernel, attribute))
    with launcher_module.cute_cuda_graph() as graph:
        captured = bound(a, b)
    (owned,) = _captured(kernel, attribute)[before:]
    assert owned is not eager and key not in exchange_workspace._SPARES.spares
    # Four output tiles of four splits: the counters behind the partials
    # grow by a period of 4 with every replay.
    counters = owned[4 * 4 * 128 * 128 * 4 :][:16].view(torch.int32)
    for replay in range(1, 4):
        captured.zero_()
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(captured, expected, rtol=1e-2, atol=1e-1)
        assert counters.tolist() == [replay * 4] * 4


@_GPU
@pytest.mark.cuda
@pytest.mark.filterwarnings("ignore:The CUDA Graph is empty")
def test_a_capture_begins_behind_its_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    assert exchange_workspace.make_spares in launch_caches._BEFORE_CAPTURE
    seen: list[tuple[bool, bool]] = []

    def begins() -> None:
        # Ahead of the count and the begin: the thread may still allocate
        # and wait.
        seen.append(
            (
                launch_caches.capture_may_be_active(),
                torch.cuda.is_current_stream_capturing(),
            )
        )

    monkeypatch.setattr(
        launch_caches, "_BEFORE_CAPTURE", [*launch_caches._BEFORE_CAPTURE, begins]
    )
    with launcher_module.cute_cuda_graph():
        assert seen == [(False, False)]
        assert launch_caches.capture_may_be_active()
    assert seen == [(False, False)]
