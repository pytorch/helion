"""The CuTe launcher's table of fast relaunch states, one per launch metadata.

CPU stand-ins: each state is a real ``CuteFastRelaunch`` over CPU tensors
whose executor records the launches it serves; the marshalled path and the
build are stubs that count what they do and add set costs to a running total
(``_Launches.now``), so a test can compare what a launch sequence spends with
what it spent before there was a table.  The table's policy reads no clock.
``test_cute_fast_relaunch.py`` launches real kernels.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import struct
import threading
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from unittest.mock import patch

import pytest
import torch

from helion import exc
from helion.runtime.cute import compile_cache
from helion.runtime.cute import launch_caches
from helion.runtime.cute import launcher
from helion.runtime.cute.arg_signature import ArgSignature
from helion.runtime.cute.fast_relaunch import CuteFastRelaunch
from helion.runtime.cute.fast_relaunch import FastRelaunchTable
from helion.runtime.cute.fast_relaunch import PackedLaunch
from helion.runtime.cute.fast_relaunch import _Slot
from helion.runtime.cute.fast_relaunch import alignment_test
from helion.runtime.cute.fast_relaunch import cxx_tensor_guards
from helion.runtime.cute.fast_relaunch import launch_key
from helion.runtime.cute.host_wrappers.mma_dag import MmaDagAliasGuard

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator

pytestmark = pytest.mark.cpu_only

BLOCK = {"block": (32, 1, 1)}
# The stand-in costs of a marshalled launch and of a build, which the tests
# add up to compare launch sequences with the parent's all-marshalled cost.
MARSHAL = 100
BUILD = 400
FULL = FastRelaunchTable.FULL_LAUNCH
REPEAT = FastRelaunchTable.REPEAT_LAUNCH
# The launches on the full marshalled path that build a metadata's state,
# and those that build one whose build JITs a C-API twin.
AFTER = -(-FastRelaunchTable.BUILD_AFTER // FULL)
AFTER_JIT = -(-FastRelaunchTable.BUILD_AFTER_JIT // FULL)
# Those that the last-launch entry serves.
AFTER_REPEAT = -(-FastRelaunchTable.BUILD_AFTER // REPEAT)


class _Executor:
    """A non-C-API executor: the relaunch hands it its marshalled arguments,
    and it records which state launched what."""

    def __init__(self, label: object, launched: list[tuple[object, int]]) -> None:
        self.label = label
        self.launched = launched

    def run_compiled_program(self, exe_args: list[object]) -> str:
        self.launched.append((self.label, cast("int", exe_args[0])))
        return "relaunched"


def _signature(args: tuple[object, ...]) -> ArgSignature:
    return ArgSignature.build(args, (), lambda tensor: None)


def _state(
    args: tuple[object, ...],
    grid: tuple[int, int, int],
    launched: list[tuple[object, int]],
    *,
    block: tuple[int, int, int] = BLOCK["block"],
    alias_plan: dict[str, object] | None = None,
    cxx: bool = False,
    packed: bool = False,
) -> CuteFastRelaunch:
    """The state ``_cute_build_fast_relaunch`` would build for this launch:
    every tensor's metadata and alignment pinned, every scalar's value, the
    grid and block; its executor is labelled with the first tensor's shape
    and alignment.  ``cxx``: with the real C++ tensor guard
    (``cxx_tensor_guards``) of the launch's CPU tensors.  ``packed``: with a
    packed C-API launch, whose entry records the launch as the executor
    does (it returns None), so that a state with the C++ guard and without
    an alias guard relaunches on straight-line code (``compile_relaunch``)."""
    signature = _signature(args)
    tensors = signature.tensors
    tensor_guards = tuple(fact.fastpath_guard(fact.alignment) for fact in tensors)
    label = (tensors[0].shape, tensors[0].alignment)
    cxx_guards = None
    if cxx:
        cxx_guards = cxx_tensor_guards(args, tensor_guards)
        assert cxx_guards is not None
    return CuteFastRelaunch(
        executor=_Executor(label, launched),
        exe_args=[0] * (len(tensors) + 1),
        tensor_guards=tensor_guards,
        scalar_guards=tuple(fact.guard() for fact in signature.scalars),
        constexpr_flags=(),
        tensor_slots=tuple(
            (fact.index, position, None) for position, fact in enumerate(tensors)
        ),
        by_ref_writers=[],
        by_val_slots=[len(tensors)],
        arg_count=len(args),
        grid=grid,
        block=block,
        compile_options=None,
        device_index=0,
        last_raw=0,
        keepalive=(),
        alias_guard=None if alias_plan is None else MmaDagAliasGuard(alias_plan, args),
        packed_launch=None
        if not packed
        else PackedLaunch(
            packed_args=[0] * (len(tensors) + 1),
            capi_func=lambda packed_args: launched.append((label, packed_args[0])),
            cuda_result=None,
            cuda_error=None,
        ),
        cxx_guards=cxx_guards,
    )


@dataclass
class _Wrapper:
    """A compiled wrapper: whether a build for it JITs a C-API twin
    (``CompiledCuteLauncher.jits_capi_function``)."""

    jits: bool


class _Launches:
    """A kernel object launched through ``default_cute_launcher``.  The
    marshalled path is stubbed: it adds ``marshal_ns`` to ``now``, sets a
    last-launch entry and offers the launch to
    ``_cute_maybe_build_fastpath``, as the real one does; with ``repeat``
    set, a launch of the metadata of the last-launch entry is served by that
    entry instead, which it leaves in place, and adds ``repeat_ns``.  The
    build (``_cute_build_fast_relaunch``) adds ``build_ns`` (and ``twin_ns``
    for a wrapper whose C-API twin it JITs) and returns ``_state``, or None
    for the shapes in ``refused``, or raises ``raising`` for the shapes in
    ``raises``.  ``baked``: each shape (and alignment class) has a wrapper
    of its own, else one wrapper serves every shape.  ``twin``: the wrappers
    start without their C-API twin.  ``staged``: every launch's first
    operand is staged (``_cute_stage_under_aligned_operands``) into an
    aligned copy.  A state's ``wrapper_ready`` answers whether the
    marshalled path has launched its shape at the alignment classes asked
    (``loaded``), through a wrapper whose twin a build would not JIT.
    ``cxx`` and ``packed``: the states are built with the real C++ tensor
    guard, and with a packed C-API launch as well (``_state``)."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        alias_plan: dict[str, object] | None = None,
        twin: bool = False,
        baked: bool = False,
        cxx: bool = False,
        packed: bool = False,
    ) -> None:
        self.kernel = SimpleNamespace(_helion_cute_param_constexpr=())
        self.now = 0
        self.marshal_ns = MARSHAL
        self.repeat_ns = MARSHAL // 2
        self.build_ns = BUILD
        self.twin_ns = 30 * BUILD
        self.twin = twin
        self.baked = baked
        self.repeat = False
        self.wrappers: dict[object, _Wrapper] = {}
        self.loaded: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
        self.launched: list[tuple[object, int]] = []
        self.marshalled: list[tuple[int, ...]] = []
        self.repeated = 0
        self.builds: list[tuple[int, ...]] = []
        self.refused: set[tuple[int, ...]] = set()
        self.raises: set[tuple[int, ...]] = set()
        self.raising: BaseException = KeyboardInterrupt()
        self.staged = False
        self.capturing = False
        self.entry_matches = True
        self.alias_plan = alias_plan
        self.cxx = cxx
        self.packed = packed
        # (An earlier test of the process may have initialized CUDA.)
        monkeypatch.setattr(launcher, "_ensure_cuda_context", lambda: None)
        monkeypatch.setattr(launcher, "_launch_cute_marshalled", self._marshalled)
        monkeypatch.setattr(launcher, "_cute_build_fast_relaunch", self._build)
        monkeypatch.setattr(
            launcher,
            "_cute_jits_capi_function",
            lambda compiled: getattr(compiled, "jits", False),
        )
        monkeypatch.setattr(launcher, "_cute_last_launch_cache_entry", self._entry)
        monkeypatch.setattr(launcher, "_cute_stage_under_aligned_operands", self._stage)
        monkeypatch.setattr(
            torch.cuda, "is_current_stream_capturing", lambda: self.capturing
        )
        # (CPU-only torch builds lack the accessor the relaunch samples.)
        monkeypatch.setattr(
            torch._C, "_cuda_getCurrentRawStream", lambda device: 0xD00, raising=False
        )

    def _wrapper(self, args: tuple[object, ...]) -> _Wrapper:
        first = cast("torch.Tensor", args[0])
        shape = (_shape(args), min(16, first.data_ptr() & -first.data_ptr()))
        if not self.baked:
            shape = ()
        if shape not in self.wrappers:
            self.wrappers[shape] = _Wrapper(self.twin)
        return self.wrappers[shape]

    def _stage(
        self, kernel: object, args: tuple[object, ...]
    ) -> tuple[tuple[object, ...], list[tuple[torch.Tensor, torch.Tensor]]] | None:
        if not self.staged:
            return None
        first = cast("torch.Tensor", args[0])
        copy = first.clone()
        return (copy, *args[1:]), [(first, copy)]

    def _marshalled(
        self,
        kernel: object,
        args: tuple[object, ...],
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        compile_options: str | None,
    ) -> str:
        self.marshalled.append(_shape(args))
        key = launch_key(args, grid, block, compile_options)
        entry = getattr(kernel, launch_caches.LAST_LAUNCH_CACHE_ATTRIBUTE, None)
        if self.repeat and entry is not None and entry.key == key:
            self.now += self.repeat_ns
            self.repeated += 1
            return "marshalled"
        self.now += self.marshal_ns
        if self.staged:
            # What the copy-back then writes to the caller's operand.
            cast("torch.Tensor", args[0]).fill_(7.0)
        compiled = self._wrapper(args)
        self.loaded.add((_shape(args), _classes(args)))
        setattr(
            kernel,
            launch_caches.LAST_LAUNCH_CACHE_ATTRIBUTE,
            SimpleNamespace(launch=None, compiled=compiled, key=key),
        )
        launcher._cute_maybe_build_fastpath(
            kernel,
            args,
            grid,
            block,
            compile_options,
            cast("Any", None),
            compiled,
            signature=_signature(args),
        )
        return "marshalled"

    def _entry(self, kernel: object, *rest: object) -> object:
        """The last-launch entry, when it is this launch's."""
        if not self.entry_matches:
            return None
        return getattr(kernel, launch_caches.LAST_LAUNCH_CACHE_ATTRIBUTE)

    def _build(
        self,
        kernel: object,
        args: tuple[object, ...],
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        compile_options: str | None,
        launch: object,
        compiled: object,
        **kwargs: object,
    ) -> CuteFastRelaunch | None:
        self.builds.append(_shape(args))
        self.now += self.build_ns
        if isinstance(compiled, _Wrapper) and compiled.jits:
            self.now += self.twin_ns
            compiled.jits = False
        if _shape(args) in self.raises:
            raise self.raising
        if _shape(args) in self.refused:
            return None
        state = _state(
            args,
            grid,
            self.launched,
            block=block,
            alias_plan=self.alias_plan,
            cxx=self.cxx,
            packed=self.packed,
        )
        state.context = launcher._ensure_cuda_context()
        shape = _shape(args)
        state.wrapper_ready = lambda classes: self._ready(shape, classes)
        return state

    def _ready(self, shape: tuple[int, ...], classes: tuple[int, ...]) -> bool:
        """``wrapper_ready`` of a state of ``shape``: the marshalled path
        has launched the shape at the alignment ``classes``, through a
        wrapper whose C-API twin a build would not JIT."""
        if (shape, classes) not in self.loaded:
            return False
        wrapper = self.wrappers.get((shape, classes[0]) if self.baked else ())
        return wrapper is not None and not wrapper.jits

    def __call__(self, *args: object, **kwargs: object) -> object:
        first = cast("torch.Tensor", args[0])
        return launcher.default_cute_launcher(
            self.kernel, (first.size(0),), *args, **(kwargs or BLOCK)
        )

    @property
    def current(self) -> object:
        return getattr(self.kernel, launch_caches.FASTPATH_ATTRIBUTE, None)

    @property
    def table(self) -> FastRelaunchTable:
        return getattr(self.kernel, launch_caches.FASTPATHS_ATTRIBUTE)

    def states(self) -> list[tuple[int, ...]]:
        """The first tensor's shape of each state, the next eviction
        candidate first."""
        return [state.tensor_guards[0][4] for state in self.table.states]


class _OnDevice(torch.Tensor):
    """A CPU tensor that reports another device: a stand-in for a tensor on
    another CUDA device, whose index the key and the guards read."""

    reported: torch.device

    @property
    def device(self) -> torch.device:  # pyrefly: ignore[bad-override]
        return self.reported


def _on_device(tensor: torch.Tensor, index: int) -> torch.Tensor:
    """``tensor`` reporting device ``cuda:<index>``."""
    standin = cast("_OnDevice", torch.Tensor._make_subclass(_OnDevice, tensor))
    standin.reported = torch.device("cuda", index)
    return standin


def _shape(args: tuple[object, ...]) -> tuple[int, ...]:
    return tuple(cast("torch.Tensor", args[0]).shape)


def _classes(args: tuple[object, ...]) -> tuple[int, ...]:
    """The alignment class of each tensor's pointer (its lowest set bit, at
    most 16 bytes), as the launch key holds them."""
    return tuple(
        min(16, pointer & -pointer) if (pointer := arg.data_ptr()) else 16
        for arg in args
        if isinstance(arg, torch.Tensor)
    )


def _args(rows: int, scale: int = 1) -> tuple[object, ...]:
    """A launch: a tensor of ``rows`` rows (the grid), its output, a scalar."""
    x = torch.empty(rows, 4)
    return (x, torch.empty_like(x), scale)


def _key(args: tuple[object, ...], **kwargs: object) -> tuple[object, ...]:
    """The launch key of ``launch(*args)`` with the harness's grid and
    block."""
    block = cast("tuple[int, int, int]", kwargs.get("block", BLOCK["block"]))
    key = launch_key(args, (_shape(args)[0], 1, 1), block, None)
    assert key is not None
    return key


def _build_states(launch: _Launches, *rows: int) -> None:
    """Launch each of ``rows`` until its metadata has a state: once for the
    kernel's first launch, ``BUILD_AFTER`` times for any other."""
    for count in rows:
        builds = len(launch.builds)
        for _ in range(AFTER_JIT):
            assert launch(*_args(count)) == "marshalled"
            if len(launch.builds) > builds:
                break
        assert len(launch.builds) == builds + 1, count


def _launch_until_paused(launch: _Launches, rows: Iterator[int]) -> None:
    """Launch fresh metadata, each ``BUILD_AFTER`` times (which builds its
    state, never to serve), until the table pauses."""
    for _ in range(1000):
        if launch.table.pause:
            return
        row = next(rows)
        for _ in range(AFTER):
            launch(*_args(row))
    raise AssertionError("the table never paused")


def test_each_metadata_relaunches_through_its_own_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first launch builds its state at once; another metadata builds
    one on its ``BUILD_AFTER``-th marshalled launch, and the new state is
    kept, not made current.  From then on every launch at either shape, of
    fresh tensors, is relaunched by its own state, found by the launch's
    key, and the one that served last is tried first."""
    launch = _Launches(monkeypatch)
    assert launch(*_args(8)) == "marshalled"
    assert launch.states() == [(8, 4)] and launch.current is launch.table.states[0]
    assert launch(*_args(8)) == "relaunched"
    for _ in range(AFTER - 1):
        assert launch(*_args(16)) == "marshalled"
    assert launch.builds == [(8, 4)]
    assert launch.table.counts == {hash(_key(_args(16))): (AFTER - 1) * FULL}
    assert launch(*_args(16)) == "marshalled"
    assert launch.builds == [(8, 4), (16, 4)]
    assert launch.states() == [(8, 4), (16, 4)] and not launch.table.counts
    first, second = launch.table.states
    assert launch.current is first
    marshalled = list(launch.marshalled)
    launch.launched.clear()
    for rows in (16, 16, 8, 16, 8, 8):
        args = _args(rows)
        assert launch(*args) == "relaunched"
        assert launch.launched[-1] == (((rows, 4), 16), args[0].data_ptr())
        assert launch.current is (first if rows == 8 else second)
    assert launch.marshalled == marshalled
    # The current state recorded the launch as the host code spells it, so it
    # serves before the entry normalizes the launch.
    with patch.object(
        launcher,
        "_default_cute_launcher_normalized",
        side_effect=AssertionError("the launch was normalized"),
    ):
        assert launch(*_args(8)) == "relaunched"
    # Spellings that no state recorded normalize to the same launch: the
    # current state serves them, or another state, found by its key: another
    # grid tuple, and another block tuple.
    for rows in (8, 16, 8):
        for spelling in (((rows, 1, 1), BLOCK), ((rows,), {"block": (32,)})):
            args = _args(rows)
            assert (
                launcher.default_cute_launcher(
                    launch.kernel, spelling[0], *args, **spelling[1]
                )
                == "relaunched"
            )
            assert launch.launched[-1] == (((rows, 4), 16), args[0].data_ptr())
    assert launch.marshalled == marshalled
    assert launch(*_args(24)) == "marshalled"
    assert len(launch.table.states) == 2 and launch.table.counts
    # Dropping the relaunch state forgets the table; the next launch starts
    # a new one.
    launch_caches.drop_relaunch_state(launch.kernel)
    assert launch(*_args(16)) == "marshalled"
    assert launch.states() == [(16, 4)]


def test_a_metadata_pays_at_most_one_build_before_its_launches_are_relaunched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Metadata launched k times in a row and never again: those launched
    fewer than ``BUILD_AFTER`` times build nothing and cost what they did
    before there was a table (every launch marshalled); at ``BUILD_AFTER``
    a metadata has paid one build on top, and every later launch of it is
    relaunched."""
    for k in (1, 2, AFTER - 1, AFTER, AFTER + 1, 2 * AFTER, 4 * AFTER):
        launch = _Launches(monkeypatch)
        launch(*_args(1000))
        start = launch.now
        for rows in range(1, 21):
            for _ in range(k):
                launch(*_args(rows))
        built = k >= AFTER
        assert len(launch.builds) == 1 + (20 if built else 0), k
        assert launch.now - start == 20 * (
            min(k, AFTER) * MARSHAL + (BUILD if built else 0)
        ), k
        assert len(launch.launched) == 20 * max(0, k - AFTER), k


def test_a_launch_the_last_launch_entry_serves_counts_for_less(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A launch on the full marshalled path counts ``FULL_LAUNCH`` toward its
    metadata's state, one that the last-launch entry serves (the same tensors
    again) ``REPEAT_LAUNCH``: a metadata relaunched k times with its tensors
    builds its state once the launches weigh ``BUILD_AFTER``, after more
    launches than one of fresh tensors, as such launches cost less.  Below
    that it costs what it did before there was a table; at it, one build on
    top, and every later launch of it is relaunched."""
    first = 1 + -(-(FastRelaunchTable.BUILD_AFTER - FULL) // REPEAT)
    assert first > AFTER
    for k in (1, AFTER, first - 1, first, first + 1, 2 * first):
        launch = _Launches(monkeypatch)
        launch.repeat = True
        launch(*_args(1000))
        start = launch.now
        for rows in range(1, 21):
            args = _args(rows)
            for _ in range(k):
                launch(*args)
        built = k >= first
        assert len(launch.builds) == 1 + (20 if built else 0), k
        launches = min(k, first)
        assert launch.repeated == 20 * (launches - 1), k
        assert launch.now - start == 20 * (
            MARSHAL + (launches - 1) * launch.repeat_ns + (BUILD if built else 0)
        ), k
        assert len(launch.launched) == 20 * max(0, k - first), k
    assert not launch.table.counts


def test_counts_are_kept_per_exact_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    """A metadata's state waits for its own ``BUILD_AFTER`` marshalled
    launches: launches of metadata that differ from it only in what the
    sizes and scalar values leave out (dtype, strides, pointer alignment,
    ``True`` for ``1``) count for themselves, and a metadata launched once
    is never built."""
    launch = _Launches(monkeypatch)
    x, out = torch.empty(8, 4), torch.empty(8, 4)
    launch(x, out, 1)
    siblings = [
        (x.double(), out.double(), 1),
        (torch.empty(8, 8)[:, :4], out, 1),
        (torch.empty(8 * 4 + 1)[1:].view(8, 4), out, 1),
        (x, out, True),
        (x, out, 1.0),
    ]
    for _ in range(AFTER - 1):
        for args in siblings:
            assert launch(*args) == "marshalled"
    assert len(launch.builds) == 1
    assert sorted(launch.table.counts.values()) == [(AFTER - 1) * FULL] * len(siblings)
    fresh = (torch.empty(8 * 4 + 2)[2:].view(8, 4), out, 1)
    assert launch(*fresh) == "marshalled" and len(launch.builds) == 1
    for args in siblings:
        assert launch(*args) == "marshalled"
        assert launch(*args) == "relaunched"
    assert len(launch.builds) == 1 + len(siblings)


def test_a_build_that_jits_a_capi_twin_waits_for_its_own_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A wrapper that bakes the layout of each shape has a C-API twin to
    JIT per shape, so a new shape gets its state on its
    ``BUILD_AFTER_JIT``-th marshalled launch; one wrapper serving every
    shape JITed its twin with the kernel's first state, and its shapes get
    theirs on their ``BUILD_AFTER``-th."""
    launch = _Launches(monkeypatch, twin=True, baked=True)
    launch(*_args(8))
    assert launch.builds == [(8, 4)] and launch.now == MARSHAL + BUILD + launch.twin_ns
    for _ in range(AFTER_JIT - 1):
        assert launch(*_args(16)) == "marshalled"
    wrapper = launch.wrappers[((16, 4), 16)]
    assert launch.builds == [(8, 4)] and wrapper.jits
    assert launch(*_args(16)) == "marshalled"
    assert launch.builds == [(8, 4), (16, 4)] and not wrapper.jits
    assert launch(*_args(16)) == "relaunched"
    launch = _Launches(monkeypatch, twin=True)
    launch(*_args(8))
    _build_states(launch, 16)
    assert launch.marshalled.count((16, 4)) == AFTER


def test_the_policy_builds_at_the_launch_counts_it_was_measured_at(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The launch counts that the policy's costs were measured at, as
    numbers rather than from the constants: a metadata's state follows its
    68th launch on the full marshalled path (so a prefill shape of a
    64-layer model, launched once per layer, builds none), its 269th launch
    of the same tensors (the first on the full
    path), and its 1536th full-path launch when the build JITs a C-API
    twin.  The other constants as numbers too."""
    for kind, launches in (("full", 68), ("repeat", 269), ("twin", 1536)):
        launch = _Launches(monkeypatch, twin=kind == "twin", baked=kind == "twin")
        launch.repeat = kind == "repeat"
        launch(*_args(1000))
        builds = len(launch.builds)
        for _ in range(launches - 1):
            assert launch(*_args(8)) == "marshalled"
        assert len(launch.builds) == builds, kind
        assert launch(*_args(8)) == "marshalled"
        assert len(launch.builds) == builds + 1, kind
        assert launch(*_args(8)) == "relaunched"
    assert (
        FastRelaunchTable.COUNTS,
        FastRelaunchTable.PAUSE_AFTER,
        FastRelaunchTable.PAUSE_LAUNCHES,
        FastRelaunchTable.PAUSE_DOUBLINGS,
        launch_caches.FAST_RELAUNCH_STATE_LIMIT,
    ) == (256, 16, 4096, 4, 64)


def test_the_count_map_keeps_the_most_recently_launched_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Never-repeating metadata cost a count each and build nothing; the
    table counts at most ``COUNTS`` metadata, forgetting the least recently
    launched, so a metadata launched again before ``COUNTS`` others keeps
    its count."""
    counts = FastRelaunchTable.COUNTS
    launch = _Launches(monkeypatch)
    launch(*_args(1))
    for rows in range(2, 2 + 3 * counts):
        assert launch(*_args(rows)) == "marshalled"
    table = launch.table
    assert len(table.counts) == counts and set(table.counts.values()) == {FULL}
    assert len(launch.builds) == 1
    assert list(table.counts)[-1] == hash(_key(_args(1 + 3 * counts)))
    for others in (counts - 1, counts):
        recurring = 10_000 + others
        for _ in range(AFTER - 1):
            launch(*_args(recurring))
        for rows in range(20_000, 20_000 + others):
            launch(*_args(rows))
        builds = len(launch.builds)
        launch(*_args(recurring))
        assert len(launch.builds) == builds + (others < counts), others
    # A launch makes its metadata the most recently launched: launched
    # again after ``COUNTS - 1`` others, it outlasts ``COUNTS - 1`` more.
    for batch in (30_000, 40_000):
        launch(*_args(99))
        for rows in range(batch, batch + counts - 1):
            launch(*_args(rows))
    assert table.counts[hash(_key(_args(99)))] == 2 * FULL


def test_the_table_keeps_its_bound_and_the_current_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """At most ``limit`` states: an addition evicts the oldest state that is
    neither the kernel's current one nor referenced (served through the
    table since an eviction last passed over it); a referenced state is
    passed over once and goes behind the others."""
    monkeypatch.setattr(launcher, "_FAST_RELAUNCH_STATE_LIMIT", 3)
    launch = _Launches(monkeypatch)
    _build_states(launch, 8, 16, 24)
    assert launch.states() == [(8, 4), (16, 4), (24, 4)]
    launch(*_args(24))  # 24 and 8 serve through the table; 24 is current
    launch(*_args(8))
    launch(*_args(24))
    _build_states(launch, 32)  # 8 is passed over (and moved behind), 16 evicted
    assert launch.states() == [(24, 4), (8, 4), (32, 4)]
    assert launch.table.unserved == 1  # 16 never served
    assert launch(*_args(16)) == "marshalled"
    # 24 is current; 8, the kernel's first state, served as its current one:
    # its eviction does not count.
    _build_states(launch, 40)
    assert launch.states() == [(24, 4), (32, 4), (40, 4)]
    assert launch.table.unserved == 1
    assert launch(*_args(40)) == "relaunched"  # 40 is current
    _build_states(launch, 48)  # 24 passed over, 32 evicted (it never served)
    assert launch.states() == [(40, 4), (24, 4), (48, 4)]
    assert launch.table.unserved == 2
    # Every other state referenced: the eviction passes over each once and
    # then evicts the oldest; never the current one.
    for rows in (48, 24, 40):
        assert launch(*_args(rows)) == "relaunched"
    _build_states(launch, 56)
    assert launch.states() == [(40, 4), (48, 4), (56, 4)]
    assert launch.current is launch.table.states[0]
    assert launch.table.unserved == 2


def test_the_first_state_served_from_the_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The kernel's first state is its current one from its build: evicted
    without ever being found through the table, it does not count as a
    state that never served."""
    monkeypatch.setattr(launcher, "_FAST_RELAUNCH_STATE_LIMIT", 3)
    launch = _Launches(monkeypatch)
    _build_states(launch, 8, 16, 24)
    launch(*_args(16))
    launch(*_args(24))
    _build_states(launch, 32)  # 8, never found through the table, evicted
    assert launch.states() == [(16, 4), (24, 4), (32, 4)]
    assert launch.table.unserved == 0


def test_states_evicted_unserved_pause_building(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Metadata launched exactly ``BUILD_AFTER`` times and never again get
    states that never serve.  Once the table is full their evictions count,
    and at ``PAUSE_AFTER`` of them building and counting pause for
    ``PAUSE_LAUNCHES`` marshalled launches, twice as long after each pause
    with no new state serving in between, up to ``2 ** PAUSE_DOUBLINGS``
    times; the states keep serving.  The first launch that a new state
    serves resets the doubling."""
    monkeypatch.setattr(launcher, "_FAST_RELAUNCH_STATE_LIMIT", 4)
    monkeypatch.setattr(FastRelaunchTable, "PAUSE_AFTER", 2)
    monkeypatch.setattr(FastRelaunchTable, "PAUSE_LAUNCHES", 3 * AFTER)
    launch = _Launches(monkeypatch)
    launch(*_args(1))
    table = launch.table
    rows = iter(range(10, 1 << 20))
    pauses = []
    builds_per_pause = []
    for _ in range(7):
        builds = len(launch.builds)
        _launch_until_paused(launch, rows)
        pauses.append(table.pause)
        builds_per_pause.append(len(launch.builds) - builds)
        builds = len(launch.builds)
        assert launch(*_args(1)) == "relaunched"
        for _ in range(table.pause):
            launch(*_args(next(rows)))
        assert not table.pause
        assert len(launch.builds) == builds and not table.counts
    unit = FastRelaunchTable.PAUSE_LAUNCHES
    assert pauses == [
        unit,
        2 * unit,
        4 * unit,
        8 * unit,
        16 * unit,
        16 * unit,
        16 * unit,
    ]
    # The table full of states that never served, each build evicts one.
    # A pause answers for the states it found in the table: their evictions
    # after it count for nothing, so the next pause takes ``PAUSE_AFTER``
    # evictions of states built after it (``limit - 1`` builds evict the
    # others first; the current state stays).
    assert builds_per_pause[1:] == [3 + FastRelaunchTable.PAUSE_AFTER] * 6
    # A new state serving its first launch: the next pause is the first's
    # length again.
    _build_states(launch, 5)
    assert launch(*_args(5)) == "relaunched" and table.pauses == 0
    _launch_until_paused(launch, rows)
    assert table.pause == unit


def test_a_workload_that_shifts_after_a_pause_gets_its_states(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Building pauses while the table is full of states that never served.
    Once the pause is over, a new recurring set evicts them as it builds its
    states, and those evictions do not start another pause: every metadata
    of the set gets its state on its ``AFTER``-th launch, one round of the
    set after another, and the set is then relaunched."""
    monkeypatch.setattr(launcher, "_FAST_RELAUNCH_STATE_LIMIT", 8)
    monkeypatch.setattr(FastRelaunchTable, "PAUSE_AFTER", 2)
    monkeypatch.setattr(FastRelaunchTable, "PAUSE_LAUNCHES", 64)
    launch = _Launches(monkeypatch)
    launch(*_args(1))
    table = launch.table
    rows = iter(range(10, 1 << 20))
    _launch_until_paused(launch, rows)
    assert sum(not slot.served for slot in table.slots.values()) == 7
    for _ in range(table.pause):
        launch(*_args(next(rows)))
    assert not table.pause
    recurring = range(5000, 5007)
    for _ in range(AFTER):
        for count in recurring:
            launch(*_args(count))
    assert not table.pause
    assert [launch(*_args(count)) for count in recurring] == ["relaunched"] * 7


def test_cycling_more_metadata_than_the_table_holds_stays_bounded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A recurring set larger than the table, cycled, evicts states before
    they serve.  Every build follows ``BUILD_AFTER`` marshalled launches of
    its metadata, so the sequence costs at most a build per that many
    launches more than before there was a table, and the pauses keep the
    builds fewer.  Every launch is correct, and when the workload shifts to
    a set that fits, it gets states again."""
    monkeypatch.setattr(launcher, "_FAST_RELAUNCH_STATE_LIMIT", 8)
    monkeypatch.setattr(FastRelaunchTable, "PAUSE_AFTER", 2)
    monkeypatch.setattr(FastRelaunchTable, "PAUSE_LAUNCHES", 64)
    launch = _Launches(monkeypatch)
    launch(*_args(1000))
    start = launch.now
    cycle = range(1, 101)
    pauses = 0
    # (Each metadata reaches its count four times.)
    for _ in range(4 * AFTER):
        for rows in cycle:
            paused = launch.table.pause
            assert launch(*_args(rows)) in ("marshalled", "relaunched")
            pauses += launch.table.pause > paused
    launches = 4 * AFTER * len(cycle)
    # Each build follows ``AFTER`` launches of its metadata, and the pauses
    # skip some of them.
    assert pauses >= 3
    assert len(launch.builds) - 1 < launches / AFTER
    assert launch.now - start <= launches * (MARSHAL + BUILD / AFTER)
    assert {label for label, _pointer in launch.launched} <= {
        ((rows, 4), 16) for rows in (*cycle, 1000)
    }
    for _ in range(launch.table.pause):
        launch(*_args(5000))
    assert not launch.table.pause
    for _ in range(AFTER):
        for rows in (2000, 3000):
            launch(*_args(rows))
    assert [launch(*_args(rows)) for rows in (2000, 3000) * 2] == ["relaunched"] * 4


def test_a_failed_build_counts_as_unserved_and_starts_its_count_over(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A metadata whose state cannot be built is marshalled and probed again
    only after ``BUILD_AFTER`` more launches; the failure counts toward a
    pause, and the other states keep serving."""
    launch = _Launches(monkeypatch)
    launch.refused = {(16, 4)}
    launch(*_args(8))
    for _ in range(AFTER):
        assert launch(*_args(16)) == "marshalled"
        assert launch(*_args(8)) == "relaunched"
    assert launch.builds == [(8, 4), (16, 4)] and launch.table.unserved == 1
    for _ in range(AFTER - 1):
        assert launch(*_args(16)) == "marshalled"
    assert launch.builds == [(8, 4), (16, 4)]
    launch(*_args(16))
    assert launch.builds == [(8, 4), (16, 4), (16, 4)]
    assert launch(*_args(8)) == "relaunched"
    assert not launch.table.building


def test_a_failed_first_build_marks_the_kernel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """As before there was a table: a kernel whose first build fails is
    marked, makes no table and is never probed again."""
    launch = _Launches(monkeypatch)
    launch.refused = {(8, 4)}
    for rows in (8, 8, *[16] * (2 * AFTER)):
        assert launch(*_args(rows)) == "marshalled"
    assert launch.builds == [(8, 4)]
    assert launch.current is False
    assert not hasattr(launch.kernel, launch_caches.FASTPATHS_ATTRIBUTE)


def test_a_first_launch_with_tensors_on_two_devices_marks_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If no relaunch state can be made of it, the kernel is not marked, and the next
    launch, with its tensors on one device, gets one."""
    launch = _Launches(monkeypatch)
    launch.refused = {(8, 4)}
    assert launch(torch.zeros(8, 4), torch.zeros(8, 4).to("meta")) == "marshalled"
    launch.refused = set()
    assert [launch(*_args(8)) for _ in range(2)] == ["marshalled", "relaunched"]


def test_a_build_that_raises_gives_its_claim_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An exception out of a build (an interrupt) reaches the caller and
    leaves no build in flight: the metadata's next ``BUILD_AFTER``
    marshalled launches build its state."""
    launch = _Launches(monkeypatch)
    launch.raises = {(16, 4)}
    launch(*_args(8))
    for _ in range(AFTER - 1):
        launch(*_args(16))
    with pytest.raises(KeyboardInterrupt):
        launch(*_args(16))
    assert launch.builds == [(8, 4), (16, 4)]
    table = launch.table
    assert not table.building and table.unserved == 1
    launch.raises = set()
    _build_states(launch, 16)
    assert launch.marshalled.count((16, 4)) == 2 * AFTER
    assert launch(*_args(16)) == "relaunched" and not table.building


def test_a_staged_launch_is_copied_back_and_not_counted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A launch whose under-aligned operand is staged into an aligned copy
    writes the copy back to the operand, and counts toward no state: its
    copies have another alignment class than its operands, whose launches
    no state serves."""
    launch = _Launches(monkeypatch)
    launch(*_args(8))
    launch.staged = True
    for _ in range(3 * AFTER):
        args = _args(16)
        assert launch(*args) == "marshalled"
        assert bool((cast("torch.Tensor", args[0]) == 7.0).all())
    assert launch.builds == [(8, 4)] and not launch.table.counts


def test_a_launch_the_slow_path_refuses_stays_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each state keeps every guard of the launch it was built for, so a
    launch that differs from a built metadata in anything the slow path
    looks at is not served by the table: a negative view is refused, an
    aliasing store is refused by the state's alias guard, and another dtype,
    scalar or under-aligned pointer is marshalled."""
    plan = {"tensor_idx": [0, 1], "tensor_names": ["x", "out"], "stored": [0, 1]}
    launch = _Launches(monkeypatch, alias_plan=plan)
    _build_states(launch, 16, 8)
    launch(*_args(16))  # current: 16; the launches below reach 8's state
    x, out, scale = _args(8)
    with pytest.raises(exc.BackendUnsupported, match="negative view"):
        launch(torch._neg_view(x), out, scale)
    with pytest.raises(exc.BackendUnsupported, match="alias"):
        launch(x, x, scale)
    marshalled = len(launch.marshalled)
    launch(x.double(), out.double(), scale)
    launch(x, out, scale + 1)
    wide = torch.empty(8 * 4 + 1)
    launch(wide[1:].view(8, 4), out, scale)
    assert len(launch.marshalled) == marshalled + 3
    assert launch(x, out, scale) == "relaunched"


def test_the_launch_key_names_each_fact_a_state_pins() -> None:
    """``launch_key`` differs wherever a state's guards would refuse the
    other launch: the dtype, sizes, strides, device, the pointer's alignment
    class, the argument count, a scalar's type, value, zero sign and NaN
    bits, the grid, block and compile options.  It is the same for launches
    that one state serves: pointers of one alignment class, fresh tensors,
    equal scalars."""
    grid, block = (8, 1, 1), (32, 1, 1)

    def key(*args: object, **launch: object) -> tuple[object, ...] | None:
        return launch_key(
            args,
            cast("tuple[int, int, int]", launch.get("grid", grid)),
            cast("tuple[int, int, int]", launch.get("block", block)),
            cast("str | None", launch.get("options")),
        )

    x = torch.empty(8, 4)
    storage = torch.empty(64)
    assert storage.data_ptr() % 16 == 0
    nan_bits = struct.unpack("<d", struct.pack("<Q", 0x7FF8000000000001))[0]
    base = key(x, 1, 2.0)
    assert base == key(torch.empty(8, 4), 1, 2.0)
    assert hash(base) == hash(key(torch.empty(8, 4), 1, 2.0))
    # Fact by fact: each launch below is another metadata than ``base``.
    variants = [
        key(x.double(), 1, 2.0),
        key(torch.empty(8, 5), 1, 2.0),
        key(torch.empty(8, 8)[:, :4], 1, 2.0),
        key(torch.empty(8, 4, device=torch.device("meta")), 1, 2.0),
        key(storage[1:33].view(8, 4), 1, 2.0),
        key(x, 1, 2.0, 0),
        key(x, True, 2.0),
        key(x, 1.0, 2.0),
        key(x, 1, 2),
        key(x, 1, 3.0),
        key(x, 1, 2.0, grid=(16, 1, 1)),
        key(x, 1, 2.0, block=(64, 1, 1)),
        key(x, 1, 2.0, options="--opt-level=2"),
    ]
    assert all(variant is not None for variant in variants)
    assert len({base, *variants}) == 1 + len(variants)
    # The same for a later tensor's facts, and for sizes that differ at equal
    # numel and strides; and a device of another index.
    y = torch.empty(8, 4)
    pair = key(x, y, 1)
    assert pair == key(x, torch.empty(8, 4), 1)
    assert key(_on_device(x, 0), y, 1) == key(_on_device(x, 0), y, 1)
    variants = [
        key(x, y.double(), 1),
        key(x, torch.empty(8, 8)[:, :4], 1),
        key(x, storage[1:33].view(8, 4), 1),
        key(x, storage[2:34].view(8, 4), 1),
        key(x, torch.empty(4, 8), 1),
        key(x, torch.empty(8, 8)[:, :1], 1),
        key(x, torch.empty(1, 8), 1),
        key(x, _on_device(y, 0), 1),
        key(x, _on_device(y, 1), 1),
        key(_on_device(x, 1), y, 1),
    ]
    assert len({pair, *variants}) == 1 + len(variants)
    # Pointers of one alignment class (the lowest set bit, at most 16
    # bytes) are one metadata; another class is another.
    raw = torch.empty(64, dtype=torch.uint8)
    assert raw.data_ptr() % 16 == 0
    by_offset = {offset: key(raw[offset : offset + 4], 1) for offset in range(33)}
    for first in by_offset:
        for second in by_offset:
            same_class = min(16, (first | 32) & -(first | 32)) == min(
                16, (second | 32) & -(second | 32)
            )
            assert (by_offset[first] == by_offset[second]) == same_class
    # Zeros of either sign and NaNs of other bits are other metadata; a NaN
    # of the same bits is the same.
    assert key(x, 0.0) != key(x, -0.0)
    assert key(x, 0.0) == key(x, 0.0 * 1)
    assert key(x, float("nan")) == key(x, float("nan"))
    assert key(x, float("nan")) != key(x, nan_bits) != key(x, -float("nan"))
    # An argument that cannot be hashed: no key.
    assert key(x, [1]) is None


def test_each_fact_a_state_pins_gets_its_own_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A launch that differs from a built metadata only in a scalar, the
    dtype, a stride, the pointer alignment, ``True`` for ``1``, or the sign
    of a zero is another metadata: on its ``BUILD_AFTER``-th launch it gets
    a state of its own, which then relaunches it.  So is one that differs in
    a later tensor's dtype, strides, alignment, sizes (at equal numel and
    strides too) or device index."""
    launch = _Launches(monkeypatch)
    x, out = torch.empty(8, 4), torch.empty(8, 4)
    launch(x, out, 1, 0.0)
    wide = torch.empty(8 * 4 + 1)
    strided = torch.empty(8, 8)[:, :4]
    variants = (
        (x, out, 2, 0.0),
        (x.double(), out.double(), 1, 0.0),
        (wide[1:].view(8, 4), out, 1, 0.0),
        (strided, out, 1, 0.0),
        (x, out, True, 0.0),
        (x, out, 1, -0.0),
        # A later tensor's facts (each launch after an under-aligned one
        # differs from it in more than the alignment, so that no state
        # serves it leniently).
        (x, out.double(), 1, 0.0),
        (x, torch.empty(8, 8)[:, :4], 1, 0.0),
        (x, torch.empty(8 * 4 + 1)[1:].view(8, 4), 1, 0.0),
        (x, torch.empty(8, 8)[:, :1], 1, 0.0),
        (x, torch.empty(1, 8), 1, 0.0),
        (x, _on_device(out, 0), 1, 0.0),
        (x, _on_device(out, 1), 1, 0.0),
    )
    for args in variants:
        assert [launch(*args) for _ in range(AFTER + 1)] == ["marshalled"] * AFTER + [
            "relaunched"
        ]
    assert len(launch.table.states) == 1 + len(variants)
    assert launch(x, out, 1, 0.0) == "relaunched"
    for args in variants:
        assert launch(*args) == "relaunched"


def test_a_table_hit_runs_every_guard_of_its_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The state found under a launch's key decides by its own guards: with
    every launch given the key of the state of ``_args(8)``, that state
    serves only launches of its own metadata, and the others are marshalled
    (counting under that key, which has a state, so no state is built).
    That includes the same tensors and scalars launched with another grid,
    or with one more argument, which only the state's grid and argument
    count tell apart; and the current state tells them apart as well."""
    launch = _Launches(monkeypatch)
    _build_states(launch, 16, 8)
    first, eights = launch.table.states
    eight_key = _key(_args(8))
    monkeypatch.setattr(launcher, "_cute_launch_key", lambda *launch: eight_key)
    x, out, scale = _args(8)
    variants = [
        ((x, out, scale), True),
        ((torch.empty(8, 4), torch.empty(8, 4), scale), True),
        ((x.double(), out.double(), scale), False),
        ((x, out, scale + 1), False),
        ((x, out, True), False),
        ((torch.empty(8 * 4 + 1)[1:].view(8, 4), out, scale), False),
        ((torch.empty(8, 8)[:, :4], out, scale), False),
        (_args(16), False),
        (_args(24), False),
        ((x, out, scale, 7), False),
    ]

    def call(args: tuple[object, ...], grid: tuple[int, ...] | None = None) -> object:
        return launcher.default_cute_launcher(
            launch.kernel, grid or (_shape(args)[0],), *args, **BLOCK
        )

    builds = len(launch.builds)
    for _ in range(AFTER):
        for args, grid, served in [
            *((args, None, served) for args, served in variants),
            ((x, out, scale), (16,), False),
        ]:
            # The current state is another's, so the table is asked.
            setattr(launch.kernel, launch_caches.FASTPATH_ATTRIBUTE, first)
            launch.launched.clear()
            result = call(args, grid)
            if _shape(args) == (16, 4):
                assert result == "relaunched"
                continue
            assert result == ("relaunched" if served else "marshalled"), args
            if served:
                assert launch.launched == [(((8, 4), 16), args[0].data_ptr())]
                assert launch.current is eights
    # The current state, asked on the normalized launch (a spelling of the
    # grid that it did not record): another grid, one more argument.
    for args, grid in (((x, out, scale), (16,)), ((x, out, scale, 7), (8, 1, 1))):
        setattr(launch.kernel, launch_caches.FASTPATH_ATTRIBUTE, eights)
        launch.launched.clear()
        assert call(args, grid) == "marshalled"
        assert launch.launched == []
    assert len(launch.builds) == builds


def test_an_under_aligned_state_serves_only_its_own_alignment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The marshalled path launches a pointer through the wrapper compiled
    for its proved alignment.  So the state built for a view at a 4-byte
    offset serves the views at such offsets, and an aligned launch is
    served by the aligned state, whichever is current."""
    launch = _Launches(monkeypatch)
    x, out, scale = _args(8)
    launch(x, out, scale)
    wide = torch.empty(8 * 4 + 1)
    odd = wide[1:].view(8, 4)
    assert odd.data_ptr() % 16 == 4
    assert [launch(odd, out, scale) for _ in range(AFTER + 1)] == [
        "marshalled"
    ] * AFTER + ["relaunched"]
    assert launch.launched[-1][0] == ((8, 4), 4)
    assert launch.current is launch.table.states[1]
    for args in (_args(8), (odd, out, scale), _args(8)):
        assert launch(*args) == "relaunched"
        alignment = 16 if args[0] is not odd else 4
        assert launch.launched[-1] == (((8, 4), alignment), args[0].data_ptr())
    # A 12-byte offset has the 4-byte offset's alignment class.  An 8-byte
    # offset is a third wrapper's, which no state's exact test takes; the
    # aligned state, current, has no lenient test (it was compiled for no
    # under-aligned pointer), so the launch is marshalled.
    twelve = torch.empty(8 * 4 + 3)[3:].view(8, 4)
    assert twelve.data_ptr() % 16 == 12
    assert launch(twelve, out, scale) == "relaunched"
    assert launch.launched[-1][0] == ((8, 4), 4)
    eight = torch.empty(8 * 4 + 2)[2:].view(8, 4)
    assert eight.data_ptr() % 16 == 8
    assert launch(*_args(8)) == "relaunched"
    assert launch(eight, out, scale) == "marshalled"


def test_an_under_aligned_state_adopts_a_better_aligned_launch_without_a_wrapper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The kernel's first launch is of a view at a 4-byte offset, so its
    state is compiled for that alignment.  An aligned launch of the shape,
    whose metadata has no state, is served by that state through its own
    wrapper, as before there was a table.  The marshalled path has never
    launched the aligned metadata, so a state of its own would compile or
    load its wrapper (and JIT that wrapper's twin): the first state adopts
    it instead.  It then serves the aligned launches on the entry's relaunch,
    with no lookup, count, marshalled launch or build, also past
    ``BUILD_AFTER_JIT``; and the table keeps it under the aligned key, so a
    lookup from another current state finds it there.  The same holds when
    the aligned wrapper is loaded but a build would JIT its twin.  (While a
    build of the aligned key's state is in flight, nothing is adopted.)"""
    lookups: list[object] = []
    lookup = FastRelaunchTable.try_launch

    def counting(table: FastRelaunchTable, *args: Any) -> Any:
        lookups.append(args[1])
        return lookup(table, *args)

    monkeypatch.setattr(FastRelaunchTable, "try_launch", counting)
    for twin, loaded in ((False, False), (True, False), (True, True)):
        launch = _Launches(monkeypatch, twin=twin, baked=twin)
        out = torch.empty(8, 4)
        odd = torch.empty(8 * 4 + 1)[1:].view(8, 4)
        assert odd.data_ptr() % 16 == 4
        assert launch(odd, out, 1) == "marshalled"
        first = launch.current
        if loaded:
            launch.loaded.add(((8, 4), (16, 16)))
            launch.wrappers[((8, 4), 16)] = _Wrapper(jits=True)
        lookups.clear()
        marshalled = len(launch.marshalled)
        aligned_key = _key(_args(8))
        # (Not while a build of the aligned key's state is in flight.)
        launch.table.building.add(aligned_key)
        assert launch(torch.empty(8, 4), out, 1) == "relaunched"
        assert not first.adopted and aligned_key not in launch.table.slots
        launch.table.building.clear()
        lookups.clear()
        for count in range(1, AFTER_JIT * FULL + 2):
            x = torch.empty(8, 4)
            assert launch(x, out, 1) == "relaunched"
            assert launch.launched[-1] == (((8, 4), 4), x.data_ptr())
            assert launch.current is first
            if count == 1:
                assert lookups == [aligned_key]
        assert lookups == [aligned_key], (twin, loaded)
        assert len(launch.marshalled) == marshalled and len(launch.builds) == 1
        assert first.adopted == {(16, 16)} and not launch.table.counts
        assert launch.table.slots[aligned_key].state is first
        assert launch.table.states == (first,)
        # The under-aligned launch is the state's own.
        assert launch(odd, out, 1) == "relaunched"
        # Another current state: the lookup finds the first state under the
        # aligned key (a slot that has served: no new state's first service,
        # which would start the pauses' doubling over).
        other = _state(_args(24), (24, 1, 1), launch.launched)
        setattr(launch.kernel, launch_caches.FASTPATH_ATTRIBUTE, other)
        launch.table.pauses = 2
        x = torch.empty(8, 4)
        assert launch(x, out, 1) == "relaunched"
        assert launch.launched[-1] == (((8, 4), 4), x.data_ptr())
        assert launch.current is first and launch.table.pauses == 2
        assert len(launch.marshalled) == marshalled and len(launch.builds) == 1


def test_an_under_aligned_state_hands_a_launch_over_once_its_wrapper_is_loaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The kernel's first state is compiled for a 4-byte offset.  An aligned
    launch of its shape went through the marshalled path while another
    state was current, so the aligned wrapper is loaded and a state of its
    own costs a build only.  Then the first state, current again, serves the
    aligned launches leniently and counts them toward that state like
    launches the last-launch entry serves; the one that brings the count to
    ``BUILD_AFTER`` is marshalled and builds the aligned state, which serves
    the aligned launches from then on, whichever state is current: the
    under-aligned state no longer serves them.  The same holds when the
    wrapper is loaded before the first aligned launch (the first lenient
    launch asks).  A wrapper unloaded before the count reaches
    ``BUILD_AFTER`` is asked about again there: the launch is adopted, not
    marshalled, and its count starts over.  The launches at and past
    ``BUILD_AFTER`` that the marshalled path builds nothing from (under
    CUDA-graph capture, or with another thread's last-launch entry) leave
    the count past it: each later one is marshalled again, also past
    ``BUILD_AFTER_JIT``, until one builds."""
    for case in ("natural", "loaded", "unloaded", "captured", "other entry"):
        launch = _Launches(monkeypatch)
        out = torch.empty(8, 4)
        odd = torch.empty(8 * 4 + 1)[1:].view(8, 4)
        assert launch(odd, out, 1) == "marshalled"
        first = launch.current
        count = 0
        if case == "natural":
            _build_states(launch, 16)
            assert launch(*_args(16)) == "relaunched"
            assert launch.current is not first
            assert launch(*_args(8)) == "marshalled"
            count = FULL
            assert launch(odd, out, 1) == "relaunched" and launch.current is first
        else:
            launch.loaded.add(((8, 4), (16, 16)))
        builds = len(launch.builds)
        lenient = -(-(FastRelaunchTable.BUILD_AFTER - count) // REPEAT) - 1
        for _ in range(lenient):
            x = torch.empty(8, 4)
            assert launch(x, out, 1) == "relaunched"
            assert launch.launched[-1] == (((8, 4), 4), x.data_ptr())
            assert launch.current is first and len(launch.builds) == builds
        assert not first.adopted
        marshalled = len(launch.marshalled)
        if case == "unloaded":
            launch.loaded.clear()
            assert launch(*_args(8)) == "relaunched"
            assert launch.launched[-1][0] == ((8, 4), 4)
            assert len(launch.marshalled) == marshalled
            assert first.adopted == {(16, 16)} and not launch.table.counts
            assert len(launch.builds) == builds
            continue
        if case in ("captured", "other entry"):
            # (Four full-path launches take the count past both thresholds.)
            monkeypatch.setattr(
                FastRelaunchTable,
                "BUILD_AFTER_JIT",
                FastRelaunchTable.BUILD_AFTER + 2 * FULL,
            )
            launch.capturing = case == "captured"
            launch.entry_matches = case == "captured"
            for _ in range(4):
                assert launch(*_args(8)) == "marshalled"
            assert len(launch.builds) == builds and launch.current is first
            assert not first.adopted
            launch.capturing = False
            launch.entry_matches = True
        assert launch(*_args(8)) == "marshalled"
        assert len(launch.builds) == builds + 1
        assert launch(*_args(8)) == "relaunched"
        assert launch.launched[-1][0] == ((8, 4), 16)
        aligned = launch.current
        assert aligned is not first and not launch.table.counts
        # The aligned state exists: it serves every aligned launch, also with
        # the under-aligned state current, and that one serves its own.
        for args in ((odd, out, 1), _args(8), (odd, out, 1), _args(8)):
            setattr(launch.kernel, launch_caches.FASTPATH_ATTRIBUTE, first)
            assert launch(*args) == "relaunched"
            alignment = 4 if args[0] is odd else 16
            assert launch.launched[-1][0] == ((8, 4), alignment)
            assert launch.current is (first if args[0] is odd else aligned)
        assert len(launch.builds) == builds + 1


def test_evicting_an_adopted_key_gives_its_launches_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An adopted key takes a slot of the table, the current state's too,
    and its eviction takes it from the state that adopted it, so that a
    state built for the key later is not shadowed.  A later aligned launch
    is served leniently and adopted again."""
    monkeypatch.setattr(launcher, "_FAST_RELAUNCH_STATE_LIMIT", 2)
    launch = _Launches(monkeypatch)
    out = torch.empty(8, 4)
    odd = torch.empty(8 * 4 + 1)[1:].view(8, 4)
    launch(odd, out, 1)
    first = launch.current
    assert launch(torch.empty(8, 4), out, 1) == "relaunched"
    assert first.adopted == {(16, 16)} and len(launch.table.slots) == 2
    # A third key, built with the first state current: the adopted key is
    # the one that can go.
    for _ in range(AFTER):
        assert launch(*_args(16)) == "marshalled"
    assert launch.current is first
    assert not first.adopted
    assert _key(_args(8)) not in launch.table.slots
    assert launch(*_args(8)) == "relaunched"
    assert launch.launched[-1][0] == ((8, 4), 4)
    assert first.adopted == {(16, 16)}
    assert launch.table.slots[_key(_args(8))].state is first
    assert len(launch.table.slots) == 2
    # The same eviction with another state current: the first state's own
    # key has served through the table since (second chance), so a build
    # under the other state evicts the adopted key, whose classes go too.
    other = _state(_args(24), (24, 1, 1), launch.launched)
    setattr(launch.kernel, launch_caches.FASTPATH_ATTRIBUTE, other)
    assert launch(odd, out, 1) == "relaunched" and launch.current is first
    setattr(launch.kernel, launch_caches.FASTPATH_ATTRIBUTE, other)
    for _ in range(AFTER):
        assert launch(*_args(32)) == "marshalled"
    assert _key(_args(8)) not in launch.table.slots
    assert not first.adopted


@pytest.mark.parametrize(
    ("cxx", "packed", "alias"),
    [
        (False, False, False),
        (True, False, False),
        (True, True, False),
        (True, True, True),
    ],
    ids=["general", "general-cxx", "straight-line", "alias-guard"],
)
def test_an_adopting_state_still_pins_every_other_fact(
    monkeypatch: pytest.MonkeyPatch, cxx: bool, packed: bool, alias: bool
) -> None:
    """A state that adopted the aligned launches of its metadata takes only
    them: aligned launches of the same grid and alignment classes with
    another size (of the first or a later tensor), another stride, another
    dtype or another scalar are refused by its other guards and marshalled,
    each the first time (when the readiness question is asked) and the
    second, while the adopted launches keep being relaunched.  In each
    relaunch form: the general method without and with the real C++ tensor
    guard, and the straight-line code of a C-API state, whose C++ guard
    misses the other size and stride and whose scalar test hands the other
    scalar to the general method."""
    plan = {"tensor_idx": [0, 1], "tensor_names": ["x", "out"], "stored": [0, 1]}
    launch = _Launches(
        monkeypatch, cxx=cxx, packed=packed, alias_plan=plan if alias else None
    )
    out = torch.empty(8, 4)
    odd = torch.empty(8 * 4 + 1)[1:].view(8, 4)
    assert odd.data_ptr() % 16 == 4
    assert launch(odd, out, 1) == "marshalled"
    first = cast("CuteFastRelaunch", launch.current)
    # (An alias guard keeps a state on the general method.)
    assert (first.relaunch is CuteFastRelaunch.launch_general) == (not packed or alias)
    x = torch.empty(8, 4)
    assert launch(x, out, 1) != "marshalled"
    assert first.adopted == {(16, 16)} and launch.current is first
    variants = {
        "size": (torch.empty(8, 5), out, 1),
        "later size": (x, torch.empty(8, 5), 1),
        "stride": (torch.empty(8, 8)[:, :4], out, 1),
        "dtype": (torch.empty(8, 4, dtype=torch.float64), out, 1),
        "scalar": (x, out, 2),
    }
    for name, args in variants.items():
        assert _classes(args) == (16, 16), name
        for _ in range(2):
            launched = len(launch.launched)
            assert launch(*args) == "marshalled", name
            assert len(launch.launched) == launched, name
            assert launch.current is first, name
        y = torch.empty(8, 4)
        assert launch(y, out, 1) != "marshalled"
        assert launch.launched[-1] == (((8, 4), 4), y.data_ptr())
    assert first.adopted == {(16, 16)} and len(launch.builds) == 1
    # Facts that the variants above do not isolate: a later tensor of another
    # size with the same strides, another device, and a later tensor below
    # its compiled alignment (16 bytes) beside a first one above its own.
    eight = torch.empty(8 * 4 + 2)[2:].view(8, 4)
    assert eight.data_ptr() % 16 == 8
    refused = {
        "later size, same strides": (x, torch.empty(7, 4), 1),
        "device": (x, _on_device(out, 1), 1),
        "under-aligned later tensor": (x, eight, 1),
    }
    for name, args in refused.items():
        for _ in range(2):
            launched = len(launch.launched)
            assert launch(*args) == "marshalled", name
            assert len(launch.launched) == launched, name
    # A lazily negated view, another grid, and (with an alias guard) an
    # aliasing store.
    launched = len(launch.launched)
    with pytest.raises(exc.BackendUnsupported, match="negative view"):
        launch(torch._neg_view(x), out, 1)
    grid = launcher.default_cute_launcher(launch.kernel, (16,), x, out, 1, **BLOCK)
    assert grid == "marshalled"
    if alias:
        with pytest.raises(exc.BackendUnsupported, match="alias"):
            launch(x, x, 1)
    assert len(launch.launched) == launched
    # A tuple of mixed classes is matched pointer by pointer: with (8, 16)
    # adopted too, (16, 8), whose second pointer is below its compiled 16,
    # is still refused.
    assert launch(eight, out, 1) != "marshalled"
    assert first.adopted == {(16, 16), (8, 16)}
    for _ in range(2):
        launched = len(launch.launched)
        assert launch(x, eight, 1) == "marshalled"
        assert len(launch.launched) == launched


@pytest.mark.parametrize(
    "order", [((16, 8), (8, 16)), ((8, 16), (16, 8))], ids=["16-8-first", "8-16-first"]
)
def test_evicting_one_alias_keeps_the_others_and_the_adopting_states_key(
    monkeypatch: pytest.MonkeyPatch, order: tuple[tuple[int, int], tuple[int, int]]
) -> None:
    """A state compiled for two pointers at 4-byte offsets adopts the mixed
    alignment classes (16, 8) and (8, 16), each under its own key, and
    relaunches each by its own classes.  With the table at its limit, a third
    adoption, (16, 16), evicts the oldest alias and nothing else: the other
    alias keeps its classes and is still relaunched, and the adopting state's
    own key stays (the eviction passes over the current state's own key, as
    a build's does)."""
    monkeypatch.setattr(launcher, "_FAST_RELAUNCH_STATE_LIMIT", 3)
    launch = _Launches(monkeypatch)

    def at(*classes: int) -> tuple[object, ...]:
        """A launch whose two tensors' pointers have these alignment
        classes (a float32 view at 0, 1 or 2 elements into its storage)."""
        offsets = {16: 0, 4: 1, 8: 2}
        args = (
            *(
                torch.empty(8 * 4 + 2)[offsets[c] : offsets[c] + 32].view(8, 4)
                for c in classes
            ),
            1,
        )
        assert _classes(args) == classes
        return args

    assert launch(*at(4, 4)) == "marshalled"
    first = cast("CuteFastRelaunch", launch.current)
    table = launch.table
    own = _key(at(4, 4))
    aliases = {classes: _key(at(*classes)) for classes in ((16, 8), (8, 16), (16, 16))}
    entry_only = patch.object(
        launcher,
        "_default_cute_launcher_normalized",
        side_effect=AssertionError("the launch was normalized"),
    )
    for classes in order:
        args = at(*classes)
        assert launch(*args) == "relaunched"
        assert launch.launched[-1] == (((8, 4), 4), args[0].data_ptr())
        # Adopted with its own classes: the entry relaunches the next one.
        with entry_only:
            args = at(*classes)
            assert launch(*args) == "relaunched"
            assert launch.launched[-1] == (((8, 4), 4), args[0].data_ptr())
    assert first.adopted == set(order)
    assert list(table.slots) == [own, aliases[order[0]], aliases[order[1]]]
    assert launch(*at(16, 16)) == "relaunched"
    assert first.adopted == {order[1], (16, 16)}
    assert list(table.slots) == [own, aliases[order[1]], aliases[(16, 16)]]
    assert table.slots[own].state is first and table.slots[own].adopted is None
    with entry_only:
        for classes in (order[1], (16, 16), (4, 4)):
            args = at(*classes)
            assert launch(*args) == "relaunched"
            assert launch.launched[-1] == (((8, 4), 4), args[0].data_ptr())
    assert launch.marshalled == [(8, 4)] and len(launch.builds) == 1


def test_the_lenient_relaunch_keeps_its_other_guards_and_waits_out_a_pause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A state that serves a better-aligned launch leniently still pins
    every other fact: the same tensors launched with another grid, or with
    one more argument or fewer, are marshalled (which loads the aligned wrapper, so
    the aligned launches count toward a state of their own).  While
    building is paused, the launch that would bring the count to
    ``BUILD_AFTER`` is served leniently too (the pause counts it, and its
    count stays), and the first launch after the pause is the one
    marshalled to build.  Nor does a pause ask whether a launch's wrapper
    is loaded: a better-aligned launch whose wrapper is not is adopted on
    the first launch after the pause."""
    launch = _Launches(monkeypatch)
    out = torch.empty(8, 4)
    odd = torch.empty(8 * 4 + 1)[1:].view(8, 4)
    launch(odd, out, 1)
    first = launch.current
    x = torch.empty(8, 4)
    # (Twice each: the first launch of a metadata asks whether its wrapper is
    # loaded, a later one goes to the lenient relaunch's own guards.)
    for args, grid in (((x, out, 1), (16,)), ((x, out, 1, 7), (8,)), ((x,), (8,))):
        for _ in range(2):
            assert (
                launcher.default_cute_launcher(launch.kernel, grid, *args, **BLOCK)
                == "marshalled"
            )
    launch_caches.drop_relaunch_state(launch.kernel)
    launch(odd, out, 1)
    first = launch.current
    table = launch.table
    builds = len(launch.builds)
    for _ in range(AFTER_REPEAT - 1):
        assert launch(x, out, 1) == "relaunched"
    table.pause = 5
    for _ in range(5):
        assert launch(x, out, 1) == "relaunched"
        assert launch.current is first
    assert not table.pause and len(launch.builds) == builds
    assert launch(x, out, 1) == "marshalled" and len(launch.builds) == builds + 1
    assert launch(x, out, 1) == "relaunched" and launch.current is not first
    launch_caches.drop_relaunch_state(launch.kernel)
    launch.loaded.clear()
    launch(odd, out, 1)
    first = launch.current
    launch.table.pause = 3
    for pause in (2, 1, 0):
        assert launch(x, out, 1) == "relaunched"
        assert launch.table.pause == pause and not first.adopted
    assert launch(x, out, 1) == "relaunched" and first.adopted == {(16, 16)}


def test_the_alignment_test_is_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    """``alignment_test`` and the relaunch that applies it, in both the
    general method and the straight-line code a C-API state compiles: a
    state compiled for 16 bytes takes every multiple of 16, one compiled for
    fewer only the pointers whose lowest set bit is its alignment, and those
    of the alignment classes it adopted (``FastRelaunchTable._adopt``).
    Its lenient form (``try_launch_lenient``) takes every pointer of at
    least that alignment."""
    assert alignment_test(16) == (15, 0) and alignment_test(None) == (0, 0)
    assert alignment_test(4) == (7, 4) and alignment_test(1) == (1, 1)
    monkeypatch.setattr(
        torch._C, "_cuda_getCurrentRawStream", lambda device: 0xD00, raising=False
    )
    for alignment in (1, 2, 4, 8, 16):
        mask, want = alignment_test(alignment)
        for pointer in range(64, 128):
            proved = min(16, pointer & -pointer)
            assert (pointer & mask == want) == (proved == alignment)
    storage = torch.empty(64, dtype=torch.uint8)
    base = storage.data_ptr()
    assert base % 16 == 0
    calls: list[int] = []
    for compiled in (False, True):
        for alignment in (2, 4, 16):
            view = storage[alignment : alignment + 8]
            state = _state((view, 1), (1, 1, 1), [])
            assert state.pointer_masks == (alignment_test(alignment)[0],)
            if compiled:
                state = CuteFastRelaunch(
                    executor=state.executor,
                    exe_args=[0, 0],
                    tensor_guards=state.tensor_guards,
                    scalar_guards=state.scalar_guards,
                    constexpr_flags=(),
                    tensor_slots=state.tensor_slots,
                    by_ref_writers=[],
                    by_val_slots=[1],
                    arg_count=2,
                    grid=(1, 1, 1),
                    block=BLOCK["block"],
                    compile_options=None,
                    device_index=0,
                    last_raw=0,
                    keepalive=(),
                    packed_launch=PackedLaunch(
                        packed_args=[0, 0],
                        capi_func=lambda packed: calls.append(packed[0]),
                        cuda_result=None,
                        cuda_error=None,
                    ),
                    cxx_guards=SimpleNamespace(check=lambda *tensors: True),
                )
                assert state.relaunch is not CuteFastRelaunch.launch_general
            for offset in (2, 4, 6, 8, 16, 32):
                other = storage[offset : offset + 8]
                hit, _result = state.try_launch(
                    (other, 1), (1, 1, 1), BLOCK["block"], None
                )
                proved = min(16, offset & -offset)
                assert hit == (proved == alignment), (compiled, alignment, offset)
                # The lenient test takes every pointer of at least the
                # compiled alignment (for 16 bytes, the exact test).
                hit, _result = state.try_launch_lenient(
                    (other, 1), (1, 1, 1), BLOCK["block"], None
                )
                assert hit == (proved >= alignment), (compiled, alignment, offset)
                assert (state.lenient_masks is state.pointer_masks) == (alignment == 16)
            if alignment == 16:
                # (Only a state compiled for an under-aligned pointer adopts.)
                continue
            # Adopted alignment classes, on the relaunch itself.
            state.adopted = frozenset({(8,)})
            for offset in (2, 4, 6, 8, 16, 24, 32):
                other = storage[offset : offset + 8]
                hit, _result = state.try_launch(
                    (other, 1), (1, 1, 1), BLOCK["block"], None
                )
                proved = min(16, offset & -offset)
                assert hit == (proved in (alignment, 8)), (compiled, alignment, offset)
    assert calls and all(pointer % 2 == 0 for pointer in calls)


def test_capture_counts_but_builds_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """A marshalled launch under CUDA-graph capture counts toward its
    metadata's state but builds none (a build may JIT a twin and load its
    library): the first eager launch once the count is reached builds it."""
    launch = _Launches(monkeypatch)
    launch(*_args(8))
    launch.capturing = True
    for _ in range(AFTER + 2):
        assert launch(*_args(16)) == "marshalled"
    assert launch.states() == [(8, 4)]
    launch.capturing = False
    assert launch(*_args(16)) == "marshalled"
    assert launch.states() == [(8, 4), (16, 4)]
    assert launch(*_args(16)) == "relaunched"


def test_another_block_or_options_is_not_served(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same tensors and grid with another block or compile options are
    another launch: no state of the first serves it, as the current state or
    from the table, and it gets a state of its own."""
    launch = _Launches(monkeypatch)
    args = _args(8)
    launch(*args)
    first = launch.current
    other = {"block": (64, 1, 1)}
    for _ in range(AFTER):
        assert launch(*args, **other) == "marshalled"
    assert launch(*args, **other) == "relaunched"
    assert launch.current is not first and launch.current.block == (64, 1, 1)
    assert launch(*args) == "relaunched"
    assert launch.current is first
    # A state asked directly for a launch of other options or block misses.
    key = _key(args)
    assert launch.table.try_launch(
        None, key, args, (8, 1, 1), (32, 1, 1), "--opt-level=2"
    ) == (False, None, None)
    assert launch.table.try_launch(None, key, args, (8, 1, 1), (64, 1, 1), None) == (
        False,
        None,
        None,
    )
    with_options = {"block": (32, 1, 1), "cute_compile_options": "--opt-level=2"}
    assert launch(*args, **with_options) == "marshalled"


def test_a_metadata_with_a_state_or_a_build_gets_no_second_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A launch that reaches the marshalled path although its metadata has a
    state builds none, nor does one whose metadata a concurrent launch is
    building; its count starts over.  An entry of another launch (another
    thread's) leaves the build to a later launch."""
    launch = _Launches(monkeypatch)
    args = _args(8)
    launch(*args)
    table = launch.table
    key = _key(args)
    for _ in range(2 * AFTER - 1):
        launcher._cute_offer_marshalled(
            launch.kernel, table, key, args, (8, 1, 1), (32, 1, 1), None, FULL
        )
    assert launch.builds == [(8, 4)] and table.counts == {hash(key): (AFTER - 1) * FULL}
    assert table.claim("key") and not table.claim("key")
    table.settle("key", None, None)
    assert table.claim("key")
    table.settle("key", None, None)
    launch.entry_matches = False
    for _ in range(AFTER + 2):
        launch(*_args(16))
    assert launch.builds == [(8, 4)]
    launch.entry_matches = True
    launch(*_args(16))
    assert launch.builds == [(8, 4), (16, 4)]


def test_a_lookup_asks_at_most_one_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Whatever the number of states sharing a grid, a launch that none
    serves asks the guards of the current state once (the normalized launch
    does not ask them again when the spelling is the one the state
    recorded) and of no other state; a hit asks only its own state."""
    launch = _Launches(monkeypatch)
    rows = tuple(range(8, 40))
    grid_of_all = (4,)

    def call(count: int) -> object:
        x = torch.empty(count, 4)
        return launcher.default_cute_launcher(
            launch.kernel, grid_of_all, x, torch.empty_like(x), 1, **BLOCK
        )

    call(rows[0])
    for count in rows[1:]:
        for _ in range(AFTER):
            call(count)
        assert call(count) == "relaunched"
    table = launch.table
    assert len(table.states) == len(rows)
    asked: list[object] = []
    for state in table.states:

        def counting(
            state: CuteFastRelaunch,
            args: tuple[object, ...],
            relaunch: Callable[..., tuple[bool, object]] = state.relaunch,
        ) -> tuple[bool, object]:
            asked.append(state)
            return relaunch(state, args)

        state.relaunch = counting
    general = CuteFastRelaunch.launch_general

    def lenient(state: CuteFastRelaunch, *args: Any) -> tuple[bool, object]:
        asked.append(("lenient", state))
        return general(state, *args)

    # (A state compiled for no under-aligned pointer has no lenient test to
    # ask: it is not asked again.)
    monkeypatch.setattr(CuteFastRelaunch, "launch_general", lenient)
    assert call(1000) == "marshalled"
    assert asked == [launch.current]
    asked.clear()
    assert call(rows[5]) == "relaunched"
    assert len(asked) == 2 and asked[1] is launch.current


def test_a_drop_during_a_table_hit_leaves_the_kernel_without_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``drop_relaunch_state`` between a table hit and the store that makes
    the state current (a release on another thread) leaves the dropped state
    dropped: the launch does not make it current again, and the kernel's
    next launch is a first launch, which builds a new state and table."""
    launch = _Launches(monkeypatch)
    _build_states(launch, 8, 16)
    launch(*_args(8))
    table = launch.table
    hit = FastRelaunchTable.try_launch

    def dropping(*args: Any) -> tuple[bool, object, CuteFastRelaunch | None]:
        result = hit(*args)
        launch_caches.drop_relaunch_state(launch.kernel)
        return result

    monkeypatch.setattr(FastRelaunchTable, "try_launch", dropping)
    assert launch(*_args(16)) == "relaunched"
    monkeypatch.setattr(FastRelaunchTable, "try_launch", hit)
    assert not hasattr(launch.kernel, launch_caches.FASTPATH_ATTRIBUTE)
    assert not hasattr(launch.kernel, launch_caches.FASTPATHS_ATTRIBUTE)
    builds = len(launch.builds)
    assert launch(*_args(16)) == "marshalled"
    assert len(launch.builds) == builds + 1 and launch.table is not table
    assert launch(*_args(16)) == "relaunched"


class _Hooked(SimpleNamespace):
    """A kernel object that runs ``hook`` after each attribute it loses."""

    hook: Callable[[str], None] | None = None

    def __delattr__(self, name: str) -> None:
        super().__delattr__(name)
        if self.hook is not None:
            self.hook(name)


def test_a_launch_during_a_drop_builds_no_table_of_its_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``drop_relaunch_state`` drops the table before the current state: a
    launch between the two finds a current state, so it builds no first
    state and no table that the drop would then leave behind, or take from
    a state it leaves current; after the drop the kernel has neither, and
    its next launch starts both."""
    launch = _Launches(monkeypatch)
    hooked = _Hooked(**vars(launch.kernel))
    launch.kernel = hooked
    _build_states(launch, 8)
    seen: list[str] = []

    states = {launch_caches.FASTPATH_ATTRIBUTE, launch_caches.FASTPATHS_ATTRIBUTE}

    def launch_between(name: str) -> None:
        # Between the drop of the first of the two and that of the other.
        if name in states and not seen:
            seen.append(name)
            launch(*_args(16))

    hooked.hook = launch_between
    launch_caches.drop_relaunch_state(hooked)
    hooked.hook = None
    assert seen == [launch_caches.FASTPATHS_ATTRIBUTE]
    assert not hasattr(hooked, launch_caches.FASTPATH_ATTRIBUTE)
    assert not hasattr(hooked, launch_caches.FASTPATHS_ATTRIBUTE)
    builds = len(launch.builds)
    assert launch(*_args(16)) == "marshalled"
    assert len(launch.builds) == builds + 1
    assert launch.states() == [(16, 4)]


class _Stand:
    """A stand-in state for the table's own bookkeeping, which counts the
    launches it is asked."""

    context = None

    def __init__(self, name: int) -> None:
        self.name = name
        self.asked = 0

    def try_launch(self, *args: object) -> tuple[bool, object]:
        self.asked += 1
        return True, self.name


def test_a_launch_runs_on_the_gpu_of_its_tensors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each GPU has a CUDA context, and a launch from that of another one faults on the
    tensors. So a state is tried in its own context only."""
    launch, gpu = _Launches(monkeypatch), [0]
    launched_on: list[tuple[str, int]] = []

    @contextmanager
    def device(device: torch.device) -> Iterator[None]:
        outer, gpu[0] = gpu[0], device.index
        try:
            yield
        finally:
            gpu[0] = outer

    def on_a_gpu(name: str, run: Callable[..., Any]) -> Callable[..., Any]:
        def runs(*args: object) -> object:
            launched_on.append((name, gpu[0]))
            return run(*args)

        return runs

    monkeypatch.setattr(launcher, "_ensure_cuda_context", lambda: 0xC0 + gpu[0])
    monkeypatch.setattr(torch.cuda, "current_device", lambda: gpu[0])
    monkeypatch.setattr(torch.cuda, "device", device)
    marshalled = launcher._launch_cute_marshalled
    monkeypatch.setattr(
        launcher, "_launch_cute_marshalled", on_a_gpu("marshalled", marshalled)
    )
    for name in ("try_launch", "try_launch_raw"):
        run = on_a_gpu("state", getattr(CuteFastRelaunch, name))
        monkeypatch.setattr(CuteFastRelaunch, name, run)
    x = torch.zeros(8).as_subclass(_OnDevice)
    x.reported = torch.device("cuda", 1)
    for current in (0, 1, 0, 0, 1):
        gpu[0] = current
        launch(x)
        assert gpu[0] == current
    assert launched_on == [("marshalled", 1), *[("state", 1)] * 4]


def test_a_lookup_asks_the_state_of_its_key_but_the_current_one() -> None:
    stands = [_Stand(name) for name in range(32)]
    table = FastRelaunchTable(64, 0, cast("Any", stands[0]))
    for stand in stands[1:]:
        assert table.claim(stand.name)
        table.settle(stand.name, cast("Any", stand), None)
    assert table.try_launch(None, 99, (), (1, 1, 1), (1, 1, 1), None)[0] is False
    current = stands[20]
    assert table.try_launch(current, 4, (), (1, 1, 1), (1, 1, 1), None) == (
        True,
        4,
        stands[4],
    )
    assert table.try_launch(current, 20, (), (1, 1, 1), (1, 1, 1), None)[0] is False
    assert [stand.asked for stand in stands if stand.asked] == [1]


def test_concurrent_builds_and_lookups_keep_the_table_whole() -> None:
    """Threads that count, claim, settle and look up at once leave a table
    within its bounds, with no build in flight."""
    table = FastRelaunchTable(4, 0, cast("Any", _Stand(0)))
    errors: list[BaseException] = []

    def work(offset: int) -> Callable[[], None]:
        def run() -> None:
            try:
                for step in range(400):
                    name = (offset + step) % 12
                    if table.count(name, REPEAT) >= 2 and table.claim(name):
                        table.settle(name, cast("Any", _Stand(name)), None)
                    assert len(table.slots) <= table.limit
                    assert len(table.counts) <= table.COUNTS
                    table.try_launch(None, name, (), (1, 1, 1), (1, 1, 1), None)
            except BaseException as error:  # pragma: no cover - reported below
                errors.append(error)

        return run

    threads = [threading.Thread(target=work(offset)) for offset in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert 0 < len(table.slots) <= table.limit
    assert not table.building


class _MarkedAgain(_Slot):
    """A slot that another thread's lookup marks as having served again
    whenever an eviction clears the mark: lookups set it without the
    table's lock."""

    @property
    def referenced(self) -> bool:  # pyrefly: ignore[bad-override]
        return True

    @referenced.setter
    def referenced(self, value: bool) -> None:
        pass


def test_an_eviction_ends_while_lookups_mark_every_candidate_again() -> None:
    """Hits between an eviction's two passes can mark every candidate
    again; the second pass evicts the oldest whatever its mark, so the
    build that evicts keeps its state and its launch does not fail."""
    first = _Stand(0)
    table = FastRelaunchTable(3, 0, cast("Any", first))
    for name in (1, 2):
        table.slots[name] = _MarkedAgain(cast("Any", _Stand(name)))
    assert table.claim(3)
    table.settle(3, cast("Any", _Stand(3)), first)
    assert list(table.slots) == [0, 2, 3]
    assert table.unserved == 1


def test_concurrent_builds_jit_a_shared_wrappers_capi_twin_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The builds of two launch metadata that share a twinless wrapper (two
    scalar values of a wrapper that bakes no layout) can run at once: the
    wrapper JITs its C-API twin once, and both states get the twin it
    keeps, which ``unload_libraries`` unloads.  The first JIT waits for a
    second to begin, which only an unserialized JIT lets happen."""
    monkeypatch.setattr(
        compile_cache, "is_tvm_ffi_compiled_function", lambda compiled: True
    )
    entered = threading.Event()
    second = threading.Event()
    jits: list[object] = []

    def jit(
        self: object, module: object, function_name: str, *, has_gpu_module: bool
    ) -> object:
        jits.append(module)
        if len(jits) == 1:
            entered.set()
            second.wait(timeout=0.25)
        else:
            second.set()
        return object()

    monkeypatch.setattr(
        compile_cache.CompiledCuteLauncher, "_jit_cuda_dialect_function", jit
    )
    compiled = compile_cache.CompiledCuteLauncher(object(), None)
    compiled._compiled = SimpleNamespace(
        ir_module=object(), function_name="entry", has_gpu_module=True
    )
    twins: list[object] = []
    threads = [
        threading.Thread(target=lambda: twins.append(compiled.capi_function()))
        for _ in range(2)
    ]
    threads[0].start()
    assert entered.wait(timeout=10)
    threads[1].start()
    for thread in threads:
        thread.join(timeout=10)
    assert len(jits) == 1
    assert len(twins) == 2 and twins[0] is twins[1] is compiled._capi_compiled
