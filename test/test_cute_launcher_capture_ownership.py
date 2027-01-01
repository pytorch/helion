from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import contextlib
import contextvars
import gc
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import patch
import weakref

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import is_cuda
from helion._testing import skipIfNotCUDA
from helion._testing.cute_capture_gate import capture_stand_ins
from helion._testing.cute_launcher import mock_cute_launcher_runtime
from helion._testing.cute_zero_fill import COLUMN_SUM_CONFIG
from helion._testing.cute_zero_fill import atomic_column_sum
from helion.autotuner.benchmark_job import BenchmarkJob
from helion.autotuner.precompile_future import _load_compiled_fn
from helion.autotuner.precompile_future import _serialize_compiled_fn
from helion.autotuner.precompile_future import _unload_compiled_fn
import helion.language as hl
from helion.runtime.cute import compile_cache
from helion.runtime.cute import launch_caches
from helion.runtime.cute import launcher
from helion.runtime.cute import paged_partition
from helion.runtime.triton.launcher import stream_queue

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from pathlib import Path

    from helion.autotuner.precompile_future import SerializedCompiledFunction


def _launch_entry(storage: torch.Tensor) -> launcher._CuteLaunchArgCacheEntry:
    return launcher._CuteLaunchArgCacheEntry(
        schema=(),
        launch_args=(),
        grouped_static_metadata=(),
        owned_tensors=(storage,),
    )


@skipIfNotCUDA()
def test_the_per_thread_stream_keeps_launcher_state_per_thread() -> None:
    """State that the launcher keeps per stream follows the stream's queue
    (``stream_queue``): two host threads on CUDA's per-thread default stream
    (handle 2) are two queues, with a stream context and a paged partition
    workspace each, where two threads on one ordinary stream share them.  A
    thread that starts after another has ended is a queue as well, and is
    not handed what the ended thread kept."""
    like = torch.zeros(1, device=DEVICE)

    def take(stream: torch.cuda.Stream) -> tuple[object, torch.Tensor]:
        with torch.cuda.stream(stream):
            return (
                launch_caches.cuda_stream_capture_context(like.device),
                paged_partition.paged_partition_workspace(
                    like, ctas=1, record_bytes=16
                ),
            )

    per_thread = torch.cuda.ExternalStream(2, device=like.device)
    shared = torch.cuda.Stream(device=like.device)
    # One worker thread, alive beside this one for the whole test.
    with ThreadPoolExecutor(max_workers=1) as worker:
        mine = take(per_thread)
        theirs = worker.submit(take, per_thread).result()
        mine_again = take(per_thread)
        theirs_again = worker.submit(take, per_thread).result()
        on_shared = take(shared)
        their_shared = worker.submit(take, shared).result()
    # The worker has ended: the next thread often gets its identifier.
    with ThreadPoolExecutor(max_workers=1) as successor:
        later = successor.submit(take, per_thread).result()
    # The workspaces' fills are queued on each thread's stream: the device
    # is done with them before the tensors are released.
    torch.cuda.synchronize(like.device)
    assert mine[0] == (stream_queue(2), None)
    # (No capture is active in any of them.)
    assert theirs[0][1] is None and later[0][1] is None
    assert len({mine[0], theirs[0], later[0]}) == 3
    assert mine_again[0] == mine[0] and theirs_again[0] == theirs[0]
    assert on_shared[0] == their_shared[0] == (shared.cuda_stream, None)
    assert mine[1] is not theirs[1]
    assert mine_again[1] is mine[1] and theirs_again[1] is theirs[1]
    assert their_shared[1] is on_shared[1] is not mine[1]
    assert later[1] is not theirs[1] and later[1] is not mine[1]


# The exchange workspaces that the launcher keeps per (stream, capture) and
# whose pointer the launch arguments hold: a wrapper plan of each kind, and
# a grid that it accepts.
_STREAM_WORKSPACE_PLANS: dict[str, tuple[dict[str, object], tuple[int, int, int]]] = {
    "split_k": (
        {
            "kind": "helion_tcgen05_split_k",
            "splits": 2,
            "tile_elems": 8,
            "tiles": 3,
            "param": "workspace",
        },
        (6, 1, 1),
    ),
    "mma_dag_fixup": (
        {
            "kind": "helion_mma_dag_fixup",
            "tiles": 3,
            "rounds": 2,
            "slabs": 2,
            "rows": 4,
            "param": "workspace",
        },
        (6, 1, 1),
    ),
    "merged_sync": (
        {
            "kind": "helion_tcgen05_merged_sync",
            "num_slots": 4,
            "param": "workspace",
        },
        (4, 1, 1),
    ),
    "side_k_stats": (
        {
            "kind": "helion_tcgen05_side_k_stats",
            "slots": 4,
            "rows_per_slot": 128,
            "n_posts": 2,
            "param": "workspace",
        },
        (4, 1, 1),
    ),
}


@pytest.mark.parametrize("workspace_plan", sorted(_STREAM_WORKSPACE_PLANS))
def test_cached_launch_arguments_stay_with_their_streams_workspace(
    workspace_plan: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The launch arguments of a kernel with an exchange workspace hold the
    workspace's pointer, and the workspace is its (stream, capture)'s: the
    launches of two streams would mix their partials and counters in one.
    The launch-argument cache and the last-launch guard serve the arguments
    to the context that built them, and miss on another stream, on another
    thread of CUDA's per-thread stream and under a capture, whose launches
    get arguments with a workspace of their own."""
    plan, grid = _STREAM_WORKSPACE_PLANS[workspace_plan]
    kernel = SimpleNamespace(_helion_cute_wrapper_plans=[plan])
    args = (torch.zeros(4),)
    context: list[tuple[object, int | None]] = [(7, None)]
    mock_cute_launcher_runtime(
        monkeypatch, lambda dtype, address, space, *, assumed_align: address
    )
    monkeypatch.setattr(
        launcher, "_cuda_stream_capture_context", lambda device: context[0]
    )

    def launch() -> tuple[launcher._CuteLaunchArgCacheEntry, torch.Tensor]:
        entry = launcher._build_cached_cute_schema_and_args(kernel, args, grid)
        (workspace,) = entry.owned_tensors
        assert workspace.data_ptr() in entry.launch_args
        return entry, workspace

    first, workspace = launch()
    key = launcher._cute_launch_arg_cache_key(kernel, args, grid)
    guard = launcher._cute_last_launch_arg_guard(kernel, args, grid)
    assert launch()[0] is first
    assert guard.matches(kernel, args, grid)
    workspaces = [workspace]
    # Another stream, two threads of the per-thread stream, a capture.
    for other in ((9, None), ((2, object()), None), ((2, object()), None), (7, 3)):
        context[0] = other
        assert launcher._cute_launch_arg_cache_key(kernel, args, grid) != key
        assert not guard.matches(kernel, args, grid)
        entry, workspace = launch()
        assert entry is not first
        assert all(workspace is not earlier for earlier in workspaces)
        assert launch()[0] is entry
        workspaces.append(workspace)
    context[0] = (7, None)
    assert launcher._cute_launch_arg_cache_key(kernel, args, grid) == key
    assert guard.matches(kernel, args, grid)
    assert launch() == (first, workspaces[0])


@pytest.mark.parametrize("workspace_plan", sorted(_STREAM_WORKSPACE_PLANS))
def test_a_graph_owns_the_workspace_of_a_launch_of_another_thread(
    workspace_plan: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A thread that captures nothing launches into the capture of another one. The
    workspace leaves the kernel's caches with that graph, and with no other, such as one
    that a copied context still names behind its capture."""
    plan, grid = _STREAM_WORKSPACE_PLANS[workspace_plan]
    kernel = SimpleNamespace(_helion_cute_wrapper_plans=[plan])
    mock_cute_launcher_runtime(
        monkeypatch, lambda dtype, address, space, *, assumed_align: address
    )
    # (Each stream stands for its capture id.)
    streams = [101]
    capture = lambda device: (7, streams[-1])  # noqa: E731

    @contextlib.contextmanager
    def on_the_stream(stream: SimpleNamespace) -> Iterator[None]:
        streams.append(stream.capture)
        try:
            yield
        finally:
            streams.pop()

    monkeypatch.setattr(launcher, "_cuda_stream_capture_context", capture)
    monkeypatch.setattr(launch_caches, "cuda_stream_capture_context", capture)
    monkeypatch.setattr(torch.cuda, "stream", on_the_stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: 7)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda tensor, stream: None)
    ended, other, own = (
        SimpleNamespace(
            _helion_resources=launch_caches.CudaGraphResources({}, {}, set(), set())
        )
        for _ in range(3)
    )
    underway = {
        id(graph): (graph, SimpleNamespace(device=None, capture=capture_id))
        for graph, capture_id in ((other, 100), (own, 101))
    }
    monkeypatch.setattr(launch_caches, "_GRAPHS_UNDERWAY", underway)
    context = contextvars.copy_context()
    context.run(launch_caches.ACTIVE_CUDA_GRAPH.set, ended)
    build = launcher._build_cached_cute_schema_and_args
    context.run(build, kernel, (torch.zeros(4),), grid)

    def kept() -> list[int]:
        return [
            len(cache)
            for name, cache in vars(kernel).items()
            if name.endswith(("_workspace_cache", "_capture_owned_launch_tensors"))
        ]

    for graph in (ended, other):
        graph._helion_resources.release()
    assert kept() == [1, 1]
    own._helion_resources.release()
    assert kept() == [0, 0]


def test_a_graph_is_found_only_until_its_capture_ends() -> None:
    """Behind the end another capture can begin on the stream, by which the graph would be
    taken for that one's."""

    underway = []

    class Events(list[str]):
        def append(self, event: str) -> None:
            super().append(event)
            underway.append(len(launch_caches._GRAPHS_UNDERWAY))

    events = Events()
    with capture_stand_ins(events), launch_caches.cute_cuda_graph():
        events.append("launch")
    assert events == ["capture_begin", "launch", "capture_end"]
    assert underway == [0, 1, 0]


def test_a_stand_in_capture_makes_no_spare_workspaces() -> None:
    """Kernels that earlier tests launched leave sizes behind that the next
    capture makes spares for."""
    made: list[str] = []
    with (
        patch.object(
            launch_caches, "_BEFORE_CAPTURE", [lambda: made.append("a spare")]
        ),
        capture_stand_ins([]),
        launch_caches.cute_cuda_graph(),
    ):
        pass
    assert made == []


def test_managed_capture_retains_ungrouped_descriptor_through_lru_eviction() -> None:
    cute_kernel = SimpleNamespace()
    resources = launch_caches.CudaGraphResources({}, {}, set(), set())
    graph = SimpleNamespace(_helion_resources=resources)
    first_ref: weakref.ReferenceType[torch.Tensor] | None = None
    build_count = 0

    def build(
        _kernel: object,
        _args: tuple[object, ...],
        _grid: tuple[int, int, int],
        **_kwargs: object,
    ) -> launcher._CuteLaunchArgCacheEntry:
        nonlocal build_count, first_ref
        build_count += 1
        storage = torch.empty(128, dtype=torch.uint8)
        if build_count == 1:
            first_ref = weakref.ref(storage)
        return _launch_entry(storage)

    token = launch_caches.ACTIVE_CUDA_GRAPH.set(graph)  # pyrefly: ignore
    try:
        with (
            patch.dict(launch_caches._GRAPHS_UNDERWAY, {id(graph): (graph, None)}),
            patch.object(
                launcher,
                "_cuda_stream_capture_context",
                return_value=(101, 202),
            ),
            patch.object(launcher, "_cute_kernel_param_is_constexpr", return_value=()),
            patch.object(launcher, "_build_cute_schema_and_args", side_effect=build),
            patch.object(torch.cuda, "current_stream", return_value="capture-stream"),
            patch.object(torch.Tensor, "record_stream", autospec=True),
        ):
            first = launcher._build_cached_cute_schema_and_args(
                cute_kernel, (), (1, 1, 1)
            )
    finally:
        launch_caches.ACTIVE_CUDA_GRAPH.reset(token)

    capture_cache = cute_kernel._helion_cute_capture_owned_launch_tensors
    assert len(capture_cache) == 1
    assert first_ref is not None
    assert first_ref() is first.owned_tensors[0]
    del first

    with (
        patch.object(
            launcher,
            "_cuda_stream_capture_context",
            return_value=(101, None),
        ),
        patch.object(launcher, "_cute_kernel_param_is_constexpr", return_value=()),
        patch.object(launcher, "_build_cute_schema_and_args", side_effect=build),
    ):
        for grid_x in range(2, 10):
            launcher._build_cached_cute_schema_and_args(cute_kernel, (), (grid_x, 1, 1))

    assert len(cute_kernel._helion_cute_launch_arg_cache) == 8
    gc.collect()
    assert first_ref() is not None

    resources.release()
    gc.collect()
    assert capture_cache == {}
    assert first_ref() is None


def test_raw_capture_conservatively_retains_ungrouped_descriptor() -> None:
    cute_kernel = SimpleNamespace()
    storage = torch.empty(128, dtype=torch.uint8)
    storage_ref = weakref.ref(storage)

    with patch.object(
        launcher,
        "_cuda_stream_capture_context",
        return_value=(303, 404),
    ):
        launcher._retain_cute_capture_owned_launch_tensors(
            cute_kernel,
            grouped_launch_contexts=(),
            owned_tensors=(storage,),
        )

    capture_cache = cute_kernel._helion_cute_capture_owned_launch_tensors
    del storage
    gc.collect()
    assert storage_ref() is not None
    capture_cache.clear()
    gc.collect()
    assert storage_ref() is None


def test_last_launch_fast_hit_promotes_owned_tensors_to_capture() -> None:
    cute_kernel = SimpleNamespace()
    storage = torch.empty(128, dtype=torch.uint8)
    launch = _launch_entry(storage)
    last_launch = SimpleNamespace(
        arg_guard=SimpleNamespace(grouped_launch_contexts=()),
        launch=launch,
        compiled=lambda *args: args,
    )

    with (
        patch.object(
            launcher, "_cute_last_launch_cache_entry", return_value=last_launch
        ),
        patch.object(launcher, "_retain_cute_capture_owned_launch_tensors") as retain,
        patch.object(launcher, "_record_cute_owned_launch_tensors") as record,
        patch.object(launcher, "_cute_current_stream", return_value="stream"),
    ):
        result = launcher.default_cute_launcher(cute_kernel, (1,), 7)

    assert result == ("stream",)
    retain.assert_called_once_with(
        cute_kernel,
        grouped_launch_contexts=(),
        owned_tensors=(storage,),
    )
    record.assert_called_once_with((storage,))


@skipIfNotCUDA()
def test_managed_graph_reset_releases_resources_before_recapture() -> None:
    graph = launch_caches.CuteCUDAGraph.__new__(launch_caches.CuteCUDAGraph)
    resources = launch_caches.CudaGraphResources({}, {}, set(), set())
    graph._helion_resources = resources
    owner = SimpleNamespace(cache={})

    def retain(key: str) -> weakref.ReferenceType[torch.Tensor]:
        value = object()
        owner.cache[key] = value
        resources.cache_entries[(id(owner), "cache", key)] = (
            owner,
            "cache",
            key,
            value,
        )
        tensor = torch.empty(1)
        resources.tensors[id(tensor)] = tensor
        return weakref.ref(tensor)

    def parent_reset(_graph: object) -> None:
        assert resources.cache_entries
        assert resources.tensors

    with patch.object(
        torch.cuda.CUDAGraph,
        "reset",
        autospec=True,
        side_effect=parent_reset,
    ) as reset:
        first_ref = retain("first")
        graph.reset()
        assert first_ref() is None
        assert owner.cache == {}
        assert resources == launch_caches.CudaGraphResources({}, {}, set(), set())

        second_ref = retain("second")
        graph.reset()
        assert second_ref() is None
        assert owner.cache == {}
        assert resources == launch_caches.CudaGraphResources({}, {}, set(), set())

    assert reset.call_count == 2


@helion.kernel(static_shapes=True, autotune_effort="none")
def _captured_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = x[tile] + y[tile]
    return out


_Candidate = tuple["SerializedCompiledFunction", torch.Tensor, torch.Tensor]


@pytest.fixture(scope="module")
def compile_cache_dir(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """A fresh on-disk compile cache for the module's candidates: every copy
    loaded from a candidate's wrapper is then a reload (the DSL keeps a
    fresh compile alive for the life of the process)."""
    if not is_cuda():
        pytest.skip("CUDA graph capture requires CUDA")
    with pytest.MonkeyPatch.context() as environment:
        environment.setenv(
            "CUTE_DSL_CACHE_DIR", str(tmp_path_factory.mktemp("cute-dsl-cache"))
        )
        yield


@pytest.fixture(scope="module")
def candidate(compile_cache_dir: None) -> _Candidate:
    """A kernel as the benchmark worker gets a candidate: its serialized
    wrapper, with the compiled module in the on-disk compile cache, and its
    arguments."""
    x = torch.randn(64, 64, device=DEVICE)
    y = torch.randn(64, 64, device=DEVICE)
    bound = _captured_add.bind((x, y))
    fn = bound.compile_config(bound.config_spec.default_config())
    fn(x, y)
    torch.cuda.synchronize()
    return _serialize_compiled_fn(fn), x, y


@pytest.fixture(scope="module")
def zero_fill_candidate(
    compile_cache_dir: None,
) -> tuple[SerializedCompiledFunction, torch.Tensor]:
    """A ``cute_pdl`` candidate whose host zero fill launches a second
    kernel of the same generated module."""
    x = torch.randn(1024, 1024, dtype=torch.bfloat16, device=DEVICE)
    bound = atomic_column_sum.bind((x,))
    fn = bound.compile_config(
        bound.config_spec.normalized_config(
            helion.Config.from_dict({**COLUMN_SUM_CONFIG, "cute_pdl": True})
        )
    )
    fn(x)
    torch.cuda.synchronize()
    return _serialize_compiled_fn(fn), x


@contextlib.contextmanager
def _collector_off() -> Iterator[None]:
    """Nothing is collected until the test collects: a dropped candidate
    waits, as in the worker, for a collection inside the next capture."""
    gc.collect()
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


def _library_modules(kernel: object) -> list[weakref.ReferenceType[object]]:
    """The DSL modules that hold the CUDA libraries ``kernel``'s compiled
    launchers loaded."""
    return [
        weakref.ref(compiled.jit_module)
        for compiled_launcher in getattr(
            kernel, "_helion_cute_compiled_launchers", {}
        ).values()
        for compiled in (compiled_launcher._compiled, compiled_launcher._capi_compiled)
        if getattr(compiled, "jit_module", None) is not None
    ]


def _launched_copy(
    spec: SerializedCompiledFunction, *args: torch.Tensor
) -> tuple[Callable[..., torch.Tensor], list[weakref.ReferenceType[object]]]:
    """A copy of the candidate loaded and launched once, as a worker job
    does, and the DSL modules that hold the CUDA libraries it loaded, for
    every kernel of the generated module. Each module refers to itself, as it
    does through its executor in CuTe DSL 4.8.1 (not in 4.9.0), so that only
    the collector frees it."""
    fn = _load_compiled_fn(spec)
    fn(*args)
    torch.cuda.synchronize()
    kernel = fn.__globals__[f"_helion_{fn.__name__}"]
    for compiled_launcher in kernel._helion_cute_compiled_launchers.values():
        # Reloaded from the on-disk cache, not compiled: a fresh compile is a
        # TVM-FFI function, which the DSL keeps alive, with a C-API twin.
        assert not compile_cache.is_tvm_ffi_compiled_function(
            compiled_launcher._compiled
        )
        assert compiled_launcher._capi_compiled is None
        assert compiled_launcher._launch_devices == {torch.cuda.current_device()}
    modules = [
        module
        for name, value in fn.__globals__.items()
        if name.startswith("_helion_")
        for module in _library_modules(value)
    ]
    assert _library_modules(kernel)
    for reference in modules:
        module = reference()
        assert type(module).__name__ == "CudaDialectJitModule"
        module.__dict__["_itself"] = module
    del module
    assert _holding_libraries(modules) == [True] * len(modules)
    return fn, modules


def _holding_libraries(modules: list[weakref.ReferenceType[object]]) -> list[bool]:
    return [
        bool(module.cuda_library) and not module.is_unloaded()  # type: ignore[attr-defined]
        for module in [reference() for reference in modules]
    ]


@contextlib.contextmanager
def _capture(kind: str) -> Iterator[torch.cuda.CUDAGraph]:
    if kind == "cute_cuda_graph":
        with launch_caches.cute_cuda_graph() as managed:
            yield managed
    else:
        raw = torch.cuda.CUDAGraph()
        with torch.cuda.graph(raw):
            yield raw


def _capture_over_collection(
    candidate: _Candidate, kind: str, garbage: list[weakref.ReferenceType[object]]
) -> list[bool]:
    """The worker's next job: load the candidate again, warm it and capture
    two launches with a collection between them, which finalizes ``garbage``
    (the modules of a dropped copy) inside the capture; then replay. Returns
    which of ``garbage`` held a loaded library when the collection ran."""
    spec, x, y = candidate
    live, _modules = _launched_copy(spec, x, y)
    graph = None
    try:
        with _capture(kind) as graph:
            first = live(x, y)
            held = _holding_libraries(garbage)
            gc.collect()
            assert [module() for module in garbage] == [None] * len(garbage)
            second = live(x, y)
        x.add_(1.0)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(first, x + y)
        torch.testing.assert_close(second, x + y)
    finally:
        if graph is not None:
            graph.reset()
        _unload_compiled_fn(live)
    return held


_CAPTURES = ("cute_cuda_graph", "torch.cuda.graph")


@skipIfNotCUDA()
@pytest.mark.parametrize("capture", _CAPTURES)
def test_capture_survives_collecting_a_candidate_unloaded_at_job_end(
    candidate: _Candidate, capture: str
) -> None:
    spec, x, y = candidate
    with _collector_off():
        dead, modules = _launched_copy(spec, x, y)
        # The end of a benchmark-worker job: the libraries are unloaded here,
        # and the modules are garbage only the collector frees.
        _unload_compiled_fn(dead)
        del dead
        held = _capture_over_collection(candidate, capture, modules)
    assert held == [False] * len(modules)


@skipIfNotCUDA()
@pytest.mark.parametrize("capture", _CAPTURES)
def test_capture_survives_finalizing_a_candidate_that_holds_its_library(
    candidate: _Candidate, capture: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A copy dropped without the worker's teardown still holds its library
    when the collector finalizes it inside the capture: the finalizer leaves
    the library loaded instead of asking the driver to unload it there."""
    spec, x, y = candidate
    monkeypatch.setattr(compile_cache, "_SKIPPED_CAPTURE_UNLOADS", 0, raising=False)
    with _collector_off():
        dead, modules = _launched_copy(spec, x, y)
        sys.modules.pop(dead.__module__)
        del dead
        held = _capture_over_collection(candidate, capture, modules)
    assert held == [True] * len(modules)
    assert compile_cache.skipped_capture_unloads() == len(modules)


@skipIfNotCUDA()
def test_job_end_unload_reaches_the_zero_fill_kernel(
    zero_fill_candidate: tuple[SerializedCompiledFunction, torch.Tensor],
) -> None:
    """The host zero fill of a ``cute_pdl`` candidate launches a second
    kernel of its generated module, which loads a library of its own: the
    end of the job unloads it with the main kernel's, so that neither waits
    for the collector."""
    spec, x = zero_fill_candidate
    with _collector_off():
        fn, modules = _launched_copy(spec, x)
        fill = fn.__globals__[f"_helion_zero_fill_0_helion_{fn.__name__}"]
        assert _library_modules(fill)
        _unload_compiled_fn(fn)
        assert _holding_libraries(modules) == [False] * len(modules)


def _modules_holding_libraries() -> int:
    """How many of the DSL's modules in this process hold a loaded library."""
    return sum(
        1
        for item in gc.get_objects()
        if type(item).__name__ == "CudaDialectJitModule"
        and item.cuda_library
        and not item.is_unloaded()
    )


@skipIfNotCUDA()
def test_benchmark_job_leaves_no_loaded_library_behind(
    candidate: _Candidate, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The benchmark worker's job, run here: the library its candidate loaded
    is unloaded when the job ends, so none waits for the collector to unload
    it inside the next job's capture."""
    spec, x, y = candidate
    monkeypatch.setenv("HELION_BENCHMARK_CUDAGRAPH", "1")
    torch.save((x, y), tmp_path / "args.pt")
    job = BenchmarkJob(
        fn_spec=spec,
        args_path=str(tmp_path / "args.pt"),
        fixed_repetitions=2,
        l2_flush_mode="off",
        input_banks=2,
    )
    with _collector_off():
        loaded = _modules_holding_libraries()
        for _ in range(2):
            assert job() > 0
            assert _modules_holding_libraries() == loaded
