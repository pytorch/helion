"""The compiles and the launches of several threads: what they share of the launcher and
of the CuTe DSL, which works on one object of the process."""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import wait
from contextlib import nullcontext
import gc
from importlib.util import module_from_spec
from importlib.util import spec_from_file_location
import inspect
import os
import sys
import threading
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from unittest.mock import MagicMock
from unittest.mock import patch
import warnings
import weakref

from cutlass.cutlass_dsl.cutlass import CuTeDSL
import cutlass.utils
import pytest
import torch

from helion.runtime.cute import companion_launch
from helion.runtime.cute import compile_cache
from helion.runtime.cute import exchange_workspace
from helion.runtime.cute import launch_caches
from helion.runtime.cute import launcher
from helion.runtime.cute import occupancy
from helion.runtime.cute import standalone_launcher

if TYPE_CHECKING:
    from types import ModuleType

pytestmark = pytest.mark.cpu_only


def _launcher_copy(name: str) -> ModuleType:
    """The launcher's file once more, as every exported module holds it."""
    spec = spec_from_file_location(name, standalone_launcher.__file__)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_copies_of_the_launcher_compile_one_after_another() -> None:
    """The DSL compiles on one object of the process, and every exported module
    compiles through a copy of the launcher of its own. The second copy's compile
    waits for the end of the first one's: both at once would raise errors of MLIR or
    abort. Each has neutral names, and a thread that does not compile for Helion has
    the DSL's names meanwhile."""
    dsl = CuTeDSL()  # the one of the process
    signature = inspect.signature(lambda: None)

    def name() -> str:
        return cast(
            "str", cast("Any", dsl).mangle_name("my_cutlass_gemm", (), signature)
        )

    inside, asks, leave = (threading.Event() for _ in range(3))
    done = []

    def first() -> str:
        inside.set()
        assert leave.wait(30)
        done.append("first")
        return name()

    def second() -> str:
        done.append("second")
        return name()

    def ask() -> str:
        asks.set()
        return copies[1]._standalone_compile(second, (), None)

    copies = [_launcher_copy(f"_helion_launcher_copy_{index}") for index in range(2)]
    compiled = MagicMock()
    compiled.__getitem__.return_value = lambda wrapper, **_: wrapper()
    with (
        patch.object(standalone_launcher.cute, "compile", compiled),
        ThreadPoolExecutor(2) as threads,
    ):
        outer = threads.submit(copies[0]._standalone_compile, first, (), None)
        assert inside.wait(30)
        inner = threads.submit(ask)
        assert asks.wait(30)
        waited = not wait([inner], timeout=0.2).done
        plain = name()
        leave.set()
        names = [outer.result(30), inner.result(30)]
    assert waited and done == ["first", "second"]
    assert all(text.startswith("cutedsl_my_cutedsl_gemm") for text in names), names
    assert plain == name() and plain.startswith("cutlass_my_cutlass_gemm")


def test_the_lock_is_the_one_of_the_dsl() -> None:
    """A compile of another library, in another thread, reads the record that the
    launcher clears behind its own. (CuTe DSL 4.8.1 has no lock.)"""
    dsl_lock = pytest.importorskip("cutlass.base_dsl.dsl_lock").dsl_lock
    assert standalone_launcher._STANDALONE_COMPILE_LOCK is dsl_lock
    assert _launcher_copy("_helion_launcher_copy")._STANDALONE_COMPILE_LOCK is dsl_lock


@pytest.mark.skipif(sys.platform == "win32", reason="fork is POSIX-only")
def test_the_fork_handler_is_there_before_the_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Another copy of the launcher compiles with the lock as soon as it finds it, and a
    child forked meanwhile would keep it held."""
    shared = standalone_launcher._STANDALONE_DSL_GLOBALS
    monkeypatch.delitem(shared, "_helion_compile_lock")
    found = []
    monkeypatch.setattr(
        os,
        "register_at_fork",
        lambda after_in_child: found.append("_helion_compile_lock" in shared),
    )
    lock = standalone_launcher._standalone_compile_lock()
    assert found == [False] and shared["_helion_compile_lock"] is lock


@pytest.mark.skipif(sys.platform == "win32", reason="fork is POSIX-only")
def test_a_child_forked_during_a_compile_can_compile() -> None:
    """The child has no thread that would release the lock it was forked with."""
    lock = standalone_launcher._STANDALONE_COMPILE_LOCK
    with ThreadPoolExecutor(1) as thread:
        thread.submit(lock.acquire).result()
        try:
            with warnings.catch_warnings():
                # (3.12 warns of a fork beside other threads)
                warnings.simplefilter("ignore", DeprecationWarning)
                pid = os.fork()
            if pid == 0:
                os._exit(0 if lock.acquire(timeout=10) else 1)
            _, status = os.waitpid(pid, 0)
        finally:
            thread.submit(lock.release).result()
    assert os.waitstatus_to_exitcode(status) == 0


def test_threads_that_call_a_kernel_first_together_compile_it_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second compile of the kernel would take as long again, and its libraries
    would escape ``unload_libraries``."""
    together = threading.Barrier(2)
    create = launcher._create_cute_wrapper
    compiled = []

    def create_together(*args: Any, **kwargs: Any) -> object:
        wrapper = create(*args, **kwargs)
        together.wait(30)
        return wrapper

    def compile_(wrapper: object, args: object, options: object) -> object:
        compiled.append(wrapper)
        threading.Event().wait(0.05)
        return lambda *values: values

    monkeypatch.setattr(launcher, "_create_cute_wrapper", create_together)
    monkeypatch.setattr(compile_cache, "compile_with_options", compile_)
    kernel = SimpleNamespace(__name__="scalar_kernel")

    def call() -> object:
        schema = (("scalar", "float"),)
        made = launcher._get_compiled_cute_launcher(kernel, schema, (32, 1, 1))
        assert cast("Any", made)(2.0) == (2.0,)
        return made

    with ThreadPoolExecutor(2) as threads:
        calls = [threads.submit(call) for _ in range(2)]
        made = [each.result(60) for each in calls]
    assert made[0] is made[1]
    assert len(compiled) == 1


def test_a_failed_launch_does_not_read_the_success_of_another() -> None:
    """In CuTe DSL 4.8.1 the executor of a C-API function has one cell for the CUDA
    status of all its launches, which it reads after each."""
    launched = threading.Event()
    status = []

    def launch(code: int) -> int:
        status[:] = [code]
        launched.set()
        threading.Event().wait(0.1)
        return status[0]

    function = compile_cache.CompiledCuteLauncher(object(), None)
    with (
        patch.object(compile_cache, "compile_with_options", return_value=launch),
        ThreadPoolExecutor(1) as thread,
    ):
        failed = thread.submit(function, 1)
        assert launched.wait(30)
        assert function(0) == 0
        assert failed.result(30) == 1


def test_a_probe_of_the_cluster_count_waits_for_a_compile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``HardwareInfo`` compiles the kernel that it asks the driver about."""
    lock = standalone_launcher._STANDALONE_COMPILE_LOCK
    probes = []

    def probe(cluster_size: int) -> int:
        probes.append(cluster_size)
        return 33

    monkeypatch.setattr(occupancy, "_MAX_ACTIVE_CLUSTERS_CACHE", {})
    monkeypatch.setattr(launcher, "_ensure_cute_dsl_arch_env", lambda args: None)
    monkeypatch.setattr(torch.cuda, "device", lambda index: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda index: None)
    info = SimpleNamespace(get_max_active_clusters=probe)
    monkeypatch.setattr(cutlass.utils, "HardwareInfo", lambda index: info)
    asks = threading.Event()

    def ask() -> int:
        asks.set()
        return occupancy.get_max_active_clusters(torch.device("cuda", 0), 4)

    with ThreadPoolExecutor(1) as thread:
        with lock:
            clusters = thread.submit(ask)
            assert asks.wait(30)
            assert not wait([clusters], timeout=0.2).done and not probes
        assert clusters.result(30) == 33


class _Contended(OrderedDict):
    """A launch cache in which another thread is first to drop every entry."""

    def pop(self, key: object, *default: object) -> object:
        super().pop(key, None)
        return super().pop(key, *default)

    def move_to_end(self, key: object, last: bool = True) -> None:
        super().pop(key, None)
        super().move_to_end(key, last)


def test_a_launch_cache_may_lose_an_entry_to_another_thread() -> None:
    """The threads that launch a kernel share its caches, which no lock guards: an
    entry that one of them looks up again or drops may be gone by then."""
    arguments, workspaces = _Contended(), _Contended()
    kernel = SimpleNamespace(
        __name__="kernel",
        _helion_cute_launch_arg_cache=arguments,
        _helion_test_workspaces=workspaces,
    )
    entry = launcher._CuteLaunchArgCacheEntry((), (), (), ())
    with (
        patch.object(launcher, "_cute_kernel_param_is_constexpr", return_value=()),
        patch.object(launcher, "_build_cute_schema_and_args", return_value=entry),
    ):
        # More launches than a cache keeps, and the last one again.
        for grid in (*range(1, 11), 10):
            launcher._build_cached_cute_schema_and_args(kernel, (), (grid, 1, 1))
            exchange_workspace.cached_exchange_workspace(
                kernel,
                "_helion_test_workspaces",
                (grid, None),
                device=torch.device("cpu"),
                nbytes=8,
                zero_from=0,
                limit=8,
            )
    assert [key[1][0] for key in arguments] == [*range(3, 10)]
    assert [key[0] for key in workspaces] == [*range(3, 11)]


def test_grouped_metadata_stays_in_its_cache_while_another_thread_stores_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A thread that captures a CUDA graph does not build the metadata that it
    misses: it is an error there."""

    class Cache(OrderedDict):
        def __delitem__(self, key: object, default: object = None) -> None:
            raise AssertionError("the entry was gone for a while")

        pop = __delitem__  # type: ignore[assignment]

    plan: dict[str, object] = {
        "kind": "tcgen05_grouped_static_persistent",
        "group_count": 2,
        "bm": 128,
        "bn": 64,
        "bk": 128,
        "n_size": 256,
        "k_total_size": 128,
    }
    cache = Cache()
    kernel = SimpleNamespace(
        _helion_cute_wrapper_plans=[plan],
        _helion_tcgen05_grouped_static_metadata_cache=cache,
    )
    layout = torch.arange(256, dtype=torch.int32) // 128
    # (The layout is a CUDA tensor.)
    monkeypatch.setattr(
        launcher, "_tcgen05_grouped_static_layout_arg", lambda plan, args: args[0]
    )
    monkeypatch.setattr(
        launcher, "_cuda_stream_capture_context", lambda device: (None, None)
    )

    def build() -> object:
        return launcher._build_tcgen05_grouped_static_metadata(kernel, plan, (layout,))

    first = build()
    (key,) = cache
    cache["other"] = first
    assert build() is first
    assert list(cache) == ["other", key]
    # The entry of a tensor that is gone, whose id the layout has now.
    cache[key] = SimpleNamespace(matches=lambda *tensors: False)
    second = build()
    assert cache[key] is second
    # Another thread stored its own while this one built.
    monkeypatch.setattr(
        launcher, "_tcgen05_grouped_static_metadata_cache_entry", lambda *args: None
    )
    third = build()
    assert third is not second and cache[key] is third


def test_threads_that_launch_a_kernel_first_together_share_its_caches() -> None:
    """Another cache in the first one's place would free a workspace whose address a
    CUDA graph of the other thread holds."""
    other_threads = OrderedDict()

    class Kernel:
        def __getattr__(self, name: str) -> object:
            # Another thread makes the cache just after this one found none.
            vars(self)[name] = other_threads
            raise AttributeError(name)

    assert launch_caches.kernel_cache(Kernel(), "_cache") is other_threads


def test_threads_that_launch_into_one_graph_share_a_workspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The graph replays with the address of the one that the kernel keeps."""
    first, spare = torch.zeros(2), torch.zeros(2)

    class Cache(OrderedDict):
        def setdefault(self, key: object, default: object = None) -> object:
            # Another thread keeps its own just before this one does.
            return super().setdefault(key, first)

    device, spares = torch.device("cpu"), OrderedDict({("cpu", None, 8): spare})
    kernel = SimpleNamespace(
        _helion_test_workspaces=Cache(),
        _helion_tcgen05_dynamic_tensormap_workspace_cache=Cache(),
        _helion_cute_companion_state_cache=Cache(),
        _helion_cute_companion_spare_states=spares,
    )
    graph = MagicMock()
    capture = MagicMock(return_value=(7, 101))
    monkeypatch.setattr(launcher, "_cuda_stream_capture_context", capture)
    monkeypatch.setattr(launcher, "get_num_sm", lambda device: 132)
    monkeypatch.setattr(companion_launch, "cuda_stream_capture_context", capture)
    monkeypatch.setitem(launch_caches._GRAPHS_UNDERWAY, id(graph), (graph, None))
    capturing = launch_caches.ACTIVE_CUDA_GRAPH.set(graph)
    try:
        exchange = exchange_workspace.cached_exchange_workspace(
            kernel,
            "_helion_test_workspaces",
            (7, 101),
            device=device,
            nbytes=8,
            zero_from=0,
            limit=8,
        )
        tensormaps = launcher._tcgen05_grouped_dynamic_tensormap_workspace(
            kernel, device=device, tensormap_count=1
        )
        state = companion_launch.companion_state(kernel, device, (1, 1, 1), 8)
    finally:
        launch_caches.ACTIVE_CUDA_GRAPH.reset(capturing)
    assert exchange is first and tensormaps is first and state is first
    # This thread's graph takes them out of the caches when it dies.
    retained = [call.args[3] for call in graph._helion_resources.retain.mock_calls]
    assert len(retained) == 3 and all(tensor is first for tensor in retained)
    # The state that this thread took from the spares serves the next graph.
    assert [*spares.values()] == [spare]


def test_a_dropped_copy_of_the_launcher_is_freed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An exported module's namespace holds its compiled kernels, and the
    autotuner's handoff evaluation loads and drops one module a case. What the
    copies leave on the DSL's class and in its module keeps no namespace of a copy:
    not that of the first one, which leaves the mangler and the flag there, nor
    that of the last, which installs its function."""
    shared = vars(sys.modules[CuTeDSL.__module__])
    monkeypatch.setattr(CuTeDSL, "mangle_name", shared["_helion_dsl_mangle_name"])
    for key in ("_helion_dsl_mangle_name", "_helion_neutral_names"):
        monkeypatch.delitem(shared, key)
    functions = [
        weakref.ref(_launcher_copy(f"_helion_dropped_copy_{index}")._standalone_compile)
        for index in range(3)
    ]
    gc.collect()
    assert [function() for function in functions] == [None, None, None]
    assert cast("Any", CuTeDSL).mangle_name.__globals__ == {}
