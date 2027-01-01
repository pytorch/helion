"""helion.inductor's kernels tuned behind the kernel before them
(``helion.inductor.kernel_sequence``), with stand-in kernels on CPU;
``test_inductor_backend.py`` checks a compiled graph's on a GPU."""

from __future__ import annotations

import gc
import json
import os
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock
import weakref

import pytest
import torch

import helion
from helion import exc
from helion._compat import requires_torch_version

if not requires_torch_version("2.16"):
    # helion.inductor raises ImportError below torch 2.16 (helion/inductor/__init__.py).
    pytest.skip("helion.inductor needs torch 2.16", allow_module_level=True)

# After the check: torch 2.13 and 2.14 may not have it.
from torch._inductor.codegen.wrapper import CommentLine
from torch._inductor.codegen.wrapper import KernelDefinitionLine

from helion._testing import cpu_render_target
from helion._testing import skipUnlessBackends
from helion._testing.inductor_cpu import cuda_tensor
from helion._testing.inductor_cpu import helion_output_code
from helion._testing.inductor_cpu import stock_inductor_fusion
from helion.autotuner import local_cache
from helion.autotuner.base_cache import AutotuneCacheBase
from helion.autotuner.base_search import BaseSearch
from helion.autotuner.benchmark_prelude import PreludeRefused
from helion.autotuner.benchmark_prelude import PreludeSearchFailed
from helion.autotuner.benchmark_prelude import active_prelude
from helion.autotuner.benchmark_prelude import alone_in_place_of
from helion.autotuner.benchmark_prelude import is_followed_in_sequence
from helion.inductor import kernel_sequence
from helion.inductor import tuner
from helion.inductor.codegen.scheduling import HelionScheduling
from helion.inductor.codegen.sequence import module_key
from helion.inductor.codegen.sequence import note_call
from helion.inductor.codegen.sequence import note_definition
from helion.inductor.codegen.sequence import predecessor
from helion.inductor.kernel_sequence import GraphKernels
from helion.inductor.kernel_sequence import in_sequence
import helion.language as hl
from helion.runtime import settings
from helion.runtime.kernel import BoundKernel
from helion.runtime.ref_mode import RefMode
from helion.runtime.settings import default_autotuner_fn

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from helion.autotuner.base_search import BaseAutotuner
    from helion.runtime.settings import AutotunerFunction

pytestmark = pytest.mark.cpu_only


def fill(buffer: torch.Tensor, value: float) -> None:
    buffer.fill_(value)


def double_into(x: torch.Tensor, out: torch.Tensor) -> None:
    out.copy_(x * 2)


@pytest.fixture(autouse=True)
def timers_take_a_prelude(monkeypatch: pytest.MonkeyPatch) -> None:
    """The stand-in kernels' searches could time behind a prelude
    (``benchmark_prelude_unsupported``, which the provider tests check) and
    read short kernels from the trace (``times_short_kernels``)."""
    monkeypatch.setattr(
        kernel_sequence,
        "benchmark_prelude_unsupported",
        lambda settings, config_spec, kernel: None,
    )
    monkeypatch.setattr(kernel_sequence, "times_short_kernels", lambda bound: True)


class _Kernel:
    """A stand-in for a Helion kernel: its calls note the prelude they are
    timed behind and whether a later kernel follows them, and its compiled
    function is ``fn``."""

    def __init__(
        self,
        fn: object,
        autotuner_fn: object = default_autotuner_fn,
        ref_mode: RefMode = RefMode.OFF,
    ) -> None:
        self.fn = fn
        self.autotuner_fn = autotuner_fn
        self.ref_mode = ref_mode
        self.preludes: list[object] = []
        self.followed: list[bool] = []
        self.name = getattr(fn, "__name__", "kernel")
        self.settings = SimpleNamespace(autotune_prelude_regime="flush")

    def normalize_args(self, *args: object) -> tuple[object, ...]:
        return args

    def __call__(self, *args: object) -> object:
        self.preludes.append(active_prelude())
        self.followed.append(is_followed_in_sequence())
        return self.fn(*args)  # pyrefly: ignore [not-callable]

    def bind(self, args: tuple[object, ...]) -> SimpleNamespace:
        def compile_config(allow_print: bool) -> object:
            if self.ref_mode != RefMode.OFF:
                # (no config: the call ran eagerly)
                raise RuntimeError("no config provided and no implicit config")
            return self.fn

        return SimpleNamespace(
            compile_config=compile_config,
            settings=SimpleNamespace(
                autotuner_fn=self.autotuner_fn, ref_mode=self.ref_mode
            ),
            config_spec=None,
        )


def _module(autotuner_fn: object = default_autotuner_fn) -> dict[str, object]:
    module: dict[str, object] = {}
    for name, fn, after in (("first", fill, None), ("second", double_into, "first")):
        module[name] = in_sequence(  # pyrefly: ignore
            _Kernel(fn, autotuner_fn), module, name, after=after
        )
    return module


def test_a_first_call_is_timed_behind_the_call_before() -> None:
    module = _module()
    first, second = module["first"], module["second"]
    buffer, out = torch.zeros(4), torch.zeros(4)
    module["first"](buffer, 3.0)  # pyrefly: ignore [not-callable]
    module["second"](buffer, out)  # pyrefly: ignore [not-callable]
    assert torch.equal(out, torch.full([4], 6.0))
    assert first.kernel.preludes == [None]  # pyrefly: ignore [missing-attribute]
    # The first kernel's search knows a kernel runs right behind it (the
    # final verification of LFBOTreeSearch then prefers a release of its
    # dependents, and on CuTe the kernel keeps that search as its default at
    # quick effort: test_default_autotuner.py); the last's does not, and
    # neither does a search outside the sequence.
    assert first.kernel.followed == [True]  # pyrefly: ignore [missing-attribute]
    assert second.kernel.followed == [False]  # pyrefly: ignore [missing-attribute]
    assert not is_followed_in_sequence()
    (prelude,) = second.kernel.preludes  # pyrefly: ignore [missing-attribute]
    (step,) = prelude.steps
    # The buffer the first call filled is the one the second reads.
    assert step.fn is fill and step.args[0] is buffer and prelude.args[0] is buffer
    # The module calls the kernels themselves from now on, and keeps no call.
    assert module["first"] is first.kernel  # pyrefly: ignore [missing-attribute]
    assert module["second"] is second.kernel  # pyrefly: ignore [missing-attribute]
    graph = module["_helion_graph_kernels"]
    assert isinstance(graph, GraphKernels) and graph.last is None


@pytest.mark.parametrize("copied", [False, True])
def test_deferred_alignment_check(copied: bool) -> None:
    module = _module()
    check = torch._C._dynamo.guards.copy_if_misaligned
    module["copy_if_misaligned"] = check
    buffer, out = torch.zeros(4), torch.zeros(4)
    module["first"](buffer, 3.0)  # pyrefly: ignore [not-callable]
    x = torch.zeros(5)[int(copied) :]
    aligned = module["copy_if_misaligned"](x)  # pyrefly: ignore [not-callable]
    assert (aligned is not x) == copied
    module["second"](buffer, out)  # pyrefly: ignore [not-callable]
    assert module["copy_if_misaligned"] is check
    [prior] = module["second"].preludes  # pyrefly: ignore [missing-attribute]
    assert (prior is None) == copied


def test_a_kernel_behind_another_searches_in_the_cycle_regime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Behind the call before, the search times its candidates in cycles of
    # that call and the candidate; a kernel tuned alone keeps its setting,
    # and so does one whose setting the environment names.
    monkeypatch.delenv("HELION_AUTOTUNE_PRELUDE_REGIME", raising=False)
    monkeypatch.delenv("HELION_BENCHMARK_CUDAGRAPH", raising=False)
    module = _module()
    first, second = module["first"], module["second"]
    assert first.kernel.settings.autotune_prelude_regime == "flush"  # pyrefly: ignore [missing-attribute]
    assert second.kernel.settings.autotune_prelude_regime == "cycle"  # pyrefly: ignore [missing-attribute]
    # (an empty variable is unset, as for Settings)
    monkeypatch.setenv("HELION_AUTOTUNE_PRELUDE_REGIME", " ")
    assert _module()["second"].kernel.settings.autotune_prelude_regime == "cycle"  # pyrefly: ignore [missing-attribute]
    # The user's choice of regime, whatever it names, leaves the kernel's
    # setting alone (the stand-in's is "flush"), and so does an opt-out of
    # timing CUDA graphs, which the cycle timer captures.
    for name, value in (
        ("HELION_AUTOTUNE_PRELUDE_REGIME", "cycle"),
        ("HELION_BENCHMARK_CUDAGRAPH", "0"),
    ):
        monkeypatch.delenv("HELION_AUTOTUNE_PRELUDE_REGIME", raising=False)
        monkeypatch.setenv(name, value)
        second = _module()["second"]
        assert second.kernel.settings.autotune_prelude_regime == "flush"  # pyrefly: ignore [missing-attribute]
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HELION_BENCHMARK_CUDAGRAPH", "1")
    assert _module()["second"].kernel.settings.autotune_prelude_regime == "cycle"  # pyrefly: ignore [missing-attribute]


def test_later_calls_skip_the_sequence() -> None:
    module = _module()
    first = module["first"]
    buffer = torch.zeros(4)
    for value in (1.0, 2.0):
        module["first"](buffer, value)  # pyrefly: ignore [not-callable]
    # The second call went to the kernel itself, outside any prelude block.
    assert first.kernel.preludes == [None, None]  # pyrefly: ignore [missing-attribute]
    graph = module["_helion_graph_kernels"]
    assert isinstance(graph, GraphKernels) and graph.launched == 1


def _second_kernel_preludes(module: dict[str, object]) -> list[object]:
    """The preludes the second kernel's first call was timed behind."""
    buffer, out = torch.zeros(4), torch.zeros(4)
    module["first"](buffer, 3.0)  # pyrefly: ignore [not-callable]
    module["second"](buffer, out)  # pyrefly: ignore [not-callable]
    assert torch.equal(out, torch.full([4], 6.0))
    return module["second"].preludes  # pyrefly: ignore [missing-attribute]


def test_a_kernel_whose_search_cannot_time_behind_a_prelude_is_tuned_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HELION_AUTOTUNE_L2_FLUSH=0, graph replays, timing in this process or a
    distributed kernel (``benchmark_prelude_unsupported``), and a custom
    autotuner, whose provider may not run a prelude: the search would refuse
    one, so the second kernel is called outside any prelude block."""
    assert _second_kernel_preludes(_module(autotuner_fn=lambda *args: None)) == [None]
    monkeypatch.setattr(
        kernel_sequence,
        "benchmark_prelude_unsupported",
        lambda settings, config_spec, kernel: "the regime does not flush per call",
    )
    assert _second_kernel_preludes(_module()) == [None]


def test_the_tuner_process_searches_behind_the_call_before() -> None:
    """helion.inductor.tuner's autotuner_fn runs the default search in the
    tuner process, behind the prelude the call is timed behind here
    (``runs_default_search``)."""
    (prelude,) = _second_kernel_preludes(_module(autotuner_fn=tuner.autotuner_fn))
    assert prelude is not None
    (step,) = prelude.steps  # pyrefly: ignore [missing-attribute]
    assert step.fn is fill


def test_a_kernel_that_skips_the_first_run_is_tuned_alone_later() -> None:
    """Three kernels, the middle one in a branch the first run does not
    take: the call kept for a prelude goes once the last kernel the module
    defines has run, and the middle kernel's first call, in a later run, is
    tuned alone rather than behind a call of the first run."""
    module: dict[str, object] = {}
    for name, fn, after in (
        ("first", fill, None),
        ("branch", double_into, "first"),
        ("last", fill, "branch"),
    ):
        module[name] = in_sequence(  # pyrefly: ignore
            _Kernel(fn), module, name, after=after
        )
    branch, last = module["branch"], module["last"]
    buffer, out = torch.zeros(4), torch.zeros(4)
    module["first"](buffer, 3.0)  # pyrefly: ignore [not-callable]
    module["last"](buffer, 1.0)  # pyrefly: ignore [not-callable]
    # The call before the last kernel's is the first kernel's, not the
    # branch's it names: tuned alone.
    assert last.kernel.preludes == [None]  # pyrefly: ignore [missing-attribute]
    graph = module["_helion_graph_kernels"]
    assert isinstance(graph, GraphKernels) and graph.last is None
    module["branch"](buffer, out)  # pyrefly: ignore [not-callable]
    assert branch.kernel.preludes == [None]  # pyrefly: ignore [missing-attribute]


def test_a_kernel_whose_search_reads_events_is_tuned_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A search that reads its candidates between CUDA events (Triton's)
    could not resolve a short kernel behind the call before: the second
    kernel is tuned alone."""
    monkeypatch.setattr(kernel_sequence, "times_short_kernels", lambda bound: False)
    module = _module()
    buffer, out = torch.zeros(4), torch.zeros(4)
    module["first"](buffer, 3.0)  # pyrefly: ignore [not-callable]
    second = module["second"]
    module["second"](buffer, out)  # pyrefly: ignore [not-callable]
    assert second.kernel.preludes == [None]  # pyrefly: ignore [missing-attribute]


def test_a_kernel_after_no_kernel_is_tuned_alone() -> None:
    """``after=None`` (another launch came between the two calls, or the call
    before was a later call of its kernel): the kernel is tuned alone, and
    the call before it, which no kernel names, is not kept."""
    module: dict[str, object] = {}
    for name, fn in (("first", fill), ("second", double_into)):
        module[name] = in_sequence(_Kernel(fn), module, name)  # pyrefly: ignore
    second = module["second"]
    graph = module["_helion_graph_kernels"]
    assert isinstance(graph, GraphKernels) and not graph.wanted
    buffer, out = torch.zeros(4), torch.zeros(4)
    module["first"](buffer, 3.0)  # pyrefly: ignore [not-callable]
    assert graph.last is None
    module["second"](buffer, out)  # pyrefly: ignore [not-callable]
    assert second.kernel.preludes == [None]  # pyrefly: ignore [missing-attribute]


@pytest.mark.parametrize(
    "failure",
    [
        PreludeSearchFailed(": 3 of the 3 tested configs had no reading"),
        PreludeRefused("a benchmark prelude requires arguments that can cross"),
    ],
)
def test_a_search_that_fails_behind_the_prelude_is_tuned_alone(
    failure: Exception,
) -> None:
    """A prelude that failed in the benchmark worker and left the search
    without a config, or that the provider refused: the kernel is tuned
    alone, once the copies that the failed search made are freed."""
    copies: list[weakref.ref[torch.Tensor]] = []

    class _Fragile(_Kernel):
        def __call__(self, *args: object) -> object:
            if active_prelude() is not None:
                self.preludes.append(active_prelude())
                copy = torch.zeros(4)
                copies.append(weakref.ref(copy))
                raise failure
            assert copies[0]() is None
            return super().__call__(*args)

    module: dict[str, object] = {}
    module["first"] = in_sequence(_Kernel(fill), module, "first")  # pyrefly: ignore
    second = module["second"] = in_sequence(  # pyrefly: ignore
        _Fragile(double_into), module, "second", after="first"
    )
    buffer, out = torch.zeros(4), torch.zeros(4)
    module["first"](buffer, 3.0)  # pyrefly: ignore [not-callable]
    module["second"](buffer, out)  # pyrefly: ignore [not-callable]
    assert torch.equal(out, torch.full([4], 6.0))
    preludes = second.kernel.preludes  # pyrefly: ignore [missing-attribute]
    assert len(preludes) == 2 and preludes[0] is not None and preludes[1] is None


def _add_one(x: torch.Tensor, out: torch.Tensor) -> None:
    for i in hl.tile(x.size(0)):
        out[i] = x[i] + 1


def test_a_tuner_process_searches_under_the_default_dtype_of_its_parent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # It serves the searches of a whole process, whose default dtype may change.
    monkeypatch.setattr(tuner, "_search", lambda search: torch.get_default_dtype())
    for dtype in (torch.float64, torch.float32):
        search = Mock(environ=dict(os.environ), default_dtype=dtype)
        assert tuner._reply(search) is dtype
        assert torch.get_default_dtype() is torch.float32


def _search_elsewhere(
    bound: BoundKernel[object], args: Sequence[object], **kwargs: object
) -> BaseAutotuner:
    """``tuner.autotuner_fn`` for arguments on a GPU, which these stand for."""
    cache = default_autotuner_fn(bound, args, **kwargs)
    assert isinstance(cache, AutotuneCacheBase)
    return tuner._TunedElsewhere(cache, bound, args, kwargs, torch.device("cuda:0"))


@skipUnlessBackends(["triton", "cute"])
@pytest.mark.parametrize("autotuner_fn", [default_autotuner_fn, _search_elsewhere])
@pytest.mark.parametrize("failure", [PreludeSearchFailed, PreludeRefused])
def test_the_next_process_finds_the_config_of_a_kernel_tuned_alone(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    failure: type[Exception],
    autotuner_fn: AutotunerFunction,
) -> None:
    """The second kernel's search behind the first kernel's call fails, and
    the kernel is tuned alone. The next process looks behind that call
    first: it finds the config there without a search, also where a miss is
    an error, and HELION_FORCE_AUTOTUNE searches behind the call again. Both
    with the search in this process and, simulated in it, in the tuner
    process."""
    searches: list[str] = []

    def search(self: BaseSearch, *, skip_cache: bool = False) -> helion.Config:
        if self._benchmark_prelude is not None:
            searches.append("behind")
            raise failure("no reading")
        searches.append("alone")
        # The forced search's winner is another config than the first one's.
        block = 2 if self.settings.force_autotune else 4
        default = self.config_spec.default_config()
        return helion.Config(**{**default.config, "block_sizes": [block]})

    def tuner_process(
        self: tuner._TunerProcess,
        cache: AutotuneCacheBase,
        bound: BoundKernel[object],
        args: Sequence[object],
        kwargs: dict[str, object],
        device: torch.device,
        skip_cache: bool,
    ) -> helion.Config:
        # (it gets this process's prelude, and not the mark of a search that
        # stands in for another)
        with alone_in_place_of(None):
            return cache.autotune(skip_cache=skip_cache)

    monkeypatch.setattr(BaseSearch, "autotune", search)
    monkeypatch.setattr(tuner._TunerProcess, "run", tuner_process)
    monkeypatch.setattr(settings, "_default_searches", [_search_elsewhere])
    # The binding, the config space, the cache and its keys are the real ones.
    # Only the device that a key names is a stand-in (it has none for the CPU),
    # and the compiled kernel.
    monkeypatch.setattr(local_cache, "extract_device", lambda args: torch.device("mps"))
    monkeypatch.setattr(local_cache, "get_device_name", lambda device: "a GPU")
    monkeypatch.setattr(
        BoundKernel,
        "compile_config",
        lambda self, config=None, **kwargs: lambda x, out: out.copy_(x + 1),
    )
    monkeypatch.setenv("HELION_CACHE_DIR", str(tmp_path))
    for name in ("SKIP_CACHE", "FORCE_AUTOTUNE", "ASSERT_CACHE_HIT"):
        monkeypatch.delenv(f"HELION_{name}", raising=False)

    def first_run(value: float) -> list[str]:
        """The searches of the first run of a graph of two kernels in a
        process of its own; the first kernel's call takes ``value``."""
        searches.clear()
        kernel = helion.kernel(
            _add_one,
            static_shapes=True,
            autotune_effort="quick",
            autotune_cache="LocalAutotuneCache",
            autotuner_fn=autotuner_fn,
            ref_mode=RefMode.OFF,
        )
        module: dict[str, object] = {}
        module["first"] = in_sequence(_Kernel(fill), module, "first")  # pyrefly: ignore
        module["second"] = in_sequence(kernel, module, "second", after="first")
        buffer, out = torch.zeros(4), torch.zeros(4)
        module["first"](buffer, value)  # pyrefly: ignore [not-callable]
        module["second"](buffer, out)  # pyrefly: ignore [not-callable]
        assert torch.equal(out, torch.full([4], value + 1))
        return list(searches)

    with cpu_render_target():
        # Behind another call the search alone is a cache hit.
        for value, ran in ((3.0, ["behind", "alone"]), (5.0, ["behind"])):
            assert first_run(value) == ran
            with monkeypatch.context() as patched:
                patched.setenv("HELION_ASSERT_CACHE_HIT", "1")
                assert first_run(value) == []
        monkeypatch.setenv("HELION_FORCE_AUTOTUNE", "1")
        assert first_run(3.0) == ["behind", "alone"]
    # The forced winner replaced the entry alone and the one behind the call
    # with 3.0; the one behind the call with 5.0 is the first winner's.
    entries = [json.loads(path.read_text()) for path in tmp_path.glob("*.best_config")]
    configs = [json.loads(entry["config"]) for entry in entries]
    assert sorted(config["block_sizes"] for config in configs) == [[2], [2], [4]]


@skipUnlessBackends(["triton", "cute"])
@pytest.mark.parametrize("autotuner_fn", [default_autotuner_fn, _search_elsewhere])
@pytest.mark.parametrize("failure", [PreludeSearchFailed, PreludeRefused])
def test_a_refused_config_of_a_kernel_tuned_alone_is_tuned_again(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    failure: type[Exception],
    autotuner_fn: AutotunerFunction,
) -> None:
    """The config of a kernel that was tuned alone sits under both keys, and
    a later version's code generation refuses it. The next process meets it
    behind the call before, where the search that answers the refusal fails
    as the first one did: that is no answer, and the search alone, which
    reads the same refused config, replaces both entries. The process after
    it finds the new config without a search."""
    searches: list[str] = []
    refused: set[int] = set()

    def search(self: BaseSearch, *, skip_cache: bool = False) -> helion.Config:
        if self._benchmark_prelude is not None:
            searches.append("behind")
            raise failure("no reading")
        searches.append("alone")
        block = 2 if refused else 4
        default = self.config_spec.default_config()
        return helion.Config(**{**default.config, "block_sizes": [block]})

    def tuner_process(
        self: tuner._TunerProcess,
        cache: AutotuneCacheBase,
        bound: BoundKernel[object],
        args: Sequence[object],
        kwargs: dict[str, object],
        device: torch.device,
        skip_cache: bool,
    ) -> helion.Config:
        with alone_in_place_of(None):
            return cache.autotune(skip_cache=skip_cache)

    def compile_config(
        self: BoundKernel[object], config: helion.Config, **kwargs: object
    ) -> object:
        if config.block_sizes[0] in refused:
            raise exc.BackendUnsupported(self.env.backend.name, "the block size")
        return lambda x, out: out.copy_(x + 1)

    monkeypatch.setattr(BaseSearch, "autotune", search)
    monkeypatch.setattr(tuner._TunerProcess, "run", tuner_process)
    monkeypatch.setattr(settings, "_default_searches", [_search_elsewhere])
    monkeypatch.setattr(local_cache, "extract_device", lambda args: torch.device("mps"))
    monkeypatch.setattr(local_cache, "get_device_name", lambda device: "a GPU")
    monkeypatch.setattr(BoundKernel, "compile_config", compile_config)
    monkeypatch.setenv("HELION_CACHE_DIR", str(tmp_path))
    for name in ("SKIP_CACHE", "FORCE_AUTOTUNE", "ASSERT_CACHE_HIT"):
        monkeypatch.delenv(f"HELION_{name}", raising=False)

    def first_run() -> tuple[list[str], list[list[int]]]:
        """The searches of the first run of a graph of two kernels in a
        process of its own, and the block sizes of the entries after it."""
        searches.clear()
        kernel = helion.kernel(
            _add_one,
            static_shapes=True,
            autotune_effort="quick",
            autotune_cache="LocalAutotuneCache",
            autotuner_fn=autotuner_fn,
            ref_mode=RefMode.OFF,
        )
        module: dict[str, object] = {}
        module["first"] = in_sequence(_Kernel(fill), module, "first")  # pyrefly: ignore
        module["second"] = in_sequence(kernel, module, "second", after="first")
        buffer, out = torch.zeros(4), torch.zeros(4)
        module["first"](buffer, 3.0)  # pyrefly: ignore [not-callable]
        module["second"](buffer, out)  # pyrefly: ignore [not-callable]
        assert torch.equal(out, torch.full([4], 4.0))
        entries = [json.loads(p.read_text()) for p in tmp_path.glob("*.best_config")]
        configs = [json.loads(entry["config"]) for entry in entries]
        return list(searches), sorted(config["block_sizes"] for config in configs)

    with cpu_render_target():
        assert first_run() == (["behind", "alone"], [[4], [4]])
        refused.add(4)
        assert first_run() == (["behind", "alone"], [[2], [2]])
        assert first_run() == ([], [[2], [2]])


@pytest.mark.parametrize(
    "failure",
    [
        exc.NoConfigFound(),
        exc.InvalidAPIUsage("a codegen error"),
        # (of the kernel's own run, say, which may have written its arguments)
        torch.OutOfMemoryError("CUDA out of memory."),
    ],
)
def test_a_kernel_that_fails_behind_the_prelude_on_its_own_is_not_tuned_again(
    failure: Exception,
) -> None:
    """A search without a working config, or a kernel that does not compile,
    fails behind the prelude as it would alone: it is not searched again."""

    class _Broken(_Kernel):
        def __call__(self, *args: object) -> object:
            self.preludes.append(active_prelude())
            raise failure

    module: dict[str, object] = {}
    module["first"] = in_sequence(_Kernel(fill), module, "first")  # pyrefly: ignore
    second = module["second"] = in_sequence(  # pyrefly: ignore
        _Broken(double_into), module, "second", after="first"
    )
    buffer, out = torch.zeros(4), torch.zeros(4)
    module["first"](buffer, 3.0)  # pyrefly: ignore [not-callable]
    with pytest.raises(type(failure)):
        module["second"](buffer, out)  # pyrefly: ignore [not-callable]
    preludes = second.kernel.preludes  # pyrefly: ignore [missing-attribute]
    assert len(preludes) == 1 and preludes[0] is not None
    # The failed call keeps the first kernel's call (its arguments) no longer.
    graph = module["_helion_graph_kernels"]
    assert isinstance(graph, GraphKernels) and graph.last is None


def test_a_kernel_that_fails_to_bind_lets_the_call_before_go() -> None:
    """A first call that fails before it runs (its kernel does not bind)
    keeps the call before it, and that call's tensors, no longer."""

    class _Unbound(_Kernel):
        def bind(self, args: tuple[object, ...]) -> SimpleNamespace:
            raise exc.InvalidAPIUsage("a binding error")

    module: dict[str, object] = {}
    module["first"] = in_sequence(_Kernel(fill), module, "first")  # pyrefly: ignore
    module["second"] = in_sequence(  # pyrefly: ignore
        _Unbound(double_into), module, "second", after="first"
    )
    buffer, out = torch.zeros(4), torch.zeros(4)
    module["first"](buffer, 3.0)  # pyrefly: ignore [not-callable]
    graph = module["_helion_graph_kernels"]
    assert isinstance(graph, GraphKernels) and graph.last is not None
    with pytest.raises(exc.InvalidAPIUsage):
        module["second"](buffer, out)  # pyrefly: ignore [not-callable]
    assert graph.last is None


class _Wrapper:
    """The ``lines`` of Inductor's wrapper codegen and its root (a graph
    partition's or a subgraph's is its parent's), as ``codegen.sequence``
    reads them."""

    def __init__(self, parent: _Wrapper | None = None) -> None:
        self.lines: list[object] = []
        self.parent = parent

    def get_root_graph(self) -> _Wrapper:
        return self if self.parent is None else self.parent.get_root_graph()

    def call(self, name: str) -> None:
        self.lines.append(f"{name}(buf0, buf1)")
        note_call(self, name, ["buf0", "buf1"])  # pyrefly: ignore [bad-argument-type]


def _after(wrapper: _Wrapper) -> str | None:
    return predecessor(wrapper)  # pyrefly: ignore [bad-argument-type]


def test_a_first_call_is_named_behind_the_helion_call_just_before_it() -> None:
    """Frees, comments, ``del`` and ``pass`` lines between two Helion kernel
    calls launch nothing: the second kernel's first call is timed behind the
    first's."""
    wrapper = _Wrapper()
    assert _after(wrapper) is None
    wrapper.call("helion_k0")
    wrapper.lines += [
        CommentLine("# Topologically Sorted Source Nodes: [sum_1]"),
        "del buf0",
        "pass",
        "",
    ]
    assert _after(wrapper) == "helion_k0"


def test_deferred_matrix_inputs_keep_the_predecessor() -> None:
    def fn(x: torch.Tensor, w: torch.Tensor, residual: torch.Tensor):
        h = x @ w
        return h, (h + residual).sum(1)

    args = [cuda_tensor(1024, 1024, dtype=torch.bfloat16) for _ in range(3)]
    with stock_inductor_fusion():
        source = helion_output_code(fn, *args, autotune_effort="full")
    lines = source.splitlines()
    first, second = [
        i
        for i, line in enumerate(lines)
        if line.lstrip().startswith("helion_fused_") and " = " not in line
    ]
    assert any(
        "copy_if_misaligned(" in line or "assert_size_stride" in line
        for line in lines[first + 1 : second]
    )
    assert source.count(" = helion_in_sequence(") == 2
    assert source.count("after=None") == 1


def test_deferred_input_guard_keeps_the_predecessor() -> None:
    wrapper = _Wrapper()
    wrapper.call("helion_k0")
    wrapper.lines.append("arg1_1 = copy_if_misaligned(arg1_1)")
    assert _after(wrapper) == "helion_k0"
    wrapper.lines.append("arg1_1 = copy_if_misaligned(arg1_1_orig)")
    assert _after(wrapper) is None


def test_a_first_call_after_another_launch_is_tuned_alone() -> None:
    """An extern kernel between the two calls, or a later call of the kernel
    before (the runtime records only first calls: ``K(a); K(b); L(c)``
    would time ``L`` behind ``K(a)``): no kernel is named."""
    wrapper = _Wrapper()
    wrapper.call("helion_k0")
    wrapper.lines.append("extern_kernels.mm(buf1, arg1_1, out=buf2)")
    assert _after(wrapper) is None
    wrapper.call("helion_k1")
    assert _after(wrapper) == "helion_k1"
    wrapper.call("helion_k1")
    assert _after(wrapper) is None


def test_a_first_call_across_graph_partitions_is_tuned_alone() -> None:
    """Partitions of one graph share its kernels: K's call in the second
    partition is not its first, and the call before a partition's first
    call is in another wrapper, across the op that split the graph."""
    root = _Wrapper()
    first, second = _Wrapper(root), _Wrapper(root)
    first.call("helion_k")
    assert _after(second) is None
    second.call("helion_k")
    assert _after(second) is None
    second.call("helion_l")
    assert _after(second) == "helion_l"


def test_a_kernel_behind_another_loads_a_module_of_its_own() -> None:
    """Graphs with one kernel source share its PyCodeCache module, and so
    the config the first to call it selects: a kernel timed behind another
    loads its module under the other kernel's source."""
    alone = HelionScheduling.format_kernel_definition("helion_k", "src")
    assert "helion_k = PyCodeCache.load(helion_k_source).kernel" in alone
    assert 'helion_in_sequence(helion_k, globals(), "helion_k", after=None)' in alone
    behind = HelionScheduling.format_kernel_definition(
        "helion_l", "src", "helion_k", "0123456789abcdef"
    )
    assert (
        "helion_l = PyCodeCache.load(helion_l_source, '0123456789abcdef').kernel"
        in behind
    )
    assert "after='helion_k'" in behind


def test_reference_mode_runs_the_kernels_without_a_sequence() -> None:
    """HELION_INTERPRET=1 runs each kernel eagerly: no config to record
    for a prelude, so no kernel is timed behind another."""
    module: dict[str, object] = {}
    for name, fn, after in (("first", fill, None), ("second", double_into, "first")):
        module[name] = in_sequence(  # pyrefly: ignore
            _Kernel(fn, ref_mode=RefMode.EAGER), module, name, after=after
        )
    second = module["second"]
    buffer, out = torch.zeros(4), torch.zeros(4)
    module["first"](buffer, 3.0)  # pyrefly: ignore [not-callable]
    module["second"](buffer, out)  # pyrefly: ignore [not-callable]
    assert torch.equal(out, torch.full([4], 6.0))
    assert second.kernel.preludes == [None]  # pyrefly: ignore [missing-attribute]


def test_a_kernel_behind_another_keys_its_module_on_that_kernels_key() -> None:
    """C behind B behind A and C behind B behind D: B runs at the config
    selected behind A in one graph and behind D in the other, so the two
    Cs load modules of their own, though B's source is the same."""
    keys = []
    for first in ("a_source", "d_source"):
        wrapper = _Wrapper()
        module_key(wrapper, "helion_b", "helion_x", first, [])  # pyrefly: ignore
        keys.append(module_key(wrapper, "helion_c", "helion_b", "b_source", []))  # pyrefly: ignore
    assert keys[0] != keys[1]
    # A kernel behind one that was tuned alone keys on its source alone.
    wrapper = _Wrapper()
    alone = module_key(wrapper, "helion_c", "helion_b", "b_source", [])  # pyrefly: ignore
    assert alone not in keys and len(alone) == 16


def test_a_kernel_behind_another_keys_its_module_on_the_buffers_they_share() -> None:
    """B in ``A(x, tmp); B(tmp, out)`` reads the buffer A has just written,
    and in ``A(x, tmp); B(y, out)`` one A did not touch: the two load modules
    of their own, though the sources are the same.  B passing A's buffer
    through a view shares it as well."""

    def key(b_args: list[str]) -> str:
        wrapper = _Wrapper()
        note_call(wrapper, "helion_a", ["x", "tmp"])  # pyrefly: ignore
        return module_key(wrapper, "helion_b", "helion_a", "a_source", b_args)  # pyrefly: ignore

    behind = key(["tmp", "out"])
    assert behind != key(["y", "out"])
    assert behind == key(["tmp.view(4, 4)", "out"])


@pytest.mark.parametrize(
    "between",
    [
        "extern_kernels.mm(buf1, arg1_1, out=buf2)",
        "arg1_1 = copy_if_misaligned(arg1_1)",
    ],
)
def test_consecutive_repeat_calls_mark_definition_followed(between: str) -> None:
    """Two consecutive calls of the same kernel with no GPU launch between
    them update its ``KernelDefinitionLine`` to pass ``followed=True``; an
    intervening launch leaves ``followed`` unset, and recording a definition
    does not retain the wrapper past garbage collection."""
    wrapper = _Wrapper()
    body = HelionScheduling.format_kernel_definition("helion_k", "src")
    followed_body = HelionScheduling.format_kernel_definition(
        "helion_k", "src", followed=True
    )
    defn = KernelDefinitionLine(wrapper, "helion_k", body)  # pyrefly: ignore [bad-argument-type]
    wrapper.lines.append(defn)
    note_definition(wrapper, "helion_k", defn, followed_body)  # pyrefly: ignore [bad-argument-type]
    wrapper.call("helion_k")
    assert "followed=True" not in defn.kernel_body
    wrapper.lines.append(CommentLine("# allocation / view only"))
    wrapper.call("helion_k")
    assert (
        'helion_in_sequence(helion_k, globals(), "helion_k", after=None, followed=True)'
        in defn.kernel_body
    )

    # An intervening GPU launch between the two calls keeps followed unset.
    wrapper_sep = _Wrapper()
    body_sep = HelionScheduling.format_kernel_definition("helion_k", "src")
    followed_sep = HelionScheduling.format_kernel_definition(
        "helion_k", "src", followed=True
    )
    defn_sep = KernelDefinitionLine(wrapper_sep, "helion_k", body_sep)  # pyrefly: ignore [bad-argument-type]
    wrapper_sep.lines.append(defn_sep)
    note_definition(wrapper_sep, "helion_k", defn_sep, followed_sep)  # pyrefly: ignore [bad-argument-type]
    wrapper_sep.call("helion_k")
    wrapper_sep.lines.append(between)
    wrapper_sep.call("helion_k")
    assert "followed=True" not in defn_sep.kernel_body

    # Storing definition records must not pin wrappers in _CALLS.
    wrapper_ref = weakref.ref(wrapper)
    del wrapper, defn, wrapper_sep, defn_sep
    gc.collect()
    assert wrapper_ref() is None


def test_self_followed_kernel_sets_followed_in_sequence_without_prelude() -> None:
    """``in_sequence(..., followed=True)`` runs the kernel's first call inside
    ``followed_in_sequence(True)`` even with no distinct successor naming it as
    ``after``, and records no prelude on ``GraphKernels.last``."""
    module: dict[str, object] = {}
    kern = _Kernel(fill)
    module["k"] = in_sequence(kern, module, "k", after=None, followed=True)  # pyrefly: ignore [bad-argument-type]
    buf = torch.zeros(4)
    module["k"](buf, 2.0)  # pyrefly: ignore [not-callable]
    assert torch.equal(buf, torch.full([4], 2.0))
    assert kern.followed == [True]
    graph = module["_helion_graph_kernels"]
    assert isinstance(graph, GraphKernels) and graph.last is None
