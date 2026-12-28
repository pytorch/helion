"""helion.inductor's kernels tuned behind the kernel before them
(``helion.inductor.kernel_sequence``), with stand-in kernels on CPU;
``test_inductor_backend.py`` checks a compiled graph's on a GPU."""

from __future__ import annotations

from contextlib import contextmanager
from contextlib import nullcontext
import gc
import json
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock
from unittest.mock import call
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

from helion import Config
from helion._compiler.cute.backend import CuteBackend
from helion._testing import cpu_render_target
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import b200_target
from helion._testing.inductor_cpu import cuda_tensor
from helion._testing.inductor_cpu import helion_output_code
from helion._testing.inductor_cpu import helion_sources
from helion._testing.inductor_cpu import stock_inductor_fusion
from helion.autotuner import local_cache
from helion.autotuner.base_cache import AutotuneCacheBase
from helion.autotuner.base_search import BaseSearch
from helion.autotuner.benchmark_prelude import BenchmarkPrelude
from helion.autotuner.benchmark_prelude import KernelSequence
from helion.autotuner.benchmark_prelude import PreludeOutput
from helion.autotuner.benchmark_prelude import PreludeRefused
from helion.autotuner.benchmark_prelude import PreludeSearchFailed
from helion.autotuner.benchmark_prelude import active_prelude
from helion.autotuner.benchmark_prelude import alone_in_place_of
from helion.autotuner.benchmark_prelude import is_followed_in_sequence
from helion.inductor import kernel_sequence
from helion.inductor import sequence_timing as timing
from helion.inductor import tuner
from helion.inductor.codegen.scheduling import HelionScheduling
from helion.inductor.codegen.sequence import module_key
from helion.inductor.codegen.sequence import note_call
from helion.inductor.codegen.sequence import note_definition
from helion.inductor.codegen.sequence import predecessor
from helion.inductor.codegen.sequence import predecessor_repeats
from helion.inductor.kernel_sequence import GraphKernels
from helion.inductor.kernel_sequence import in_sequence
from helion.inductor.sequence_timing import _can_select
from helion.inductor.sequence_timing import _copies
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
            kernel=self,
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


@pytest.mark.parametrize(
    "use_rows, use_cols", [(True, True), (True, False), (False, True)]
)
def test_siblings_replay_their_tuple_producer(use_rows: bool, use_cols: bool) -> None:
    def partials(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return (x + 1).view(2, 4), x + 2

    module: dict[str, object] = {}
    first, second, third = _Kernel(partials), _Kernel(double_into), _Kernel(double_into)
    for name, kernel, after in (
        ("mm", first, None),
        ("row", second, "mm"),
        ("col", third, "row"),
    ):
        module[name] = in_sequence(kernel, module, name, after=after)  # pyrefly: ignore
    x = torch.arange(8)
    rows, cols = module["mm"](x)  # pyrefly: ignore [not-callable]
    module["row"](rows.flatten(0, 1) if use_rows else x, torch.empty_like(x))  # pyrefly: ignore [not-callable]
    module["col"](cols if use_cols else x, torch.empty_like(x))  # pyrefly: ignore [not-callable]
    assert first.followed == second.followed == [True]
    assert third.followed == [False]
    (prelude,) = third.preludes
    assert isinstance(prelude, BenchmarkPrelude)
    if use_rows and use_cols:
        producer, sibling = prelude.steps
        assert producer.fn is partials and sibling.fn is double_into
        assert isinstance(sibling.args[0], PreludeOutput)
        assert isinstance(prelude.args[0], PreludeOutput)
        assert (sibling.args[0].step, sibling.args[0].leaf) == (0, 0)
        assert sibling.args[0].size == (8,)
        assert (prelude.args[0].step, prelude.args[0].leaf) == (0, 1)
    else:
        (sibling,) = prelude.steps
        assert sibling.fn is double_into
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


@pytest.mark.parametrize("count", [2, 3])
@pytest.mark.parametrize("copied", [False, True])
def test_only_the_last_consecutive_call_supplies_the_prelude(
    count: int, copied: bool
) -> None:
    def inc(x: torch.Tensor) -> torch.Tensor:
        return x + 1

    first, second = _Kernel(inc), _Kernel(torch.add)
    guard = torch._C._dynamo.guards.copy_if_misaligned
    module: dict[str, object] = {"copy_if_misaligned": guard}
    module["k"] = in_sequence(first, module, "k", followed=True)  # pyrefly: ignore [bad-argument-type]
    module["g"] = in_sequence(second, module, "g", after="k", after_repeats=count - 1)  # pyrefly: ignore [bad-argument-type]
    inputs = [torch.full((4,), i) for i in range(count)]
    x = module["k"](inputs[0])  # pyrefly: ignore [not-callable]
    module["copy_if_misaligned"](torch.zeros(5)[int(copied) :])  # pyrefly: ignore [not-callable]
    for arg in inputs[1:-1]:
        module["k"](arg)  # pyrefly: ignore [not-callable]
    y = module["k"](inputs[-1])  # pyrefly: ignore [not-callable]
    assert module["k"] is first
    out = module["g"](x, y)  # pyrefly: ignore [not-callable]
    assert torch.equal(out, torch.full((4,), count + 1))
    assert first.preludes == [None] * count
    assert module["g"] is second and module["copy_if_misaligned"] is guard
    graph = module["_helion_graph_kernels"]
    assert (
        isinstance(graph, GraphKernels) and graph.last is None and graph.launched == 2
    )
    (prelude,) = second.preludes
    if copied:
        assert prelude is None
    else:
        assert isinstance(prelude, BenchmarkPrelude)
        (step,) = prelude.steps
        assert step.args[0] is inputs[-1]
        assert prelude.args[0] is x and isinstance(prelude.args[1], PreludeOutput)
        assert prelude.args[1].step == 0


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


@pytest.mark.parametrize("repeats, calls", [(0, 1), (2, 1), (2, 2), (2, 3)])
def test_a_kernel_that_skips_the_first_run_is_tuned_alone_later(
    repeats: int, calls: int
) -> None:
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
            _Kernel(fn),
            module,
            name,
            after=after,
            after_repeats=repeats if after == "first" else 0,
        )
    branch, last = module["branch"], module["last"]
    buffer, out = torch.zeros(4), torch.zeros(4)
    for _ in range(calls):
        module["first"](buffer, 3.0)  # pyrefly: ignore [not-callable]
    module["last"](buffer, 1.0)  # pyrefly: ignore [not-callable]
    assert isinstance(module["first"], _Kernel)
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
    alone."""

    class _Fragile(_Kernel):
        def __call__(self, *args: object) -> object:
            if active_prelude() is not None:
                self.preludes.append(active_prelude())
                raise failure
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
    # (Only a GPU can compare the launches of a kernel that was tuned alone.)
    monkeypatch.setattr(kernel_sequence, "retime_sequence", lambda *a, **k: None)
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


@pytest.mark.parametrize(
    "failure", [exc.NoConfigFound(), exc.InvalidAPIUsage("a codegen error")]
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
    """Frees, comments and ``del`` lines between two Helion kernel calls
    launch nothing: the second kernel's first call is timed behind the
    first's."""
    wrapper = _Wrapper()
    assert _after(wrapper) is None
    wrapper.call("helion_k0")
    wrapper.lines += [
        CommentLine("# Topologically Sorted Source Nodes: [sum_1]"),
        "del buf0",
        "",
    ]
    assert _after(wrapper) == "helion_k0"


@skipUnlessBackends(["cute"])
def test_only_the_private_matmul_output_gets_store_priority() -> None:
    def stats(x: torch.Tensor, w: torch.Tensor):
        return torch.var_mean((x @ w).float(), dim=1, correction=0)

    def returned(x: torch.Tensor, w: torch.Tensor):
        y = x @ w
        return y, *torch.var_mean(y.float(), dim=1, correction=0)

    def shared(x: torch.Tensor, w: torch.Tensor, v: torch.Tensor):
        y = x @ w
        return (*torch.var_mean(y.float(), dim=1, correction=0), y @ v)

    args = [cuda_tensor(1024, 1024, dtype=torch.bfloat16) for _ in range(2)]
    v = cuda_tensor(1024, 1024, dtype=torch.bfloat16)
    with stock_inductor_fusion():
        dot, rows = helion_sources(stats, *args, autotune_effort="full")
        public = helion_sources(returned, *args, autotune_effort="full")
        multiple = helion_sources(shared, *args, v, autotune_effort="full")
    assert "torch.addmm(" in dot
    assert "@_retain_tma_outputs('out0')" in dot
    assert "_retain_tma_outputs" not in rows
    assert public and all("_retain_tma_outputs" not in code for code in public)
    assert len(multiple) >= 2 and "torch.addmm(" in multiple[0]
    assert "_retain_tma_outputs" not in multiple[0]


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


def test_two_products_with_a_shared_kernel_record_the_second_product() -> None:
    def fn(x: torch.Tensor, w: torch.Tensor, y: torch.Tensor, v: torch.Tensor):
        left, right = ((x @ w) + (y @ v)).chunk(2, 1)
        return left.sigmoid() * right.tanh()

    args = [cuda_tensor(256, 256, dtype=torch.bfloat16) for _ in range(4)]
    with stock_inductor_fusion():
        source = helion_output_code(fn, *args, autotune_effort="full")
    first, second = [
        line for line in source.splitlines() if " = helion_in_sequence(" in line
    ]
    name = first.split(" = ")[0]
    assert f"after={name!r}, after_repeats=1" in second


def test_deferred_input_guard_keeps_the_predecessor() -> None:
    wrapper = _Wrapper()
    wrapper.call("helion_k0")
    wrapper.lines.append("arg1_1 = copy_if_misaligned(arg1_1)")
    assert _after(wrapper) == "helion_k0"
    wrapper.lines.append("arg1_1 = copy_if_misaligned(arg1_1_orig)")
    assert _after(wrapper) is None


def test_a_first_call_after_another_launch_is_tuned_alone() -> None:
    """A launch breaks the initial run, including K(a); extern; K(b); K(c)."""
    wrapper = _Wrapper()
    wrapper.call("helion_k0")
    wrapper.lines.append("extern_kernels.mm(buf1, arg1_1, out=buf2)")
    assert _after(wrapper) is None
    wrapper.call("helion_k1")
    assert _after(wrapper) == "helion_k1"
    wrapper.lines.append("extern_kernels.mm(buf1, arg1_1, out=buf2)")
    wrapper.call("helion_k1")
    wrapper.call("helion_k1")
    assert _after(wrapper) is None


def test_a_repeat_keys_the_successor_on_the_last_calls_buffers() -> None:
    def key(shared: str) -> str:
        wrapper = _Wrapper()
        for i in range(3):
            wrapper.lines += ["x = copy_if_misaligned(x)", f"k(x, buf{i})"]
            note_call(wrapper, "k", ["x", f"buf{i}"])  # pyrefly: ignore [bad-argument-type]
        assert _after(wrapper) == "k"
        assert predecessor_repeats(wrapper) == 2  # pyrefly: ignore [bad-argument-type]
        return module_key(wrapper, "g", "k", "src", [shared])  # pyrefly: ignore [bad-argument-type]

    assert key("buf2") == key("buf2.view(4)")
    assert key("buf2") != key("buf0") == key("unrelated")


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


@skipUnlessBackends(["cute"])
def test_graph_launch_config_is_local_to_its_wrapper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(kernel_sequence, "_times_in_cycles", lambda: True)

    @helion.kernel(backend="cute", autotune_effort="full")
    def copy_tile(x: torch.Tensor, y: torch.Tensor) -> None:
        for i in hl.tile(x.size(0)):
            y[i] = x[i]

    def make() -> dict[str, object]:
        namespace: dict[str, object] = {}
        namespace["copy"] = in_sequence(copy_tile, namespace, "copy")
        return namespace

    alone = make()
    left, right = make(), make()
    for ns in (left, right):
        ns["next"] = in_sequence(copy_tile, ns, "next", after="copy")
    single = alone["copy"]
    assert isinstance(single, kernel_sequence.SequencedKernel)
    assert single.kernel is copy_tile
    for name in ("copy", "next"):
        a, b = left[name], right[name]
        assert isinstance(a, kernel_sequence.SequencedKernel)
        assert isinstance(b, kernel_sequence.SequencedKernel)
        assert a.kernel is not b.kernel and a.kernel is not copy_tile
        assert a.kernel.fn is b.kernel.fn is copy_tile.fn
        assert a.kernel.settings is not b.kernel.settings


def test_sequence_rotation_reaches_device_memory_within_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    props = SimpleNamespace(L2_cache_size=4096)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: props)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (1 << 20, 1 << 20))
    x, tmp, out = torch.arange(16.0), torch.zeros(16), torch.zeros(16)
    sequence = KernelSequence()
    sequence.record(double_into, (x, tmp), None)
    sequence.record(double_into, (tmp, out), None)

    def rotate() -> int:
        copies = _copies(sequence.prelude(()), {tmp.untyped_storage()})
        return len({c._steps[0][1][0].data_ptr() for c in copies})

    # Only x and out rotate. At sixteen copies they touch half of L2.
    assert (
        rotate() * (x.nbytes + out.nbytes)
        == timing._CYCLE_L2_MULTIPLE * props.L2_cache_size
    )
    with monkeypatch.context() as limits:
        limits.setattr(timing, "_REPLAY_BATCH_MAX_CALLS", 24)
        assert rotate() == 24
    free = 8192
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (free, free))
    count = rotate()
    # Each clone briefly includes tmp before reusing the first copy.
    used = count * (x.nbytes + out.nbytes) + 2 * tmp.nbytes
    assert used <= free * timing._BATCH_MEMORY_FRACTION < used + x.nbytes + out.nbytes
    free = 1024
    for props.L2_cache_size in (4096, 128):
        with pytest.raises(timing.PreludeUnsupported):
            rotate()


def test_retiming_keeps_intermediate_views_on_one_private_buffer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: SimpleNamespace(L2_cache_size=128),
    )
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (1 << 20, 1 << 20))
    x, shared, out = torch.arange(8.0), torch.zeros(8), torch.zeros(4)
    sequence = KernelSequence()
    sequence.record(double_into, (x, shared), None)
    sequence.record(double_into, (shared[1::2], out), None)
    copies = _copies(sequence.prelude(()), {shared.untyped_storage()})
    for copy in copies:
        copy.run()
        assert torch.equal(copy._steps[1][1][1], 4 * x[1::2])
    writes = [copy._steps[0][1][1] for copy in copies]
    assert len({t.data_ptr() for t in writes}) == 1
    assert not shared.any() and not out.any()
    assert len({copy._steps[0][1][0].data_ptr() for copy in copies}) == len(copies) > 1


@skipUnlessBackends(["cute"])
def test_pdl_choices_preserve_the_winning_tile_and_release_site() -> None:

    spec = SimpleNamespace(
        supports_config_key=lambda key: True,
        target_device_capability=(10, 0),
        has_explicit_pdl=False,
        cute_dependent_phase_launches=False,
    )
    cfg = Config(
        block_sizes=[128],
        cute_pdl=True,
        cute_pdl_release="launch",
        cute_pdl_spread=True,
    )
    choices = CuteBackend.sequence_configs(cfg, spec)
    assert [
        (c["cute_pdl"], c.get("cute_pdl_spread", False)) for c in choices.values()
    ] == [(False, False), (True, False), (True, True)]
    for c in choices.values():
        assert c["block_sizes"] == cfg["block_sizes"]
        assert c["cute_pdl_release"] == "launch"
    cfg = Config(block_sizes=[128], cute_pdl=True, cute_pdl_release="auto")
    off = CuteBackend.sequence_configs(cfg, spec)["off"]
    assert "cute_pdl_release" not in off
    cfg.config["cute_pdl_capture_overlap"] = False
    choices = CuteBackend.sequence_configs(cfg, spec)
    assert "cute_pdl_capture_overlap" not in choices["off"]
    assert "cute_pdl_capture_overlap" not in choices["spread"]
    spec.has_explicit_pdl = True
    assert not CuteBackend.sequence_configs(cfg, spec)


@skipUnlessBackends(["cute"])
def test_forced_launch_policy_does_not_participate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    @helion.kernel(backend="cute", autotune_effort="full")
    def copy_tile(x: torch.Tensor, y: torch.Tensor) -> None:
        for i in hl.tile(x.size(0)):
            y[i] = x[i]

    monkeypatch.setattr(
        copy_tile.settings, "autotune_config_overrides", {"cute_pdl": False}
    )
    assert not _can_select(copy_tile)
    monkeypatch.setattr(copy_tile.settings, "autotune_config_overrides", {})
    assert _can_select(copy_tile)
    # An exported kernel runs the config that its heuristic stores.
    with monkeypatch.context() as exported:
        exported.setattr(copy_tile.settings, "autotune_cache", "AOTAutotuneCache")
        assert not _can_select(copy_tile)
    monkeypatch.setattr(
        copy_tile.settings, "autotune_config_filter", lambda config: config
    )
    assert not _can_select(copy_tile)


def test_neighbor_choice_does_not_change_the_next_prelude(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # In A -> B -> C -> D, C releases early after comparing A,B,C.
    # D's search must still hit its entry behind C's search winner.
    class Tuned(_Kernel):
        def bind(self, args: tuple[object, ...]) -> SimpleNamespace:
            b = super().bind(args)
            b.config_spec = object()
            b._config = None
            b.kernel = self
            return b

    def search(x: torch.Tensor) -> torch.Tensor:
        return x + 1

    def release_early(x: torch.Tensor) -> torch.Tensor:
        return x + 1

    modules: dict[str, object] = {}
    calls = [Tuned(search) for _ in range(4)]
    monkeypatch.setattr(kernel_sequence, "_times_in_cycles", lambda: True)
    monkeypatch.setattr(kernel_sequence, "_can_select", lambda _: True)
    monkeypatch.setattr(
        kernel_sequence,
        "retime_sequence",
        lambda *_, **__: setattr(calls[2], "fn", release_early),
    )
    names = list("abcd")
    for i, (name, k) in enumerate(zip(names, calls, strict=True)):
        modules[name] = in_sequence(
            k,
            modules,
            name,
            names[i - 1] if i else None,  # pyrefly: ignore [bad-argument-type]
        )
    x = torch.ones(8)
    for name in names:
        x = modules[name](x)  # pyrefly: ignore [not-callable]
    assert calls[2].fn is release_early
    (prelude,) = calls[3].preludes
    assert isinstance(prelude, BenchmarkPrelude)
    assert prelude.steps[0].fn is search


class _Tuned(_Kernel):
    """A stand-in whose first call picks its config, as a search would."""

    def __init__(self, name: str) -> None:
        super().__init__(lambda x: x + 1)
        self.name = name
        self.bound = super().bind(())
        self.bound._config = None
        self.bound.kernel = self

    def bind(self, args: tuple[object, ...]) -> SimpleNamespace:
        return self.bound

    refuses = False

    def __call__(self, *args: object) -> object:
        if self.refuses and active_prelude() is not None:
            raise PreludeRefused("the prelude does not fit on the GPU")
        self.bound._config = Config()
        return super().__call__(*args)


def test_a_kernel_tuned_alone_chooses_its_launch_in_a_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loops: list[tuple[str, str, bool]] = []

    def retime(calls: list[tuple], only: SimpleNamespace, *, partial: bool) -> None:
        names = "".join(b.kernel.name for b, _, _ in calls)
        loops.append((names, only.kernel.name, partial))

    monkeypatch.setattr(kernel_sequence, "_times_in_cycles", lambda: True)
    monkeypatch.setattr(kernel_sequence, "_can_select", lambda _: True)
    monkeypatch.setattr(kernel_sequence, "retime_sequence", retime)
    kernels: dict[str, _Tuned] = {name: _Tuned(name) for name in "abcdefghijk"}

    def run(*graph: tuple[str, str | None]) -> list[tuple[str, str, bool]]:
        loops.clear()
        module: dict[str, object] = {}
        for name, after in graph:
            module[name] = in_sequence(kernels[name], module, name, after=after)  # pyrefly: ignore [bad-argument-type]
        x = torch.zeros(4)
        for name, _ in graph:
            x = module[name](x)  # pyrefly: ignore [not-callable]
        return loops

    # A graph of one kernel runs it behind its own last call.
    assert run(("a", None)) == [("a", "a", False)]
    # The search of c is timed behind b, which shows c's launch. That of b is
    # chosen in turn with c, at the config that c's search found. The two are
    # not the whole graph: d runs behind an extern kernel, with none behind it.
    graph = ("b", None), ("c", "b"), ("d", None)
    assert run(*graph) == [("bc", "b", True), ("d", "d", True)]
    # Another graph has chosen the launch of b, whose Kernel is shared.
    assert run(("b", None), ("e", "b")) == []
    assert run(("f", None), ("g", "f")) == [("fg", "f", False)]
    # The search of i cannot be timed behind h. Their launches still can.
    monkeypatch.setattr(kernel_sequence, "times_short_kernels", lambda _: False)
    assert run(("h", None), ("i", "h")) == [("i", "i", True), ("hi", "h", False)]
    # Nor can that of k behind j, as its prelude does not fit on the GPU.
    monkeypatch.setattr(kernel_sequence, "times_short_kernels", lambda _: True)
    kernels["k"].refuses = True
    assert run(("j", None), ("k", "j")) == [("k", "k", True), ("jk", "j", False)]


def test_the_windows_that_choose_launches_together(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    windows: list[str] = []

    def retime(
        calls: list[tuple], *, partial: bool, keep: list[SimpleNamespace]
    ) -> None:
        kept = [
            f"({b.kernel.name})" if b in keep else b.kernel.name for b, _, _ in calls
        ]
        windows.append(" ".join(["pause"] * partial + kept))

    monkeypatch.setattr(kernel_sequence, "_times_in_cycles", lambda: True)
    monkeypatch.setattr(kernel_sequence, "_can_select", lambda _: True)
    monkeypatch.setattr(kernel_sequence, "retime_sequence", retime)

    def run(*calls: str, shared: str = "") -> list[str]:
        windows.clear()
        names = list(dict.fromkeys(calls))
        kernels = {name: _Tuned(name) for name in names}
        module: dict[str, object] = {}
        for i, name in enumerate(names):
            kernels[name].bound.config_spec = object()
            if name == shared:
                kernels[name].bound._config = Config()
            after = names[i - 1] if i else None
            repeats = calls.count(after) - 1 if after else 0
            module[name] = in_sequence(  # pyrefly: ignore [bad-argument-type]
                kernels[name], module, name, after=after, after_repeats=repeats
            )
        x = torch.zeros(4)
        for name in calls:
            x = module[name](x)  # pyrefly: ignore [not-callable]
        return windows

    assert run("mm", "gate") == ["mm gate"]
    # The launch of a kernel that another graph has tuned stays.
    assert run("mm", "gate", shared="mm") == ["(mm) gate"]
    assert run("mm", "rows", "fold") == ["mm rows fold"]
    # A loop runs its first kernel behind its last. In act, mm, rows, fold no
    # graph runs act behind rows, or mm behind fold: a pause comes between
    # them. Only the loop of all four needs none.
    assert run("act", "mm", "rows", "fold") == [
        "pause act mm rows",
        "act mm rows fold",
    ]
    # Later windows leave out the start of the graph. The launch of their first
    # kernel stays as the window before chose it, behind the one left out.
    assert run("act", "mm", "rows", "fold", "gate") == [
        "pause act mm rows",
        "pause act mm rows fold",
        "pause (rows) fold gate",
    ]
    # fold(x); fold(y) are the two calls before gate(x, y). The kernel ahead
    # of them would leave no trace in the windows that end in gate.
    assert run("rows", "fold", "fold", "gate") == [
        "pause rows fold fold",
        "rows fold fold gate",
    ]
    assert run("rows", "fold", "fold", "fold", "gate") == [
        "pause rows fold fold",
        "pause fold fold gate",
    ]
    # The window of act and mm waits for the next kernel. A search of it that
    # cannot be timed behind mm opens none.
    monkeypatch.setattr(kernel_sequence, "_can_select", lambda k: k.name != "topk")
    assert run("act", "mm", "topk") == ["pause act mm"]


@skipUnlessBackends(["cute"])
@pytest.mark.parametrize(
    ("failure", "burst", "steady", "only"),
    [
        (None, 1.6, 2.4, ""),
        (None, 2.4, 1.6, ""),
        # The launch of one kernel is free, beside a fixed one or in a loop of
        # its own, which has no other call to rotate or to key the cache on.
        (None, 1.6, 2.4, "one of two"),
        (None, 1.6, 2.4, "alone"),
        # A graph gains 2% from two late launches. The calls of the host lose
        # more, so K launches early, as it does where nothing sets them apart.
        (None, 1.6, 2.4, "early"),
        (None, 2.0, 2.0, "tie"),
        # So it does where the calls of the host gain 20% and a graph loses 2%,
        # and where a graph's gain of 2% is a loss when it is read again.
        (None, 1.7, 2.45, "slow graph"),
        (None, 1.6, 2.4, "moved"),
        # A gain of 20% may move as much.
        (None, 1.6, 1.6, "still faster"),
        # The calls are the middle of a graph: K keeps its launch, and every
        # round starts behind a kernel that no launch overlaps.
        (None, 1.6, 2.4, "keep"),
        # A launch that CuTe refuses, or a graph that CUDA does not capture,
        # ends the comparison, and the tuned launches stay.
        ("dsl", 1.6, 2.4, ""),
        ("capture", 1.6, 2.4, ""),
        # So does a host that never gets ahead of the device.
        ("slow host", 1.6, 2.4, ""),
        # These errors have to surface: one that is no launch's, and three
        # shapes of a device that is lost: a RuntimeError, one that Helion
        # words itself, and one that only the cause names.
        ("unrelated", 1.6, 2.4, ""),
        ("fatal", 1.6, 2.4, ""),
        ("wrapped", 1.6, 2.4, ""),
        ("chained", 1.6, 2.4, ""),
    ],
)
def test_retime_consecutive_calls_together(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    burst: float,
    steady: float,
    failure: str | None,
    only: str,
) -> None:

    @helion.kernel(backend="cute", autotune_effort="quick" if only else "full")
    def copy_tile(x: torch.Tensor, y: torch.Tensor) -> None:
        for i in hl.tile(x.size(0)):
            y[i] = x[i]

    # Only switching both calls to K off while leaving G on wins.
    fast = {"alone": [False], "keep": [True, True, False]}.get(
        only, [False, False, True]
    )
    n = len(fast)
    x, y, z = (torch.zeros(128) for _ in range(3))
    with b200_target():
        k, g = (copy_tile._bind_isolated((x, y)) for _ in range(2))
    config = helion.Config(block_sizes=[128], cute_pdl=True, cute_pdl_release="auto")
    on = k._normalized_config_copy(config)
    off = k._normalized_config_copy(helion.Config(block_sizes=[128], cute_pdl=False))
    flags: list[bool] = []
    called: list[bool] = []
    clock, stop, timer = Mock(), Mock(), Mock()
    samples: list[float] = []
    naps: list[float] = []
    timer.sleep.side_effect = naps.append
    clock.record.side_effect = lambda: (samples.clear(), called.clear())
    clock.query.side_effect = lambda: failure == "slow host"

    # The host's calls change how the process replays graphs.
    steady_state = True

    def dispatch(*, again: bool = False) -> None:
        nonlocal steady_state
        steady_state = steady_state or again

    def elapsed(end: object) -> float:
        nonlocal steady_state
        if called:
            # The host's own calls: 2 ms a round, and another time launched late.
            assert not samples and len(called) % n == 0
            assert len(called) <= 192
            steady_state = False
            late = {"early": 2.4, "slow graph": 1.6}.get(only, 2.0)
            return (late if called[:n] == fast else 2.0) * len(called) / n
        assert steady_state
        timer.sleep.reset_mock()
        return sum(samples)

    clock.elapsed_time.side_effect = elapsed

    spread = False
    capturing = False
    warmed: set[int] = set()
    lengths: list[int] = []

    def compile_config(cfg: helion.Config = on, *, allow_print: bool = False):
        def run(*args: object) -> None:
            nonlocal spread
            if capturing:
                assert id(args[0]) in warmed
            else:
                warmed.add(id(args[0]))
            if cfg.config.get("cute_pdl_spread"):
                spread = True
                if failure == "dsl":
                    common = pytest.importorskip("cutlass.base_dsl.common")
                    raise common.DSLRuntimeError("unsupported launch")
                if failure == "wrapped":
                    raise exc.BackendUnsupported("cute", "CUDA_ERROR_ILLEGAL_ADDRESS")
                if failure == "chained":
                    raise exc.BackendUnsupported(
                        "cute", "capture query"
                    ) from RuntimeError("cudaErrorIllegalAddress")
                if failure == "unrelated" and capturing:
                    raise RuntimeError("unexpected launcher error")
            (flags if capturing else called).append(bool(cfg["cute_pdl"]))

        return run

    @contextmanager
    def capture(stream: object):
        nonlocal capturing
        assert warmup.call_args_list[0] == call(again=True)
        flags.clear()
        graph = Mock()
        capturing = True
        yield graph
        capturing = False
        warmed.clear()
        if spread and failure == "capture":
            raise RuntimeError("CUDA graph capture failed")
        if spread and failure == "fatal":
            raise RuntimeError("CUDA error: an illegal memory access was encountered")
        assert flags and flags == flags[:n] * (len(flags) // n)
        lengths.append(len(flags))
        assert flags[0] == flags[1 % n]
        # The arithmetic means tie. The geometric mean picks the same
        # pair whether it wins after idle or in the steady stream.
        target = flags[:n] == fast

        readings: set[int] = set()

        def replay() -> None:
            ms = burst if timer.sleep.called else steady
            readings.add(len(naps))
            if only in ("moved", "still faster") and len(readings) > 2:
                ms *= 1.04
            samples.append(ms if target else 2.0)

        graph.replay.side_effect = replay

    monkeypatch.setattr(timing, "_graph_capture", capture)
    monkeypatch.setattr(timing, "time", timer)
    warmup = Mock(side_effect=dispatch)
    monkeypatch.setattr(timing, "steady_graph_dispatch", warmup)
    monkeypatch.setattr(timing, "_capture_stream", Mock())
    monkeypatch.setattr(torch.cuda, "stream", nullcontext)
    monkeypatch.setattr(torch.cuda, "current_stream", Mock())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "Event", Mock(side_effect=[clock, stop] * 2))
    props = SimpleNamespace(L2_cache_size=128)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: props)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (1 << 20, 1 << 20))
    for bound in (k, g):
        monkeypatch.setattr(bound, "compile_config", compile_config)
        bound.set_config(on)
    install = Mock(wraps=k.set_config)
    monkeypatch.setattr(k, "set_config", install)
    monkeypatch.setattr(timing, "should_skip_cache", lambda: False)
    monkeypatch.setattr(timing, "get_helion_cache_dir", lambda: tmp_path)
    monkeypatch.setattr(BenchmarkPrelude, "fingerprint", lambda self: "same")
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "mock")
    for b in (k, g):
        monkeypatch.setattr(b.settings, "force_autotune", False)
        monkeypatch.setattr(b.settings, "autotune_cache", "LocalAutotuneCache")
    calls = [(k, (x, y), None), (k, (x, z), None), (g, (z, y), None)][:n]
    if only in ("early", "tie", "slow graph", "moved", "still faster"):
        if only == "tie":
            for bound in (k, g):
                bound.set_config(off)
        timing.retime_sequence(calls)
        assert k._require_implicit_config()["cute_pdl"] == (only != "still faster")
        assert g._require_implicit_config()["cute_pdl"]
        # The process replays graphs as it did before.
        assert steady_state
        return
    if only == "keep":
        pause = Mock()
        monkeypatch.setattr(torch, "zeros", lambda *_, **__: pause)
        timing.retime_sequence(calls, partial=True, keep=[k])
        install.assert_not_called()
        assert g._require_implicit_config() == off
        # Four launches of G, over two copies of the arguments.
        assert pause.add_.call_count % 2 == 0 and pause.add_.called
        return
    if only:
        timing.retime_sequence(calls, k)
        install.assert_called_once_with(off)
        assert g._require_implicit_config() == on
        (path,) = (tmp_path / "sequences").glob("*.best_config")
        prelude = KernelSequence()
        prelude.record(fill, (x, 1), None)
        key = (prelude.prelude(()), [k, g][: n // 2 + 1], [0, 0, 1][:n])
        k.set_config(on)
        assert timing._cache_path(*key, k) == path != timing._cache_path(*key)
        return
    if failure is not None:
        if failure in ("wrapped", "chained"):
            with pytest.raises(exc.BackendUnsupported):
                timing.retime_sequence(calls)
        elif failure in ("unrelated", "fatal"):
            with pytest.raises(
                RuntimeError, match="unexpected launcher|illegal memory"
            ):
                timing.retime_sequence(calls)
        else:
            timing.retime_sequence(calls)
        assert spread or failure == "slow host"
        assert k._require_implicit_config() == on
        assert g._require_implicit_config() == on
        install.assert_not_called()
        assert not list(tmp_path.rglob("*.best_config"))
        return

    timing.retime_sequence(calls)
    launches = warmup.call_count
    # The first graph took 2.4 ms at most. The others hold two rounds of its
    # calls, which fit in a burst of 5 ms.
    assert set(lengths[1:]) == {2 * lengths[0]}
    assert k._require_implicit_config() == off
    assert g._require_implicit_config() == on
    install.assert_called_once_with(off)

    (path,) = (tmp_path / "sequences").glob("*.best_config")
    saved = json.loads(path.read_text())
    assert saved["positions"] == [0, 0, 1]
    assert saved["configs"] == [off.config, on.config]
    k.set_config(on)
    monkeypatch.setattr(timing, "_graph_capture", Mock(side_effect=AssertionError))
    timing.retime_sequence(calls)
    assert warmup.call_count == launches
    assert k._require_implicit_config() == off
    # A stale entry cannot supply an unrelated tile.
    k.set_config(on)
    saved["configs"][1] = helion.Config(block_sizes=[1]).config
    path.write_text(json.dumps(saved))
    assert not timing._restore(path, [k, g])
    assert k._require_implicit_config() == on

    # Changing the runtime invalidates even a loose entry.
    prelude = KernelSequence()
    prelude.record(fill, (x, 1), None)
    assert timing._cache_path(prelude.prelude(()), [k, g], [0, 0, 1]) == path
    monkeypatch.setattr(torch.version, "cuda", "other")
    other = timing._cache_path(prelude.prelude(()), [k, g], [0, 0, 1])
    assert other is not None and other != path and not other.exists()

    # Strict searches must not restore entries across library revisions.
    monkeypatch.setattr(k.settings, "autotune_cache", "StrictLocalAutotuneCache")
    monkeypatch.setattr(timing, "helion_key", lambda: "v1")
    monkeypatch.setattr(timing, "torch_key_wrapper", lambda: "torch")
    monkeypatch.setattr(timing, "triton_key_wrapper", lambda: "triton")
    strict = timing._cache_path(prelude.prelude(()), [k, g], [0, 0, 1])
    assert strict is not None and strict != other
    monkeypatch.setattr(timing, "helion_key", lambda: "v2")
    assert timing._cache_path(prelude.prelude(()), [k, g], [0, 0, 1]) != strict
