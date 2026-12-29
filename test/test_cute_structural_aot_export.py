from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import dataclasses
import functools
import hashlib
import inspect
import json
from pathlib import Path
import threading
import types
from typing import TYPE_CHECKING
from typing import Any
from typing import ClassVar
from typing import cast
from unittest.mock import Mock
from unittest.mock import patch

import pytest
import torch
from torch._dynamo.source import GetItemSource
from torch._inductor.codecache import PyCodeCache
from torch.utils._pytree import tree_leaves

import helion
from helion._compiler.cute import cooperative_grid_init
from helion._compiler.cute import cooperative_grid_ptx
from helion._compiler.cute.autotune.config_keys import GRID_INIT_KEY
from helion._testing.aot_export_scenarios import HELD_A
from helion._testing.aot_export_scenarios import HELD_B
from helion._testing.aot_export_scenarios import INELIGIBLE
from helion._testing.aot_export_scenarios import KERNEL
from helion._testing.aot_export_scenarios import OTHER_DIR
from helion._testing.aot_export_scenarios import OTHER_POLICY
from helion._testing.aot_export_scenarios import OTHER_SOURCE
from helion._testing.aot_export_scenarios import PLAIN
from helion._testing.aot_export_scenarios import SHAPES
from helion._testing.aot_export_scenarios import TWIN
from helion._testing.aot_export_scenarios import import_after_rewrite
from helion._testing.aot_export_scenarios import run_export_scenario
from helion._testing.aot_export_scenarios import scenario_names
from helion._testing.cute_ordered_mma import duplicate_mma_loads
from helion._testing.cute_structural import _case
from helion._testing.cute_structural import _cpu_only  # noqa: F401
from helion._testing.cute_structural import _function
from helion._testing.cute_structural import _module
from helion._testing.held_overrides import hold_block_sizes
from helion.autotuner.aot_cache import AOTAutotuneCache
from helion.autotuner.aot_cache import TunedConfig
from helion.autotuner.aot_compile import generate_standalone_file
from helion.autotuner.aot_structural_export import _export_call_key
from helion.autotuner.aot_structural_export import _export_classifiers
from helion.autotuner.aot_structural_export import _export_guard_key
from helion.autotuner.aot_structural_export import export_runtime_guards
from helion.autotuner.aot_structural_policy import attach_model_policy
from helion.autotuner.aot_structural_policy import policy_path
from helion.autotuner.base_search import BaseSearch
from helion.autotuner.finite_search import FiniteSearch
from helion.autotuner.local_cache import LocalAutotuneCache
from helion.autotuner.surrogate_pattern_search import LFBOTreeSearch
import helion.language as hl
from helion.runtime.cute.structural_config import StructuralPolicyError
from helion.runtime.cute.structural_policy import CUTE_STRUCTURAL_SETTINGS
from helion.runtime.cute.structural_policy import CuteStructuralPolicy
from helion.runtime.kernel import _resolve_index_widths

pytestmark = pytest.mark.cpu_only

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    import contextlib


@pytest.fixture(autouse=True)
def _shared_budget() -> Iterator[None]:
    with patch(
        "helion._compiler.cute.thread_budget.shared_memory_budget_bytes",
        return_value=232448,
    ):
        yield


def _relocate(function: Callable[..., Any], tmp_path: Path) -> Callable[..., Any]:
    source = tmp_path / "original.py"
    source.write_bytes(Path(function.__code__.co_filename).read_bytes())
    copied = types.FunctionType(
        function.__code__.replace(co_filename=str(source)),
        function.__globals__,
        function.__name__,
        function.__defaults__,
        function.__closure__,
    )
    copied.__annotations__ = function.__annotations__.copy()
    return copied


def _model(
    name: str, configs: list[helion.Config], policy: CuteStructuralPolicy, size: int
) -> str:
    raw = f"def key_{name}(*args):\n    return int(args[0].shape[0] > {size})\ndef autotune_{name}(*args):\n    return {{}}\n"
    return attach_model_policy(raw, {name: configs}, policy)


def _one_config_model(
    name: str, config: helion.Config, policy: CuteStructuralPolicy
) -> str:
    """A heuristic model that selects ``config`` for every call of ``name``."""
    raw = f"def key_{name}(*args):\n    return 0\ndef autotune_{name}(*args):\n    return {{}}\n"
    return attach_model_policy(raw, {name: [config]}, policy)


def _metadata(value: object) -> object:
    if isinstance(value, torch.Tensor):
        return (str(value.dtype), tuple(value.shape), value.stride())
    if isinstance(value, (tuple, list)):
        return tuple(_metadata(item) for item in value)
    return value


def _call(
    fn: Callable[..., Any], args: tuple[object, ...]
) -> tuple[object, list[dict[str, object]]]:
    calls: list[dict[str, object]] = []

    def hold(
        kernel: Callable[..., Any], grid: object, *values: object, **kwargs: object
    ) -> None:
        calls.append(
            {
                "kernel": kernel,
                "source": inspect.getsource(kernel),
                "grid": grid,
                "arguments": _metadata(values),
                "kwargs": kwargs,
                "constants": {
                    name: value
                    for name, value in kernel.__globals__.items()
                    if name.startswith("_BLOCK_SIZE_")
                },
            }
        )

    result = fn(*args, _launcher=hold)
    return result, calls


@pytest.mark.parametrize("setting", CUTE_STRUCTURAL_SETTINGS)
@pytest.mark.parametrize("static", [False, True])
def test_actual_public_export_keeps_all_structural_source_closures(
    setting: str,
    static: bool,
    tmp_path: Path,
) -> None:
    original, args, marker = _case(setting)
    function = _relocate(original, tmp_path)
    policy = CuteStructuralPolicy(**{setting: True})
    kernel = helion.aot_kernel(
        function,
        backend="cute",
        static_shapes=static,
        cute_structural_policy=policy,
        autotune_effort="none",
    )
    bound = kernel._bind_isolated(args)
    configs = [bound.config_spec.default_config()]
    configs.append(copy.deepcopy(configs[0]))
    configs[1].block_sizes[0] *= 2
    model = tmp_path / "model.py"
    model.write_text(_model(kernel.name, configs, policy, args[0].shape[0]))
    cache = AOTAutotuneCache(BaseSearch(bound, args))
    generated = []
    original_codegen = bound.to_triton_code

    def capture_codegen(config: helion.Config) -> str:
        code = original_codegen(config)
        generated.append(code)
        return code

    with (
        patch.object(cache, "_find_heuristic_file", return_value=model),
        patch.object(bound, "to_triton_code", side_effect=capture_codegen),
    ):
        cache._maybe_run_compile()
    path = policy_path(tmp_path / f"original_{kernel.name}_standalone.py", policy)
    exported = _module(path)
    direct = PyCodeCache.load(generated[0])
    result, before = _call(getattr(direct, kernel.name), args)
    exported_result, after = _call(getattr(exported, kernel.name), args)
    assert _metadata(result) == _metadata(exported_result)
    assert all(
        a.data_ptr() != b.data_ptr()
        for a, b in zip(tree_leaves(result), tree_leaves(exported_result), strict=True)
    )
    assert len(before) == len(after) >= 1
    for a, b in zip(before, after, strict=True):
        assert {k: v for k, v in a.items() if k != "kernel"} == {
            k: v for k, v in b.items() if k != "kernel"
        }
    prefix = "_helion_aot"
    sources = vars(exported)[f"{prefix}_sources"]
    assert tuple(generated) == sources
    assert vars(exported)[f"{prefix}_source_hashes"] == tuple(
        hashlib.sha256(code.encode()).hexdigest() for code in sources
    )
    modules = vars(exported)[f"{prefix}_modules"]
    assert Path(modules[0].__file__).read_text() == sources[0]
    # Source module identity includes the explicit policy even if two policies
    # happen to generate identical code. Child sources retain their own hashes.
    assert modules[0] is PyCodeCache.load(sources[0], extra=policy.identity())
    assert (
        modules[0]
        is not PyCodeCache.load(sources[0], extra=CuteStructuralPolicy().identity())
        if policy != CuteStructuralPolicy()
        else True
    )
    if not static:
        assert len(sources) == 2
        second_direct = PyCodeCache.load(sources[1])
        _, direct_calls = _call(getattr(second_direct, kernel.name), args)
        _, linked_calls = _call(vars(exported)[f"{prefix}_functions"][1], args)
        assert [call["constants"] for call in direct_calls] == [
            call["constants"] for call in linked_calls
        ]
        for module in modules:
            wrapper = getattr(module, kernel.name)
            if "_helion_cute_kernels" in vars(wrapper):
                assert (
                    tuple(call["kernel"] for call in _call(wrapper, args)[1])
                    == wrapper._helion_cute_kernels
                )
    fresh = tuple(
        torch.empty_strided(arg.shape, arg.stride(), dtype=arg.dtype)
        if isinstance(arg, torch.Tensor)
        else arg
        for arg in args
    )
    _call(getattr(exported, kernel.name), fresh)
    altered = list(fresh)
    altered[0] = torch.empty(
        (fresh[0].shape[0] * 2, *fresh[0].shape[1:]), dtype=fresh[0].dtype
    )
    requires_bound = bool(
        bound.env.specialized_vars
        or bound.env.specialized_strides
        or bound.env.tensor_descriptor_layout_guards
        or any(
            extractor.fact == "input_tensor_metadata"
            for extractor in bound._compiler_seed_specialization_extractors
        )
    )
    if static or requires_bound:
        hold = Mock(side_effect=AssertionError("unsupported child invoked"))
        with pytest.raises(ValueError, match="No standalone variant"):
            getattr(exported, kernel.name)(*altered, _launcher=hold)
        hold.assert_not_called()
    else:
        _, selected = _call(getattr(exported, kernel.name), tuple(altered))
        _, expected = _call(vars(exported)[f"{prefix}_functions"][1], tuple(altered))
        assert selected == expected
    (tmp_path / "closure-result.json").write_text(
        json.dumps(
            {
                "setting": setting,
                "static": static,
                "launches": len(after),
                "requires_bound": requires_bound,
                "sources": list(vars(exported)[f"{prefix}_source_hashes"]),
                "output": str(path),
                "marker": marker,
            },
            indent=2,
        )
    )


@pytest.mark.parametrize(
    ("static", "structural", "mutation"),
    [
        (False, True, "size"),
        (True, True, "size"),
        (True, False, "size"),
        (True, True, "classifier"),
        (True, False, "item"),
    ],
    ids=["dynamic", "static", "ordinary-static", "during-guards", "ordinary-list-item"],
)
def test_resized_specialized_input_cannot_publish_an_exact_variant(
    tmp_path: Path,
    static: bool,
    structural: bool,
    mutation: str,
) -> None:
    def fixed(x, out):
        n = hl.specialize(x.size(0))
        for _ in hl.grid(1):
            out[0] = n

    if mutation == "item":

        def item(x, out):
            n = hl.specialize(x[0])
            for _ in hl.grid(1):
                out[0] = n

        function = item
        value = [7]
    else:
        function = fixed
        value = torch.empty(7, 0)

    policy = CuteStructuralPolicy() if structural else None
    kernel = helion.aot_kernel(
        _relocate(function, tmp_path),
        backend="cute",
        static_shapes=static,
        cute_structural_policy=policy,
    )
    args = (value, torch.zeros(1, dtype=torch.int64))
    bound = kernel._bind_isolated(args)
    model = tmp_path / "model.py"
    model.write_text(
        attach_model_policy(
            f"def key_{kernel.name}(*args):\n    return 0\ndef autotune_{kernel.name}(*args):\n    return {{}}\n",
            {kernel.name: [helion.Config(block_sizes=[])]},
            policy,
        )
    )
    cache = AOTAutotuneCache(BaseSearch(bound, args))
    path = policy_path(tmp_path / f"original_{kernel.name}_standalone.py", policy)
    with patch.object(cache, "_find_heuristic_file", return_value=model):
        cache._maybe_run_compile()
        original = path.read_bytes()
        if mutation == "classifier":

            def resizing_guard(bound, current):
                result = export_runtime_guards(bound, current)
                current[0].resize_(15, 0)
                return result

            with patch(
                "helion.autotuner.aot_structural_export.export_runtime_guards",
                resizing_guard,
            ):
                cache._maybe_run_compile()
            args[0].resize_(15, 0)
        else:
            if mutation == "item":
                value[0] = 15
            else:
                value.resize_(15, 0)
            with pytest.raises(
                helion.exc.InvalidAPIUsage,
                match="bound (?:specialized input|input metadata)",
            ):
                cache._maybe_run_compile()
    assert path.read_bytes() == original
    hold = Mock()
    with pytest.raises(ValueError, match="No standalone variant"):
        getattr(_module(path), kernel.name)(*args, _launcher=hold)
    hold.assert_not_called()


def _two_grid_phases(x: torch.Tensor) -> torch.Tensor:
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for tile in hl.tile(x.numel()):
        tmp[tile] = x[tile] + 1
    hl.barrier()
    for tile in hl.tile(x.numel()):
        out[tile] = tmp[tile] * 2
    return out


def test_unversioned_aot_search_never_collects_an_unexportable_grid_winner(
    tmp_path: Path,
) -> None:
    function = _relocate(_two_grid_phases, tmp_path)
    ordinary = helion.kernel(function, backend="cute", static_shapes=True)
    unversioned = helion.aot_kernel(function, backend="cute", static_shapes=True)
    local_override = helion.kernel(
        function,
        backend="cute",
        static_shapes=True,
        autotune_cache="AOTAutotuneCache",
        autotuner_fn=LocalAutotuneCache[LFBOTreeSearch],
    )
    versioned = helion.aot_kernel(
        function,
        backend="cute",
        static_shapes=True,
        cute_structural_policy=CuteStructuralPolicy(),
    )
    args = (torch.empty(513),)
    with patch.object(
        cooperative_grid_init, "grid_toolkit_installed", return_value=True
    ):
        for kernel, admits in (
            (ordinary, True),
            (local_override, True),
            (unversioned, False),
            (versioned, True),
        ):
            bound = kernel._bind_isolated(args)
            spec = bound.config_spec
            generation = spec.create_config_generation()
            assert (GRID_INIT_KEY in generation._key_to_flat_indices) is admits
            nominees = [
                cfg
                for _, cfg in generation.seed_flat_config_pairs()
                if cfg.get(GRID_INIT_KEY)
            ]
            assert bool(nominees) is admits
            if not admits:
                saved = helion.Config.from_dict(
                    spec.default_config().config
                    | {"pid_type": "persistent_blocked", GRID_INIT_KEY: True}
                )
                assert not spec.backend.can_reuse_autotune_result(spec, saved)
                with pytest.raises(helion.exc.InvalidConfig, match="unversioned AOT"):
                    spec.backend.validate_aot_bundle_config(saved)
                assert not spec.backend.aot_fallback_config(spec, saved).get(
                    GRID_INIT_KEY
                )
                model = tmp_path / "unversioned.py"
                model.write_text(
                    f"CONFIGS = [{{}}, {{{GRID_INIT_KEY!r}: True}}]\n"
                    f"def autotune_{kernel.name}(*args):\n    return CONFIGS[0]\n"
                )
                cache = AOTAutotuneCache(BaseSearch(bound, args))
                cache.mode = "compile"
                with (
                    patch.object(cache, "_find_heuristic_file", return_value=model),
                    patch.object(bound, "to_triton_code") as render,
                ):
                    with pytest.raises(
                        helion.exc.InvalidConfig, match="unversioned AOT"
                    ):
                        cache._maybe_run_compile()
                    with (
                        patch.object(
                            cache, "_get_heuristic_config", return_value=saved
                        ),
                        patch.object(cache, "_maybe_run_compile") as emit,
                    ):
                        with pytest.raises(
                            helion.exc.InvalidConfig, match="unversioned AOT"
                        ):
                            cache.get()
                        emit.assert_not_called()
                    render.assert_not_called()
                assert not list(tmp_path.glob("*standalone.py"))


def test_actual_aot_owner_filters_unversioned_factory_and_direct_search(
    tmp_path: Path,
) -> None:
    function = _relocate(_two_grid_phases, tmp_path)
    indexed = AOTAutotuneCache[LFBOTreeSearch]
    kernel = helion.kernel(
        function, backend="cute", static_shapes=True, autotuner_fn=indexed
    )
    args = (torch.empty(513),)
    with patch.object(
        cooperative_grid_init, "grid_toolkit_installed", return_value=True
    ):
        bound = kernel._bind_isolated(args)
        normal = LFBOTreeSearch(bound, args)
        assert not bound.config_spec.unversioned_aot_bundle
        control = helion.Config(pid_type="persistent_blocked")
        grid = helion.Config.from_dict(control.config | {GRID_INIT_KEY: True})
        assert normal._apply_config_filter([control, grid], record_trace=False)[1] == [
            0,
            1,
        ]
        for cache in (
            indexed(bound, args),
            AOTAutotuneCache(LFBOTreeSearch(bound, args)),
            AOTAutotuneCache(FiniteSearch(bound, args, [control, grid])),
        ):
            assert isinstance(cache, AOTAutotuneCache)
            searches = [cache.autotuner]
            if cache._autotuner_factory is not None:
                searches.append(cache._autotuner_factory())
            for search in searches:
                assert search._apply_config_filter([control, grid], record_trace=False)[
                    1
                ] == [0]
            assert not cache._can_reuse(grid)
            with pytest.raises(helion.exc.InvalidConfig, match="unversioned AOT"):
                cache.put(grid)
        cache._tuned_configs[kernel.name] = [
            TunedConfig(c, cache.shape_key) for c in (control, grid)
        ]
        cache._measure_fn = lambda: [args]
        with (
            patch.object(kernel, "bind", return_value=bound),
            patch.object(
                bound, "compile_config", return_value=lambda *args: None
            ) as compile_config,
            patch("triton.testing.do_bench", return_value=1.0),
            patch.object(cache, "_save_measurement") as measured,
        ):
            cache._run_measure_fn_workflow()
        compile_config.assert_called_once_with(control)
        assert measured.call_args.kwargs["config"] == control
        assert normal._apply_config_filter([control, grid], record_trace=False)[1] == [
            0,
            1,
        ]


def test_evaluating_a_stored_grid_slot_keeps_flat_choices_and_rejects_unknown_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HELION_AOT_MODE", "evaluate")
    kernel = helion.aot_kernel(
        _relocate(duplicate_mma_loads.fn, tmp_path),
        backend="cute",
        static_shapes=True,
        cute_structural_policy=CuteStructuralPolicy(),
    )
    policy = kernel.cute_structural_policy
    assert policy is not None
    args = (
        torch.empty(128, 64, dtype=torch.bfloat16),
        torch.empty(64, 64, dtype=torch.bfloat16),
    )
    bound = kernel._bind_isolated(args)
    raw = helion.Config(
        block_sizes=[128, 64, 64, 64],
        cute_mma_dag="warp",
        pid_type="persistent_blocked",
    )
    software = bound.config_spec.normalized_config(raw)
    assert software.pid_type == "flat"
    learned = helion.Config.from_dict(raw.config | {GRID_INIT_KEY: True})
    model = tmp_path / "evaluate.py"
    cache = AOTAutotuneCache(BaseSearch(bound, args))
    with (
        patch.object(cache, "_find_heuristic_file", return_value=model),
        patch.object(
            cooperative_grid_init, "grid_toolkit_installed", return_value=False
        ),
    ):
        model.write_text(_model(kernel.name, [learned], policy, 1000))
        assert cache.get() == software
        bad = helion.Config.from_dict(learned.config | {"unrecognized_control": 1})
        model.write_text(_model(kernel.name, [bad], policy, 1000))
        with pytest.raises(helion.exc.InvalidConfig):
            cache.get()
        number = helion.Config.from_dict(learned.config | {GRID_INIT_KEY: 1})
        model.write_text(_model(kernel.name, [number], policy, 1000))
        with pytest.raises(helion.exc.InvalidConfig, match="must be a boolean"):
            cache.get()
        cache.mode = "compile"
        with pytest.raises(helion.exc.InvalidConfig, match="must be a boolean"):
            cache.get()


@pytest.mark.parametrize("static", [False, True])
def test_grid_winner_exports_each_original_slot_and_binding(
    static: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HELION_AOT_MODE", "compile")
    kernel = helion.aot_kernel(
        _relocate(_two_grid_phases, tmp_path),
        backend="cute",
        static_shapes=static,
        cute_structural_policy=CuteStructuralPolicy(),
    )
    policy = kernel.cute_structural_policy
    assert policy is not None
    configs = [
        helion.Config(block_sizes=[width, width], pid_type="persistent_blocked")
        for width in (16, 32)
    ]
    grid_winner = helion.Config.from_dict(configs[1].config | {GRID_INIT_KEY: True})
    model = tmp_path / "grid_heuristic.py"
    model.write_text(_model(kernel.name, [configs[0], grid_winner], policy, 64))
    path = policy_path(tmp_path / f"original_{kernel.name}_standalone.py", policy)
    expected = []
    with patch.object(
        cooperative_grid_ptx,
        "grid_sync_asm",
        side_effect=AssertionError("export cannot require NVRTC"),
    ):
        for slot, length in enumerate((64, 128)):
            args = (torch.empty(length),)
            bound = kernel._bind_isolated(args)
            cache = AOTAutotuneCache(BaseSearch(bound, args))
            expected.append(bound.to_triton_code(configs[slot]))
            with patch.object(cache, "_find_heuristic_file", return_value=model):
                selected = cache.get()
            assert (
                selected is not None
                and selected.block_sizes == configs[slot].block_sizes
            )
            assert not selected.get(GRID_INIT_KEY)
            exported = _module(path)
            assert expected[-1] in vars(exported)["_helion_aot_sources"]
            _, launches = _call(getattr(exported, kernel.name), args)
            assert len(launches) == 1
            assert "_cute_grid_barrier" in launches[0]["source"]
            direct = getattr(PyCodeCache.load(expected[-1]), kernel.name)
            _, direct_launches = _call(direct, args)
            assert launches[0]["constants"] == direct_launches[0]["constants"]
        for prog in vars(exported)["_helion_aot_sources"]:
            assert "_cute_toolkit_grid_sync" not in prog
        assert set(expected) <= set(vars(exported)["_helion_aot_sources"])
        previous = path.read_bytes()
        bad = helion.Config.from_dict(grid_winner.config | {"unrecognized_control": 1})
        model.write_text(_model(kernel.name, [configs[0], bad], policy, 64))
        with (
            patch.object(cache, "_find_heuristic_file", return_value=model),
            pytest.raises(helion.exc.InvalidConfig),
        ):
            cache.get()
        assert path.read_bytes() == previous


@pytest.mark.parametrize("static", [False, True])
@pytest.mark.parametrize("conditional", [False, True])
def test_a_grid_winners_export_is_of_the_config_compile_mode_selects_under_a_hook(
    static: bool, conditional: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # In compile mode the kernel runs the bundle's program of the slot its
    # model selects, as the backend's hook for unsearched configs leaves it
    # (the cache's get, then the hit), and the export compiles the same:
    # the bundle step, then the hook. The hook is stubbed to hold
    # block_sizes, for every config or (conditional) only for one that
    # still sets the grid init flag, which the bundle step takes out: asked
    # ahead of that step, such a hook would export another program than the
    # kernel runs.
    monkeypatch.setenv("HELION_AOT_MODE", "compile")
    kernel = helion.aot_kernel(
        _relocate(_two_grid_phases, tmp_path),
        backend="cute",
        static_shapes=static,
        cute_structural_policy=CuteStructuralPolicy(),
        autotune_config_overrides={"block_sizes": [64, 64]},
    )
    policy = kernel.cute_structural_policy
    assert policy is not None
    stored = helion.Config.from_dict(
        {
            "block_sizes": [32, 32],
            "pid_type": "persistent_blocked",
            GRID_INIT_KEY: True,
        }
    )
    model = tmp_path / "grid_heuristic.py"
    model.write_text(_one_config_model(kernel.name, stored, policy))
    path = policy_path(tmp_path / f"original_{kernel.name}_standalone.py", policy)
    args = (torch.empty(128),)
    bound = kernel._bind_isolated(args)
    with (
        patch.object(
            cooperative_grid_ptx,
            "grid_sync_asm",
            side_effect=AssertionError("export cannot require NVRTC"),
        ),
        hold_block_sizes(
            type(bound.config_spec.search_surface),
            only_with=GRID_INIT_KEY if conditional else None,
        ),
    ):
        cache = AOTAutotuneCache(BaseSearch(bound, args))
        with patch.object(cache, "_find_heuristic_file", return_value=model):
            selected = cache.autotune()
        assert not selected.get(GRID_INIT_KEY)
        assert selected.block_sizes == ([32, 32] if conditional else [64, 64])
        assert (
            bound.to_triton_code(selected) in vars(_module(path))["_helion_aot_sources"]
        )


def test_dynamic_specialized_export_accumulates_exact_metadata_groups(
    tmp_path: Path,
) -> None:
    original, args, _ = _case("cute_materialize_transformed_operands")
    function = _relocate(original, tmp_path)
    policy = CuteStructuralPolicy(cute_materialize_transformed_operands=True)
    kernel = helion.aot_kernel(
        function, backend="cute", static_shapes=False, cute_structural_policy=policy
    )
    bound = kernel._bind_isolated(args)
    config = bound.config_spec.default_config()
    model = tmp_path / "model.py"
    code = f"def key_{kernel.name}(*args):\n    return 0\ndef autotune_{kernel.name}(*args):\n    return {{}}\n"
    model.write_text(attach_model_policy(code, {kernel.name: [config]}, policy))
    inputs = [args, (torch.empty((32, 40), dtype=torch.bfloat16), args[1])]
    for values in inputs:
        current = kernel._bind_isolated(values)
        cache = AOTAutotuneCache(BaseSearch(current, values))
        with patch.object(cache, "_find_heuristic_file", return_value=model):
            cache._maybe_run_compile()
    path = policy_path(tmp_path / f"original_{kernel.name}_standalone.py", policy)
    exported = _module(path)
    assert len(exported._helion_aot_groups) == 2
    assert all(key[0] == "exact" for key in exported._helion_aot_groups)
    for values in inputs:
        _call(getattr(exported, kernel.name), values)
    hold = Mock()
    with pytest.raises(ValueError, match="No standalone variant"):
        getattr(exported, kernel.name)(
            torch.empty((48, 40), dtype=torch.bfloat16), args[1], _launcher=hold
        )
    hold.assert_not_called()


def test_dynamic_user_key_snapshot_and_named_argument_dispatch(tmp_path: Path) -> None:
    function = _function(tmp_path)
    policy = CuteStructuralPolicy()

    def make_key(shift: int):
        def size_key(x: torch.Tensor) -> tuple[int, torch.dtype]:
            return x.numel() + shift, x.dtype

        return size_key

    kernel = helion.aot_kernel(
        function,
        backend="cute",
        static_shapes=False,
        key=make_key(0),
        cute_structural_policy=policy,
    )
    args = (torch.empty(37),)
    bound = kernel._bind_isolated(args)
    configs = [helion.Config(block_sizes=[32]), helion.Config(block_sizes=[64])]
    raw = "def key__pointwise(*args):\n    assert args[1] == 4\n    return int(args[0] > 64)\ndef autotune__pointwise(*args):\n    return {}\n"
    model = tmp_path / "model.py"
    model.write_text(attach_model_policy(raw, {kernel.name: configs}, policy))
    cache = AOTAutotuneCache(BaseSearch(bound, args))
    with patch.object(cache, "_find_heuristic_file", return_value=model):
        cache._maybe_run_compile()
    path = policy_path(tmp_path / "original__pointwise_standalone.py", policy)
    module = _module(path)
    for size, index in ((37, 0), (101, 1)):
        x = torch.empty(size)
        calls = []
        module._pointwise(
            x=x, _launcher=lambda *args, calls=calls, **kwargs: calls.append(args[0])
        )
        assert calls[0] is module._helion_aot_modules[index]._helion__pointwise

    # Identical function text with different captured state would change the
    # selection for an already published group, even on a compile-cache hit.
    previous = path.read_bytes()
    with (
        patch.object(cache, "_find_heuristic_file", return_value=model),
        patch.object(kernel, "_aot_user_key", make_key(64)),
        pytest.raises(StructuralPolicyError, match="same custom key"),
    ):
        cache._maybe_run_compile()
    assert path.read_bytes() == previous


def test_a_dynamic_export_embeds_the_model_its_configs_came_from(
    tmp_path: Path,
) -> None:
    # The embedded model selects among the exported configs by index, so the
    # configs, the bytes in the export's entry and the embedded text are of
    # one reading of the model file, also when the file is rewritten while
    # the export generates its code.
    function = _function(tmp_path)
    policy = CuteStructuralPolicy()
    kernel = helion.aot_kernel(
        function, backend="cute", static_shapes=False, cute_structural_policy=policy
    )
    args = (torch.empty(37),)
    bound = kernel._bind_isolated(args)
    blocks = [helion.Config(block_sizes=[size]) for size in (16, 32, 64)]
    raw = "def key__pointwise(*args):\n    return {}\ndef autotune__pointwise(*args):\n    return {{}}\n"
    two = attach_model_policy(
        raw.format("int(args[0].shape[0] > 64)"), {kernel.name: blocks[:2]}, policy
    )
    three = attach_model_policy(raw.format(2), {kernel.name: blocks}, policy)
    model = tmp_path / "model.py"
    model.write_text(two)
    path = policy_path(tmp_path / "original__pointwise_standalone.py", policy)
    cache = AOTAutotuneCache(BaseSearch(bound, args))

    def rewrite_then_generate(config: helion.Config) -> str:
        model.write_text(three)
        return generate(config)

    def dispatched(size: int) -> tuple[int, int]:
        """How many configs the file holds, and the one a call selects."""
        module = _module(path)
        calls: list[object] = []
        module._pointwise(
            torch.empty(size), _launcher=lambda *args, **kwargs: calls.append(args[0])
        )
        kernels = [each._helion__pointwise for each in module._helion_aot_modules]
        return len(kernels), kernels.index(calls[0])

    generate = bound.to_triton_code
    with (
        patch.object(cache, "_find_heuristic_file", return_value=model),
        patch.object(bound, "to_triton_code", rewrite_then_generate),
    ):
        cache._maybe_run_compile()
        assert [dispatched(size) for size in (37, 101)] == [(2, 0), (2, 1)]
        # The next call reads the bytes the file holds then, which are
        # another entry's: the file stays with the model that wrote it.
        with pytest.raises(StructuralPolicyError, match="already owns"):
            cache._maybe_run_compile()
        assert [dispatched(size) for size in (37, 101)] == [(2, 0), (2, 1)]


def test_a_static_export_selects_from_the_model_its_entry_is_of(
    tmp_path: Path,
) -> None:
    # A static export reads the model file once: the selector selects from
    # the bytes its entry is of, also when the file is rewritten during the
    # export.
    function = _function(tmp_path)
    policy = CuteStructuralPolicy()
    kernel = helion.aot_kernel(
        function, backend="cute", static_shapes=True, cute_structural_policy=policy
    )
    args = (torch.empty(37),)
    bound = kernel._bind_isolated(args)
    models = {
        block: _one_config_model(
            kernel.name, helion.Config(block_sizes=[block]), policy
        )
        for block in (32, 64)
    }
    model = tmp_path / "model.py"
    model.write_text(models[32])
    path = policy_path(tmp_path / f"original_{kernel.name}_standalone.py", policy)
    cache = AOTAutotuneCache(BaseSearch(bound, args))
    select = cache._get_heuristic_config

    def select_then_rewrite(*arguments: Any, **named: Any) -> helion.Config | None:
        config = select(*arguments, **named)
        model.write_text(models[64])
        return config

    with patch.object(cache, "_find_heuristic_file", return_value=model):
        with patch.object(cache, "_get_heuristic_config", select_then_rewrite):
            cache._maybe_run_compile()
        exported = path.read_text()
        assert "_BLOCK_SIZE_0 = 32" in exported
        # The next call reads the bytes the file holds then, which are
        # another entry's: the file stays with the model that wrote it.
        with pytest.raises(StructuralPolicyError, match="already owns"):
            cache._maybe_run_compile()
        assert path.read_text() == exported


def test_bad_model_and_unrelocatable_user_key_do_not_replace_export(
    tmp_path: Path,
) -> None:
    policy = CuteStructuralPolicy()
    model = attach_model_policy(
        "def key_demo(*args):\n    return 0\ndef autotune_demo(*args):\n    return {}\n",
        {"demo": [helion.Config()]},
        policy,
    )
    path = policy_path(tmp_path / "demo_standalone.py", policy)
    path.write_text("prior artifact")
    for code, key in (
        (model.replace("'version': 1", "'version': 2"), None),
        (model, lambda x: x.shape),
    ):
        with pytest.raises(StructuralPolicyError):
            generate_standalone_file(
                "demo",
                ["def demo(x):\n    return x\n"],
                code,
                tmp_path,
                structural_policy=policy,
                user_key=key,
            )
        assert path.read_text() == "prior artifact"


def test_structural_dispatch_uses_builtin_index_type(tmp_path: Path) -> None:
    policy = CuteStructuralPolicy()
    path = generate_standalone_file(
        "int",
        ["def int(x): return x + 1"],
        _one_config_model("int", helion.Config(), policy),
        tmp_path,
        structural_policy=policy,
    )
    assert _module(path).int(x=4) == 5


def test_a_rewritten_structural_file_is_imported_as_written(tmp_path: Path) -> None:
    # The structural writer removes the bytecode of the file it replaces, as
    # the plain one does: a file of the same size, written within the second
    # of the file an import has left bytecode of, is imported as written.
    policy = CuteStructuralPolicy()
    model = _one_config_model("demo", helion.Config(), policy)

    def write(value: int) -> Path:
        return generate_standalone_file(
            "demo",
            [f"def demo(x):\n    return {value}\n"],
            model,
            tmp_path,
            structural_policy=policy,
        )

    path = write(16)
    before, after = import_after_rewrite(path, lambda: write(32))
    assert (before.demo(0), after.demo(0)) == (16, 32)


@pytest.mark.parametrize("setting", CUTE_STRUCTURAL_SETTINGS)
def test_static_export_accumulates_selected_configs_and_own_constants(
    setting: str, tmp_path: Path
) -> None:
    original, first, _marker = _case(setting)
    function = _relocate(original, tmp_path)
    policy = CuteStructuralPolicy(**{setting: True})
    kernel = helion.aot_kernel(
        function, backend="cute", static_shapes=True, cute_structural_policy=policy
    )
    second = (
        torch.empty((first[0].shape[0] * 2, *first[0].shape[1:]), dtype=first[0].dtype),
        *first[1:],
    )
    config = kernel._bind_isolated(first).config_spec.default_config()
    configs = [config, copy.deepcopy(config)]
    configs[1].block_sizes[0] *= 2
    model = tmp_path / "model.py"
    model.write_text(_model(kernel.name, configs, policy, first[0].shape[0]))
    generated = []
    for index, args in enumerate((first, second)):
        bound = kernel._bind_isolated(args)
        cache = AOTAutotuneCache(BaseSearch(bound, args))
        codegen = bound.to_triton_code

        def capture(
            config: helion.Config, generate: Callable[..., str] = codegen
        ) -> str:
            code = generate(config)
            generated.append(code)
            return code

        with (
            patch.object(cache, "_find_heuristic_file", return_value=model),
            patch.object(bound, "to_triton_code", side_effect=capture) as compile_code,
        ):
            cache._maybe_run_compile()
        compile_code.assert_called_once_with(configs[index])
    path = policy_path(tmp_path / f"original_{kernel.name}_standalone.py", policy)
    module = _module(path)
    assert len(module._helion_aot_modules) == 2
    assert set(module._helion_aot_sources) == set(generated)
    for args, code in zip((first, second), generated, strict=True):
        _, actual = _call(getattr(module, kernel.name), args)
        _, expected = _call(getattr(PyCodeCache.load(code), kernel.name), args)
        assert [
            {k: v for k, v in call.items() if k != "kernel"} for call in actual
        ] == [{k: v for k, v in call.items() if k != "kernel"} for call in expected]


def _two_inputs(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    # Writing an external output registers the cache-specialized storage
    # alias facts; a fresh host allocation would need no such guard.
    for tile in hl.tile(x.numel()):
        out[tile] = x[tile] + y[tile]
    return out


def _constant_scale(x: torch.Tensor, factor: hl.constexpr) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.numel()):
        out[tile] = x[tile] * factor
    return out


@pytest.mark.parametrize("static", [False, True])
def test_export_guards_tensor_identity_and_accepts_fresh_pointers(
    static: bool, tmp_path: Path
) -> None:
    function = _relocate(_two_inputs, tmp_path)
    policy = CuteStructuralPolicy()
    kernel = helion.aot_kernel(
        function, backend="cute", static_shapes=static, cute_structural_policy=policy
    )
    args = (torch.empty(37), torch.empty(37), torch.empty(37))
    bound = kernel._bind_isolated(args)
    config = bound.config_spec.default_config()
    model = tmp_path / "model.py"
    model.write_text(_one_config_model(kernel.name, config, policy))
    cache = AOTAutotuneCache(BaseSearch(bound, args))
    with patch.object(cache, "_find_heuristic_file", return_value=model):
        cache._maybe_run_compile()
    module = _module(
        policy_path(tmp_path / f"original_{kernel.name}_standalone.py", policy)
    )
    wrapper = getattr(module, kernel.name)
    _call(wrapper, (torch.empty(37), torch.empty(37), torch.empty(37)))
    hold = Mock()
    with pytest.raises(ValueError, match="No standalone variant"):
        wrapper(args[0], args[0], args[2], _launcher=hold)
    hold.assert_not_called()
    misaligned = torch.empty(38)[1:]
    overlap = torch.empty(37)
    for changed in (
        (misaligned, torch.empty(37), torch.empty(37)),
        (overlap[:], overlap[:], torch.empty(37)),
        (torch.empty(37), overlap[:], overlap[:]),
    ):
        with pytest.raises(ValueError, match="No standalone variant"):
            wrapper(*changed, _launcher=hold)
        hold.assert_not_called()
    if not static:
        # FP32 extents keep the same remainder in the 32-byte alignment class.
        for count in (5, 53, 101):
            fresh = tuple(torch.empty(count) for _ in range(3))
            result, calls = _call(wrapper, fresh)
            assert result.shape == (count,)
            assert len(calls) == 1
        singleton = tuple(torch.empty(1) for _ in range(3))
        with pytest.raises(ValueError, match="No standalone variant"):
            wrapper(*singleton, _launcher=hold)
        hold.assert_not_called()
        # Other scalar/tail/stride classes need the same rebind as BoundKernel.
        # Exporting those observations accumulates their generated variants.
        extra = [
            singleton,
            *(
                tuple(torch.empty(count * 3)[::3] for _ in range(3))
                for count in (0, 2, 91)
            ),
        ]
        for fresh in extra:
            current = kernel._bind_isolated(fresh)
            current_cache = AOTAutotuneCache(BaseSearch(current, fresh))
            with patch.object(
                current_cache, "_find_heuristic_file", return_value=model
            ):
                current_cache._maybe_run_compile()
        module = _module(
            policy_path(tmp_path / f"original_{kernel.name}_standalone.py", policy)
        )
        wrapper = getattr(module, kernel.name)
        for fresh in extra:
            result, calls = _call(wrapper, fresh)
            assert result.shape == fresh[0].shape
            assert len(calls) == 1
        # Metadata-only large view: the automatic index width would change.
        large = torch.empty(1).expand(2**31)
        with pytest.raises(ValueError, match="No standalone variant"):
            wrapper(
                large,
                torch.empty(1).expand(2**31),
                torch.empty(1).expand(2**31),
                _launcher=hold,
            )
        hold.assert_not_called()


def test_dynamic_constexpr_export_requires_the_observed_bound_signature(
    tmp_path: Path,
) -> None:
    function = _relocate(_constant_scale, tmp_path)
    policy = CuteStructuralPolicy()
    kernel = helion.aot_kernel(
        function, backend="cute", static_shapes=False, cute_structural_policy=policy
    )
    args = (torch.empty(37), 2)
    bound = kernel._bind_isolated(args)
    config = bound.config_spec.default_config()
    model = tmp_path / "model.py"
    model.write_text(_one_config_model(kernel.name, config, policy))
    cache = AOTAutotuneCache(BaseSearch(bound, args))
    with patch.object(cache, "_find_heuristic_file", return_value=model):
        cache._maybe_run_compile()
    module = _module(
        policy_path(tmp_path / f"original_{kernel.name}_standalone.py", policy)
    )
    wrapper = getattr(module, kernel.name)
    _call(wrapper, (torch.empty(37), 2))
    hold = Mock()
    with pytest.raises(ValueError, match="No standalone variant"):
        wrapper(torch.empty(37), 3, _launcher=hold)
    hold.assert_not_called()


@pytest.mark.parametrize("static", [False, True])
def test_a_structural_file_keeps_the_entry_that_wrote_it(
    static: bool, tmp_path: Path
) -> None:
    # One file, two entries: the calls of one kernel on two hardware ids.
    # Under a structural policy a file keeps the entry that wrote it first.
    # The call of the other entry is refused and changes nothing, on disk
    # or in what counts as exported, and the first entry's calls keep
    # accumulating. The constexpr argument makes each call a variant of its
    # own on the dynamic path too.
    function = _relocate(_constant_scale, tmp_path)
    policy = CuteStructuralPolicy()
    kernel = helion.aot_kernel(
        function, backend="cute", static_shapes=static, cute_structural_policy=policy
    )
    calls = {size: (torch.empty(size), 2) for size in (37, 45)}
    bound = {size: kernel._bind_isolated(args) for size, args in calls.items()}
    model = tmp_path / "model.py"
    stored = bound[37].config_spec.default_config()
    model.write_text(_one_config_model(kernel.name, stored, policy))
    path = policy_path(tmp_path / f"original_{kernel.name}_standalone.py", policy)

    def export(hardware: str, size: int) -> set[int]:
        cache = AOTAutotuneCache(BaseSearch(bound[size], calls[size]))
        cache.hardware_id = hardware
        with patch.object(cache, "_find_heuristic_file", return_value=model):
            cache._maybe_run_compile()
        # Executed from its text: the file as it is on disk.
        module = types.ModuleType(path.stem)
        module.__file__ = str(path)
        exec(compile(path.read_text(), str(path), "exec"), vars(module))
        dispatched = set()
        for candidate, args in calls.items():
            try:
                _call(getattr(module, kernel.name), args)
            except ValueError as error:
                assert "No standalone variant" in str(error)
                continue
            dispatched.add(candidate)
        return dispatched

    assert export("first", 37) == {37}
    exported = path.read_bytes()
    with pytest.raises(StructuralPolicyError, match="already owns"):
        export("second", 45)
    assert path.read_bytes() == exported
    # The refused call does not count as exported: the same call of the
    # file's own entry is written.
    assert export("first", 45) == {37, 45}
    # The file is its entry's: a repeated call writes nothing.
    written = path.stat().st_mtime_ns
    assert export("first", 37) == {37, 45}
    assert path.stat().st_mtime_ns == written


@pytest.mark.parametrize("static", [False, True])
def test_a_structural_file_refuses_an_export_under_other_held_overrides(
    static: bool, tmp_path: Path
) -> None:
    # A backend may hold the configs a kernel selects without a search to
    # some of its ``autotune_config_overrides``. Stubbed here as one that
    # holds them to ``block_sizes``: the model's config is then exported as
    # the kernel compiles it, in an entry of what the kernel holds. Under a
    # structural policy a file keeps the entry that wrote it first, so the
    # same call under another held override is refused: the dynamic export
    # does not skip it as already compiled, the static one does not collide
    # with the variant of the earlier override, and neither puts its variant
    # into the file. Clearing the AOT cache starts a replacement file.
    function = _function(tmp_path)
    policy = CuteStructuralPolicy()
    kernel = helion.aot_kernel(
        function, backend="cute", static_shapes=static, cute_structural_policy=policy
    )
    args = (torch.empty(37),)
    bound = kernel._bind_isolated(args)
    model = tmp_path / "model.py"
    stored = helion.Config(block_sizes=[32])
    model.write_text(_one_config_model(kernel.name, stored, policy))
    path = policy_path(tmp_path / f"original_{kernel.name}_standalone.py", policy)

    def export(overrides: dict[str, object]) -> str:
        bound.settings.autotune_config_overrides = overrides
        cache = AOTAutotuneCache(BaseSearch(bound, args))
        with patch.object(cache, "_find_heuristic_file", return_value=model):
            cache._maybe_run_compile()
        return path.read_text()

    def refused(overrides: dict[str, object]) -> None:
        exported = path.read_text()
        with pytest.raises(StructuralPolicyError, match="already owns"):
            export(overrides)
        assert path.read_text() == exported

    with hold_block_sizes(type(bound.config_spec.search_surface)):
        for held, other, size in (
            ({}, {"block_sizes": [64]}, 32),
            ({"block_sizes": [64]}, {}, 64),
        ):
            exported = export(held)
            assert (f"_BLOCK_SIZE_0 = {size}" in exported, size) == (True, size)
            assert f"_BLOCK_SIZE_0 = {96 - size}" not in exported
            # An override the backend does not hold changes nothing.
            assert export({**held, "cute_pdl": True}) == exported
            refused(other)
            assert export(held) == exported
            AOTAutotuneCache.clear_caches()


@pytest.mark.parametrize("static", [False, True])
def test_exports_racing_under_other_overrides_leave_the_first_publishers_file(
    static: bool, tmp_path: Path
) -> None:
    # Two kernels over one function, one of them under an override the
    # backend holds its unsearched configs to (stubbed as ``block_sizes``),
    # export from two threads. The kernel without the override is still
    # generating code when the other writes the file. Under a structural
    # policy a file keeps the entry that wrote it first, and a variant is
    # published once its code is generated: the first kernel's export is
    # then refused, as it would be had its turn come later, and the file
    # holds the other kernel's variant alone.
    function = _function(tmp_path)
    policy = CuteStructuralPolicy()
    args = (torch.empty(37),)
    model = tmp_path / "model.py"
    path = policy_path(tmp_path / "original__pointwise_standalone.py", policy)
    surface = None
    first_generating = threading.Event()
    second_published = threading.Event()

    def exporter(overrides: dict[str, object]) -> Callable[[], None]:
        nonlocal surface
        kernel = helion.aot_kernel(
            function,
            backend="cute",
            static_shapes=static,
            cute_structural_policy=policy,
        )
        bound = kernel._bind_isolated(args)
        bound.settings.autotune_config_overrides = overrides
        surface = type(bound.config_spec.search_surface)
        if not model.exists():
            stored = helion.Config(block_sizes=[32])
            model.write_text(_one_config_model(kernel.name, stored, policy))
        generate = bound.to_triton_code

        def to_triton_code(config: helion.Config) -> str | None:
            code = generate(config)
            if not overrides and not second_published.is_set():
                first_generating.set()
                assert second_published.wait(timeout=60)
            return code

        def export() -> None:
            cache = AOTAutotuneCache(BaseSearch(bound, args))
            with (
                patch.object(cache, "_find_heuristic_file", return_value=model),
                patch.object(bound, "to_triton_code", to_triton_code),
            ):
                cache._maybe_run_compile()

        return export

    first = exporter({})
    second = exporter({"block_sizes": [64]})

    def export_second() -> None:
        assert first_generating.wait(timeout=60)
        try:
            second()
        finally:
            second_published.set()

    assert surface is not None
    with hold_block_sizes(surface):
        with ThreadPoolExecutor(max_workers=2) as pool:
            racing = [pool.submit(first), pool.submit(export_second)]
            with pytest.raises(StructuralPolicyError, match="already owns"):
                racing[0].result()
            racing[1].result()
        exported = path.read_text()
        assert "_BLOCK_SIZE_0 = 64" in exported
        assert "_BLOCK_SIZE_0 = 32" not in exported
        # The second kernel's call is exported and is not written again; the
        # first kernel's next call is refused as well.
        second()
        assert path.read_text() == exported
        with pytest.raises(StructuralPolicyError, match="already owns"):
            first()
        assert path.read_text() == exported


class _StructuralExports:
    """Standalone exports of CuTe kernels under a structural policy, static
    or dynamic, for ``helion._testing.aot_export_scenarios``. The backend's
    hooks are stubbed to hold a kernel's unsearched configs to
    ``block_sizes``."""

    kernels = frozenset({KERNEL, TWIN, OTHER_DIR, OTHER_SOURCE, OTHER_POLICY})
    # A file keeps the entry that wrote it first.
    owned = True
    codegen_failure_raises = True
    # The block size the model's config is compiled with under what a kernel
    # holds; the exported variant launches with it.
    _BLOCK: ClassVar[dict[str | None, int]] = {PLAIN: 32, HELD_A: 64, HELD_B: 16}

    def __init__(self, tmp_path: Path, *, static: bool) -> None:
        self.static = static
        self._root = tmp_path
        (tmp_path / "other").mkdir()
        functions = {False: _function(tmp_path), True: _function(tmp_path / "other")}
        self._policies = {
            name: CuteStructuralPolicy(cute_region_fission=name == OTHER_POLICY)
            for name in self.kernels
        }
        self._kernels = {
            name: helion.aot_kernel(
                functions[name == OTHER_SOURCE],
                backend="cute",
                static_shapes=static,
                cute_structural_policy=self._policies[name],
            )
            for name in sorted(self.kernels)
        }
        self._bound: dict[tuple[str, int], Any] = {}
        # The specs of the bindings the stubbed hook leaves alone.
        self._ineligible: set[int] = set()

    def hooks(self) -> contextlib.AbstractContextManager[None]:
        surface = type(self._bind(KERNEL, SHAPES[0]).config_spec.search_surface)
        return hold_block_sizes(surface, self._ineligible)

    def _bind(self, kernel: str, shape: int) -> Any:
        if (kernel, shape) not in self._bound:
            bound = self._kernels[kernel]._bind_isolated((torch.empty(shape),))
            # A static export compiles the config of the call at hand, which
            # the hook leaves alone for ``INELIGIBLE``; a dynamic export is
            # generated once, for every call.
            if self.static and shape == INELIGIBLE:
                self._ineligible.add(id(bound.config_spec))
            self._bound[kernel, shape] = bound
        return self._bound[kernel, shape]

    def _model(self, kernel: str) -> Path:
        policy = self._policies[kernel]
        model = self._root / f"model_{policy.identity()}.py"
        if not model.exists():
            name = self._kernels[kernel].name
            stored = helion.Config(block_sizes=[self._BLOCK[PLAIN]])
            model.write_text(_one_config_model(name, stored, policy))
        return model

    def export(
        self,
        kernel: str,
        held: str | None,
        shape: int,
        *,
        during_codegen: Callable[[], None] | None = None,
        fail: bool = False,
    ) -> None:
        bound = self._bind(kernel, shape)
        bound.settings.autotune_config_overrides = (
            {} if held is PLAIN else {"block_sizes": [self._BLOCK[held]]}
        )
        generate = bound.to_triton_code

        def to_triton_code(config: helion.Config) -> str | None:
            if fail:
                raise RuntimeError("stubbed code generation failed to compile")
            code = generate(config)
            if during_codegen is not None:
                during_codegen()
            return code

        cache = AOTAutotuneCache(BaseSearch(bound, (torch.empty(shape),)))
        if kernel == OTHER_DIR:
            cache.data_dir = self._root / "other_aot"
        with (
            patch.object(
                cache, "_find_heuristic_file", return_value=self._model(kernel)
            ),
            patch.object(bound, "to_triton_code", to_triton_code),
        ):
            cache._maybe_run_compile()

    def file(self, kernel: str) -> Path:
        directory = self._root / "other" if kernel == OTHER_SOURCE else self._root
        name = self._kernels[kernel].name
        return policy_path(
            directory / f"original_{name}_standalone.py", self._policies[kernel]
        )

    def files(self) -> set[Path]:
        return set(self._root.rglob("*_standalone*.py"))

    def dispatched(self, path: Path) -> dict[int, str | None]:
        # Executed from its text: the file as it is on disk.
        module = types.ModuleType(path.stem)
        module.__file__ = str(path)
        exec(compile(path.read_text(), str(path), "exec"), vars(module))
        wrapper = getattr(module, self._kernels[KERNEL].name)
        held = {block: name for name, block in self._BLOCK.items()}
        variants: dict[int, str | None] = {}
        for shape in SHAPES:
            try:
                _, (call,) = _call(wrapper, (torch.empty(shape),))
            except ValueError as error:
                assert "No standalone variant" in str(error)
                continue
            # The variant launches with the block size it was compiled for.
            launch = cast("dict[str, tuple[int, ...]]", call["kwargs"])
            variants[shape] = held[launch["block"][0]]
        return variants


# Each scenario is another sequence of exports, and the static and the
# dynamic structural path keep their entries apart, so every scenario runs
# on both.
@pytest.mark.parametrize("static", [False, True])
@pytest.mark.parametrize(
    "scenario", scenario_names(_StructuralExports.kernels, failures=True)
)
def test_standalone_export_scenarios(
    scenario: str, static: bool, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # What every standalone file holds after each export of kernels whose
    # held overrides change, differ or agree, two structural policies over
    # one function among them: see the scenario table.
    driver = _StructuralExports(tmp_path, static=static)
    with driver.hooks():
        run_export_scenario(scenario, driver, caplog)


def test_compile_deduplication_includes_original_source_bytes(tmp_path: Path) -> None:
    function = _function(tmp_path)
    policy = CuteStructuralPolicy()
    kernel = helion.aot_kernel(
        function, backend="cute", static_shapes=False, cute_structural_policy=policy
    )
    args = (torch.empty(37),)
    bound = kernel._bind_isolated(args)
    model = tmp_path / "model.py"
    config = bound.config_spec.default_config()
    model.write_text(_one_config_model(kernel.name, config, policy))
    cache = AOTAutotuneCache(BaseSearch(bound, args))
    with (
        patch.object(cache, "_find_heuristic_file", return_value=model),
        patch.object(
            bound, "to_triton_code", wraps=bound.to_triton_code
        ) as compile_code,
    ):
        cache._maybe_run_compile()
        cache._maybe_run_compile()
        assert compile_code.call_count == 1
        source = Path(function.__code__.co_filename)
        source.write_text(source.read_text() + "\n# new exact source identity\n")
        cache._maybe_run_compile()
        assert compile_code.call_count == 2


@pytest.mark.parametrize("kind", ["content", "opaque", "projection", "storage_changed"])
def test_unrelocatable_bound_guard_cannot_replace_an_existing_export(
    kind: str, tmp_path: Path
) -> None:
    function = _function(tmp_path)
    policy = CuteStructuralPolicy()
    kernel = helion.aot_kernel(
        function, backend="cute", static_shapes=False, cute_structural_policy=policy
    )
    args = (torch.empty(37),)
    bound = kernel._bind_isolated(args)
    config = bound.config_spec.default_config()
    model = tmp_path / "model.py"
    model.write_text(_one_config_model(kernel.name, config, policy))
    cache = AOTAutotuneCache(BaseSearch(bound, args))
    with patch.object(cache, "_find_heuristic_file", return_value=model):
        cache._maybe_run_compile()
    path = policy_path(tmp_path / f"original_{kernel.name}_standalone.py", policy)
    previous = path.read_bytes()
    key, specialization = next(
        (key, value)
        for key, value in bound.env.runtime_input_specializations.items()
        if value.reusable_tensor_properties
    )
    if kind == "content":
        invalid = dataclasses.replace(
            specialization, reusable_tensor_properties=frozenset()
        )
    elif kind == "opaque":
        invalid = dataclasses.replace(specialization, classifier=lambda values: None)
    elif kind == "projection":
        invalid = dataclasses.replace(
            specialization,
            sources=(GetItemSource(specialization.sources[0], slice(None)),),
        )
    else:
        args[0].set_(torch.empty(38)[1:])
        invalid = specialization
    bound.env.runtime_input_specializations[key] = invalid
    with (
        patch.object(cache, "_find_heuristic_file", return_value=model),
        pytest.raises(StructuralPolicyError),
    ):
        cache._maybe_run_compile()
    assert path.read_bytes() == previous


def _canonical_copy(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i, j in hl.tile(x.shape):
        out[i, j] = x[i, j] + 1
    return out


@pytest.mark.parametrize("static_first", [False, True])
def test_structural_writer_keeps_the_owner_of_its_output(tmp_path, static_first):
    policy = CuteStructuralPolicy()
    fn = _relocate(_canonical_copy, tmp_path)
    tensor = torch.empty(7, 0)
    model = tmp_path / "model.py"
    name = fn.__name__
    model.write_text(_model(name, [helion.Config()], policy, 8))
    path = policy_path(tmp_path / f"original_{name}_standalone.py", policy)
    for static in (static_first, not static_first):
        kernel = helion.aot_kernel(
            fn, backend="cute", static_shapes=static, cute_structural_policy=policy
        )
        bound = kernel._bind_isolated((tensor,))
        cache = AOTAutotuneCache(BaseSearch(bound, (tensor,)))
        with (
            patch.object(cache, "_find_heuristic_file", return_value=model),
            patch.object(
                bound, "to_triton_code", return_value=f"def {name}(x): return 7"
            ),
        ):
            if static == static_first:
                cache._maybe_run_compile()
                previous = path.read_bytes()
            else:
                with pytest.raises(StructuralPolicyError, match="already owns"):
                    cache._maybe_run_compile()
                assert path.read_bytes() == previous


def test_structural_selector_uses_the_model_snapshot_that_compiled_its_children(
    tmp_path,
):
    policy = CuteStructuralPolicy()
    function = _relocate(_canonical_copy, tmp_path)
    kernel = helion.aot_kernel(
        function, backend="cute", static_shapes=False, cute_structural_policy=policy
    )
    tensor = torch.empty(7, 0)
    bound = kernel._bind_isolated((tensor,))
    cache = AOTAutotuneCache(BaseSearch(bound, (tensor,)))
    model = tmp_path / "model.py"
    configs = [helion.Config(block_sizes=[n]) for n in (16, 32)]
    original = _model(kernel.name, configs, policy, 5)
    swapped = _model(kernel.name, list(reversed(configs)), policy, 50)
    model.write_text(original)

    def compile_child(config):
        model.write_text(swapped)
        return f"def {kernel.name}(x): return {config.block_sizes[0]}"

    with (
        patch.object(cache, "_find_heuristic_file", return_value=model),
        patch.object(bound, "to_triton_code", side_effect=compile_child),
    ):
        cache._maybe_run_compile()
    path = policy_path(tmp_path / f"original_{kernel.name}_standalone.py", policy)
    # Seven rows select config 1 in the original model, and config 0 in the replacement.
    assert getattr(_module(path), kernel.name)(tensor) == 32


@pytest.mark.parametrize("dtype", [None, torch.uint32])
def test_dynamic_export_guards_empty_grid_index_width(
    tmp_path: Path, dtype: torch.dtype | None
) -> None:
    policy = CuteStructuralPolicy()
    kernel = helion.aot_kernel(
        _relocate(_canonical_copy, tmp_path),
        backend="cute",
        static_shapes=False,
        index_dtype=dtype,
        cute_structural_policy=policy,
    )
    model = tmp_path / "model.py"
    raw = (
        "def key__canonical_copy(*args):\n    return 0\n"
        "def autotune__canonical_copy(*args):\n    return {}\n"
    )
    model.write_text(attach_model_policy(raw, {kernel.name: [helion.Config()]}, policy))
    path = policy_path(tmp_path / "original__canonical_copy_standalone.py", policy)
    previous_target = tmp_path / "existing.py"
    previous_target.write_text("# existing target")
    path.symlink_to(previous_target)
    limit = torch.iinfo(dtype or torch.int32).max
    narrow, wide = (torch.empty(n, 0) for n in (7, limit + 8))
    observed_guards = []
    for tensor in (narrow, wide):
        bound = kernel._bind_isolated((tensor,))
        observed_guards.append(export_runtime_guards(bound, (tensor,)))
        cache = AOTAutotuneCache(BaseSearch(bound, (tensor,)))
        if tensor is wide:
            cache.data_dir = tmp_path / "second-data-dir"
        # Isolate dispatch from compilation and GPU launch. Encode the actual
        # binder decision in the generated child so wrong selection is visible.
        decision = (str(bound.env.index_dtype), bound.env.wide_empty_grid)
        code = f"def {kernel.name}(x):\n    return {decision!r}\n"
        with (
            patch.object(cache, "_find_heuristic_file", return_value=model),
            patch.object(bound, "to_triton_code", return_value=code),
        ):
            if tensor is wide and dtype is None:
                previous = path.read_bytes()
                source = tmp_path / "original.py"
                original = source.read_bytes()
                source.write_bytes(original + b"\n# different source revision\n")
                with pytest.raises(StructuralPolicyError, match="already owns"):
                    cache._maybe_run_compile()
                assert path.read_bytes() == previous
                source.write_bytes(original)
            cache._maybe_run_compile()
        wrapper = getattr(_module(path), kernel.name)
        assert wrapper(tensor) == decision
        if tensor is narrow:
            assert wrapper(torch.empty(limit, 0)) == decision
            with pytest.raises(ValueError, match="No standalone variant"):
                wrapper(wide)
    assert not path.is_symlink()
    assert previous_target.read_text() == "# existing target"
    assert observed_guards[0] == observed_guards[1]
    assert wrapper(narrow) != wrapper(wide)
    previous = path.read_bytes()
    other_model = tmp_path / "changed_model.py"
    other_model.write_text(model.read_text() + "\n# updated model\n")
    with (
        patch.object(cache, "_find_heuristic_file", return_value=other_model),
        patch.object(bound, "to_triton_code", return_value=code),
        pytest.raises(StructuralPolicyError, match="different heuristic model"),
    ):
        cache._maybe_run_compile()
    assert path.read_bytes() == previous

    # Tensor metadata can change between binding and export.
    bound = kernel._bind_isolated((narrow,))
    cache = AOTAutotuneCache(BaseSearch(bound, (narrow,)))
    narrow.resize_(wide.shape)
    with (
        patch.object(cache, "_find_heuristic_file", return_value=model),
        pytest.raises(helion.exc.InvalidAPIUsage, match="bound kernel"),
    ):
        cache._maybe_run_compile()
    narrow.resize_(15, 0)

    def resize_while_compiling(config):
        narrow.resize_(wide.shape)
        return code

    with (
        patch.object(cache, "_find_heuristic_file", return_value=model),
        patch.object(bound, "to_triton_code", side_effect=resize_while_compiling),
        pytest.raises(
            helion.exc.InvalidAPIUsage, match="changed during code generation"
        ),
    ):
        cache._maybe_run_compile()
    narrow.resize_(7, 0)
    # Capture the same width that is actually serialized, even if a caller
    # mutates metadata between the initial binder validation and that read.

    def resize_after_validation(settings, inputs):
        observed = _resolve_index_widths(settings, inputs)
        narrow.resize_(wide.shape)
        return observed

    with (
        patch.object(cache, "_find_heuristic_file", return_value=model),
        patch(
            "helion.autotuner.aot_cache._resolve_index_widths",
            side_effect=resize_after_validation,
        ),
        pytest.raises(helion.exc.InvalidAPIUsage, match="signature index width"),
    ):
        cache._maybe_run_compile()
    narrow.resize_(7, 0)
    if dtype is not None:
        # An oversized nonempty tensor cannot use the fixed dtype's wide-grid
        # variant, even when it has the same rank and requires no large storage.
        nonempty = torch.empty(1).expand(limit + 8, 1)
        assert _export_call_key(
            (wide,), dynamic=True, index_limit=limit
        ) != _export_call_key((nonempty,), dynamic=True, index_limit=limit)
        with pytest.raises(ValueError, match="No standalone variant"):
            wrapper(nonempty)

    # Two binders cannot assign different width policies to one exported file.
    alias = tmp_path / "alias.py"
    alias.symlink_to(kernel.fn.__code__.co_filename)
    other = helion.aot_kernel(
        _module(alias)._canonical_copy,
        backend="cute",
        static_shapes=False,
        index_dtype=torch.int32,
        cute_structural_policy=policy,
    )._bind_isolated((narrow,))
    previous = path.read_bytes()
    cache = AOTAutotuneCache(BaseSearch(other, (narrow,)))
    cache.data_dir = tmp_path / "other-aot-dir"
    with (
        patch.object(cache, "_find_heuristic_file", return_value=model),
        patch.object(other, "to_triton_code", return_value=code),
        pytest.raises(StructuralPolicyError, match="same index dtype"),
    ):
        cache._maybe_run_compile()
    assert path.read_bytes() == previous


def _stride_extent_copy(x: torch.Tensor) -> torch.Tensor:
    intermediate = torch.empty((x.stride(0), 2), device=x.device, dtype=x.dtype)
    out = torch.empty_like(intermediate)
    for i, j in hl.tile(out.shape):
        out[i, j] = 1
    return out


def _optional_output_copy(
    x: torch.Tensor, out: torch.Tensor, allocate: hl.constexpr
) -> torch.Tensor:
    if allocate:
        result = torch.empty_like(x)
    else:
        result = out
    for i, j in hl.tile(x.shape):
        result[i, j] = x[i, j] + 1
    return result


@functools.cache
def _legacy_export_case() -> tuple[Any, ...]:
    policy = CuteStructuralPolicy()
    kernel = helion.aot_kernel(
        _optional_output_copy,
        backend="cute",
        static_shapes=True,
        cute_structural_policy=policy,
    )
    args = (torch.empty(4, 8), torch.empty(4, 8), False)
    bound = kernel._bind_isolated(args)
    config = bound.config_spec.default_config()
    code = bound.to_triton_code(config)
    guards, observed = export_runtime_guards(bound, args)
    assert guards and all(len(guard) == 7 for guard in guards)
    return policy, kernel.name, args, config, code, guards, observed


@pytest.mark.parametrize("mode", ["static", "dynamic", "model"])
def test_legacy_guard_export_dispatch_and_no_match_diagnostic(
    mode: str, tmp_path: Path
) -> None:
    policy, name, args, config, code, guards, observed = _legacy_export_case()
    options: dict[str, Any] = {}
    if mode == "static":
        options["dispatch_keys"] = [(_export_call_key(args), observed)]
    elif mode == "dynamic":
        options["dynamic_groups"] = [
            (("dynamic", (_export_call_key(args, dynamic=True), observed)), [0])
        ]
    path = generate_standalone_file(
        name,
        [code],
        _model(name, [config], policy, 100),
        tmp_path,
        structural_policy=policy,
        runtime_guards=guards,
        **options,
    )
    exported = _module(path)
    wrapper = getattr(exported, name)
    expected_result, expected_calls = _call(getattr(PyCodeCache.load(code), name), args)
    result, calls = _call(wrapper, args)
    assert _metadata(result) == _metadata(expected_result)
    assert [{k: v for k, v in call.items() if k != "kernel"} for call in calls] == [
        {k: v for k, v in call.items() if k != "kernel"} for call in expected_calls
    ]
    assert exported._helion_aot_sources == (code,)
    if mode != "model":
        incompatible = (torch.empty(8), torch.empty(8), False)
        launcher = Mock()
        with pytest.raises(ValueError, match="No standalone variant") as error:
            wrapper(*incompatible, _launcher=launcher)
        assert repr(_export_call_key(incompatible)) in str(error.value)
        launcher.assert_not_called()


def test_conflicting_guard_arguments_do_not_replace_export(tmp_path: Path) -> None:
    policy = CuteStructuralPolicy()
    guard = ("dummy", "module", "classifier", "hash", "fact", (), ())
    path = policy_path(tmp_path / "demo_standalone.py", policy)
    path.write_text("prior artifact")
    with pytest.raises(
        StructuralPolicyError, match="runtime_guards.*runtime_guard_plans"
    ):
        generate_standalone_file(
            "demo",
            ["def demo(x):\n    return x\n"],
            _model("demo", [helion.Config()], policy, 100),
            tmp_path,
            dispatch_keys=[((), (), ())],
            structural_policy=policy,
            runtime_guards=(guard,),
            runtime_guard_plans=((),),
        )
    assert path.read_text() == "prior artifact"


@pytest.mark.parametrize("dynamic", [False, True])
def test_unlisted_guard_plan_does_not_replace_export(
    dynamic: bool, tmp_path: Path
) -> None:
    policy = CuteStructuralPolicy()
    unlisted = (("dummy", "module", "classifier", "hash", "fact", (), ()),)
    keys = [((), (), ()), (unlisted, (), ())]
    options: dict[str, Any] = {}
    if dynamic:
        options["dynamic_groups"] = [
            (("dynamic", key), [index]) for index, key in enumerate(keys)
        ]
    else:
        options["dispatch_keys"] = keys
    path = policy_path(tmp_path / "demo_standalone.py", policy)
    path.write_text("prior artifact")
    with pytest.raises(StructuralPolicyError, match="plan.*runtime_guard_plans"):
        generate_standalone_file(
            "demo",
            ["def demo(x):\n    return x\n"] * 2,
            _model("demo", [helion.Config()], policy, 100),
            tmp_path,
            structural_policy=policy,
            runtime_guard_plans=((),),
            **options,
        )
    assert path.read_text() == "prior artifact"


def test_guard_only_no_match_reports_observed_plan_keys(tmp_path: Path) -> None:
    policy, name, args, config, code, guards, observed = _legacy_export_case()
    path = generate_standalone_file(
        name,
        [code],
        _model(name, [config], policy, 100),
        tmp_path,
        dispatch_keys=[(guards, _export_call_key(args), observed)],
        structural_policy=policy,
        runtime_guard_plans=(guards,),
    )
    wrapper = getattr(_module(path), name)
    _call(wrapper, args)
    alias_args = (args[0], args[0].view_as(args[0]), False)
    assert _export_call_key(alias_args) == _export_call_key(args)
    changed_guards = _export_guard_key(alias_args, guards, _export_classifiers(guards))
    assert changed_guards != observed
    launcher = Mock()
    with pytest.raises(ValueError, match="No standalone variant") as error:
        wrapper(*alias_args, _launcher=launcher)
    assert repr(changed_guards) in str(error.value)
    launcher.assert_not_called()


@pytest.mark.parametrize("static", [False, True])
@pytest.mark.parametrize("canonical_first", [False, True])
def test_export_retains_different_layout_guard_plans_in_both_orders(
    static: bool, canonical_first: bool, tmp_path: Path
) -> None:
    function = _relocate(_optional_output_copy if static else _canonical_copy, tmp_path)
    policy = CuteStructuralPolicy()
    kernel = helion.aot_kernel(
        function, backend="cute", static_shapes=static, cute_structural_policy=policy
    )
    inputs = [(torch.empty(4, 8),), (torch.empty_strided((4, 8), (16, 1)),)]
    if static:
        # Static dimensions need no canonical classifier. An external output
        # introduces a distinct storage plan through the same public exporter.
        inputs = [
            (torch.empty(4, 8), torch.empty(4, 8), True),
            (torch.empty(4, 8), torch.empty(4, 8), False),
        ]
    if not canonical_first:
        inputs.reverse()
    bound = kernel._bind_isolated(inputs[0])
    model = tmp_path / "model.py"
    model.write_text(
        _model(kernel.name, [bound.config_spec.default_config()], policy, 100)
    )
    generated = []
    plans = []
    for args in inputs:
        current = kernel._bind_isolated(args)
        cache = AOTAutotuneCache(BaseSearch(current, args))
        original_codegen = current.to_triton_code

        def capture(
            config: helion.Config, generate: Callable[..., str] = original_codegen
        ) -> str:
            code = generate(config)
            generated.append(code)
            return code

        with (
            patch.object(cache, "_find_heuristic_file", return_value=model),
            patch.object(current, "to_triton_code", side_effect=capture),
        ):
            cache._maybe_run_compile()
        plans.append(export_runtime_guards(current, args)[0])
    assert len(generated) == 2 and plans[0] != plans[1]
    path = policy_path(tmp_path / f"original_{kernel.name}_standalone.py", policy)
    exported = _module(path)
    assert sorted(exported._helion_aot_sources) == sorted(generated)
    utility_source = Path(exported._helion_aot_utilities.__file__).read_text()
    assert (
        "from helion._compiler.runtime_tensor_guards import _CanonicalLayoutClassifier"
        in utility_source
    )
    for args, code in zip(inputs, generated, strict=True):
        direct = getattr(PyCodeCache.load(code), kernel.name)
        expected_result, expected_calls = _call(direct, args)
        actual_result, actual_calls = _call(getattr(exported, kernel.name), args)
        assert _metadata(actual_result) == _metadata(expected_result)
        assert len(actual_calls) == len(expected_calls) == 1
        assert {k: v for k, v in actual_calls[0].items() if k != "kernel"} == {
            k: v for k, v in expected_calls[0].items() if k != "kernel"
        }


@pytest.mark.parametrize("stride_extent", [False, True])
def test_export_rank_mismatch_refuses_before_launch(
    stride_extent: bool, tmp_path: Path
) -> None:
    function = _relocate(
        _stride_extent_copy if stride_extent else _canonical_copy, tmp_path
    )
    policy = CuteStructuralPolicy()
    kernel = helion.aot_kernel(
        function, backend="cute", static_shapes=False, cute_structural_policy=policy
    )
    args = (
        (torch.empty_strided((3, 2), (5, 1)),)
        if stride_extent
        else (torch.empty(4, 6),)
    )
    bound = kernel._bind_isolated(args)
    model = tmp_path / "model.py"
    model.write_text(
        _model(kernel.name, [bound.config_spec.default_config()], policy, 100)
    )
    cache = AOTAutotuneCache(BaseSearch(bound, args))
    with patch.object(cache, "_find_heuristic_file", return_value=model):
        cache._maybe_run_compile()
    path = policy_path(tmp_path / f"original_{kernel.name}_standalone.py", policy)
    wrapper = getattr(_module(path), kernel.name)
    _call(wrapper, args)
    incompatible = torch.empty(()) if stride_extent else torch.empty(6)
    launcher = Mock()
    with pytest.raises(ValueError, match="No standalone variant"):
        wrapper(incompatible, _launcher=launcher)
    launcher.assert_not_called()


@pytest.mark.parametrize("stride_extent", [False, True])
def test_canonical_metadata_export_replays_live_layout_and_extent_classes(
    stride_extent: bool, tmp_path: Path
) -> None:
    function = _relocate(
        _stride_extent_copy if stride_extent else _canonical_copy, tmp_path
    )
    policy = CuteStructuralPolicy()
    kernel = helion.aot_kernel(
        function, backend="cute", static_shapes=False, cute_structural_policy=policy
    )
    args = (
        (torch.empty_strided((3, 2), (5, 1)),)
        if stride_extent
        else (torch.empty(4, 6),)
    )
    bound = kernel._bind_isolated(args)
    guards, observed = export_runtime_guards(bound, args)
    metadata_guards = [guard for guard in guards if len(guard) == 8]
    assert metadata_guards and all(guard[5] == () for guard in metadata_guards)
    assert any(
        step[0] == ("stride" if stride_extent else "size")
        for guard in metadata_guards
        for _index, path in guard[6]
        for step in path
        if isinstance(step, tuple)
    )
    assert observed
    config = bound.config_spec.default_config()
    model = tmp_path / "model.py"
    model.write_text(_model(kernel.name, [config], policy, 100))
    cache = AOTAutotuneCache(BaseSearch(bound, args))
    with patch.object(cache, "_find_heuristic_file", return_value=model):
        cache._maybe_run_compile()
    path = policy_path(tmp_path / f"original_{kernel.name}_standalone.py", policy)
    wrapper = getattr(_module(path), kernel.name)
    _call(wrapper, args)
    _call(wrapper, (torch.empty_strided(args[0].size(), args[0].stride()),))
    utilities = wrapper.__globals__["_helion_aot_utilities"]
    metadata_plan = tuple(metadata_guards)
    classifiers = utilities._export_classifiers(metadata_plan)
    metadata_key = utilities._export_guard_key(args, metadata_plan, classifiers)
    compatible = (
        torch.empty_strided((3, 2), (7, 1)) if stride_extent else torch.empty(8, 6)
    )
    # The independent vector-alignment guard also records exact shapes/strides.
    # Exercise canonical metadata replay without weakening that existing guard.
    assert (
        utilities._export_guard_key((compatible,), metadata_plan, classifiers)
        == metadata_key
    )
    incompatible = (
        [torch.empty_strided((3, 2), (1, 1))]
        if stride_extent
        else [torch.empty(4, 1), torch.empty(6, 4).t()]
    )
    for value in incompatible:
        assert (
            utilities._export_guard_key((value,), metadata_plan, classifiers)
            != metadata_key
        )
        launcher = Mock()
        with pytest.raises(ValueError, match="No standalone variant"):
            wrapper(value, _launcher=launcher)
        launcher.assert_not_called()
    # Mutating the original argument cannot rewrite the binding snapshot.
    snapshot = bound.env.bound_metadata_specialization_results.copy()
    args[0].set_(incompatible[0])
    with pytest.raises(StructuralPolicyError, match="changed their bound"):
        export_runtime_guards(bound, args)
    assert bound.env.bound_metadata_specialization_results == snapshot


def test_export_classifier_identity_and_input_projection_match_bound_kernel(
    tmp_path: Path,
) -> None:
    function = _relocate(_two_inputs, tmp_path)
    kernel = helion.aot_kernel(
        function,
        backend="cute",
        static_shapes=False,
        cute_structural_policy=CuteStructuralPolicy(),
    )
    args = (torch.empty(37), torch.empty(37), torch.empty(37))
    bound = kernel._bind_isolated(args)
    guards, observed = export_runtime_guards(bound, args)
    from helion.autotuner.aot_compile import _standalone_value_key

    expected = tuple(
        (key, _standalone_value_key(specialization.classifier(args)))
        for key, specialization in sorted(
            bound.env.runtime_input_specializations.items()
        )
    )
    assert observed == expected
    assert {guard[5] for guard in guards} == {("data_ptr", "storage_span")}
    x = torch.empty(38)[1:]
    storage = x.untyped_storage()[x.element_size() :]
    other = x.new_empty(0).set_(storage, 0, x.shape, x.stride())
    assert x.data_ptr() == other.data_ptr()
    classifiers = _export_classifiers(guards)
    with_prefix = _export_guard_key((x, *args[1:]), guards, classifiers)
    no_prefix = _export_guard_key((other, *args[1:]), guards, classifiers)
    assert with_prefix != no_prefix
    broken = list(guards)
    fields = list(broken[0])
    fields[3] = "0" * 64
    broken[0] = tuple(fields)
    with pytest.raises(ValueError, match="source identity changed"):
        _export_classifiers(tuple(broken))
    key, specialization = next(iter(bound.env.runtime_input_specializations.items()))
    original = specialization.classifier
    cloned = types.FunctionType(
        original.__code__, original.__globals__, original.__name__
    )
    cloned.__qualname__ = original.__qualname__
    bound.env.runtime_input_specializations[key] = dataclasses.replace(
        specialization, classifier=cloned
    )
    assert export_runtime_guards(bound, args) == (guards, observed)
    changed_globals = types.FunctionType(
        original.__code__, original.__globals__.copy(), original.__name__
    )
    changed_globals.__qualname__ = original.__qualname__
    bound.env.runtime_input_specializations[key] = dataclasses.replace(
        specialization, classifier=changed_globals
    )
    with pytest.raises(StructuralPolicyError, match="declared global"):
        export_runtime_guards(bound, args)


def _listed_rows(w: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """``w[idx]`` for an index list padded with the table's row count: the
    load masks the padding off itself."""
    M = w.size(0)
    N = idx.size(0)
    out = torch.empty([N, 2048], dtype=w.dtype, device=w.device)
    for tile_n, tile_k in hl.tile([N, 2048]):
        rows = idx[tile_n]
        out[tile_n, tile_k] = hl.load(w, [rows, tile_k], extra_mask=(rows < M)[:, None])
    return out


def _scalar_metadata(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    at_start = bool(x.storage_offset() == 0)
    for i in hl.grid(out.size(0)):
        out[i] = max(x.size(0), 1) + at_start
    return out


def test_export_selects_the_zero_predicates_of_each_binding(tmp_path: Path) -> None:
    # Packet residues are identical for all three inputs.
    policy = CuteStructuralPolicy()
    kernel = helion.aot_kernel(
        _relocate(_scalar_metadata, tmp_path),
        backend="cute",
        static_shapes=False,
        cute_structural_policy=policy,
    )
    x = torch.empty(16)
    out = torch.empty(4, dtype=torch.int32)
    model = tmp_path / "model.py"
    path = policy_path(tmp_path / f"original_{kernel.name}_standalone.py", policy)
    cases = [(value, out) for value in (x[8:], x[:8], x[:0])]
    sources = []
    for args in cases:
        bound = kernel._bind_isolated(args)
        config = bound.config_spec.default_config()
        if not sources:
            model.write_text(_one_config_model(kernel.name, config, policy))
        cache = AOTAutotuneCache(BaseSearch(bound, args))
        with patch.object(cache, "_find_heuristic_file", return_value=model):
            cache._maybe_run_compile()
        sources.append(bound.to_code(config))
    exported = _module(path)
    assert len(set(sources)) == 3
    for args, source in zip(cases, sources, strict=True):
        _, calls = _call(getattr(exported, kernel.name), args)
        assert len(calls) == 1
        assert calls[0]["source"] in source


@pytest.mark.parametrize("first", [320, 0])
def test_a_masked_kernel_exports_tables_with_and_without_rows(
    tmp_path: Path, first: int
) -> None:
    """A table with rows and one without are two bindings of a kernel that
    loads the table under an ``extra_mask``: a guard fact tells them apart,
    and a packet whose mask fails reads the first element of the table with
    rows.  A dynamic export keys no guard fact, so its code takes neither
    side for granted: both bindings export the same variant, in either
    order and with an empty index list as well, its loads stay behind their
    mask, and the file launches it for every table.  A binding that has
    exported generates what it exported from then on."""
    policy = CuteStructuralPolicy()
    kernel = helion.aot_kernel(
        _relocate(_listed_rows, tmp_path),
        backend="cute",
        static_shapes=False,
        cute_structural_policy=policy,
    )
    config = helion.Config(
        block_sizes=[1, 2048], num_threads=[0, 512], cute_vector_widths=[1, 4]
    )
    model = tmp_path / "model.py"
    model.write_text(_one_config_model(kernel.name, config, policy))
    path = policy_path(tmp_path / f"original_{kernel.name}_standalone.py", policy)
    calls = [
        (torch.empty((rows, 2048)), torch.zeros(listed, dtype=torch.int32))
        for rows, listed in ((first, 64), (320 - first, 64), (0, 0))
    ]
    bounds = []
    for args in calls:
        bound = kernel.bind(args)
        bounds.append(bound)
        cache = AOTAutotuneCache(BaseSearch(bound, args))
        with patch.object(cache, "_find_heuristic_file", return_value=model):
            cache._maybe_run_compile()
    assert bounds[0] is not bounds[1]
    # A binding that no AOT cache holds keeps the packet of the table with
    # rows, anchored at the table's first element.  The exported code has
    # none, and neither has the code of the binding that exported it.
    with_rows = 0 if first else 1
    in_process = kernel._bind_isolated(calls[with_rows])
    assert " else w.iterator + " in in_process.to_code(config)
    assert not bounds[with_rows].env.guard_facts_enforced
    assert " else w.iterator + " not in bounds[with_rows].to_code(config)
    exported = _module(path)
    assert len(exported._helion_aot_sources) == 1
    assert " else w.iterator + " not in exported._helion_aot_sources[0]
    assert " else cutlass.Float32(0)" in exported._helion_aot_sources[0]
    for args in calls:
        _, launches = _call(getattr(exported, kernel.name), args)
        assert len(launches) == 1


@pytest.mark.parametrize("mode", ["collect", "measure", "compile", "evaluate"])
def test_an_aot_cache_times_a_masked_kernel_as_it_exports_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """The dispatcher of a dynamic export keys no guard fact, so the code
    that it launches has no packet that reads the first element of a table
    under an ``extra_mask``.  A cache holds its binding to that code in
    every mode, and each binding that its measure workflow makes for
    another input, and drops what they compiled with the packet: the modes
    that time a config (collect, measure), the one that exports it (compile)
    and the one that runs in process what the timings select (evaluate)
    generate one code."""
    monkeypatch.setenv("HELION_AOT_MODE", mode)
    kernel = helion.aot_kernel(
        _relocate(_listed_rows, tmp_path),
        backend="cute",
        static_shapes=False,
        cute_structural_policy=CuteStructuralPolicy(),
    )
    config = helion.Config(
        block_sizes=[1, 2048], num_threads=[0, 512], cute_vector_widths=[1, 4]
    )
    index = torch.zeros(64, dtype=torch.int32)
    args = (torch.empty((320, 2048)), index)
    other = (torch.empty((320, 2048), dtype=torch.float16), index)
    anchored = " else w.iterator + "

    bound = kernel.bind(args)
    assert anchored in bound.to_code(config)
    # Code that the binding compiled with the packet.
    bound._compile_cache[bound._normalized_config_copy(config)] = Mock()
    cache = AOTAutotuneCache(BaseSearch(bound, args))
    assert not bound.env.guard_facts_enforced
    assert not bound.has_compiled_config(config)
    assert anchored not in bound.to_code(config)
    if mode not in ("collect", "measure"):
        return

    measured = kernel.bind(other)
    assert measured is not bound
    assert anchored in measured.to_code(config)
    measured._compile_cache[measured._normalized_config_copy(config)] = Mock()
    timed: list[str] = []

    def compile_config(self: Any, config: Any, **kwargs: Any) -> Any:
        timed.append(self.to_code(config))
        raise RuntimeError("no device to time on")

    cache._measure_fn = lambda: [other]
    with (
        patch.object(cache, "_get_all_configs_for_kernel", return_value=[config]),
        patch.object(type(measured), "compile_config", compile_config),
    ):
        cache._run_measure_fn_workflow()
    assert not measured.env.guard_facts_enforced
    assert not measured.has_compiled_config(config)
    assert len(timed) == 1
    assert anchored not in timed[0]


def _byte_gemv(w: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """``w @ x`` for one-byte weights, converted in the kernel."""
    M, K = w.size()
    x2 = x.view(K, 1)
    out = torch.empty([M, 1], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(M):
        acc = hl.zeros([tile_m, 1], dtype=torch.float32)
        for tile_k in hl.tile(K):
            acc = hl.dot(w[tile_m, tile_k].to(x.dtype), x2[tile_k, :], acc=acc)
        out[tile_m, :] = acc
    return out.view(M)


@pytest.mark.parametrize("owner", ["factory", "direct", "structural"])
def test_an_unversioned_aot_cache_takes_no_word_packet_of_bytes(
    tmp_path: Path, owner: str
) -> None:
    """An unversioned AOT bundle launches a binding's code for inputs at any
    base residue, whatever built its cache: the kernel's default cache, a
    ``Cache[Search]`` factory or a cache constructed for the binding.  Once
    such a cache has taken the binding, a lane of 16 bytes loads a byte at a
    time, as it did before the word packet, and the MMA lowerings leave
    signed byte rows to the scalar dot.  The cache takes the binding after
    a search laid its fields out, so the fields stay.  A structural
    policy's bundle keeps a variant for each residue class and takes the
    lowerings.  Either bundle is launched without the binding's dispatch,
    so the binding generates its code without the facts of a call from
    then on, and code that it compiled before is dropped under either."""
    policy = CuteStructuralPolicy() if owner == "structural" else None
    kernel = helion.kernel(
        _relocate(_byte_gemv, tmp_path),
        backend="cute",
        static_shapes=True,
        cute_structural_policy=policy,
        autotuner_fn=AOTAutotuneCache[LFBOTreeSearch],
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    args = (
        torch.empty(250, 4000, dtype=torch.int8),
        torch.empty(4000, dtype=torch.bfloat16),
    )
    words = helion.Config(
        block_sizes=[2, 1024],
        num_threads=[2, 64],
        cute_vector_widths=[1, 16],
        cute_lane_layouts=["blocked", "strided"],
    )
    fragments = helion.Config(
        block_sizes=[16, 1024],
        num_threads=[8, 4],
        cute_vector_widths=[1, 16],
        cute_lane_layouts=["strided", "strided"],
        cute_dot_fragment_mma=True,
    )
    knob = "cute_dot_fragment_mma"
    bound = kernel._bind_isolated(args)
    spec = bound.config_spec
    assert not spec.unversioned_aot_code
    assert "_cute_load_v16b_if(w.iterator" in bound.to_code(words)
    assert knob in spec._flat_fields()
    assert spec.normalized_config(fragments).config[knob]
    # Code that the binding compiled with the word packet.
    bound._compile_cache[bound._normalized_config_copy(words)] = Mock()
    assert bound.has_compiled_config(words)
    if owner == "factory":
        cache = AOTAutotuneCache[LFBOTreeSearch](bound, args)
    else:
        cache = AOTAutotuneCache(LFBOTreeSearch(bound, args))
    assert isinstance(cache, AOTAutotuneCache)
    assert not spec.unversioned_aot_bundle
    assert spec.unversioned_aot_code is (policy is None)
    assert bound.env.per_call_facts_released
    assert not bound.has_compiled_config(words)
    code = bound.to_code(words)
    assert ("_cute_load_v16b_if(w.iterator" in code) is (policy is not None)
    assert ("cutlass.Uint32.mlir_type" in code) is (policy is not None)
    # The cache's search laid its fields out before the cache took the
    # binding: the knob stays offered and the search decodes its points.  A
    # config that turns the knob on normalizes it to off, the seeds that the
    # binding made before it had the cache included.
    assert knob in spec._flat_fields()
    generation = cache.autotuner.config_gen
    assert knob in generation.unflatten(generation.default_flat()).config
    assert spec.normalized_config(fragments).config[knob] is (policy is not None)
    if policy is None:
        seeds = [
            helion.Config.from_dict(dict(seed.config))
            for seed in spec.compiler_seed_configs
        ]
        assert any(seed.config.get(knob) for seed in seeds)
        assert not any(spec.normalized_config(seed).config.get(knob) for seed in seeds)


def test_an_unversioned_aot_cache_measures_other_inputs_as_it_exports(
    tmp_path: Path,
) -> None:
    """The measure workflow of an AOT cache binds each measured input and
    times the stored configs on that binding.  A kernel whose cache comes
    from a ``Cache[Search]`` factory builds no cache for such a binding, so
    the workflow holds it to the bundle's code itself, before it compiles:
    a config is timed as the bundle exports it."""
    kernel = helion.kernel(
        _relocate(_byte_gemv, tmp_path),
        backend="cute",
        static_shapes=True,
        autotuner_fn=AOTAutotuneCache[LFBOTreeSearch],
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    args = (
        torch.empty(250, 4000, dtype=torch.int8),
        torch.empty(4000, dtype=torch.bfloat16),
    )
    other = (
        torch.empty(500, 4000, dtype=torch.int8),
        torch.empty(4000, dtype=torch.bfloat16),
    )
    words = helion.Config(
        block_sizes=[2, 1024],
        num_threads=[2, 64],
        cute_vector_widths=[1, 16],
        cute_lane_layouts=["blocked", "strided"],
    )
    cache = AOTAutotuneCache[LFBOTreeSearch](kernel.bind(args), args)
    assert isinstance(cache, AOTAutotuneCache)
    measured = kernel.bind(other)
    assert not measured.config_spec.unversioned_aot_code
    assert "_cute_load_v16b_if(w.iterator" in measured.to_code(words)
    timed: list[str] = []

    def compile_config(self: Any, config: Any, **kwargs: Any) -> Any:
        timed.append(self.to_code(config))
        raise RuntimeError("no device to time on")

    cache._measure_fn = lambda: [other]
    with (
        patch.object(cache, "_get_all_configs_for_kernel", return_value=[words]),
        patch.object(type(measured), "compile_config", compile_config),
    ):
        cache._run_measure_fn_workflow()
    assert measured.config_spec.unversioned_aot_code
    assert len(timed) == 1
    assert "_cute_load_v16b_if(w.iterator" not in timed[0]
    assert "cutlass.Uint32.mlir_type" not in timed[0]
