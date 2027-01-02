from __future__ import annotations

import contextlib
import contextvars
import dataclasses
from functools import partial
import gc
import inspect
import itertools
import math
import operator
import os
import random
import tempfile
import threading
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from typing import Hashable
from typing import cast
import unittest
from unittest.mock import Mock
from unittest.mock import patch
import weakref

import pytest
import sympy
import torch
from torch._dynamo.source import LocalSource
from torch._dynamo.source import TensorProperty
from torch._dynamo.source import TensorPropertySource
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import DimDynamic
from torch.fx.experimental.symbolic_shapes import ShapeEnv

import helion
from helion._compiler.backend import Backend
from helion._compiler.backend_registry import get_backend
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.compile_environment import RuntimeInputSpecialization
from helion._compiler.compile_environment import _symint_free_symbols
from helion._compiler.cute.memory_ops import (
    _PERSISTENT_VEC_ALIGNMENT_SPECIALIZATION_KEY,
)
from helion._compiler.cute.memory_ops import _persistent_vec_alignment_matrix_signature
from helion._compiler.cute.memory_ops import _persistent_vec_alignment_prepared_guard
from helion._compiler.cute.memory_ops import runtime_tensor_has_specialized_alignment
from helion._compiler.cute.runtime_hooks import _CuteReductionExtent
from helion._compiler.cute.runtime_hooks import _CuteReductionExtentExtractor
from helion._compiler.cute.search_surface import _finalize_cute_tcgen05_search_planning
from helion._compiler.cute.tcgen05.search_plan import (
    _plan_cute_tcgen05_search_candidate,
)
from helion._compiler.device_function import DeviceFunction
from helion._compiler.device_function import StaticShape
from helion._compiler.runtime_tensor_guards import (
    _TENSOR_DISJOINT_MATRIX_SPECIALIZATION_KEY,
)
from helion._compiler.runtime_tensor_guards import ELEMENTS_APART
from helion._compiler.runtime_tensor_guards import (
    _tensor_storage_disjoint_matrix_signature,
)
from helion._compiler.runtime_tensor_guards import (
    _tensor_storage_disjoint_prepared_guard,
)
from helion._compiler.runtime_tensor_guards import (
    _tensor_view_disjoint_matrix_signature,
)
from helion._compiler.runtime_tensor_guards import elements_lie_apart
from helion._compiler.runtime_tensor_guards import runtime_tensors_are_proven_disjoint
from helion._compiler.type_info import CallableType
from helion._compiler.type_info import TensorType
from helion._compiler.type_info import TypeInfo
from helion._compiler.variable_origin import ArgumentOrigin
from helion._compiler.variable_origin import NameOrigin
from helion._testing import DEVICE
from helion._testing import cpu_render_target
from helion._testing import onlyBackends
from helion._testing import skipIfRefEager
from helion._testing import skipUnlessBackends
from helion._testing.binding_state import with_binding_state
from helion.autotuner.base_cache import BoundKernelInMemoryCacheKey
from helion.autotuner.base_search import BaseSearch
from helion.autotuner.benchmark_provider import LocalBenchmarkProvider
from helion.autotuner.benchmark_provider import _searching_candidates
from helion.autotuner.local_cache import LocalAutotuneCache
from helion.autotuner.render_pool import RenderAhead
import helion.language as hl
from helion.language.constexpr import ConstExpr
from helion.runtime.cute.launcher import _Tcgen05GroupedWorklistCompatibilityClassifier
from helion.runtime.kernel import BoundKernel
from helion.runtime.kernel import Kernel
from helion.runtime.kernel import PreparedMetadataSpecializationExtractor
from helion.runtime.kernel import _input_tensor_aliases
from helion.runtime.kernel import _partition_prepared_extra_guards
from helion.runtime.kernel import _PreparedCall
from helion.runtime.kernel import _RuntimeInputSpecializationExtractor

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence


@dataclasses.dataclass(frozen=True)
class _PrefixClassifier:
    prefix: str

    def __call__(self, values: Sequence[object]) -> Hashable:
        return self.prefix, tuple(values)


@helion.kernel(
    backend="cute",
    static_shapes=True,
    config=helion.Config(
        block_sizes=[4, 64], num_threads=[4, 64], cute_vector_widths=[1, 1]
    ),
)
def _flagged_first_column_update(x: torch.Tensor, flags: torch.Tensor) -> torch.Tensor:
    for tile0, tile1 in hl.tile(x.shape):
        if flags[tile0.begin] > 0:
            first = x[tile0, tile1.begin]
            x[tile0, tile1] = x[tile0, tile1] + first[:, None] + 1.0
    return x


@helion.kernel(
    backend="cute",
    static_shapes=True,
    config=helion.Config(block_sizes=[32], cute_vector_widths=[1]),
)
def _add_into(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    for tile in hl.tile(x.size()):
        x[tile] = x[tile] + y[tile]
    return x


@onlyBackends(["cute"])
class TestCuteRuntimeInputSpecialization(unittest.TestCase):
    @skipIfRefEager("prepared calls guard compiled bound kernels")
    def test_prepared_call_fact_guards_reject_realigned_and_aliased_inputs(
        self,
    ) -> None:
        x = torch.randn(64, device=DEVICE)
        y = torch.randn(64, device=DEVICE)
        for _ in range(3):
            _add_into(x.clone(), y)
        prepared = _add_into._prepared_call
        assert prepared is not None
        # Both CuTe runtime-input classifiers run through fact guards, so a
        # call with fresh tensors never re-runs them.
        self.assertFalse(prepared._extra_guards)
        self.assertEqual(len(prepared._fact_guards), 2)
        self.assertTrue(
            prepared.matches(
                _add_into,
                (torch.randn(64, device=DEVICE), torch.randn(64, device=DEVICE)),
            )
        )
        # Identical metadata but a different pointer residue or an aliasing
        # pair of storages must not run the prepared specialization.
        backing = torch.randn(129, device=DEVICE)
        unaligned = backing[1:65]
        self.assertEqual(unaligned.stride(), x.stride())
        self.assertFalse(prepared.matches(_add_into, (unaligned, y)))
        shared = torch.randn(128, device=DEVICE)
        self.assertFalse(prepared.matches(_add_into, (shared[:64], shared[64:])))
        self.assertTrue(prepared.matches(_add_into, (x, y)))

        expected = unaligned + y
        torch.testing.assert_close(_add_into(unaligned, y), expected)
        lhs, rhs = shared[:64], shared[64:]
        expected = lhs + rhs
        torch.testing.assert_close(_add_into(lhs, rhs), expected)

    @skipIfRefEager("the disjointness fact keys compiled bound kernels")
    def test_post_bind_alias_change_never_reuses_the_disjointness_proof(
        self,
    ) -> None:
        # The branch is CTA-uniform only while ``flags`` and the in-place
        # ``x`` are separate storages.  A later call whose aliasing differs
        # reaches another bound kernel through the cache key, where the proof
        # fails and the branch's race is refused; the first bound kernel and
        # its proof serve only launches with the same storage overlaps.
        x = torch.randn(8, 256, device=DEVICE)
        flags = torch.ones(8, device=DEVICE)
        separate = _flagged_first_column_update.bind((x, flags))
        _flagged_first_column_update(x, flags)
        aliased_x = torch.randn(8, 256, device=DEVICE)
        aliased_flags = aliased_x.view(-1)[:8]
        aliased = _flagged_first_column_update.bind((aliased_x, aliased_flags))
        self.assertIsNot(aliased, separate)
        with self.assertRaisesRegex(helion.exc.BackendUnsupported, "inside a branch"):
            _flagged_first_column_update(aliased_x, aliased_flags)
        again = (torch.randn(8, 256, device=DEVICE), torch.ones(8, device=DEVICE))
        self.assertIs(_flagged_first_column_update.bind(again), separate)

    def test_conflicting_tcgen05_analysis_keys_still_publish_all_guards(self) -> None:
        first = sympy.Symbol("first")
        second = sympy.Symbol("second")
        env = SimpleNamespace(specialized_vars=set())
        planning_results = (
            SimpleNamespace(
                required_specialized_vars=frozenset({first}),
                guards_complete=True,
            ),
            SimpleNamespace(
                required_specialized_vars=frozenset({second}),
                guards_complete=True,
            ),
        )

        self.assertFalse(
            _finalize_cute_tcgen05_search_planning(
                cast("CompileEnvironment", env),
                cast("Any", planning_results),
                {("first",), ("second",)},
            )
        )
        self.assertEqual(env.specialized_vars, {first, second})

        third = sympy.Symbol("third")
        incomplete = SimpleNamespace(
            required_specialized_vars=frozenset({third}),
            guards_complete=False,
        )
        self.assertFalse(
            _finalize_cute_tcgen05_search_planning(
                cast("CompileEnvironment", env),
                cast("Any", (planning_results[0], incomplete)),
                {("shared",)},
            )
        )
        self.assertEqual(env.specialized_vars, {first, second, third})

    def test_dynamic_tcgen05_candidate_plans_are_idempotent_and_specialized(
        self,
    ) -> None:
        shape_env = ShapeEnv()

        def backed_size(name: str, dim: int, hint: int) -> torch.SymInt:
            source = TensorPropertySource(
                LocalSource(name, is_input=True),
                TensorProperty.SIZE,
                dim,
            )
            symbol = shape_env.create_symbol(
                hint,
                source,
                dynamic_dim=DimDynamic.DYNAMIC,
            )
            return cast(
                "torch.SymInt",
                shape_env.create_symintnode(symbol, hint=hint, source=source),
            )

        tile_m = shape_env.create_unbacked_symint()
        tile_n = shape_env.create_unbacked_symint()
        tile_k = shape_env.create_unbacked_symint()
        problem_m = backed_size("lhs", 0, 256)
        problem_n = backed_size("rhs", 1, 512)
        problem_k = backed_size("lhs", 1, 128)
        with FakeTensorMode(shape_env=shape_env):
            lhs = torch.empty((tile_m, tile_k), device=DEVICE, dtype=torch.bfloat16)
            rhs = torch.empty((tile_k, tile_n), device=DEVICE, dtype=torch.bfloat16)
        hints = {str(tile_m): 256, str(tile_n): 512, str(tile_k): 128}
        block_ids = {str(tile_m): 0, str(tile_n): 1, str(tile_k): 2}
        env = SimpleNamespace(
            backend_name="cute",
            settings=SimpleNamespace(static_shapes=False),
            shape_env=shape_env,
            specialized_vars=set(),
            specialized_strides=set(),
            rank_checked_sources=set(),
            tensor_descriptor_layout_guards={},
            runtime_input_specializations={},
            torch_mode_sensitive=False,
            specialize_expr=lambda expr: expr,
            size_hint=lambda size: hints[str(size)],
            get_block_id=lambda size: block_ids.get(str(size)),
            block_sizes=[
                SimpleNamespace(size=problem_m),
                SimpleNamespace(size=problem_n),
                SimpleNamespace(size=problem_k),
            ],
        )

        with (
            patch.object(CompileEnvironment, "current", return_value=env),
            patch(
                "helion._compiler.cute.mma_support.get_cute_mma_support",
                return_value=SimpleNamespace(tcgen05_f8=True, tcgen05_f16bf16=True),
            ),
        ):
            planning_results = []
            for m_hint, expected_plan in ((32, False), (256, True)):
                with self.subTest(m_hint=m_hint):
                    hints[str(tile_m)] = m_hint
                    env.specialized_vars.clear()
                    planning_result = _plan_cute_tcgen05_search_candidate(
                        lhs,
                        rhs,
                        has_leading_passthrough=False,
                        allow_dynamic_hints=True,
                    )
                    plan = planning_result.plan

                    self.assertEqual(plan is not None, expected_plan)
                    self.assertTrue(planning_result.guards_complete)
                    self.assertFalse(env.specialized_vars)
                    planning_results.append(planning_result)
                    if plan is not None:
                        # DeviceIR may inspect multiple compatible MMAs before
                        # deciding whether there is one shared analysis. Each
                        # candidate must see the same compile state.
                        repeated_result = _plan_cute_tcgen05_search_candidate(
                            lhs,
                            rhs,
                            has_leading_passthrough=False,
                            allow_dynamic_hints=True,
                        )
                        repeated_plan = repeated_result.plan
                        assert repeated_plan is not None
                        self.assertEqual(
                            (plan.static_m, plan.static_n, plan.static_k),
                            (None, None, None),
                        )
                        self.assertEqual(planning_result, repeated_result)
            self.assertEqual(len(planning_results), 2)
            required_specialized_vars = frozenset().union(
                *(result.required_specialized_vars for result in planning_results)
            )
            self.assertEqual(
                required_specialized_vars,
                frozenset().union(
                    _symint_free_symbols(problem_m),
                    _symint_free_symbols(problem_n),
                    _symint_free_symbols(problem_k),
                ),
            )
            env.specialized_vars.update(required_specialized_vars)
            self.assertEqual(
                env.specialized_vars,
                set().union(
                    _symint_free_symbols(problem_m),
                    _symint_free_symbols(problem_n),
                    _symint_free_symbols(problem_k),
                ),
            )
            bound = cast("BoundKernel[Any]", object.__new__(BoundKernel))
            bound._env = cast("CompileEnvironment", env)
            bound._config = None
            bound.kernel = cast(
                "Any",
                SimpleNamespace(
                    signature=inspect.signature(lambda lhs, rhs: None),
                    settings=SimpleNamespace(
                        autotune_effort="max", force_autotune=False
                    ),
                    configs=[],
                ),
            )
            extractors = bound._specialize_extra()
            real_lhs = torch.empty((256, 128))
            real_rhs = torch.empty((128, 512))
            self.assertEqual(
                sorted(
                    cast("int", extractor((real_lhs, real_rhs)))
                    for extractor in extractors
                ),
                [128, 256, 512],
            )

            env.block_sizes[1].size = None
            env.specialized_vars.clear()
            missing_result = _plan_cute_tcgen05_search_candidate(
                lhs,
                rhs,
                has_leading_passthrough=False,
                allow_dynamic_hints=True,
            )
            self.assertIsNone(missing_result.plan)
            self.assertFalse(missing_result.guards_complete)
            self.assertFalse(env.specialized_vars)

            env.block_sizes[1].size = shape_env.create_unbacked_symint()
            unbacked_result = _plan_cute_tcgen05_search_candidate(
                lhs,
                rhs,
                has_leading_passthrough=False,
                allow_dynamic_hints=True,
            )
            self.assertIsNone(unbacked_result.plan)
            self.assertFalse(unbacked_result.guards_complete)
            self.assertFalse(env.specialized_vars)

    def test_worklist_classifier_invalidates_on_storage_rebind(self) -> None:
        classifier = _Tcgen05GroupedWorklistCompatibilityClassifier(2, 448)
        worklist = torch.tensor(
            [[0, 0, 224, 224], [1, 224, 224, 224]], dtype=torch.int32
        )
        replacement = torch.tensor(
            [[0, 0, 256, 256], [1, 256, 192, 192]], dtype=torch.int32
        )
        version = worklist._version
        original_data_ptr = worklist.data_ptr()

        self.assertEqual(classifier((worklist,)), (32, 224))
        worklist.data = replacement.data

        self.assertEqual(worklist._version, version)
        self.assertNotEqual(worklist.data_ptr(), original_data_ptr)
        self.assertEqual(classifier((worklist,)), (32,))


class TestRuntimeInputSpecialization(unittest.TestCase):
    def test_tensor_alias_key_flat_and_structured_arguments(self) -> None:
        @dataclasses.dataclass
        class Inputs:
            first: torch.Tensor
            second: torch.Tensor

        x = torch.randn(4, 8)
        y = torch.nn.Parameter(torch.randn(4, 8))
        cases = (
            ((), None),
            ((x,), None),
            ((x, y, 1e-5, None), None),
            ((x, x.view_as(x)), None),
            ((x, ConstExpr(x), y), None),
            ((x, 1e-5, x, y), (0, 0, 1)),
            (([x, x],), (0, 0)),
            ((x, [y, x]), (0, 1, 0)),
            (({"b": y, "a": x}, x), (0, 1, 0)),
            (({"a": x, "b": y}, x), (0, 1, 0)),
            ((Inputs(x, y), x), (0, 1, 0)),
        )
        for index, (args, expected) in enumerate(cases):
            with self.subTest(case=index):
                self.assertEqual(_input_tensor_aliases(args), expected)

    def test_set_config_rejects_post_bind_realignment(self) -> None:
        source = LocalSource("value", is_input=True)
        specialization = RuntimeInputSpecialization(
            sources=(source,),
            classifier_identity="alignment_test",
            classifier=_persistent_vec_alignment_matrix_signature,
            reusable_tensor_properties=frozenset(("data_ptr",)),
        )
        env = cast("CompileEnvironment", object.__new__(CompileEnvironment))
        env.runtime_input_specializations = {
            _PERSISTENT_VEC_ALIGNMENT_SPECIALIZATION_KEY: specialization
        }
        env.bound_runtime_input_specialization_results = {}
        # ``set_config`` hands the compiled callable to the backend.
        env._backend = get_backend("triton")
        env._runtime_arg_values_by_name = contextvars.ContextVar(
            "test_runtime_arg_values", default=None
        )
        with_binding_state(env)
        env.tensor_input_source = lambda _tensor: source  # type: ignore[method-assign]

        backing = torch.empty(17, dtype=torch.bfloat16)
        value = backing[1:17]
        aligned = backing[:16]
        self.assertEqual(value.data_ptr() % 4, 2)
        env.snapshot_runtime_input_specialization_results({"value": value})
        value.data = aligned.data
        self.assertEqual(value.data_ptr() % 4, 0)

        bound = cast("Any", object.__new__(BoundKernel))
        bound._env = env
        bound._run, bound._config_in_place = None, (None, False)
        bound._runtime_tensor_refs_by_name = {"value": weakref.ref(value)}
        bound._normalize_config = lambda config: config
        bound.format_kernel_decorator = lambda _config, _settings: "test"
        bound.kernel = SimpleNamespace(
            settings=SimpleNamespace(
                backend="triton",
                autotune_config_filter=None,
                autotune_benchmark_fn=None,
            )
        )
        observed: list[bool] = []

        def compile_config(_config: object) -> object:
            with bound._runtime_arg_values_for_codegen():
                observed.append(
                    runtime_tensor_has_specialized_alignment(
                        env, cast("Any", object()), 4
                    )
                )
            return lambda: None

        bound.compile_config = compile_config
        BoundKernel.set_config(bound, cast("Any", object()))

        self.assertEqual(observed, [False])

    def test_bound_runtime_specialization_snapshot_is_immutable(self) -> None:
        source = LocalSource("value", is_input=True)
        content_calls = 0

        def content_classifier(values: Sequence[object]) -> int:
            nonlocal content_calls
            content_calls += 1
            return int(cast("torch.Tensor", values[0])[0])

        specialization = RuntimeInputSpecialization(
            sources=(source,),
            classifier_identity="pointer_test",
            classifier=lambda values: cast("torch.Tensor", values[0]).data_ptr(),
            reusable_tensor_properties=frozenset(("data_ptr",)),
        )
        env = cast("CompileEnvironment", object.__new__(CompileEnvironment))
        env.runtime_input_specializations = {
            "content": RuntimeInputSpecialization(
                sources=(source,),
                classifier_identity="content_test",
                classifier=content_classifier,
            ),
            "pointer": specialization,
        }
        env.bound_runtime_input_specialization_results = {}
        original = torch.empty(8)
        original_pointer = original.data_ptr()

        env.snapshot_runtime_input_specialization_results({"value": original})
        self.assertEqual(content_calls, 0)
        self.assertNotIn("content", env.bound_runtime_input_specialization_results)
        self.assertFalse(env.runtime_input_specialization_matches_bound("late", None))
        original.data = torch.empty_like(original).data
        self.assertNotEqual(original.data_ptr(), original_pointer)

        self.assertTrue(
            env.runtime_input_specialization_matches_bound("pointer", original_pointer)
        )
        self.assertFalse(
            env.runtime_input_specialization_matches_bound(
                "pointer", original.data_ptr()
            )
        )

    def test_late_rekey_retires_bound_when_runtime_snapshot_changes(self) -> None:
        source = LocalSource("value", is_input=True)
        key = _PERSISTENT_VEC_ALIGNMENT_SPECIALIZATION_KEY
        specialization = RuntimeInputSpecialization(
            sources=(source,),
            classifier_identity="alignment_test",
            classifier=_persistent_vec_alignment_matrix_signature,
            reusable_tensor_properties=frozenset(("data_ptr",)),
        )
        env = cast("CompileEnvironment", object.__new__(CompileEnvironment))
        env.requires_fresh_binding = False
        env.runtime_input_specializations = {key: specialization}
        env.bound_runtime_input_specialization_results = {}
        env._runtime_arg_values_by_name = contextvars.ContextVar(
            "test_late_rekey_runtime_args", default=None
        )
        with_binding_state(env)
        env.tensor_input_source = lambda _tensor: source  # type: ignore[method-assign]

        backing = torch.empty(17, dtype=torch.bfloat16)
        aligned = backing[:16]
        unaligned = backing[1:17]
        value = backing[:16]
        self.assertEqual(aligned.data_ptr() % 4, 0)

        extractor = _RuntimeInputSpecializationExtractor(
            (operator.itemgetter(0),),
            specialization.classifier,
            frozenset(("data_ptr",)),
            key,
        )
        facts_a = extractor((value,))
        env.bound_runtime_input_specialization_results = {key: facts_a}

        signature = ("signature",)
        bound = cast("Any", object.__new__(BoundKernel))
        bound._reset_generation = 0
        bound._base_spec_key = signature
        bound._env = env
        bound._cache_managed = True
        stale_calls = 0

        def compiled_a(_value: torch.Tensor) -> str:
            nonlocal stale_calls
            stale_calls += 1
            return "stale-a"

        # Model a config compiled and selected while the bound still had facts A.
        config_a = object()
        bound._run = compiled_a
        bound._config = config_a
        bound._compile_cache = {config_a: compiled_a}
        bound._cache_path_map = {config_a: "compiled-a.py"}
        bound._direct_prepared_call = object()
        kernel = cast("Any", object.__new__(Kernel))
        kernel._bind_lock = threading.RLock()
        kernel._specialize_extra_lock = threading.Lock()
        kernel._reset_generation = 0
        kernel._specialization_generation = 0
        kernel._specialization_aliases = {}
        kernel._dispatch_cache = {}
        kernel._prepared_call = None
        kernel._specialize_extra = {signature: [extractor]}
        kernel._compiler_seed_specialize_extra = {signature: ()}
        kernel._has_specialization_extras = True
        kernel._bound_kernels = {
            BoundKernelInMemoryCacheKey(signature, (facts_a,)): bound
        }
        bound.kernel = kernel

        self.assertTrue(
            Kernel._extend_bound_kernel_specializations(
                kernel,
                bound,
                signature,
                [lambda _args: "tail-a"],
                (value,),
            )
        )
        (matching_cache_key,) = kernel._bound_kernels
        self.assertEqual(matching_cache_key.extra_results, (facts_a, "tail-a"))
        self.assertEqual(env.bound_runtime_input_specialization_results[key], facts_a)
        self.assertIs(bound._run, compiled_a)
        self.assertEqual(bound._compile_cache, {config_a: compiled_a})

        value.data = unaligned.data
        facts_b = extractor((value,))
        self.assertNotEqual(facts_a, facts_b)
        self.assertTrue(
            Kernel._extend_bound_kernel_specializations(
                kernel,
                bound,
                signature,
                [lambda _args: "tail-b"],
                (value,),
            )
        )
        self.assertFalse(kernel._bound_kernels)
        self.assertEqual(env.bound_runtime_input_specialization_results[key], facts_a)
        self.assertNotEqual(bound._reset_generation, kernel._reset_generation)
        self.assertIsNone(bound._run)
        self.assertIsNone(bound._config)
        self.assertFalse(bound._compile_cache)
        self.assertFalse(bound._cache_path_map)
        self.assertIsNone(bound._direct_prepared_call)

        value.data = aligned.data
        with env.use_runtime_arg_values({"value": value}):
            self.assertTrue(
                runtime_tensor_has_specialized_alignment(
                    env,
                    cast("Any", object()),
                    4,
                )
            )

        # Even if stale compiled state is assigned again, the retired bound
        # redirects before it can execute that program.
        bound._run = compiled_a
        replacement_calls = 0

        def replacement(_value: torch.Tensor) -> str:
            nonlocal replacement_calls
            replacement_calls += 1
            return "replacement-b"

        kernel.bind = lambda _args: replacement
        value.data = unaligned.data
        self.assertEqual(bound(value), "replacement-b")
        self.assertEqual(replacement_calls, 1)
        self.assertEqual(stale_calls, 0)

    @skipIfRefEager("a late specialization re-keys a compiled bound kernel")
    def test_late_rekey_outside_a_call_keeps_the_bound_key(self) -> None:
        """A config that is compiled on a binding outside a call
        (``set_config``) publishes its late specialization without the
        arguments of a call.  The binding keeps the key that the cache holds
        it under, extended by the new extractor.  Its example inputs are not
        asked for what that key holds, so inputs resized in place since the
        bind (a guard fact turns, a specialized size changes) do not move
        the binding to the class of another call.  They are what code
        generation read, and an extractor that is not keyed by the bind-time
        hints is evaluated on them."""

        @helion.kernel(static_shapes=False, autotune_effort="none")
        def add_one(x: torch.Tensor) -> torch.Tensor:
            hl.specialize(x.size(1))
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] + 1
            return out

        def late(descriptor: Hashable) -> Any:
            return lambda _args: descriptor

        def reads_the_example(descriptor: Hashable) -> Any:
            return lambda args: (descriptor, tuple(args[0].shape))

        def bind(rows: int, columns: int) -> BoundKernel:
            return add_one.bind((torch.randn(rows, columns, device=DEVICE),))

        def key_of(bound: BoundKernel) -> Any:
            (key,) = (
                key for key, cached in add_one._bound_kernels.items() if cached is bound
            )
            return key

        for resized in (None, (0, 32), (0, 64), (320, 64)):
            with self.subTest(resized=resized):
                add_one.reset()
                x = torch.randn(320, 32, device=DEVICE)
                bound = add_one.bind((x,))
                # A guard that code generation relies on: the rows are not 0.
                size = cast("sympy.Symbol", bound.fake_args[0].size(0)._sympy_())
                bound.env.keyed_size_equalities.add((size, sympy.Integer(0)))
                bound._publish_guarded_input_facts()
                (fact,) = bound._guarded_input_facts()
                self.assertEqual(
                    [fact((torch.empty(n, 32, device=DEVICE),)) for n in (0, 320, 640)],
                    [True, False, False],
                )
                held = key_of(bound).extra_results
                if resized is not None:
                    x.resize_(*resized)
                for descriptor in ("tail", "tail2"):
                    bound._extend_descriptor_specializations({}, [descriptor], late)
                    # 640 rows of 32 columns are the bound's class, whatever
                    # its example holds by now.
                    self.assertIs(bind(640, 32), bound)
                    for other in ((0, 32), (0, 64), (320, 64), (640, 64)):
                        self.assertIsNot(bind(*other), bound)
                bound._extend_descriptor_specializations(
                    {}, ["read"], reads_the_example
                )
                self.assertEqual(
                    key_of(bound).extra_results,
                    (*held, "tail", "tail2", ("read", tuple(x.shape))),
                )

    @skipIfRefEager("a late specialization re-keys a compiled bound kernel")
    def test_late_rekey_in_a_call_needs_arguments_that_give_the_bound_key(
        self,
    ) -> None:
        """The compile of a call publishes its late specialization on the
        arguments of the call (``CompileEnvironment.runtime_args``).
        Arguments that do not give the key that the cache holds the binding
        under (its holder called it with inputs of another class: a guard
        fact turns, a specialized size changes) say nothing about the
        binding for the new extractor: it leaves the cache instead of
        serving the calls of that class."""

        @helion.kernel(static_shapes=False, autotune_effort="none")
        def add_one(x: torch.Tensor) -> torch.Tensor:
            hl.specialize(x.size(1))
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] + 1
            return out

        def late(descriptor: Hashable) -> Any:
            return lambda _args: descriptor

        def bind(rows: int, columns: int) -> BoundKernel:
            return add_one.bind((torch.randn(rows, columns, device=DEVICE),))

        for called_with in (None, (0, 32), (0, 64), (320, 64)):
            with self.subTest(called_with=called_with):
                add_one.reset()
                x = torch.randn(320, 32, device=DEVICE)
                bound = add_one.bind((x,))
                # A guard that code generation relies on: the rows are not 0.
                size = cast("sympy.Symbol", bound.fake_args[0].size(0)._sympy_())
                bound.env.keyed_size_equalities.add((size, sympy.Integer(0)))
                bound._publish_guarded_input_facts()
                (fact,) = bound._guarded_input_facts()
                self.assertEqual(
                    [fact((torch.empty(n, 32, device=DEVICE),)) for n in (0, 320, 640)],
                    [True, False, False],
                )
                arguments = (
                    x
                    if called_with is None
                    else torch.randn(*called_with, device=DEVICE),
                )
                with bound.env.use_runtime_args(arguments):
                    bound._extend_descriptor_specializations({}, ["tail"], late)
                # 640 rows of 32 columns are the bound's class.
                self.assertEqual(bind(640, 32) is bound, called_with is None)
                for other in ((0, 32), (0, 64), (320, 64), (640, 64)):
                    self.assertIsNot(bind(*other), bound)
                if called_with is None:
                    continue
                # The cache no longer holds the bound.  A second descriptor
                # that it comes across re-keys nothing: the binding that
                # replaced it stays cached, and the bound stays out.
                replacement = bind(*called_with)
                with bound.env.use_runtime_args(arguments):
                    bound._extend_descriptor_specializations({}, ["tail2"], late)
                self.assertIs(bind(*called_with), replacement)
                self.assertIsNot(bind(640, 32), bound)

    @skipIfRefEager("a late specialization re-keys a compiled bound kernel")
    def test_code_generated_outside_a_call_from_changed_data_leaves_the_cache(
        self,
    ) -> None:
        """Code generation reads some keys from argument data, each time it
        runs (the tails of a grouped GEMM's layout tensors).  Outside a call
        it reads the binding's example, which can have changed in place
        since the descriptor was keyed.  The code of a config that is
        compiled then is for another class of inputs than the binding's key
        names: the binding leaves the cache and no dispatch reaches it,
        whether that compile comes across a new descriptor as well or not.
        With the example as it was, the binding keeps its key."""

        @helion.kernel(autotune_effort="none")
        def add_one(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] + 1
            return out

        def reads_data(descriptor: Hashable) -> Any:
            return lambda args: (descriptor, float(args[0][0]))

        def filled(value: float) -> torch.Tensor:
            # 256 elements leave no ragged last tile, which the Pallas
            # interpreter cannot copy (a DMA slice of a traced size).
            return torch.full((256,), value, device=DEVICE)

        for changed, also_new in itertools.product((False, True), repeat=2):
            with self.subTest(changed=changed, also_new=also_new):
                add_one.reset()
                slot: dict[Hashable, set[Hashable]] = {}
                x = filled(1.0)
                bound = add_one.bind((x,))
                bound._extend_descriptor_specializations(slot, ["tail"], reads_data)
                # Calls of the binding's class, so that the dispatch caches
                # hold it.
                for _ in range(2):
                    torch.testing.assert_close(add_one(x), filled(2.0))
                    torch.testing.assert_close(bound(x), filled(2.0))
                schema = list(add_one._specialize_extra[bound._base_spec_key])
                # A backend without eager prepared calls builds none.
                prepared_before = add_one._prepared_call
                if bound.env.backend.supports_eager_prepared_call:
                    assert prepared_before is not None
                    self.assertIs(prepared_before.bound, bound)
                generation = add_one._specialization_generation
                if changed:
                    x.fill_(3.0)
                bound._extend_descriptor_specializations(
                    slot, ["tail", "tail2"] if also_new else ["tail"], reads_data
                )
                # A fast path that fetched the binding before this point
                # compares the generation before it launches: it moves when
                # the binding leaves the cache, as when the schema grows.
                self.assertEqual(
                    add_one._specialization_generation == generation,
                    not changed and not also_new,
                )
                if prepared_before is not None:
                    self.assertEqual(
                        prepared_before.matches(add_one, (filled(1.0),)),
                        not changed and not also_new,
                    )
                self.assertEqual(add_one.bind((filled(1.0),)) is bound, not changed)
                self.assertIsNot(add_one.bind((filled(3.0),)), bound)
                published = add_one._specialize_extra[bound._base_spec_key]
                if not changed:
                    (key,) = (
                        key
                        for key, cached in add_one._bound_kernels.items()
                        if cached is bound
                    )
                    self.assertEqual(
                        key.extra_results[len(schema) - 1 :],
                        (("tail", 1.0), *([("tail2", 1.0)] if also_new else [])),
                    )
                    self.assertEqual(len(published), len(schema) + also_new)
                    continue
                # Nothing routes a call to the binding any more, and it
                # published nothing with the code that its key does not name.
                self.assertEqual(published, schema)
                self.assertNotIn(bound, add_one._bound_kernels.values())
                self.assertNotIn(bound, add_one._dispatch_cache.values())
                prepared = add_one._prepared_call
                self.assertTrue(prepared is None or prepared.bound is not bound)
                self.assertIsNone(bound._direct_prepared_call)
                for value in (1.0, 3.0):
                    torch.testing.assert_close(
                        add_one(filled(value)), filled(value + 1)
                    )
                    torch.testing.assert_close(bound(filled(value)), filled(value + 1))

    @skipIfRefEager("a late specialization re-keys a compiled bound kernel")
    def test_a_search_generates_code_from_the_arguments_that_key_it(self) -> None:
        """An explicit search runs on the binding of its arguments, whose
        example can be other tensors of the same class.  Code generation
        reads some keys from argument data (the tails of a grouped GEMM's
        layout tensors), and what the search publishes late is evaluated on
        the arguments of the search.  So the search hands code generation
        the tensors of its arguments, by parameter name: the key names the
        class that the code was generated from."""

        @helion.kernel(autotune_effort="none")
        def add_one(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] + 1
            return out

        def reads_data(descriptor: Hashable) -> Any:
            return lambda args: (descriptor, float(args[0][0]))

        def filled(value: float) -> torch.Tensor:
            # 256 elements leave no ragged last tile, which the Pallas
            # interpreter cannot copy (a DMA slice of a traced size).
            return torch.full((256,), value, device=DEVICE)

        example, searched = filled(1.0), filled(3.0)
        bound = add_one.bind((example,))
        read: list[object] = []
        evaluated_on: list[object] = []

        def search(
            self: Any, bound: BoundKernel, args: Any, *, force: bool = True
        ) -> helion.Config:
            # What code generation reads (``BoundKernel.to_code``), and what
            # a late specialization of the search is evaluated on.
            with bound._runtime_arg_values_for_codegen():
                read.append(bound.env.runtime_arg_values_by_name["x"])
            evaluated_on.append(bound.env.runtime_args)
            bound._extend_descriptor_specializations({}, ["tail"], reads_data)
            return helion.Config(block_sizes=[32])

        with patch.object(type(bound.env.backend), "autotune", search):
            add_one.autotune((searched,))
        self.assertEqual(len(read), 1)
        self.assertIs(read[0], searched)
        self.assertEqual(evaluated_on, [(searched,)])
        (key,) = (
            key for key, cached in add_one._bound_kernels.items() if cached is bound
        )
        self.assertEqual(key.extra_results[-1], ("tail", 3.0))
        self.assertIs(add_one.bind((filled(3.0),)), bound)
        self.assertIsNot(add_one.bind((filled(1.0),)), bound)
        torch.testing.assert_close(add_one(searched), filled(4.0))

    @skipIfRefEager("a late specialization re-keys a compiled bound kernel")
    def test_late_rekey_keys_a_hint_sized_extent_by_the_hints(self) -> None:
        """Code generation takes some keys from the bind-time hints: a CuTe
        persistent reduction lays its threads out for the hint of its extent
        and keys the extent's power-of-2 bucket once the config is compiled.
        Compiled outside a call, the binding is keyed with the bucket of its
        hints, whatever its example holds by then (one widened in place
        gives another).  Compiled by a call, the binding is checked against
        the call: arguments that give the keys published so far and another
        bucket than the code has take the binding out of the cache instead
        of having it serve that bucket."""

        @helion.kernel(static_shapes=False, autotune_effort="none")
        def add_one(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] + 1
            return out

        def bucket(descriptor: Any) -> Any:
            return PreparedMetadataSpecializationExtractor(
                _CuteReductionExtentExtractor(descriptor, ("x",))
            )

        def bind(elements: int) -> BoundKernel:
            return add_one.bind((torch.randn(elements, device=DEVICE),))

        source = TensorPropertySource(LocalSource("x"), TensorProperty.SIZE, 0)
        for widened, in_call in itertools.product((False, True), repeat=2):
            with self.subTest(widened=widened, in_call=in_call):
                add_one.reset()
                x = torch.randn(320, device=DEVICE)
                bound = add_one.bind((x,))
                size = cast("sympy.Symbol", bound.fake_args[0].size(0)._sympy_())
                extent = _CuteReductionExtent(size, (size,), (source,))
                self.assertEqual(bucket(extent).extractor.bound_value(bound.env), 512)
                if widened:
                    x.resize_(1024)
                    self.assertEqual(bucket(extent)((x,)), 1024)
                    self.assertEqual(
                        bucket(extent).extractor.bound_value(bound.env), 512
                    )
                with (
                    bound.env.use_runtime_args((x,))
                    if in_call
                    else contextlib.nullcontext()
                ):
                    bound._extend_descriptor_specializations({}, [extent], bucket)
                # 400 elements are in the bucket of 320, and 1024 are not.
                self.assertEqual(bind(400) is bound, not (widened and in_call))
                self.assertIsNot(bind(1024), bound)

    @skipIfRefEager("a late specialization re-keys a compiled bound kernel")
    def test_first_call_in_another_hint_bucket_runs_its_own_binding(self) -> None:
        """A binding made at one size and first called at another compiles
        during that call, and the compile is what publishes the bucket of a
        reduction extent.  The call's bucket is then not the one that the
        code was laid out for: the call runs on the binding of its own key,
        not on the code that it has just compiled from the bind-time hints."""

        @helion.kernel(static_shapes=False, autotune_effort="none")
        def add_one(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] + 1
            return out

        def bucket(descriptor: Any) -> Any:
            return PreparedMetadataSpecializationExtractor(
                _CuteReductionExtentExtractor(descriptor, ("x",))
            )

        source = TensorPropertySource(LocalSource("x"), TensorProperty.SIZE, 0)
        bound = add_one.bind((torch.randn(320, device=DEVICE),))
        size = cast("sympy.Symbol", bound.fake_args[0].size(0)._sympy_())
        extent = _CuteReductionExtent(size, (size,), (source,))
        ensure_config_exists = BoundKernel.ensure_config_exists
        ran: list[int] = []

        def compile_and_publish(self: BoundKernel, args: Any) -> None:
            ensure_config_exists(self, args)
            if self is bound:
                # What the CuTe backend does once a compiled config holds a
                # bucketed reduction (``register_compiled``).
                self._extend_descriptor_specializations({}, [extent], bucket)
                run = self._run
                assert run is not None

                def counted(*call_args: Any) -> object:
                    ran.append(call_args[0].size(0))
                    return run(*call_args)

                self._run = counted  # pyrefly: ignore[bad-assignment]

        x = torch.randn(1024, device=DEVICE)
        with patch.object(BoundKernel, "ensure_config_exists", compile_and_publish):
            result = add_one(x)
        torch.testing.assert_close(result, x + 1)
        # The binding made at 320 compiled and published, and ran nothing.
        self.assertIsNotNone(bound._run)
        self.assertEqual(ran, [])
        self.assertIsNot(add_one.bind((x,)), bound)
        self.assertIsNot(add_one.bind((torch.randn(400, device=DEVICE),)), bound)

    @skipIfRefEager("a late specialization re-keys a compiled bound kernel")
    def test_first_call_that_leaves_defaults_out_publishes_with_them(self) -> None:
        """The compile of a first call publishes its late specialization on
        the arguments of the call, and the extractors of the signature read
        them by position: the defaults that the call leaves out are among
        them.  A specialized default is read at its own position, and the
        key of the shorter call (its alias) puts the defaults behind the
        arguments that the call gave."""

        @helion.kernel(static_shapes=False, autotune_effort="none")
        def scaled(x: torch.Tensor, scale: int = 2) -> torch.Tensor:
            hl.specialize(scale)
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] * scale
            return out

        @helion.kernel(static_shapes=False, autotune_effort="none")
        def shifted(
            x: torch.Tensor, w: torch.Tensor, shift: float = 0.5
        ) -> torch.Tensor:
            hl.specialize(w.size(0))
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] + w[0] + shift
            return out

        def bucket(descriptor: Any) -> Any:
            return PreparedMetadataSpecializationExtractor(
                _CuteReductionExtentExtractor(descriptor, ("x",))
            )

        source = TensorPropertySource(LocalSource("x"), TensorProperty.SIZE, 0)
        # 256 elements leave no ragged last tile, which the Pallas
        # interpreter cannot copy (a DMA slice of a traced size).
        x = torch.randn(256, device=DEVICE)
        w = torch.full((3,), 2.0, device=DEVICE)
        cases: dict[str, tuple[Kernel, tuple[object, ...], tuple[object, ...], Any]] = {
            "specialized default": (scaled, (x,), (x, 2), x * 2),
            "alias of the shorter call": (shifted, (x, w), (x, w, 0.5), x + 2.5),
        }
        for name, (kernel, short, whole, expected) in cases.items():
            with self.subTest(name):
                bound = kernel.bind(short)
                size = cast("sympy.Symbol", bound.fake_args[0].size(0)._sympy_())
                extent = _CuteReductionExtent(size, (size,), (source,))
                ensure_config_exists = BoundKernel.ensure_config_exists

                def compile_and_publish(
                    self: BoundKernel,
                    args: Any,
                    extent: Any = extent,
                    ensure_config_exists: Any = ensure_config_exists,
                ) -> None:
                    ensure_config_exists(self, args)
                    # What the CuTe backend does once a compiled config
                    # holds a bucketed reduction (``register_compiled``).
                    self._extend_descriptor_specializations({}, [extent], bucket)

                with patch.object(
                    BoundKernel, "ensure_config_exists", compile_and_publish
                ):
                    result = kernel(*short)
                torch.testing.assert_close(result, expected)
                # The call compiled its binding and left it in the cache,
                # for the call with the defaults and the one without.
                self.assertIsNotNone(bound._run)
                self.assertIs(kernel.bind(short), bound)
                self.assertIs(kernel.bind(whole), bound)

    @skipIfRefEager("a late specialization re-keys a compiled bound kernel")
    def test_first_call_whose_search_went_to_another_binding_runs_there(self) -> None:
        """While a first call waits to compile, a late specialization that
        another binding of the signature publishes takes the call's binding
        out of the cache.  The search of the call then goes to the binding
        that the cache holds for the arguments (``BoundKernel.autotune``),
        and the call's binding stays without code: the call runs on that
        other binding."""

        @helion.kernel(static_shapes=False, autotune_effort="none")
        def add_one(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] + 1
            return out

        def bucket(descriptor: Any) -> Any:
            return PreparedMetadataSpecializationExtractor(
                _CuteReductionExtentExtractor(descriptor, ("x",))
            )

        source = TensorPropertySource(LocalSource("x"), TensorProperty.SIZE, 0)
        small = torch.randn(320, device=DEVICE)
        first = add_one.bind((small,))
        size = cast("sympy.Symbol", first.fake_args[0].size(0)._sympy_())
        extent = _CuteReductionExtent(size, (size,), (source,))
        # The bucket of the extent sets the bindings of two sizes apart.
        first._extend_descriptor_specializations({}, [extent], bucket)
        x = torch.randn(1024, device=DEVICE)
        bound = add_one.bind((x,))
        self.assertIsNot(bound, first)
        ensure_config_exists = BoundKernel.ensure_config_exists

        def waited(self: BoundKernel, args: Any) -> None:
            if self is not bound:
                ensure_config_exists(self, args)
                return
            # Another binding of the signature publishes a late
            # specialization: the cache keeps that binding alone.
            first._extend_descriptor_specializations({}, [extent], bucket)
            # What ``BoundKernel.autotune`` does with the search then.
            rebound = self.kernel.bind(tuple(args))
            assert rebound is not self
            ensure_config_exists(rebound, args)

        with patch.object(BoundKernel, "ensure_config_exists", waited):
            result = add_one(x)
        torch.testing.assert_close(result, x + 1)
        self.assertIsNone(bound._run)
        replacement = add_one.bind((x,))
        self.assertIsNot(replacement, bound)
        self.assertIsNotNone(replacement._run)

    @skipIfRefEager("a late specialization re-keys a compiled bound kernel")
    def test_failed_search_goes_to_the_binding_that_the_backend_keys(self) -> None:
        """A search that ends without a config, by the baseline's
        ``InvalidConfig`` or by ``NoConfigFound``, asks the backend what the
        code of its configs showed (``Backend.after_failed_search``).  Where
        the backend keys something that sets the arguments apart from the
        binding, the search runs on the binding of the arguments and the
        first one stays without code; where it keys nothing, the error is
        raised as it was.  The backend is not asked where another search
        cannot follow the failed one: behind an unrecoverable error, which
        may have left the device in a bad state, and in a distributed
        search, whose ranks would not decide alike."""

        def make() -> Kernel:
            # Two configs: a first call has to search, whatever the effort.
            @helion.kernel(
                static_shapes=False,
                configs=[
                    helion.Config(block_sizes=[16]),
                    helion.Config(block_sizes=[32]),
                ],
            )
            def add_one(x: torch.Tensor) -> torch.Tensor:
                out = torch.empty_like(x)
                for tile in hl.tile(x.size(0)):
                    out[tile] = x[tile] + 1
                return out

            return add_one

        def bucket(descriptor: Any) -> Any:
            return PreparedMetadataSpecializationExtractor(
                _CuteReductionExtentExtractor(descriptor, ("x",))
            )

        source = TensorPropertySource(LocalSource("x"), TensorProperty.SIZE, 0)
        x = torch.randn(1024, device=DEVICE)

        def case(
            error: Exception,
            *,
            keyed: bool,
            through_call: bool,
            asked: bool = True,
            distributed: bool = False,
        ) -> None:
            add_one = make()
            first = add_one.bind((torch.randn(320, device=DEVICE),))
            self.assertIs(add_one.bind((x,)), first)
            if distributed:
                first.env.process_group_name = "ranks"
            size = cast("sympy.Symbol", first.fake_args[0].size(0)._sympy_())
            extent = _CuteReductionExtent(size, (size,), (source,))
            backend = type(first.env.backend)
            searched: list[BoundKernel] = []
            asks: list[BoundKernel] = []

            def search(
                self: Any, bound: BoundKernel, args: Any, *, force: bool = True
            ) -> helion.Config:
                searched.append(bound)
                if bound is first:
                    raise error
                return helion.Config(block_sizes=[32])

            def key_the_extent(self: Any, bound: BoundKernel, args: Any) -> None:
                asks.append(bound)
                if keyed:
                    bound._extend_descriptor_specializations({}, [extent], bucket)

            def run() -> None:
                if through_call:
                    torch.testing.assert_close(add_one(x), x + 1)
                else:
                    add_one.autotune((x,))

            with (
                patch.object(backend, "autotune", search),
                patch.object(backend, "after_failed_search", key_the_extent),
            ):
                if keyed and asked:
                    run()
                else:
                    with self.assertRaises(type(error)) as raised:
                        run()
                    self.assertIs(raised.exception, error)
            self.assertEqual(asks, [first] if asked else [])
            if not (keyed and asked):
                self.assertEqual(searched, [first])
                self.assertIs(add_one.bind((x,)), first)
                return
            replacement = add_one.bind((x,))
            self.assertIsNot(replacement, first)
            self.assertEqual(searched, [first, replacement])
            self.assertIsNone(first._run)
            self.assertIsNotNone(replacement._run)
            torch.testing.assert_close(add_one(x), x + 1)

        def no_reference() -> Exception:
            # As the baseline of a search whose reference config does not
            # run on the arguments.
            return helion.exc.InvalidConfig("no config ran")

        def unrecoverable() -> Exception:
            error = no_reference()
            error.__cause__ = RuntimeError(
                "CUDA error: an illegal memory access was encountered"
            )
            return error

        # As a search none of whose candidates ran on the arguments.
        no_candidate = helion.exc.NoConfigFound
        with self.subTest("keyed, a call"):
            case(no_reference(), keyed=True, through_call=True)
        with self.subTest("keyed, autotune"):
            case(no_candidate(), keyed=True, through_call=False)
        with self.subTest("not keyed, a call"):
            case(no_candidate(), keyed=False, through_call=True)
        with self.subTest("not keyed, autotune"):
            case(no_reference(), keyed=False, through_call=False)
        with self.subTest("unrecoverable"):
            case(unrecoverable(), keyed=True, through_call=True, asked=False)
        with self.subTest("distributed"):
            case(
                no_candidate(),
                keyed=True,
                through_call=False,
                asked=False,
                distributed=True,
            )

    @pytest.mark.cpu_only
    @skipIfRefEager("a late specialization re-keys a compiled bound kernel")
    @skipUnlessBackends(["cute"])
    def test_failed_search_keys_the_extents_that_the_arguments_outgrow(self) -> None:
        """What the CuTe backend keys after a failed search: the reduction
        extents that the configs of that search sized from the bind-time
        hints and that its arguments put in a larger power-of-2 bucket, whose
        layout guard none of them passes.  It reads the configs that the
        search compiled, whether this process generated their code or a
        render worker did, and no other: not what the binding rendered
        before, and not what an earlier search compiled.  Arguments in the
        buckets of the bind key nothing.  A tensor inside a container
        argument is read like any other."""

        def make(container: bool) -> Kernel:
            if container:

                @helion.kernel(static_shapes=False, autotune_effort="none")
                def double_of(xs: tuple[torch.Tensor]) -> torch.Tensor:
                    x = xs[0]
                    out = torch.empty_like(x)
                    for tile_m in hl.tile(x.size(0)):
                        out[tile_m, :, :] = x[tile_m, :, :] * 2
                    return out

                return double_of

            @helion.kernel(static_shapes=False, autotune_effort="none")
            def double(x: torch.Tensor) -> torch.Tensor:
                out = torch.empty_like(x)
                for tile_m in hl.tile(x.size(0)):
                    out[tile_m, :, :] = x[tile_m, :, :] * 2
                return out

            return double

        def rendered_by_a_worker(bound: BoundKernel, config: helion.Config) -> Any:
            with tempfile.TemporaryDirectory() as tmp:
                pool = RenderAhead(
                    bound,
                    [config],
                    jobs=1,
                    timeout=120,
                    facts=None,
                    result_path=lambda: os.path.join(tmp, "render.pkl"),
                    log=Mock(),
                )
                try:
                    return pool.take(0)
                finally:
                    pool.close()

        def case(from_worker: bool, container: bool) -> None:
            double = make(container)

            def of(*shape: int) -> tuple[object, ...]:
                x = torch.randn(shape)
                return ((x,),) if container else (x,)

            small, within, wider = of(48, 4, 16), of(48, 4, 8), of(48, 4, 32)
            first = double.bind(small)
            default = first.config_spec.default_config()
            halved = helion.Config(
                **{
                    **default.config,
                    "block_sizes": [
                        max(1, b // 2) for b in default.config["block_sizes"]
                    ],
                }
            )
            # The binding has rendered the layout before any search.
            self.assertIn("larger bucket", first.to_triton_code(default))
            searched: list[BoundKernel] = []
            compiles: list[Any] = []
            keyed: list[Hashable] = []

            def search(
                self: Any, bound: BoundKernel, args: Any, *, force: bool = True
            ) -> helion.Config:
                searched.append(bound)
                if bound is not first:
                    keyed.extend(
                        descriptor
                        for descriptors in (
                            double._cute_reduction_extent_descriptors.values()
                        )
                        for descriptor in descriptors
                    )
                    return default
                with _searching_candidates():
                    for compile_config in compiles:
                        compile_config()
                raise helion.exc.NoConfigFound

            def fails(arguments: tuple[object, ...]) -> None:
                with self.assertRaises(helion.exc.NoConfigFound):
                    double.autotune(arguments)
                self.assertIs(double.bind(arguments), first)
                self.assertFalse(double._cute_reduction_extent_descriptors)

            def load_a_worker_render() -> None:
                rendered = rendered_by_a_worker(first, halved)
                self.assertEqual(rendered.status, "ok", rendered.error)
                self.assertNotIn(
                    first._normalized_config_copy(halved),
                    first._cute_reduction_extents,
                )
                first.prime_rendered_code(halved, rendered.code, rendered.record)
                first.compile_config(halved, allow_print=False)

            def compile_here() -> None:
                first.compile_config(default, allow_print=False)

            with patch.object(Backend, "autotune", search):
                # A search that compiled no config keys nothing, whatever the
                # binding rendered before it.
                fails(wider)
                # Nor does one whose arguments stay in the buckets of its
                # configs' layouts.
                compiles.append(compile_here)
                fails(within)
                # Nor does the next search for what that one compiled.
                compiles.clear()
                fails(wider)
                compiles.append(load_a_worker_render if from_worker else compile_here)
                double.autotune(wider)
            replacement = double.bind(wider)
            self.assertIsNot(replacement, first)
            self.assertEqual(searched, [first] * 4 + [replacement])
            self.assertIsNone(first._run)
            self.assertIsNotNone(replacement._run)
            # Of the two extents of the layout, only the one that the
            # arguments outgrew was keyed for the search of the replacement.
            (descriptor,) = keyed
            self.assertEqual(
                [size.idx for size in cast("_CuteReductionExtent", descriptor).sizes],
                [2],
            )
            if from_worker:
                # What the worker sent is what this process records for the
                # config when it generates the code itself.
                config = first._normalized_config_copy(halved)
                sent = first._cute_reduction_extents[config]
                first.to_triton_code(halved)
                self.assertEqual(first._cute_reduction_extents[config], sent)

        for from_worker, container in ((False, False), (True, False), (False, True)):
            with (
                self.subTest(from_worker=from_worker, container=container),
                cpu_render_target(),
            ):
                case(from_worker, container)

    @pytest.mark.cpu_only
    @skipIfRefEager("a late specialization re-keys a compiled bound kernel")
    @skipUnlessBackends(["cute"])
    def test_config_compiled_outside_a_call_keys_the_bucket_of_the_hints(self) -> None:
        """``set_config`` on a binding compiles a config with no call and no
        search behind it.  The CuTe backend keys the bucket of each
        hint-sized reduction extent of that config, and nothing holds the
        arguments that the binding was made for: it keeps weak references to
        its tensor arguments alone.  The binding is keyed from the key that
        the cache holds it under and the buckets of its hints, with no
        argument read.  It stays the binding of its class where its tensor
        comes in a container, where a specialized number stands beside the
        tensor, where its example is gone and where the example was resized
        in place since the bind."""

        @helion.kernel(static_shapes=False, autotune_effort="none")
        def double(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_m in hl.tile(x.size(0)):
                out[tile_m, :, :] = x[tile_m, :, :] * 2
            return out

        @helion.kernel(static_shapes=False, autotune_effort="none")
        def double_of(xs: tuple[torch.Tensor]) -> torch.Tensor:
            x = xs[0]
            out = torch.empty_like(x)
            for tile_m in hl.tile(x.size(0)):
                out[tile_m, :, :] = x[tile_m, :, :] * 2
            return out

        @helion.kernel(static_shapes=False, autotune_effort="none")
        def scaled(x: torch.Tensor, scale: int = 2) -> torch.Tensor:
            hl.specialize(scale)
            out = torch.empty_like(x)
            for tile_m in hl.tile(x.size(0)):
                out[tile_m, :, :] = x[tile_m, :, :] * scale
            return out

        cases: dict[str, tuple[Kernel, Any]] = {
            "container": (double_of, lambda x: ((x,),)),
            "specialized number": (scaled, lambda x: (x, 2)),
            "example gone": (double, lambda x: (x,)),
            "example resized": (double, lambda x: (x,)),
        }
        for name, (kernel, args_of) in cases.items():
            with self.subTest(name), cpu_render_target():
                kernel.reset()
                x = torch.randn(48, 4, 16)
                bound = kernel.bind(args_of(x))
                if name == "example gone":
                    del x
                    gc.collect()
                    self.assertFalse(
                        [
                            ref
                            for ref in bound._runtime_tensor_refs_by_name.values()
                            if ref()
                        ]
                    )
                elif name == "example resized":
                    x.resize_(48, 4, 32)
                bound.set_config(bound.config_spec.default_config())
                self.assertTrue(kernel._cute_reduction_extent_descriptors)
                # The class of the bind, and not the next bucket.
                self.assertIs(kernel.bind(args_of(torch.randn(48, 4, 16))), bound)
                self.assertIsNot(kernel.bind(args_of(torch.randn(48, 4, 32))), bound)
                if name == "specialized number":
                    self.assertIs(kernel.bind((torch.randn(48, 4, 16),)), bound)
                    self.assertIsNot(kernel.bind((torch.randn(48, 4, 16), 3)), bound)

    @pytest.mark.slow
    @skipIfRefEager("a late specialization re-keys a compiled bound kernel")
    @skipUnlessBackends(["cute"])
    def test_first_call_search_in_a_larger_hint_bucket_runs_its_own_binding(
        self,
    ) -> None:
        """A binding made at one size takes the search of a first call in a
        larger power-of-2 bucket: the configs that a search compiles key no
        bucket.  Every config of the binding raises its layout guard on the
        arguments, and the search of the call runs on a binding made for
        them instead of ending without a config: where the reference config
        of the search fails, where an eager baseline stands in for it and
        every candidate fails, and where render workers generated the
        candidates' code."""

        def make(**settings: Any) -> Kernel:
            @helion.kernel(static_shapes=False, **settings)
            def double(x: torch.Tensor) -> torch.Tensor:
                out = torch.empty_like(x)
                for tile_m in hl.tile(x.size(0)):
                    out[tile_m, :, :] = x[tile_m, :, :] * 2
                return out

            return double

        small = torch.randn(48, 4, 16, device=DEVICE)
        wider = torch.randn(48, 4, 32, device=DEVICE)
        probe = make(autotune_effort="none").bind((small,))
        default = probe.config_spec.default_config()
        halved = helion.Config(
            **{
                **default.config,
                "block_sizes": [max(1, b // 2) for b in default.config["block_sizes"]],
            }
        )
        for config in (default, halved):
            self.assertIn("larger bucket", probe.to_triton_code(config))

        def eager(x: torch.Tensor) -> torch.Tensor:
            return x * 2

        cases: dict[str, dict[str, Any]] = {
            "reference config": {"configs": [default, halved]},
            "every candidate": {
                "configs": [default, halved],
                "autotune_baseline_fn": eager,
            },
            "render workers": {
                "autotune_effort": "quick",
                "autotune_budget_seconds": 10,
                "autotune_baseline_fn": eager,
                # Whatever HELION_AUTOTUNE_PRECOMPILE says: the case is the
                # candidates that forked workers render.
                "autotune_precompile": "fork",
            },
        }
        for name, settings in cases.items():
            with self.subTest(name):
                double = make(**settings)
                first = double.bind((small,))
                self.assertIs(double.bind((wider,)), first)
                torch.testing.assert_close(double(wider), wider * 2, rtol=0, atol=0)
                self.assertIsNone(first._run)
                replacement = double.bind((wider,))
                self.assertIsNot(replacement, first)
                self.assertIsNotNone(replacement._run)
                if name == "render workers":
                    # The candidates of the first search were loaded from
                    # the workers' source, with the workers' records.
                    self.assertTrue(first._render_only_configs)

    @skipIfRefEager("a late specialization re-keys a compiled bound kernel")
    @skipUnlessBackends(["cute"])
    def test_a_kernel_that_a_baseline_function_calls_keys_its_bucket(self) -> None:
        """Its first call can come from the ``autotune_baseline_fn`` of a search of
        another kernel.  The config that it gets there stays, as that of any call.  It
        was installed as a candidate of the search around it, which keys nothing, and
        raised its layout guard at the next call with wider rows."""

        @helion.kernel(static_shapes=False, autotune_effort="none")
        def double(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_m in hl.tile(x.size(0)):
                out[tile_m, :, :] = x[tile_m, :, :] * 2
            return out

        def baseline(x: torch.Tensor) -> torch.Tensor:
            return double(x) + 1

        @helion.kernel(static_shapes=True, autotune_baseline_fn=baseline)
        def double_plus_one(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_m in hl.tile(x.size(0)):
                out[tile_m, :, :] = x[tile_m, :, :] * 2 + 1
            return out

        small = torch.randn(48, 4, 16, device=DEVICE)
        wider = torch.randn(48, 4, 32, device=DEVICE)
        first = double.bind((small,))
        self.assertIs(double.bind((wider,)), first)
        provider = object.__new__(LocalBenchmarkProvider)
        provider.kernel = double_plus_one.bind((small,))
        provider.settings, provider.args = provider.kernel.settings, (small,)
        with _searching_candidates():
            output, *_ = provider._custom_baseline()
        torch.testing.assert_close(output, small * 2 + 1, rtol=0, atol=0)
        self.assertIsNotNone(first._run)
        torch.testing.assert_close(double(wider), wider * 2, rtol=0, atol=0)
        self.assertIsNot(double.bind((wider,)), first)

    @pytest.mark.cpu_only
    def test_disjoint_fact_rejects_post_bind_alias_change(self) -> None:
        state_source = LocalSource("state", is_input=True)
        other_source = LocalSource("other", is_input=True)
        sources = (state_source, other_source)
        specialization = RuntimeInputSpecialization(
            sources=sources,
            classifier_identity=(
                "storage_span_disjoint_matrix_v1",
                tuple(map(repr, sources)),
            ),
            classifier=_tensor_storage_disjoint_matrix_signature,
            reusable_tensor_properties=frozenset(("storage_span",)),
        )
        backing = torch.empty(64)
        bound_values = (backing[:32], backing[16:48])
        current_values = (torch.empty(32), torch.empty(32))
        bound_result = specialization.classifier(bound_values)
        fake_state = torch.empty(32)
        fake_other = torch.empty(32)
        env = SimpleNamespace(
            backend=SimpleNamespace(tells_views_apart=False),
            input_sources={},
            bound_runtime_input_specialization_results={
                _TENSOR_DISJOINT_MATRIX_SPECIALIZATION_KEY: bound_result
            },
            runtime_arg_values_by_name={
                "state": current_values[0],
                "other": current_values[1],
            },
            runtime_input_specializations={
                _TENSOR_DISJOINT_MATRIX_SPECIALIZATION_KEY: specialization
            },
            tensor_input_source=lambda tensor: (
                state_source if tensor is fake_state else other_source
            ),
            tensor_storage_provenance=lambda tensor: (
                (tensor.untyped_storage(), False),
            ),
        )
        host = SimpleNamespace(
            params=SimpleNamespace(arguments={"state": fake_state, "other": fake_other})
        )

        with (
            patch(
                "helion._compiler.runtime_tensor_guards._tensor_alias_sources",
                return_value=sources,
            ),
            patch(
                "helion._compiler.host_function.HostFunction.current", return_value=host
            ),
        ):
            self.assertFalse(
                runtime_tensors_are_proven_disjoint(
                    cast("Any", env), cast("Any", fake_state), cast("Any", fake_other)
                )
            )
            current_result = specialization.classifier(current_values)
            env.bound_runtime_input_specialization_results[
                _TENSOR_DISJOINT_MATRIX_SPECIALIZATION_KEY
            ] = current_result
            self.assertTrue(
                runtime_tensors_are_proven_disjoint(
                    cast("Any", env), cast("Any", fake_state), cast("Any", fake_other)
                )
            )
            env.runtime_arg_values_by_name["other"] = current_values[0]
            self.assertFalse(
                runtime_tensors_are_proven_disjoint(
                    cast("Any", env), cast("Any", fake_state), cast("Any", fake_other)
                )
            )

    def test_state_ring_alias_specialization_distinguishes_storage_views(self) -> None:
        state_source = LocalSource("state", is_input=True)
        other_source = LocalSource("other", is_input=True)
        specialization = RuntimeInputSpecialization(
            sources=(state_source, other_source),
            classifier_identity="state_ring_alias_test",
            classifier=_tensor_storage_disjoint_matrix_signature,
            reusable_tensor_properties=frozenset(("storage_span",)),
        )
        env = SimpleNamespace(
            specialized_vars=set(),
            specialized_strides=set(),
            rank_checked_sources=set(),
            tensor_descriptor_layout_guards={},
            runtime_input_specializations={"state_ring_alias": specialization},
            torch_mode_sensitive=False,
        )
        kernel = SimpleNamespace(signature=inspect.signature(lambda state, other: None))
        bound = SimpleNamespace(
            _env=env,
            env=env,
            kernel=kernel,
            _fixed_config_for_td_layout_guards=lambda: None,
        )
        extractor = BoundKernel._specialize_extra(cast("BoundKernel[object]", bound))[0]

        state = torch.empty((4, 8))
        other = torch.empty((4, 8))
        backing = torch.empty(64)
        state_view = backing[:32].view(4, 8)
        other_view = backing[16:48].view(4, 8)

        self.assertEqual(state.shape, state_view.shape)
        self.assertEqual(state.stride(), state_view.stride())
        self.assertEqual(extractor((state, other)), (True,))
        self.assertEqual(extractor((state_view, other_view)), (False,))

    @pytest.mark.cpu_only
    def test_direct_stale_bound_rebinds_after_kernel_reset(self) -> None:
        calls = 0

        def replacement(value: object) -> object:
            nonlocal calls
            calls += 1
            return value

        kernel = SimpleNamespace(
            _reset_generation=2,
            bind=lambda _args: replacement,
        )
        bound = cast("Any", object.__new__(BoundKernel))
        bound._env = SimpleNamespace(requires_fresh_binding=False)
        bound.kernel = kernel
        bound._cache_managed = True
        bound._reset_generation = 1
        bound._direct_prepared_call = None

        value = object()
        self.assertIs(bound(value), value)
        self.assertEqual(calls, 1)

    @pytest.mark.cpu_only
    def test_direct_bound_call_uses_prepared_fast_path(self) -> None:
        tensor = torch.empty(8)
        kernel = SimpleNamespace(
            _annotations=[torch.Tensor],
            _compute_is_distributed=lambda _args, **_kwargs: False,
            _reset_generation=0,
            _specialization_generation=0,
        )
        bound = cast("Any", object.__new__(BoundKernel))
        bound._env = SimpleNamespace(requires_fresh_binding=False)
        bound.kernel = kernel
        bound._cache_managed = True
        bound._reset_generation = 0
        bound._run = lambda value: value
        bound._direct_prepared_call = _PreparedCall(
            cast("Any", bound),
            (tensor,),
            dist_initialized=torch.distributed.is_initialized(),
            extra_guards=(),
            is_distributed=False,
        )

        self.assertIs(bound(tensor), tensor)

    def test_prepared_call_checks_factory_guard_instead_of_classifier(self) -> None:
        tensor = torch.empty(8)
        calls = 0

        def classifier(values: Sequence[object]) -> Hashable:
            nonlocal calls
            calls += 1
            return cast("torch.Tensor", values[0]).data_ptr() % 16

        def factory(
            source_extractors: Sequence[Callable[[Sequence[object]], Hashable]],
            expected: Hashable,
        ) -> Callable[[Sequence[object]], bool]:
            (extract,) = source_extractors
            return lambda args: (
                cast("torch.Tensor", extract(args)).data_ptr() % 16 == expected
            )

        extractor = _RuntimeInputSpecializationExtractor(
            (lambda args: cast("Hashable", args[0]),),
            classifier,
            frozenset(("data_ptr",)),
            prepared_guard_factory=factory,
        )
        expected = extractor((tensor,))
        self.assertEqual(expected, 0)
        kernel = SimpleNamespace(
            _annotations=[torch.Tensor],
            _compute_is_distributed=lambda _args, **_kwargs: False,
            _reset_generation=0,
            _specialization_generation=0,
        )
        bound = SimpleNamespace(kernel=kernel)
        prepared = _PreparedCall(
            cast("Any", bound),
            (tensor,),
            dist_initialized=torch.distributed.is_initialized(),
            extra_guards=((extractor, expected),),
            is_distributed=False,
        )
        self.assertFalse(prepared._extra_guards)
        self.assertEqual(len(prepared._fact_guards), 1)

        # Fresh tensors with the same fact match without the classifier.
        calls = 0
        self.assertTrue(prepared.matches(cast("Any", kernel), (tensor,)))
        self.assertTrue(prepared.matches(cast("Any", kernel), (torch.empty(8),)))
        self.assertEqual(calls, 0)

        # Same metadata, different residue: the guard rejects the call.
        unaligned = torch.empty(9)[1:]
        self.assertEqual(unaligned.shape, tensor.shape)
        self.assertEqual(unaligned.data_ptr() % 16, 4)
        self.assertFalse(prepared.matches(cast("Any", kernel), (unaligned,)))
        self.assertEqual(calls, 0)

        kernel._specialization_generation += 1
        self.assertFalse(prepared.matches(cast("Any", kernel), (tensor,)))

    def test_prepared_partition_keeps_classifiers_whose_guard_is_unusable(
        self,
    ) -> None:
        tensor = torch.empty(8)
        source = (lambda args: cast("Hashable", args[0]),)

        def classifier(values: Sequence[object]) -> Hashable:
            return cast("torch.Tensor", values[0]).data_ptr()

        def failing_factory(
            source_extractors: Sequence[Callable[[Sequence[object]], Hashable]],
            expected: Hashable,
        ) -> Callable[[Sequence[object]], bool]:
            raise ValueError("no guard")

        accepting = _RuntimeInputSpecializationExtractor(
            source,
            classifier,
            frozenset(("data_ptr",)),
            prepared_guard_factory=lambda extractors, expected: lambda args: True,
        )
        rejecting = _RuntimeInputSpecializationExtractor(
            source,
            classifier,
            frozenset(("data_ptr",)),
            prepared_guard_factory=lambda extractors, expected: lambda args: False,
        )
        failing = _RuntimeInputSpecializationExtractor(
            source,
            classifier,
            frozenset(("data_ptr",)),
            prepared_guard_factory=failing_factory,
        )
        expected = classifier((tensor,))
        always_check, fact_guards = _partition_prepared_extra_guards(
            (tensor,),
            ((accepting, expected), (rejecting, expected), (failing, expected)),
        )
        # A guard that rejects its own arguments, or cannot be built, leaves
        # the classifier on the always-check path rather than mis-dispatching.
        self.assertEqual(always_check, ((rejecting, expected), (failing, expected)))
        self.assertEqual(len(fact_guards), 1)
        self.assertTrue(fact_guards[0]((tensor,)))

    def test_vec_alignment_prepared_guard_matches_classifier(self) -> None:
        backing = torch.empty(64, dtype=torch.bfloat16)
        aligned = backing[:16]
        sources = (
            lambda args: cast("Hashable", args[0]),
            lambda args: cast("Hashable", args[1]),
        )
        expected = _persistent_vec_alignment_matrix_signature((aligned, 3))
        guard = _persistent_vec_alignment_prepared_guard(sources, expected)
        self.assertTrue(guard((aligned, 3)))
        # The classifier keys 32-byte residues: a 32-byte shift is the same
        # class, a 16-byte shift is not.
        self.assertTrue(guard((backing[16:32], 3)))
        self.assertFalse(guard((backing[8:24], 3)))
        self.assertTrue(guard((torch.empty(16, dtype=torch.bfloat16), 3)))
        self.assertFalse(guard((backing[1:17], 3)))
        # Same shape/stride/dtype (pinned by the prepared argument guard):
        # the predicate agrees with the classifier on every residue.
        for offset in range(17):
            candidate = backing[offset : offset + 16]
            self.assertEqual(
                guard((candidate, 3)),
                _persistent_vec_alignment_matrix_signature((candidate, 3)) == expected,
                offset,
            )

    def test_vec_alignment_prepared_guard_distinguishes_storage_prefix(self) -> None:
        backing = torch.empty(64, dtype=torch.bfloat16)
        view = backing[1:17]
        storage = backing.untyped_storage()[backing.element_size() :]
        other = backing.new_empty(0).set_(storage, 0, view.shape, view.stride())
        self.assertEqual(view.data_ptr(), other.data_ptr())
        for original, changed in ((view, other), (other, view)):
            expected = _persistent_vec_alignment_matrix_signature((original,))
            guard = _persistent_vec_alignment_prepared_guard(
                (lambda args: cast("Hashable", args[0]),), expected
            )
            self.assertTrue(guard((original,)))
            self.assertFalse(guard((changed,)))
            self.assertFalse(guard((backing[:16],)))

    def test_storage_disjoint_prepared_guard_matches_classifier(self) -> None:
        sources = tuple(
            (lambda args, _index=index: cast("Hashable", args[_index]))
            for index in range(3)
        )
        backing = torch.empty(64)
        other = torch.empty(64)
        disjoint = (torch.empty(16), torch.empty(16), torch.empty(16))
        overlapping = (backing[:16], backing[16:32], torch.empty(16))
        candidates = (
            disjoint,
            overlapping,
            (other[:16], other[16:32], torch.empty(16)),
            (backing[:16], torch.empty(16), backing[32:48]),
            (backing[:16], other[:16], torch.empty(16)),
            (backing[:16], backing[16:32], backing[32:48]),
            (backing[:16], backing[8:24], torch.empty(16)),
        )
        for views, classify in (
            (False, _tensor_storage_disjoint_matrix_signature),
            (True, _tensor_view_disjoint_matrix_signature),
        ):
            for prepared_args in (disjoint, overlapping, candidates[-1]):
                expected = classify(prepared_args)
                guard = _tensor_storage_disjoint_prepared_guard(
                    sources, expected, views=views
                )
                self.assertTrue(guard(prepared_args))
                for candidate in candidates:
                    self.assertEqual(guard(candidate), classify(candidate) == expected)
        expected = _tensor_storage_disjoint_matrix_signature(disjoint)
        self.assertEqual(expected, (True, True, True))
        guard = _tensor_storage_disjoint_prepared_guard(sources, expected)
        self.assertFalse(guard(overlapping))
        self.assertTrue(guard((torch.empty(16), torch.empty(16), torch.empty(16))))

    @pytest.mark.cpu_only
    def test_views_of_one_storage_that_share_no_element(self) -> None:
        out = torch.empty(4, 64)
        ring = torch.empty(128)
        for left, right, apart in (
            # The parts of a cat: along the outer dim, and interleaved.
            (out[:2], out[2:], True),
            (out[:, :32], out[:, 32:], True),
            (out[:, 32:], out[:, :32], True),
            (out.t()[:32], out.t()[32:], True),
            (out[:, :32], out[:, 31:], False),
            (ring[::2], ring[1::2], True),
            (ring[::2], ring[::2], False),
            (ring[::2], ring[::3], False),
            # Lattices of other strides are not compared.
            (out[:, :32], out.t()[32:], False),
            (ring[:4].expand(3, 4), ring[2:6].expand(3, 4), False),
        ):
            with self.subTest(left=left.shape, right=right.shape):
                self.assertEqual(elements_lie_apart(left, right), apart)
        # Two views each, with the strides of one permuted buffer: a proof
        # never misses an element the two have in common.
        rng = random.Random(0)
        proven = 0
        for _ in range(2000):
            shape = [rng.randrange(1, 6) for _ in range(rng.randrange(1, 4))]
            base = torch.arange(math.prod(shape)).view(shape)
            base = base.permute(*rng.sample(range(base.ndim), base.ndim))
            views = []
            for _ in range(2):
                view = base
                for dim, size in enumerate(base.shape):
                    start = rng.randrange(size)
                    length = rng.randrange(1, size - start + 1)
                    view = view.narrow(dim, start, length)
                views.append(view)
            common = set(views[0].flatten().tolist()) & set(views[1].flatten().tolist())
            apart = elements_lie_apart(*views)
            self.assertFalse(apart and common)
            # It may miss a pair that shares none, where one view starts
            # earlier along one dim and later along another.
            proven += apart
        self.assertGreater(proven, 500)

    @pytest.mark.cpu_only
    @skipUnlessBackends(["cute"])
    def test_a_config_tuned_for_views_that_lie_apart_stays_theirs(self) -> None:
        """The code for two views that share no element moves loads and stores
        past each other.  A config tuned for it can be refused for two that
        overlap, so neither the kernel nor its saved config serves both."""

        @helion.kernel(static_shapes=True, autotune_effort="none")
        def scales(x: torch.Tensor, low: torch.Tensor, high: torch.Tensor) -> None:
            for row, column in hl.tile(x.shape):
                low[row, column] = x[row, column]
                high[row, column] = x[row, column] * 2

        out = torch.empty(4, 64)
        x = torch.empty(4, 32)
        apart = (x, out[:, :32], out[:, 32:])
        overlap = (x, out[:, :32], out[:, 16:48])

        def cache_of(args: tuple[torch.Tensor, ...]) -> LocalAutotuneCache:
            # No device to ask for its name.
            module = "helion.autotuner.local_cache"
            with (
                cpu_render_target(),
                patch(f"{module}.extract_device", return_value=torch.device("cuda:0")),
                patch(f"{module}.get_device_name", return_value="cpu-test-target"),
            ):
                bound = scales.bind(args)
                with patch("torch.cuda.is_available", return_value=True):
                    return LocalAutotuneCache(BaseSearch(bound, args))

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(os.environ, {"HELION_CACHE_DIR": directory}),
        ):
            tuned = cache_of(apart)
            tuned.put(helion.Config(block_sizes=[1, 32]))
            self.assertIn(ELEMENTS_APART, repr(tuned.key.extra_results))
            self.assertIsNotNone(cache_of(apart).get())
            self.assertIsNone(cache_of(overlap).get())

    def test_prepared_guards_agree_with_classifiers_on_random_storages(self) -> None:
        rng = random.Random(0)
        dtypes = (torch.float32, torch.float16, torch.int8, torch.float64)

        def make_set(
            spec: Sequence[tuple[torch.dtype, int]],
        ) -> tuple[torch.Tensor, ...]:
            # Views into shared pools (zero-size, tiny and large), private
            # allocations with offsets, and empty tensors.
            pools = [
                torch.empty(rng.choice((0, 1, 7, 64, 129)), dtype=torch.uint8)
                for _ in range(3)
            ]
            tensors: list[torch.Tensor] = []
            for dtype, numel in spec:
                element_size = torch.empty((), dtype=dtype).element_size()
                nbytes = numel * element_size
                pool = rng.choice(pools)
                if rng.random() < 0.4 and nbytes and pool.numel() >= nbytes + 16:
                    start = rng.randrange(
                        0, (pool.numel() - nbytes) // element_size + 1
                    )
                    start *= element_size
                    tensors.append(pool[start : start + nbytes].view(dtype))
                    continue
                base = torch.empty(numel + rng.randrange(0, 4), dtype=dtype)
                offset = rng.randrange(0, base.numel() - numel + 1)
                tensors.append(base[offset : offset + numel])
            return tuple(tensors)

        comparisons = 0
        rejections = [0, 0, 0]
        for _ in range(300):
            spec = [
                (rng.choice(dtypes), rng.choice((0, 1, 3, 8)))
                for _ in range(rng.randrange(2, 5))
            ]
            prepared = make_set(spec)
            sources = tuple(
                (lambda args, _index=index: cast("Hashable", args[_index]))
                for index in range(len(spec))
            )
            guards = []
            for classifier, factory in (
                (
                    _persistent_vec_alignment_matrix_signature,
                    _persistent_vec_alignment_prepared_guard,
                ),
                (
                    _tensor_storage_disjoint_matrix_signature,
                    _tensor_storage_disjoint_prepared_guard,
                ),
                (
                    _tensor_view_disjoint_matrix_signature,
                    partial(_tensor_storage_disjoint_prepared_guard, views=True),
                ),
            ):
                expected = classifier(prepared)
                guard = factory(sources, expected)
                self.assertTrue(guard(prepared))
                guards.append((guard, classifier, expected))
            for _ in range(10):
                # Same dtype/shape/stride as the prepared set, which is what
                # the prepared argument guard pins before these run.
                candidate = make_set(spec)
                comparisons += 1
                for which, (guard, classifier, expected) in enumerate(guards):
                    agrees = classifier(candidate) == expected
                    self.assertEqual(guard(candidate), agrees)
                    rejections[which] += not agrees
        self.assertEqual(comparisons, 3000)
        # Every guard saw rejecting candidates, so the agreement is not vacuous.
        self.assertTrue(all(count > 100 for count in rejections), rejections)

    def test_prepared_guard_keeps_content_classifiers_and_skips_metadata(self) -> None:
        tensor = torch.arange(4)
        content_calls = 0

        def content_classifier(values: Sequence[object]) -> int:
            nonlocal content_calls
            content_calls += 1
            return int(cast("torch.Tensor", values[0])[0])

        def content_extractor(args: Sequence[object]) -> int:
            return content_classifier((args[0],))

        metadata_extractor = PreparedMetadataSpecializationExtractor(
            lambda args: cast("torch.Tensor", args[0]).size(0)
        )
        unknown_property_extractor = _RuntimeInputSpecializationExtractor(
            (lambda args: cast("Hashable", args[0]),),
            lambda values: cast("torch.Tensor", values[0]).data_ptr(),
            frozenset(("unknown",)),
        )
        always_check, fact_guards = _partition_prepared_extra_guards(
            (tensor,),
            (
                (content_extractor, content_extractor((tensor,))),
                (metadata_extractor, metadata_extractor((tensor,))),
                (
                    unknown_property_extractor,
                    unknown_property_extractor((tensor,)),
                ),
            ),
        )
        self.assertFalse(fact_guards)
        self.assertEqual(
            always_check,
            (
                (content_extractor, 0),
                (unknown_property_extractor, tensor.data_ptr()),
            ),
        )

        tensor[0] = 3
        self.assertEqual(always_check[0][0]((tensor,)), 3)
        self.assertEqual(content_calls, 2)

    def test_tensor_alias_key_is_dynamo_safe_for_temporary_views(self) -> None:
        def fn(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            assert _input_tensor_aliases((x.T, y.T)) is None
            return x + y

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4, 8)
        y = torch.randn(4, 8)
        self.assertEqual(_input_tensor_aliases((x, x, y)), (0, 0, 1))
        torch.testing.assert_close(compiled(x, y), x + y)

    def test_extractors_have_deterministic_key_order(self) -> None:
        first = LocalSource("first", is_input=True)
        second = LocalSource("second", is_input=True)
        entries = (
            (
                "z",
                RuntimeInputSpecialization(
                    sources=(second,),
                    classifier_identity="z",
                    classifier=_PrefixClassifier("z"),
                ),
            ),
            (
                "a",
                RuntimeInputSpecialization(
                    sources=(first,),
                    classifier_identity="a",
                    classifier=_PrefixClassifier("a"),
                ),
            ),
        )

        def results(
            ordered_entries: Sequence[tuple[str, RuntimeInputSpecialization]],
        ) -> tuple[Hashable, ...]:
            env = SimpleNamespace(
                specialized_vars=set(),
                specialized_strides=set(),
                rank_checked_sources=set(),
                tensor_descriptor_layout_guards={},
                runtime_input_specializations=dict(ordered_entries),
                torch_mode_sensitive=False,
            )
            kernel = SimpleNamespace(
                signature=inspect.signature(lambda first, second: None)
            )
            bound = SimpleNamespace(
                _env=env,
                env=env,
                kernel=kernel,
                _fixed_config_for_td_layout_guards=lambda: None,
            )
            extractors = BoundKernel._specialize_extra(
                cast("BoundKernel[object]", bound)
            )
            return tuple(extractor((11, 22)) for extractor in extractors)

        expected = (("a", (11,)), ("z", (22,)))
        self.assertEqual(results(entries), expected)
        self.assertEqual(results(tuple(reversed(entries))), expected)

    @pytest.mark.cpu_only
    def test_a_binding_shares_a_schema_whose_optional_specialization_it_omits(
        self,
    ) -> None:
        # Bindings of one signature can register different tensor-property
        # specializations.  One that omits a published specialization shares
        # the schema where that one is optional: its key holds the published
        # result, its snapshot of the reusable results does not, and its own
        # specialization extends the schema.  A required one keeps such a
        # binding off the schema.
        source = LocalSource("value", is_input=True)

        def specialization(name: str, optional: bool) -> RuntimeInputSpecialization:
            return RuntimeInputSpecialization(
                sources=(source,),
                classifier_identity=name,
                classifier=_PrefixClassifier(name),
                reusable_tensor_properties=frozenset(("data_ptr",)),
                optional_in_schema=optional,
            )

        def extractor(
            name: str, specialization: RuntimeInputSpecialization
        ) -> _RuntimeInputSpecializationExtractor:
            return _RuntimeInputSpecializationExtractor(
                (operator.itemgetter(0),),
                specialization.classifier,
                specialization.reusable_tensor_properties,
                name,
                None,
                specialization,
            )

        for optional in (True, False):
            with self.subTest(optional=optional):
                published = specialization("published", optional)
                own = specialization("own", optional)
                kernel = SimpleNamespace(
                    _specialize_extra={
                        ("signature",): [extractor("published", published)]
                    },
                    _specialize_extra_lock=threading.Lock(),
                    _warned_uncovered_specializations=set(),
                    name="kernel",
                )
                self.assertEqual(
                    Kernel._runtime_specialization_extensions(
                        cast("Any", kernel), ("signature",), {"own": own}
                    ),
                    {"own"} if optional else None,
                )
                env = SimpleNamespace(
                    runtime_input_specializations={"own": own},
                    bound_runtime_input_specialization_results={},
                )
                bound = SimpleNamespace(env=env)
                recorded = BoundKernel._record_runtime_input_specialization_results(
                    cast("Any", bound),
                    [extractor("published", published), extractor("own", own)],
                    ["published result", "own result"],
                )
                self.assertIs(recorded, optional)
                self.assertEqual(
                    env.bound_runtime_input_specialization_results,
                    {"own": "own result"} if optional else {},
                )

    def test_equivalent_registration_is_idempotent(self) -> None:
        env = object.__new__(CompileEnvironment)
        env.runtime_input_specializations = {}
        source = LocalSource("value", is_input=True)
        first = RuntimeInputSpecialization(
            sources=(source,),
            classifier_identity="same",
            classifier=_PrefixClassifier("same"),
        )
        equivalent = RuntimeInputSpecialization(
            sources=(source,),
            classifier_identity="same",
            classifier=_PrefixClassifier("same"),
        )

        env.register_runtime_input_specialization("key", first)
        env.register_runtime_input_specialization("key", equivalent)

        self.assertEqual(len(env.runtime_input_specializations), 1)
        self.assertIs(env.runtime_input_specializations["key"], first)

    def test_conflicting_registration_raises(self) -> None:
        env = object.__new__(CompileEnvironment)
        env.runtime_input_specializations = {}
        source = LocalSource("value", is_input=True)
        first = RuntimeInputSpecialization(
            sources=(source,),
            classifier_identity="first",
            classifier=_PrefixClassifier("first"),
        )
        env.register_runtime_input_specialization("key", first)

        conflicts = (
            RuntimeInputSpecialization(
                sources=(source,),
                classifier_identity="different",
                classifier=_PrefixClassifier("different"),
            ),
            RuntimeInputSpecialization(
                sources=(LocalSource("other", is_input=True),),
                classifier_identity="first",
                classifier=_PrefixClassifier("first"),
            ),
        )
        for conflict in conflicts:
            with (
                self.subTest(conflict=conflict),
                self.assertRaisesRegex(
                    RuntimeError,
                    "conflicting runtime input specializations",
                ),
            ):
                env.register_runtime_input_specialization("key", conflict)


class _StrideHarness:
    def __init__(self) -> None:
        self.runtime_stride = object()

    def _tensor_property(self, *args: object) -> object:
        return self.runtime_stride


class TestLayoutProvenance(unittest.TestCase):
    @staticmethod
    def _specialize_all_input_strides(
        env: CompileEnvironment,
        tensor: torch.Tensor,
    ) -> None:
        source = env.input_sources[tensor]
        env.specialized_strides.update(
            TensorPropertySource(source, TensorProperty.STRIDE, dim)
            for dim in range(tensor.ndim)
        )

    @onlyBackends(["triton", "cute"])
    @skipIfRefEager("compiled HostFunction metadata is unavailable in ref eager mode")
    def test_kernel_trace_does_not_mark_torch_empty_out_as_fresh(self) -> None:
        @helion.kernel(
            autotune_effort="none",
            static_shapes=True,
        )
        def empty_out(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty(x.size(), out=x)
            for tile_m, tile_n in hl.tile(x.size(), block_size=[1, 4]):
                out[tile_m, tile_n] = x[tile_m, tile_n]
            return out

        x = torch.empty_strided((2, 4), (1, 2))
        bound = empty_out.bind((x,))
        self.assertFalse(
            bound.env.tensor_layout_is_symbolically_exact(bound.fake_args[0])
        )

    def test_exact_factory_layout_provenance_is_positive_and_storage_scoped(
        self,
    ) -> None:
        env = CompileEnvironment(
            torch.device("cpu"),
            helion.Settings(backend="triton", static_shapes=False),
        )
        real_input = torch.empty_strided((2, 3), (1, 2))
        origin = NameOrigin("allocation")

        with env, env.use_runtime_arg_values({"x": real_input}):
            fake_input = env.to_fake(real_input, ArgumentOrigin("x"))
            assert isinstance(fake_input, torch.Tensor)
            input_type = TensorType(ArgumentOrigin("x"), fake_input)

            shape = TypeInfo.from_example((fake_input.size(0), 32), origin)
            device = TypeInfo.from_example(torch.device("cpu"), origin)
            allocation = CallableType(origin, torch.empty).propagate_call(
                (shape,), {"device": device}, origin
            )
            assert isinstance(allocation, TensorType)

            input_like = CallableType(origin, torch.empty_like).propagate_call(
                (input_type,), {}, origin
            )
            out_target = torch.empty_strided((2, 3), (1, 2))
            out_target_type = TensorType(ArgumentOrigin("out"), out_target)
            input_shape = TypeInfo.from_example((2, 3), origin)
            out_alias = CallableType(origin, torch.empty).propagate_call(
                (input_shape,), {"out": out_target_type}, origin
            )
            exact_like = CallableType(origin, torch.empty_like).propagate_call(
                (allocation,), {}, origin
            )
            assert isinstance(input_like, TensorType)
            assert isinstance(out_alias, TensorType)
            assert isinstance(exact_like, TensorType)

            self.assertFalse(env.tensor_layout_is_symbolically_exact(fake_input))
            self.assertFalse(
                env.tensor_layout_is_symbolically_exact(fake_input.transpose(0, 1))
            )
            self.assertFalse(
                env.tensor_layout_is_symbolically_exact(input_like.fake_value)
            )
            self.assertIs(out_alias.fake_value, out_target)
            self.assertFalse(
                env.tensor_layout_is_symbolically_exact(out_alias.fake_value)
            )
            self.assertTrue(
                env.tensor_layout_is_symbolically_exact(allocation.fake_value)
            )
            self.assertTrue(
                env.tensor_layout_is_symbolically_exact(
                    allocation.fake_value.transpose(0, 1)
                )
            )
            self.assertTrue(
                env.tensor_layout_is_symbolically_exact(exact_like.fake_value)
            )

    def test_fully_specialized_input_layout_propagates_to_views(self) -> None:
        env = CompileEnvironment(
            torch.device("cpu"),
            helion.Settings(backend="triton", static_shapes=False),
        )
        real_input = torch.empty_strided((2, 3, 4), (12, 4, 1))

        with env, env.use_runtime_arg_values({"x": real_input}):
            fake_input = env.to_fake(real_input, ArgumentOrigin("x"))
            assert isinstance(fake_input, torch.Tensor)
            flattened = fake_input.view(6, 4)

            self.assertFalse(env.tensor_layout_is_symbolically_exact(flattened))
            source = env.input_sources[fake_input]
            env.specialized_strides.add(
                TensorPropertySource(source, TensorProperty.STRIDE, 0)
            )
            self.assertFalse(env.tensor_layout_is_symbolically_exact(flattened))

            self._specialize_all_input_strides(env, fake_input)
            self.assertTrue(env.tensor_layout_is_symbolically_exact(fake_input))
            self.assertTrue(env.tensor_layout_is_symbolically_exact(flattened))
            literal_view = fake_input.as_strided((6, 4), (4, 1))
            literal_view_stride = DeviceFunction.tensor_stride(
                cast("DeviceFunction", _StrideHarness()),
                literal_view,
                0,
            )
            self.assertIsInstance(literal_view_stride, StaticShape)
            self.assertEqual(literal_view_stride.name, "4")

            input_type = TensorType(ArgumentOrigin("x"), fake_input)
            specialized_like = CallableType(
                NameOrigin("allocation"), torch.empty_like
            ).propagate_call((input_type,), {}, NameOrigin("allocation"))
            assert isinstance(specialized_like, TensorType)
            self.assertTrue(
                env.tensor_layout_is_symbolically_exact(specialized_like.fake_value)
            )

    def test_shared_input_storage_layout_requires_every_alias_specialized(
        self,
    ) -> None:
        env = CompileEnvironment(
            torch.device("cpu"),
            helion.Settings(backend="triton", static_shapes=False),
        )
        real_input = torch.empty_strided((2, 3, 4), (12, 4, 1))
        real_alias = real_input.transpose(0, 1)

        with env:
            fake_input = env.to_fake(real_input, ArgumentOrigin("x"))
            fake_alias = env.to_fake(real_alias, ArgumentOrigin("alias"))
            assert isinstance(fake_input, torch.Tensor)
            assert isinstance(fake_alias, torch.Tensor)
            self.assertEqual(fake_input.untyped_storage(), fake_alias.untyped_storage())

            self._specialize_all_input_strides(env, fake_input)
            self.assertFalse(env.tensor_layout_is_symbolically_exact(fake_input))
            self.assertFalse(env.tensor_layout_is_symbolically_exact(fake_alias))
            # Once every alias of the storage is specialized, any view's is.
            self._specialize_all_input_strides(env, fake_alias)
            self.assertTrue(env.tensor_layout_is_symbolically_exact(fake_input))
            self.assertTrue(env.tensor_layout_is_symbolically_exact(fake_alias))

    def test_factory_layout_registration_requires_fresh_storage(self) -> None:
        env = CompileEnvironment(
            torch.device("cpu"),
            helion.Settings(backend="triton", static_shapes=False),
        )

        with env:
            aliased = torch.empty((2, 3))
            env.register_tensor_factory_layout(
                torch.empty,
                ([{"tensor": aliased}],),
                {},
                aliased,
            )
            self.assertFalse(env.tensor_layout_is_symbolically_exact(aliased))

            out_target = torch.empty((2, 3))
            fresh_result = torch.empty((2, 3))
            env.register_tensor_factory_layout(
                torch.empty,
                ((2, 3),),
                {"out": out_target},
                fresh_result,
            )
            self.assertFalse(env.tensor_layout_is_symbolically_exact(fresh_result))

    def test_dynamic_stride_literal_requires_positive_layout_provenance(self) -> None:
        env = CompileEnvironment(
            torch.device("cpu"),
            helion.Settings(backend="triton", static_shapes=False),
        )
        real_input = torch.empty_strided((2, 3), (1, 2))
        origin = NameOrigin("allocation")

        with env:
            fake_input = env.to_fake(real_input, ArgumentOrigin("x"))
            assert isinstance(fake_input, torch.Tensor)
            input_type = TensorType(ArgumentOrigin("x"), fake_input)
            shape = TypeInfo.from_example((fake_input.size(0), 32), origin)
            device = TypeInfo.from_example(torch.device("cpu"), origin)
            allocation = CallableType(origin, torch.empty).propagate_call(
                (shape,), {"device": device}, origin
            )
            input_like = CallableType(origin, torch.empty_like).propagate_call(
                (input_type,), {}, origin
            )
            assert isinstance(allocation, TensorType)
            assert isinstance(input_like, TensorType)

            harness = _StrideHarness()
            device_function = cast("DeviceFunction", harness)
            literal = DeviceFunction.tensor_stride(
                device_function,
                allocation.fake_value,
                1,
            )
            self.assertIsInstance(literal, StaticShape)
            self.assertEqual(literal.name, "1")

            host = SimpleNamespace(
                params=SimpleNamespace(arguments={"x": fake_input}),
                compiler_state=SimpleNamespace(static_peer_layouts=()),
            )
            with patch(
                "helion._compiler.host_function.HostFunction.current",
                return_value=host,
            ):
                for tensor in (
                    fake_input,
                    fake_input.transpose(0, 1),
                    input_like.fake_value,
                ):
                    stride = DeviceFunction.tensor_stride(
                        device_function,
                        tensor,
                        0,
                    )
                    self.assertIs(stride, harness.runtime_stride)


@onlyBackends(["cute"])
class TestDerivedInputStorageProvenance(unittest.TestCase):
    def test_derived_storage_owner_offsets_and_alignment_are_separate(self) -> None:
        env = CompileEnvironment(
            torch.device("cpu"), helion.Settings(backend="cute", static_shapes=True)
        )
        real_x = torch.empty(4, 8)
        with env:
            x = env.to_fake(real_x, ArgumentOrigin("x"))
            assert isinstance(x, torch.Tensor)
            host = SimpleNamespace(params=SimpleNamespace(arguments={"x": x}))
            with patch(
                "helion._compiler.host_function.HostFunction.current", return_value=host
            ):
                source = env.tensor_input_source(x)
                for view in (x.flatten(), x.transpose(0, 1), x.flatten()[1:]):
                    self.assertIsNone(env.tensor_input_source(view))
                    self.assertEqual(env.tensor_storage_input_source(view), source)
                self.assertEqual(
                    env.tensor_descriptor_alignment_source(x.flatten()), source
                )
                self.assertIsNone(
                    env.tensor_descriptor_alignment_source(x.flatten()[1:])
                )
                # A view a multiple of 16 bytes past its owner (a row block)
                # shares the owner's base alignment.
                for view in (x[1:], x.flatten()[4:]):
                    self.assertEqual(
                        env.tensor_descriptor_alignment_source(view), source
                    )
                self.assertIsNone(env.tensor_storage_input_source(x.clone()))

    def test_derived_storage_owner_rejects_ambiguity_and_unknown_layout(self) -> None:
        env = CompileEnvironment(
            torch.device("cpu"), helion.Settings(backend="cute", static_shapes=True)
        )
        real_x = torch.empty(4, 8)
        with env:
            x = env.to_fake(real_x, ArgumentOrigin("x"))
            assert isinstance(x, torch.Tensor)
            view = x.flatten()
            host = SimpleNamespace(params=SimpleNamespace(arguments={"x": x}))
            with patch(
                "helion._compiler.host_function.HostFunction.current", return_value=host
            ):
                self.assertIsNotNone(env.tensor_storage_input_source(view))
                env._ambiguous_tensor_input_source_ids.add(id(x))
                self.assertIsNone(env.tensor_storage_input_source(view))
                env._ambiguous_tensor_input_source_ids.clear()
                other = x[1:]
                env.input_sources[other] = LocalSource("other", is_input=True)
                self.assertIsNone(env.tensor_storage_input_source(view))
                # Both inputs lie a constant distance from the view, and a later
                # call may pass them in separate storages: no owner, so no
                # alignment source (the input at the storage's start no longer
                # owns its views).
                self.assertIsNone(env.tensor_descriptor_alignment_source(view))
                env.input_sources.pop(other)
                with (
                    patch.object(env.settings, "static_shapes", False),
                    patch.object(
                        env, "tensor_layout_is_symbolically_exact", return_value=False
                    ),
                ):
                    self.assertIsNone(env.tensor_storage_input_source(view))
                    self.assertIsNone(env.tensor_descriptor_alignment_source(view))

    def test_derived_storage_disjointness_uses_real_guard_and_lifetime(self) -> None:
        from helion._compiler.runtime_tensor_guards import (
            register_tensor_alias_specializations,
        )

        real_x, real_out = torch.empty(4, 8), torch.empty(4)
        aliases = (real_x.flatten()[:4], torch.from_dlpack(real_x).flatten()[:4])
        env = CompileEnvironment(
            torch.device("cpu"), helion.Settings(backend="cute", static_shapes=True)
        )
        with env:
            x = env.to_fake(real_x, ArgumentOrigin("x"))
            out = env.to_fake(real_out, ArgumentOrigin("out"))
            assert isinstance(x, torch.Tensor) and isinstance(out, torch.Tensor)
            derived = x.flatten()[1:]
            host = SimpleNamespace(
                params=SimpleNamespace(arguments={"x": x, "out": out})
            )
            key = _TENSOR_DISJOINT_MATRIX_SPECIALIZATION_KEY
            with patch(
                "helion._compiler.host_function.HostFunction.current", return_value=host
            ):
                with env.use_runtime_arg_values({"x": real_x, "out": real_out}):
                    # Fake storage inequality alone is never sufficient.
                    self.assertFalse(
                        runtime_tensors_are_proven_disjoint(
                            env, derived, out, allow_unbound=True
                        )
                    )
                    register_tensor_alias_specializations(env)
                    self.assertFalse(
                        runtime_tensors_are_proven_disjoint(env, derived, out)
                    )
                    self.assertTrue(
                        runtime_tensors_are_proven_disjoint(
                            env, derived, out, allow_unbound=True
                        )
                    )
                    descriptor = env.runtime_input_specializations[key]
                    env.bound_runtime_input_specialization_results[key] = (
                        descriptor.classifier((real_x, real_out))
                    )
                    self.assertTrue(
                        runtime_tensors_are_proven_disjoint(env, derived, out)
                    )
                # Bound runtime facts remain usable after weak construction inputs expire.
                with env.use_runtime_arg_values({}):
                    self.assertTrue(
                        runtime_tensors_are_proven_disjoint(env, derived, out)
                    )
                for alias in aliases:
                    with env.use_runtime_arg_values({"x": real_x, "out": alias}):
                        self.assertFalse(
                            runtime_tensors_are_proven_disjoint(env, derived, out)
                        )
                        self.assertFalse(
                            runtime_tensors_are_proven_disjoint(
                                env, derived, out, allow_unbound=True
                            )
                        )
                env.bound_runtime_input_specialization_results[key] = (False,)
                with env.use_runtime_arg_values({"x": real_x, "out": real_out}):
                    self.assertFalse(
                        runtime_tensors_are_proven_disjoint(
                            env, derived, out, allow_unbound=True
                        )
                    )

    def test_derived_storage_dispatch_rejects_later_aliasing_inputs(self) -> None:
        from test.cute_population_contracts import _target

        from helion._testing.cute_codegen import mock_cuda_unavailable

        @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
        def viewed_scan(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
            flat = x.flatten()
            for tile in hl.tile(flat.numel(), block_size=32):
                out[tile] = hl.cumsum(flat[tile], dim=0)
            return out

        x, out = torch.empty(4, 8), torch.empty(32)
        with (
            mock_cuda_unavailable(),
            _target(),
            patch(
                "torch.cuda._lazy_init", side_effect=AssertionError("CUDA forbidden")
            ),
        ):
            disjoint = viewed_scan.bind((x, out))
            self.assertIn(
                _TENSOR_DISJOINT_MATRIX_SPECIALIZATION_KEY,
                disjoint.env.runtime_input_specializations,
            )
            for alias in (x.flatten(), torch.from_dlpack(x).flatten()):
                self.assertIsNot(viewed_scan.bind((x, alias)), disjoint)
            self.assertIs(viewed_scan.bind((x, torch.empty_like(out))), disjoint)


if __name__ == "__main__":
    unittest.main()
