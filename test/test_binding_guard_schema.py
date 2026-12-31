from __future__ import annotations

import ast
from contextlib import contextmanager
from contextlib import nullcontext
from dataclasses import dataclass
import gc
import os
import subprocess
import sys
import threading
import types
from typing import NamedTuple
from unittest.mock import patch
import warnings
import weakref

import pytest
import sympy
import torch
from torch._dynamo.source import LocalSource
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

import helion
from helion import _compat
from helion._argument_device import _find_argument_device
from helion._compiler.backend_registry import get_backend_class
from helion._compiler.compile_environment import RuntimeInputSpecialization
from helion._compiler.host_function import HostFunction
from helion._testing import _get_backend
from helion._testing import cpu_render_target
from helion._testing import onlyBackends
from helion._testing import skipIfRefEager
from helion._testing.binding_observation import (
    observe_compiled_binding as _compile_observer,
)
from helion._testing.binding_observation import scalar_additions as _offset
from helion._testing.binding_observation import tensor_that_dispatches_its_strides
from helion._testing.cpu_generated_code import run_on_cpu
from helion.autotuner import BooleanFragment
from helion.autotuner import LocalAutotuneCache
from helion.autotuner.base_search import BaseSearch
import helion.language as hl
from helion.language.constexpr import ConstExpr
from helion.runtime.kernel import BoundKernel
from helion.runtime.kernel import Kernel
from helion.runtime.kernel import PreparedMetadataSpecializationExtractor
from helion.runtime.kernel import _CompilerSeedSpecializationExtractor
from helion.runtime.kernel import _default_functions
from helion.runtime.kernel import _default_key_is_fixed
from helion.runtime.kernel import _GuardedInputFact
from helion.runtime.kernel import _input_tensor_layouts
from helion.runtime.kernel import _input_tensor_metadata
from helion.runtime.kernel import _input_tensors_laid_out_as
from helion.runtime.kernel import _RuntimeInputSpecializationExtractor
from helion.runtime.kernel import _specialization_extractors
from helion.runtime.kernel import _SpecializationAlias
from helion.runtime.kernel import _walk_input_tensors

pytestmark = pytest.mark.cpu_only
FIRST = BooleanFragment()
SECOND = BooleanFragment()
SELECTOR = BooleanFragment()
FIRST_CONTAINER = (FIRST,)
SECOND_CONTAINER = (SECOND,)


@onlyBackends(["triton"])
@skipIfRefEager("binding constructs the dot constraints in compiled mode")
@pytest.mark.parametrize("disable_heuristics", [True, False])
def test_xpu_binding_keeps_dot_minimum_by_model(disable_heuristics, monkeypatch):
    @helion.kernel(
        backend="triton",
        static_shapes=True,
        autotune_effort="none",
        disable_autotuner_heuristics=disable_heuristics,
    )
    def matmul(shape, x, y):
        m, n = shape.size(0), y.size(1)
        out = torch.empty([m, n], dtype=torch.float32, device=x.device)
        for i, j in hl.tile([m, n]):
            out[i, j] = hl.dot(x[i, :], y[:, j])
        return out

    def captured(pair):
        _, x, y = pair

        def multiply(i, j):
            return hl.dot(x[i, :], y[:, j])

        return multiply

    def properties(device):
        index = device.index if isinstance(device, torch.device) else device
        product = 1 if index == 1 else 0
        return types.SimpleNamespace(
            name=f"model-{product}",
            device_id=product,
            gpu_subslice_count=128,
            has_fp64=True,
        )

    intel = types.ModuleType("triton.backends.intel.compiler")
    intel.min_dot_size = lambda props: lambda lhs, rhs: (8 << props["device_id"], 8, 16)
    # Before torch 2.12 a fake tensor may initialize a real GPU context,
    # including when another fake tensor is created while binding.
    monkeypatch.setattr(
        "torch._subclasses.fake_tensor.init_gpu_context",
        lambda *args, **kwargs: None,
        raising=False,
    )
    with FakeTensorMode():
        pairs = [
            tuple(
                torch.empty(
                    (256, 256), dtype=torch.float16, device=torch.device("xpu", d)
                )
                for _ in range(3)
            )
            for d in range(3)
        ]
    # Restore this entry alone. Binding can import native extensions
    # that cannot be loaded twice in one process.
    monkeypatch.setitem(sys.modules, "triton.backends.intel.compiler", intel)
    # No properties from this simulated Intel backend may outlive the test.
    _compat._min_dot_size.cache_clear()
    _compat._xpu_model.cache_clear()
    _compat.get_device_name.cache_clear()
    try:
        with (
            patch.object(torch.xpu, "is_available", return_value=True),
            patch.object(torch.xpu, "device_count", return_value=3),
            patch.object(torch.xpu, "current_device", return_value=0),
            patch.object(torch.xpu, "get_device_properties", properties),
        ):
            first, second, same = (matmul.bind(pair) for pair in pairs)
            assert first is same
            assert first is not second
            assert first.config_spec.block_sizes[0].min_size == 8
            assert second.config_spec.block_sizes[0].min_size == 16
            assert matmul.bind(pairs[1]) is second
            assert first._base_spec_key != second._base_spec_key
            assert matmul._base_specialization_key(pairs[2]) == first._base_spec_key
            assert first._base_spec_key in matmul._specialize_extra
            assert second._base_spec_key in matmul._specialize_extra
            # The shape input remains fixed and both dot operands move.
            mixed = matmul.bind((pairs[0][0], *pairs[1][1:]))
            assert mixed is not first
            assert mixed.config_spec.block_sizes[0].min_size == 16
            assert matmul.bind((pairs[0][0], *pairs[2][1:])) is first
            cpu = torch.empty(256)
            left = matmul.bind((cpu, *pairs[0][1:]))
            right = matmul.bind((cpu, *pairs[1][1:]))
            assert left.config_spec.block_sizes[0].min_size == 8
            assert right.config_spec.block_sizes[0].min_size == 16
            if not disable_heuristics:
                return
            # Test the callable signature without running an Intel kernel.
            keys = [
                matmul._base_specialization_key((cpu, cpu, captured(pair)))
                for pair in pairs
            ]
            assert keys[0] != keys[1]
            assert keys[0] == keys[2]

            class Hidden(torch.Tensor):
                @property
                def device(self):
                    raise AssertionError("device of a constexpr payload was read")

            unused = torch.empty(1).as_subclass(Hidden)
            kernel = helion.kernel(_unread_constexpr, ref_mode=helion.RefMode.EAGER)
            args = (pairs[0][0], (unused,))
            assert kernel.bind(args) is kernel.bind(args)
    finally:
        _compat._xpu_model.cache_clear()
        _compat._min_dot_size.cache_clear()
        _compat.get_device_name.cache_clear()


@onlyBackends(["triton"])
def test_fullgraph_capture_specializes_xpu_model_by_ordinal(monkeypatch):
    # Prepared calls without fusion read the model while Dynamo is
    # tracing. Exercise that lookup even on a host with no XPU.
    def use_model(x, device):
        model, product = _compat.xpu_model(device)
        return x + (1 if (model, product) == ("Intel", "42") else 2)

    monkeypatch.setattr(_compat, "_xpu_model", _compat._xpu_model.__wrapped__)
    monkeypatch.setattr(torch.xpu, "device_count", lambda: 2)
    monkeypatch.setattr(
        torch.xpu,
        "get_device_properties",
        lambda device: types.SimpleNamespace(name="Intel", device_id=42 + device.index),
    )
    x = torch.zeros(1)
    compiled = torch.compile(use_model, backend="eager", fullgraph=True)
    for index in (0, 1, 0):
        torch.testing.assert_close(
            compiled(x, torch.device("xpu", index)), x + index + 1
        )


@onlyBackends(["triton"])
def test_xpu_binding_key_resolves_indexless_device_before_model_lookup(monkeypatch):
    monkeypatch.setattr(_compat, "_xpu_model", _compat._xpu_model.__wrapped__)

    @helion.kernel(backend="triton", disable_autotuner_heuristics=True)
    def kernel(device, x):
        return x

    args = (torch.device("xpu"), torch.empty(1))

    def properties(device):
        return types.SimpleNamespace(name="Generic XPU", device_id=device.index)

    with (
        patch.object(torch.xpu, "is_available", return_value=True),
        patch.object(torch.xpu, "device_count", return_value=2),
        patch.object(torch.xpu, "current_device", return_value=0) as current,
        patch.object(torch.xpu, "get_device_properties", properties),
    ):
        base = kernel._base_specialization_key(args)
        fast = kernel._fast_dispatch_key(args)
        assert fast is not None
        current.return_value = 1
        assert kernel._base_specialization_key(args) != base
        assert kernel._fast_dispatch_key(args) != fast
        current.return_value = 0
        assert kernel._base_specialization_key(args) == base
        assert kernel._fast_dispatch_key(args) == fast


@helion.kernel(autotune_effort="none")
def _nested_fragment(x, a: hl.constexpr, b: hl.constexpr):
    out = torch.empty_like(x)
    for tile in hl.tile(x.numel()):
        if a == FIRST:
            if b == SECOND:
                out[tile] = x[tile] + 2.0
            else:
                out[tile] = x[tile] + 3.0
        else:
            out[tile] = x[tile] + 5.0
    return out


@helion.kernel(autotune_effort="none")
def _nested_container(x, a: hl.constexpr, b: hl.constexpr):
    out = torch.empty_like(x)
    for tile in hl.tile(x.numel()):
        if a is FIRST_CONTAINER:
            if b is SECOND_CONTAINER:
                out[tile] = x[tile] + 2.0
            else:
                out[tile] = x[tile] + 3.0
        else:
            out[tile] = x[tile] + 5.0
    return out


@onlyBackends(["triton", "cute"])
@pytest.mark.parametrize("container", [False, True])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_later_branch_preserves_new_guard_in_eager_and_direct_calls(container):
    if container:
        fn = _nested_container.fn
        first, second = FIRST_CONTAINER, SECOND_CONTAINER
        other_first, other_second = tuple([FIRST]), tuple([SECOND])
    else:
        fn = _nested_fragment.fn
        first, second = FIRST, SECOND
        other_first, other_second = BooleanFragment(), BooleanFragment()
    kernel = helion.kernel(fn, autotune_effort="none")
    x = torch.empty(17)
    shallow_args = (x, other_first, second)
    deep_args = (x, first, second)
    changed_args = (x, first, other_second)
    with (
        cpu_render_target(),
        patch.object(BoundKernel, "ensure_config_exists", _compile_observer),
    ):
        shallow = kernel(*shallow_args)
        assert _offset(shallow) == [5.0]
        prepared = kernel._prepared_call
        assert prepared is not None and prepared.matches(kernel, shallow_args)
        assert not prepared.matches(kernel, deep_args)
        deep = kernel(*deep_args)
        assert _offset(deep) == [2.0]
        changed = kernel(*changed_args)
        fresh = helion.kernel(fn, autotune_effort="none").bind(changed_args)
        assert _offset(changed) == _offset(fresh) == [3.0]
        assert _offset(deep(*changed_args)) == [3.0]
        assert _offset(shallow(*deep_args)) == [2.0]
        rebound = kernel(*shallow_args)
        assert _offset(rebound) == [5.0]
        assert kernel(*shallow_args) is rebound


@helion.kernel(autotune_effort="none")
def _selected_anchor(x, selector: hl.constexpr, value: hl.constexpr):
    out = torch.empty_like(x)
    for tile in hl.tile(x.numel()):
        if selector == SELECTOR:
            anchors = (FIRST,)
        else:
            anchors = (SECOND,)
        for anchor in anchors:
            if value == anchor:
                out[tile] = x[tile] + 2.0
            else:
                out[tile] = x[tile] + 5.0
    return out


@onlyBackends(["triton", "cute"])
@pytest.mark.parametrize("container", [False, True])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_shallow_first_call_does_not_force_repeated_deep_traces(container):
    fn = _nested_container.fn if container else _nested_fragment.fn
    first, second = (
        (FIRST_CONTAINER, SECOND_CONTAINER) if container else (FIRST, SECOND)
    )
    other = tuple([FIRST]) if container else BooleanFragment()
    kernel = helion.kernel(fn, autotune_effort="none")
    x = torch.empty(17)
    with cpu_render_target():
        shallow = kernel.bind((x, other, second))
        assert _offset(shallow) == [5.0]
        deep = kernel.bind((x, first, second))
        assert _offset(deep) == [2.0]
        for _ in range(4):
            assert kernel.bind((x, first, second)) is deep
        assert not deep.env.requires_fresh_binding


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_same_site_guard_with_different_anchor_is_not_reused():
    kernel = helion.kernel(_selected_anchor.fn, autotune_effort="none")
    x = torch.empty(17)
    other_selector = BooleanFragment()
    other_value = BooleanFragment()
    with (
        cpu_render_target(),
        patch.object(BoundKernel, "ensure_config_exists", _compile_observer),
    ):
        first = kernel(x, other_selector, FIRST)
        assert _offset(first) == [5.0]
        selected = kernel(x, SELECTOR, FIRST)
        assert _offset(selected) == [2.0]
        args = (x, SELECTOR, other_value)
        fresh = helion.kernel(_selected_anchor.fn, autotune_effort="none").bind(args)
        assert _offset(kernel(*args)) == _offset(fresh) == [5.0]
        assert _offset(selected(*args)) == [5.0]
        assert kernel(x, other_selector, FIRST) is first


@dataclass(frozen=True)
class _DataclassPair:
    a: object
    b: object


class _NamedPair(NamedTuple):
    a: object
    b: object


@helion.kernel(autotune_effort="none")
def _field_fragment_equality(x, holder):
    out = torch.empty_like(x)
    for tile in hl.tile(x.numel()):
        if holder.a == holder.b:
            out[tile] = x[tile] + 2.0
        else:
            out[tile] = x[tile] + 5.0
    return out


@onlyBackends(["triton", "cute"])
@pytest.mark.parametrize("holder_type", [_DataclassPair, _NamedPair])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_fragment_field_aliases_preserve_cached_and_direct_routes(holder_type):
    kernel = helion.kernel(_field_fragment_equality.fn, autotune_effort="none")
    x = torch.empty(17)
    shared = holder_type(hl.constexpr(FIRST), hl.constexpr(FIRST))
    distinct = holder_type(hl.constexpr(FIRST), hl.constexpr(BooleanFragment()))
    with (
        cpu_render_target(),
        patch.object(BoundKernel, "ensure_config_exists", _compile_observer),
    ):
        first = kernel(x, shared)
        assert _offset(first) == [2.0]
        prepared = kernel._prepared_call
        if prepared is not None:
            assert prepared.matches(kernel, (x, shared))
            assert not prepared.matches(kernel, (x, distinct))
        second = kernel(x, distinct)
        fresh = helion.kernel(_field_fragment_equality.fn, autotune_effort="none")
        assert _offset(second) == _offset(fresh.bind((x, distinct))) == [5.0]
        assert _offset(first(x, distinct)) == [5.0]
        assert _offset(second(x, shared)) == [2.0]
        assert kernel(x, shared) is first
        assert kernel(x, distinct) is second


@helion.kernel(autotune_effort="none")
def _captured_tuple_constructor(x, value: hl.constexpr, host: hl.constexpr):
    if host:
        captured = tuple(FIRST_CONTAINER)
    out = torch.empty_like(x)
    for tile in hl.tile(x.numel()):
        if not host:
            captured = tuple(FIRST_CONTAINER)
        if value is captured:
            out[tile] = x[tile] + 2.0
        else:
            out[tile] = x[tile] + 5.0
    return out


@onlyBackends(["triton", "cute"])
@pytest.mark.parametrize("host", [False, True])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_identity_preserving_tuple_constructor_keeps_capture_origin(host):
    kernel = helion.kernel(_captured_tuple_constructor.fn, autotune_effort="none")
    x = torch.empty(17)
    same = (x, FIRST_CONTAINER, host)
    other = (x, tuple([FIRST]), host)
    with (
        cpu_render_target(),
        patch.object(BoundKernel, "ensure_config_exists", _compile_observer),
    ):
        first = kernel(*same)
        assert _offset(first) == [2.0]
        second = kernel(*other)
        fresh = helion.kernel(_captured_tuple_constructor.fn, autotune_effort="none")
        assert _offset(second) == _offset(fresh.bind(other)) == [5.0]
        assert _offset(first(*other)) == [5.0]
        assert kernel(*same) is first
        assert kernel(*other) is second


@helion.kernel(autotune_effort="none")
def _ordinary(x):
    out = torch.empty_like(x)
    for tile in hl.tile(x.numel()):
        out[tile] = x[tile] + 2.0
    return out


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_ordinary_direct_call_does_not_add_a_bind():
    kernel = helion.kernel(_ordinary.fn, autotune_effort="none")
    x = torch.empty(17)
    with (
        cpu_render_target(),
        patch.object(BoundKernel, "ensure_config_exists", _compile_observer),
    ):
        bound = kernel(x)
        with patch.object(kernel, "bind", side_effect=AssertionError("extra bind")):
            assert bound(x) is bound


@onlyBackends(["triton", "cute"])
@skipIfRefEager("checks eager dispatch on a retained binding")
def test_direct_call_checks_empty_dimensions_in_scalar_arithmetic():
    @helion.kernel(static_shapes=False, autotune_effort="none")
    def ordinary(x):
        for tile in hl.tile(x.size(0)):
            x[tile] = 1
        return x

    @helion.kernel(static_shapes=False, autotune_effort="none")
    def maximum(x, out):
        for i in hl.grid(out.size(0)):
            out[i] = max(x.size(0), 1)
        return out

    out = torch.empty(3)
    empty, full = torch.empty(0), torch.empty(4)
    with (
        cpu_render_target(),
        patch.object(BoundKernel, "ensure_config_exists", _compile_observer),
    ):
        plain = ordinary(full)
        assert not plain.env.input_zero_checks
        if _get_backend() == "triton":
            # A size used only as a loop bound keeps the inexpensive
            # direct call and one binding for positive and empty inputs.
            assert not ordinary._has_specialization_extras
            assert ordinary(empty) is plain

        positive = maximum.bind((full, out))
        zero = positive(empty, out)
        assert zero is not positive
        assert zero is maximum(empty, out)
        assert zero(full, out) is positive
        assert positive(full, out) is positive
        assert zero(empty, out) is zero
        with patch.object(maximum, "bind", side_effect=AssertionError("extra bind")):
            assert zero(empty, out) is zero
            assert positive(full, out) is positive


def _zero_stride(x):
    return 1 if x.stride(0) == 0 else 0


def _zero_offset(x):
    return 1 if x.storage_offset() == 0 else 0


def _both_at_start(x, y):
    return 1 if x.storage_offset() + y.storage_offset() == 0 else 0


def _at_least_one(x):
    return max(x.size(0), 1)


def _positive_stride(x):
    return max(x.stride(0), 1)


def _unbound_stride(x):
    return max(torch.Tensor.stride(x, 0), 1)


def _aten_stride(x):
    step = torch.ops.aten.sym_stride.int(x, -1)
    return max(step, 1)


def _stride_index(x):
    stride = x.stride(0)
    return len(range(stride)) + {0: 5, 1: 7, 2: 9}[stride]


def _stride_type(x):
    return 10 if type(x.stride(0)) is int else 0


def _stride_text(x):
    return 1 if f"{x.stride(0)}" == "1" else 0


def _repeat_stride(x, sequence="a"):
    return 1 if sequence * x.stride(0) == sequence else 0


def _forward_stride(x):
    return x.stride(0)


def _positive_step(step):
    if step == 0:
        return 1
    return step


def _read_type(value):
    return 1 if type(value) is int else 0


def _inspect_container(value):
    return 1 if type(value[0]) is int else 0


def _inspect_slice(value):
    return value.stop if type(value.stop) is int else -1


def _inspect_record(value):
    # ClassType uses a dict of the declared fields during type propagation.
    step = value["a"] if isinstance(value, dict) else value.a
    return step if type(step) is int else -1


class _OtherReceiver:
    def size(self, n):
        return 1 if type(n) is int else 0


_OTHER_RECEIVER = _OtherReceiver()


def _other_receiver(x, probe=_OTHER_RECEIVER):
    return probe.size(x.stride(0))


@onlyBackends(["triton", "cute"])
@skipIfRefEager("checks a helper's reads in each unrolled iteration")
@pytest.mark.parametrize("prop", ["size", "stride"])
def test_unrolled_helper_zero_guard(prop, tmp_path, monkeypatch):
    def sizes(xs, out):
        for i in hl.grid(out.size(0)):
            for j in hl.static_range(2):
                out[i, j] = _at_least_one(xs[j])
        return out

    def strides(xs, out):
        for i in hl.grid(out.size(0)):
            for j in hl.static_range(2):
                out[i, j] = _zero_stride(xs[j])
        return out

    kernel = helion.kernel(
        sizes if prop == "size" else strides,
        static_shapes=False,
        autotune_effort="none",
    )
    x, out = torch.empty(8), torch.empty((2, 2), dtype=torch.int32)
    zero = torch.empty(0) if prop == "size" else torch.empty(1).expand(8)
    with cpu_render_target():
        bindings = {}
        for y in (torch.empty(8), zero, torch.empty(16)):
            args = ([x, y], out)
            bound = kernel.bind(args)
            if bound not in bindings:
                bindings[bound] = bound.to_code(bound.config_spec.default_config())
            actual = run_on_cpu(
                _get_backend(), bindings[bound], args, tmp_path, monkeypatch
            )
            read = _at_least_one if prop == "size" else _zero_stride
            expected = torch.tensor([read(x), read(y)], dtype=out.dtype).expand_as(out)
            torch.testing.assert_close(actual, expected)
        assert len(bindings) == 2


@onlyBackends(["triton", "cute"])
@skipIfRefEager("checks a helper's compound zero predicate")
@pytest.mark.parametrize("suppress", [False, True])
def test_compound_offset_zero_guard(suppress, tmp_path, monkeypatch):
    @helion.kernel(static_shapes=False, autotune_effort="none")
    def flags(x, y, out):
        for i in hl.grid(out.size(0)):
            out[i] = _both_at_start(x, y)
        return out

    x, y, out = torch.empty(24), torch.empty(24), torch.empty(3, dtype=torch.int32)
    with (
        cpu_render_target(),
        patch.object(
            HostFunction,
            "_suppress_guards_if_profiler_enabled",
            lambda env: env.shape_env.suppress_guards(),
        )
        if suppress
        else nullcontext(),
    ):
        bindings = {}
        for a, b in ((8, 8), (0, 8), (0, 0), (8, 0), (16, 16)):
            args = (x[a : a + 8], y[b : b + 8], out)
            bound = flags.bind(args)
            if bound not in bindings:
                bindings[bound] = bound.to_code(bound.config_spec.default_config())
            actual = run_on_cpu(
                _get_backend(), bindings[bound], args, tmp_path, monkeypatch
            )
            torch.testing.assert_close(actual, torch.full_like(out, int(a + b == 0)))
        assert len(bindings) == 4


@onlyBackends(["triton", "cute"])
@skipIfRefEager("checks helper stride arithmetic across layouts")
def test_helper_reads_runtime_stride(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=False, autotune_effort="none")
    def strides(x, out, read):
        n = read(x)
        for i in hl.grid(out.size(0)):
            w = x
            out[i, 0] = _positive_stride(x)
            out[i, 1] = _positive_stride(w)
            out[i, 2] = n
            out[i, 3] = _unbound_stride(x)
            out[i, 4] = _aten_stride(x)
            out[i, 5] = _positive_step(_forward_stride(x))
        return out

    out = torch.empty((2, 6), dtype=torch.int32)
    with cpu_render_target():
        bindings = {}
        for stride in (1, 2, 3, 0):
            x = torch.empty_strided((8,), (stride,))
            args = (x, out, _positive_stride)
            bound = strides.bind(args)
            if bound not in bindings:
                bindings[bound] = bound.to_code(bound.config_spec.default_config())
            actual = run_on_cpu(
                _get_backend(), bindings[bound], args, tmp_path, monkeypatch
            )
            torch.testing.assert_close(actual, torch.full_like(out, max(stride, 1)))
        if _get_backend() == "triton":
            assert len(bindings) == 2


@onlyBackends(["triton", "cute"])
@skipIfRefEager("checks concrete helper indices under guard suppression")
def test_helper_stride_as_python_index(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=False, autotune_effort="none")
    def index(x, out):
        for i in hl.grid(out.size(0)):
            out[i] = _stride_index(x)
        return out

    out = torch.empty(2, dtype=torch.int32)
    with (
        cpu_render_target(),
        patch.object(
            HostFunction,
            "_suppress_guards_if_profiler_enabled",
            lambda env: env.shape_env.suppress_guards(),
        ),
    ):
        for stride in (1, 2, 0):
            x = torch.empty_strided((8,), (stride,))
            bound = index.bind((x, out))
            code = bound.to_code(bound.config_spec.default_config())
            actual = run_on_cpu(_get_backend(), code, (x, out), tmp_path, monkeypatch)
            torch.testing.assert_close(actual, torch.full_like(out, _stride_index(x)))
            assert index.bind((x, out)) is bound


@onlyBackends(["triton", "cute"])
@skipIfRefEager("checks Python observations of a stride and its value")
def test_helper_stride_type(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=False, autotune_effort="none")
    def read(x, y, z, w, out):
        for i in hl.grid(out.size(0)):
            out[i, 0] = _stride_type(x)
            out[i, 1] = _stride_text(y)
            out[i, 2] = _repeat_stride(z)
            out[i, 3] = _read_type(_forward_stride(w))
        return out

    # A concrete read of one argument must not mask a symbolic read of
    # another. Only the formatted stride changes between calls.
    x, z, w = (torch.empty(8) for _ in range(3))
    out = torch.empty((2, 4), dtype=torch.int32)
    with cpu_render_target():
        for stride in (1, 2, 0):
            y = torch.empty_strided((8,), (stride,))
            args = (x, y, z, w, out)
            bound = read.bind(args)
            code = bound.to_code(bound.config_spec.default_config())
            actual = run_on_cpu(_get_backend(), code, args, tmp_path, monkeypatch)
            expected = torch.tensor(
                [
                    _stride_type(x),
                    _stride_text(y),
                    _repeat_stride(z),
                    _read_type(_forward_stride(w)),
                ],
                dtype=out.dtype,
            )
            torch.testing.assert_close(actual, expected.expand_as(out))


@onlyBackends(["triton", "cute"])
@skipIfRefEager("checks hidden uses of helper strides")
def test_helper_stride_handoff(tmp_path, monkeypatch):
    probe = torch.empty(1)
    probe.size = lambda n: n if type(n) is int else -1

    def inspect_override(x, probe=probe):
        return probe.size(x.stride(0))

    @helion.kernel(static_shapes=False, autotune_effort="none")
    def read(x, y, sliced, probed, records, inspect, out):
        for i in hl.grid(out.size(0)):
            out[i, 0] = _inspect_container((_forward_stride(x),))
            out[i, 1] = _other_receiver(y)
            out[i, 2] = _inspect_slice(slice(_forward_stride(sliced)))
            out[i, 3] = inspect(probed)
            for j in hl.static_range(2):
                step = _forward_stride(records[j])
                out[i, 4 + j] = _inspect_record(_DataclassPair(step, None))
        return out

    # Independent inputs keep a concrete read from hiding a symbolic one.
    # Only the first record is seen in type propagation.
    x, y = torch.empty(8), torch.empty(8)
    records = (torch.empty(8), torch.empty_strided((8,), (4,)))
    out = torch.empty((2, 6), dtype=torch.int32)
    with cpu_render_target():
        for a, b in ((1, 1), (2, 2), (3, 2), (3, 3), (0, 0)):
            sliced = torch.empty_strided((8,), (a,))
            probed = torch.empty_strided((8,), (b,))
            args = (x, y, sliced, probed, records, inspect_override, out)
            bound = read.bind(args)
            code = bound.to_code(bound.config_spec.default_config())
            actual = run_on_cpu(_get_backend(), code, args, tmp_path, monkeypatch)
            expected = torch.tensor([1, 1, a, b, 1, 4], dtype=out.dtype)
            torch.testing.assert_close(actual, expected.expand_as(out))
            assert read.bind(args) is bound


@onlyBackends(["triton", "cute"])
@skipIfRefEager("checks the origin of a stride from a lifted container")
def test_helper_stride_in_captured_container(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=False, autotune_effort="none")
    def read(fn, out):
        for i in hl.grid(out.size(0)):
            out[i] = fn()
        return out

    def capture(xs):
        return lambda: xs[0].stride(0)

    out = torch.empty(2, dtype=torch.int32)
    with cpu_render_target():
        bindings = {}
        for stride in (1, 2, 3):
            x = torch.empty_strided((8,), (stride,))
            args = (capture((x,)), out)
            bound = read.bind(args)
            if bound not in bindings:
                bindings[bound] = bound.to_code(bound.config_spec.default_config())
            actual = run_on_cpu(
                _get_backend(), bindings[bound], args, tmp_path, monkeypatch
            )
            torch.testing.assert_close(actual, torch.full_like(out, stride))
        if _get_backend() == "triton":
            assert len(bindings) == 1


def _run_capture(read, args, bindings, tmp_path, monkeypatch):
    bound = read.bind(args)
    if bound not in bindings:
        bindings[bound] = bound.to_code(bound.config_spec.default_config())
    return run_on_cpu(_get_backend(), bindings[bound], args, tmp_path, monkeypatch)


@onlyBackends(["triton", "cute"])
@skipIfRefEager("checks the addresses passed to the generated kernel")
@pytest.mark.parametrize(
    "use",
    [
        "argument",
        "capture",
        "both",
        "host_first",
        "mixed",
        "returned",
        "container",
        "returned_container",
    ],
)
def test_device_data_in_aliased_capture(use, tmp_path, monkeypatch):
    def argument(x, fn, out):
        for i in hl.grid(out.size(0)):
            out[i] = x[i] + fn()
        return out

    def capture(x, fn, out):
        for i in hl.grid(out.size(0)):
            out[i] = fn(i)
        return out

    def both(x, fn, out):
        for i in hl.grid(out.size(0)):
            out[i] = x[i] - fn(i)
        return out

    def host_first(x, fn, out):
        rank = fn(None)
        for i in hl.grid(out.size(0)):
            out[i] = fn(i) + rank
        return out

    def mixed(x, fn, out):
        for i in hl.grid(out.size(0)):
            out[i] = fn(x, i)
        return out

    def returned(x, fn, out):
        y = fn()
        for i in hl.grid(out.size(0)):
            out[i] = y[i]
        return out

    def returned_container(x, fn, out):
        pair = fn()
        for i in hl.grid(out.size(0)):
            out[i] = x[i] - pair[0][i]
        return out

    def helper(y):
        if use == "argument":
            return lambda: y.ndim
        if use == "mixed":
            return lambda t, i: hl.load(t, [i]) - hl.load(y, [i])
        if use == "returned":
            return lambda: y
        if use == "container":
            pair = (y,)
            return lambda i: hl.load(pair[0], [i])
        if use == "returned_container":
            return lambda: (y,)
        return lambda i: y.ndim if i is None else hl.load(y, [i])

    functions = {
        "argument": argument,
        "capture": capture,
        "both": both,
        "host_first": host_first,
        "mixed": mixed,
        "returned": returned,
        "container": both,
        "returned_container": returned_container,
    }
    read = helion.kernel(functions[use], static_shapes=False, autotune_effort="none")
    storage, out = torch.arange(32, dtype=torch.float32), torch.empty(2)
    a, b = storage[8:16], storage[16:24]
    with cpu_render_target():
        bindings = {}
        # The first call gives the two paths one fake. Only a load that
        # could have come from either path needs to key their identity.
        for x, y in ((a, a), (a, b), (b, a), (b, b)):
            args = (x, helper(y), out)
            actual = _run_capture(read, args, bindings, tmp_path, monkeypatch)
            expected = {
                "argument": x + y.ndim,
                "capture": y,
                "both": x - y,
                "host_first": y + y.ndim,
                "mixed": x - y,
                "returned": y,
                "container": x - y,
                "returned_container": x - y,
            }[use]
            torch.testing.assert_close(actual, expected[:2])
        ambiguous = use in ("mixed", "returned", "returned_container")
        assert len(bindings) == (2 if ambiguous else 1)
        if use == "container":
            # The capture's separate operand needs its own runtime stride.
            other = storage[8:24:2]
            args = (a, helper(other), out)
            actual = _run_capture(read, args, bindings, tmp_path, monkeypatch)
            torch.testing.assert_close(actual, (a - other)[:2])
            if _get_backend() == "triton":
                assert len(bindings) == 1


@onlyBackends(["triton", "cute"])
@skipIfRefEager("checks the container operand passed to the generated kernel")
@pytest.mark.parametrize("cell_first", [True, False])
def test_container_input_with_aliased_capture(cell_first, tmp_path, monkeypatch):
    def early(xs, fn, out):
        rank = fn()
        for i in hl.grid(out.size(0)):
            out[i] = xs[0][i] - xs[1]["x"][0][i] + rank
        return out

    def late(xs, fn, out):
        for i in hl.grid(out.size(0)):
            out[i] = xs[0][i] - xs[1]["x"][0][i] + fn()
        return out

    def capture(y, z):
        return lambda: y.ndim + z.ndim

    read = helion.kernel(
        early if cell_first else late, static_shapes=False, autotune_effort="none"
    )
    a, b, out = torch.zeros(8), torch.ones(8), torch.empty(2)
    with cpu_render_target():
        bindings = {}
        # Each cell aliases a different leaf. One path has the cell's
        # depth, the other is deeper than the cell.
        for x, y, z in ((a, a, b), (a, b, b), (a, a, a), (b, a, b)):
            other = b if x is a else a
            args = ((x, {"x": [other]}), capture(y, z), out)
            actual = _run_capture(read, args, bindings, tmp_path, monkeypatch)
            torch.testing.assert_close(actual, (x - other)[:2] + y.ndim + z.ndim)
        assert len(bindings) == 1


_GLOBAL_DATA = torch.arange(8, dtype=torch.float32)
_GLOBAL_PAIR = ({"x": _GLOBAL_DATA},)


def _cell_before_global(fn, out):
    rank = fn(None)
    for i in hl.grid(out.size(0)):
        out[i] = fn(i) - _GLOBAL_DATA[i] + rank
    return out


def _global_before_cell(fn, out):
    rank = _GLOBAL_DATA.ndim
    for i in hl.grid(out.size(0)):
        out[i] = fn(i) + rank
    return out


@onlyBackends(["triton", "cute"])
@skipIfRefEager("checks separate device operands for a global and a cell")
@pytest.mark.parametrize(
    "use",
    [
        "global_first",
        "cell_first",
        "nested",
        "nested_global_first",
        "mixed",
        "returned",
        "returned_first",
    ],
)
def test_global_with_aliased_capture(use, tmp_path, monkeypatch):
    def nested(fn, out):
        rank = fn(None)
        for i in hl.grid(out.size(0)):
            out[i] = fn(i) - _GLOBAL_PAIR[0]["x"][i] + rank
        return out

    def nested_global_first(fn, out):
        rank = _GLOBAL_PAIR[0]["x"].ndim
        for i in hl.grid(out.size(0)):
            out[i] = fn(i) - _GLOBAL_PAIR[0]["x"][i] + rank
        return out

    def returned(fn, out):
        rank = _GLOBAL_DATA.ndim
        values = fn()
        for i in hl.grid(out.size(0)):
            out[i] = values[0][i] + rank
        return out

    def returned_first(fn, out):
        values = fn()
        for i in hl.grid(out.size(0)):
            out[i] = values[0][i] - _GLOBAL_DATA[i] + _GLOBAL_DATA.ndim
        return out

    def capture(y):
        if use == "global_first":
            return lambda i: hl.load(y, [i])
        if use in ("nested", "nested_global_first"):
            pair = ({"x": y},)
            return lambda i: (
                pair[0]["x"].ndim if i is None else hl.load(pair[0]["x"], [i])
            )
        if use == "mixed":
            return lambda i: hl.load(y, [i]) - hl.load(_GLOBAL_DATA, [i])
        if use in ("returned", "returned_first"):
            return lambda: (y,)
        return lambda i: y.ndim if i is None else hl.load(y, [i])

    functions = {
        "global_first": _global_before_cell,
        "cell_first": _cell_before_global,
        "nested": nested,
        "nested_global_first": nested_global_first,
        "mixed": _global_before_cell,
        "returned": returned,
        "returned_first": returned_first,
    }
    read = helion.kernel(functions[use], static_shapes=False, autotune_effort="none")
    out = torch.empty(2)
    with cpu_render_target():
        bindings = {}
        for y in (_GLOBAL_DATA, torch.full((8,), 3.0), _GLOBAL_DATA):
            args = (capture(y), out)
            actual = _run_capture(read, args, bindings, tmp_path, monkeypatch)
            expected = y if use in ("global_first", "returned") else y - _GLOBAL_DATA
            torch.testing.assert_close(actual, expected[:2] + y.ndim)
        ambiguous = use in ("mixed", "returned", "returned_first")
        assert len(bindings) == (2 if ambiguous else 1)
        if ambiguous:
            # Keep the cell fixed while the wrapper reads a new module
            # attribute. The two tensors still have identical metadata.
            y = _GLOBAL_DATA
            args = (capture(y), out)
            for global_data in (torch.full_like(y, 4), y):
                monkeypatch.setitem(globals(), "_GLOBAL_DATA", global_data)
                actual = _run_capture(read, args, bindings, tmp_path, monkeypatch)
                expected = y if use == "returned" else y - global_data
                torch.testing.assert_close(actual, expected[:2] + y.ndim)
            assert len(bindings) == 2
        else:
            y = torch.arange(24, dtype=torch.float32)[8::2]
            actual = _run_capture(
                read, (capture(y), out), bindings, tmp_path, monkeypatch
            )
            expected = y if use == "global_first" else y - _GLOBAL_DATA
            torch.testing.assert_close(actual, expected[:2] + y.ndim)
            if _get_backend() == "triton":
                assert len(bindings) == 1


@onlyBackends(["triton", "cute"])
@skipIfRefEager("checks strides of a captured view after a global registered its base")
def test_global_and_cell_view_stride_guard(tmp_path, monkeypatch):
    def capture(y):
        return lambda i: int(y[:].stride(0) == 0)

    read = helion.kernel(
        _global_before_cell, static_shapes=False, autotune_effort="none"
    )
    out = torch.empty(2, dtype=torch.int32)
    expanded = torch.empty(1).expand(8)
    with cpu_render_target():
        bindings = {}
        for y in (_GLOBAL_DATA, expanded, _GLOBAL_DATA):
            actual = _run_capture(
                read, (capture(y), out), bindings, tmp_path, monkeypatch
            )
            torch.testing.assert_close(
                actual, torch.full_like(out, 1 + int(y is expanded))
            )


@onlyBackends(["triton", "cute"])
@skipIfRefEager("checks zero guards when a global and a cell share a fake")
@pytest.mark.parametrize("global_first", [True, False])
@pytest.mark.parametrize("empty_first", [True, False])
def test_global_and_cell_zero_guard(global_first, empty_first, tmp_path, monkeypatch):
    def cell_before_global(fn, out):
        rank = fn(None)
        for i in hl.grid(out.size(0)):
            out[i] = fn(i) + rank
        return out

    def capture(y):
        if global_first:
            return lambda i: 1 if y.size(0) == 0 else 0
        return lambda i: y.ndim if i is None else int(_GLOBAL_PAIR[0]["x"].size(0) == 0)

    read = helion.kernel(
        _global_before_cell if global_first else cell_before_global,
        static_shapes=False,
        autotune_effort="none",
    )
    out = torch.empty(2, dtype=torch.int32)
    empty, full = torch.empty(0), _GLOBAL_DATA
    first, other = (empty, full) if empty_first else (full, empty)
    with cpu_render_target():
        bindings = {}
        # Change just the path being tested, then change both together.
        for value, fixed in (
            (first, first),
            (other, first),
            (first, first),
            (other, other),
        ):
            if global_first:
                monkeypatch.setitem(globals(), "_GLOBAL_DATA", fixed)
                y = value
            else:
                monkeypatch.setitem(_GLOBAL_PAIR[0], "x", value)
                y = fixed
            actual = _run_capture(
                read, (capture(y), out), bindings, tmp_path, monkeypatch
            )
            torch.testing.assert_close(
                actual, torch.full_like(out, 1 + int(value is empty))
            )
            if global_first and value is full:
                # The cell's positive sizes still share a binding.
                assert read.bind((capture(torch.empty(4)), out)) is read.bind(
                    (capture(y), out)
                )


@onlyBackends(["triton", "cute"])
@skipIfRefEager("checks two global paths sharing a cell's layout")
def test_cell_with_two_globals(tmp_path, monkeypatch):
    def capture(y):
        return lambda i: y.size(0) - _GLOBAL_DATA.size(0) + _GLOBAL_PAIR[0]["x"].ndim

    read = helion.kernel(
        _global_before_cell, static_shapes=False, autotune_effort="none"
    )
    y = _GLOBAL_DATA
    args = (capture(y), torch.empty(2, dtype=torch.int32))
    with cpu_render_target():
        bindings = {}
        for global_data in (y, torch.empty(4)):
            monkeypatch.setitem(globals(), "_GLOBAL_DATA", global_data)
            actual = _run_capture(read, args, bindings, tmp_path, monkeypatch)
            torch.testing.assert_close(
                actual, torch.full_like(actual, 2 + y.size(0) - global_data.size(0))
            )


@onlyBackends(["triton", "cute"])
@skipIfRefEager("checks the replay of shared layout reads with a global")
@pytest.mark.parametrize("cell_first", [False, True])
def test_layout_in_global_and_cell(cell_first, tmp_path, monkeypatch):
    def capture(y):
        return lambda i: (
            y.ndim if i is None else hl.load(y, [i]) + y.size(0) + y.storage_offset()
        )

    read = helion.kernel(
        _cell_before_global if cell_first else _global_before_cell,
        static_shapes=False,
        autotune_effort="none",
    )
    out = torch.empty(2)
    with cpu_render_target():
        bindings = {}
        storage = torch.arange(16, dtype=out.dtype)
        original = _GLOBAL_DATA
        for y, global_data in (
            (original, original),
            (storage[:8], original),
            (storage[8:], original),
            (storage, original),
            (original, original),
            (original, storage[4:]),
        ):
            monkeypatch.setitem(globals(), "_GLOBAL_DATA", global_data)
            actual = _run_capture(
                read, (capture(y), out), bindings, tmp_path, monkeypatch
            )
            expected = y[:2] + y.size(0) + y.storage_offset() + 1
            if cell_first:
                expected -= global_data[:2]
            torch.testing.assert_close(actual, expected)


@onlyBackends(["triton", "cute"])
@skipIfRefEager("checks a global sharing a device operand with a container input")
def test_global_input_and_cell(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=False, autotune_effort="none")
    def read(xs, fn, out):
        rank = fn(None)
        for i in hl.grid(out.size(0)):
            out[i] = xs[0][i] - _GLOBAL_DATA[i] + fn(i) + rank
        return out

    def capture(y):
        return lambda i: y.ndim if i is None else hl.load(y, [i])

    a, b, out = _GLOBAL_DATA, torch.full((8,), 5.0), torch.empty(2)
    with cpu_render_target():
        bindings = {}
        for x, y in ((a, a), (a, b), (b, a), (b, b), (a, a)):
            args = ((x,), capture(y), out)
            actual = _run_capture(read, args, bindings, tmp_path, monkeypatch)
            torch.testing.assert_close(actual, (x - a + y)[:2] + y.ndim)
            # Changing the cell alone preserves the original binding.
            if x is a:
                assert read.bind(args) is next(iter(bindings))
        # CuTe can also trace a distinct alignment guard when xs[0]
        # stops sharing a fake with either of the other two tensors.
        assert 2 <= len(bindings) <= (3 if _get_backend() == "cute" else 2)


@onlyBackends(["triton", "cute"])
@skipIfRefEager("checks aliases between captures without an explicit input tensor")
@pytest.mark.parametrize(
    "use", ["cells", "container", "helpers", "nested", "passed", "metadata"]
)
def test_device_data_shared_between_captures(use, tmp_path, monkeypatch):
    @helion.kernel(static_shapes=False, autotune_effort="none")
    def read(fn, out):
        for i in hl.grid(out.size(0)):
            out[i] = fn(i)
        return out

    def helper(a, b):
        if use == "metadata":
            return lambda i: a.size(0) - b.size(0)
        if use == "container":
            pair = _DataclassPair({"x": [a]}, _NamedPair(b, None))
            return lambda i: hl.load(pair.a["x"][0], [i]) - hl.load(pair.b.a, [i])
        if use == "helpers":

            def left(i):
                return hl.load(a, [i])

            def right(i):
                return hl.load(b, [i])

            return lambda i: left(i) - right(i)
        if use in ("nested", "passed"):

            def first(i, other=None):
                if i is None:
                    return a.ndim
                value = hl.load(a, [i])
                return value if other is None else value - hl.load(other.a, [i])

            def second(fn, i):
                return fn(i) - hl.load(b, [i])

            def pass_record(fn, i):
                return fn(i, _DataclassPair(b, None))

            # Lift first before the caller, then reach it from inside
            # that caller with either one or both paths in scope.
            if use == "passed":
                return lambda i: first(None) - 1 + pass_record(first, i)
            return lambda i: first(None) - 1 + second(first, i)
        return lambda i: hl.load(a, [i]) - hl.load(b, [i])

    x, y, out = torch.zeros(8), torch.ones(8), torch.empty(2)
    with cpu_render_target():
        bindings = {}
        for a, b in ((x, x), (x, y), (y, x), (y, y)):
            args = (helper(a, b), out)
            actual = _run_capture(read, args, bindings, tmp_path, monkeypatch)
            expected = torch.zeros_like(out) if use == "metadata" else (a - b)[:2]
            torch.testing.assert_close(actual, expected)
        assert len(bindings) == (2 if use in ("cells", "container", "passed") else 1)
        if use == "metadata":
            # Neither the identity, the offset nor the stride is read.
            other = torch.empty(32)[8:24:2]
            assert read.bind((helper(x, other), out)) is next(iter(bindings))


@onlyBackends(["triton", "cute"])
@skipIfRefEager("checks a returned tensor loaded inside another lifted helper")
def test_aliased_capture_nested_return(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=False, autotune_effort="none")
    def read(x, fn, out):
        for i in hl.grid(out.size(0)):
            out[i] = x[i] + fn(i)
        return out

    def helper(a, b):
        def inner():
            return _DataclassPair([b], None)

        return lambda i: hl.load(a, [i]) - hl.load(inner().a[0], [i])

    x, y, out = torch.zeros(8), torch.ones(8), torch.empty(2)
    with cpu_render_target():
        bindings = {}
        for a, b in ((x, x), (x, y), (y, x), (y, y)):
            args = (x, helper(a, b), out)
            actual = _run_capture(read, args, bindings, tmp_path, monkeypatch)
            torch.testing.assert_close(actual, (x + a - b)[:2])


@onlyBackends(["triton", "cute"])
@skipIfRefEager("checks the layout shared by an argument and closure")
@pytest.mark.parametrize("difference", [True, False])
def test_helper_offset_in_aliased_capture(difference, tmp_path, monkeypatch):
    @helion.kernel(static_shapes=False, autotune_effort="none")
    def read(x, fn, out):
        for i in hl.grid(out.size(0)):
            out[i] = fn()
        return out

    def capture(x, y):
        if difference:
            return lambda: x.storage_offset() - y.storage_offset()
        return lambda: x.storage_offset() + y.storage_offset()

    storage = torch.empty(48)
    x = storage[8:16]
    other = storage[16:24]
    out = torch.empty(2, dtype=torch.int32)
    with cpu_render_target():
        for y in (x, other, x):
            args = (x, capture(x, y), out)
            bound = read.bind(args)
            code = bound.to_code(bound.config_spec.default_config())
            actual = run_on_cpu(_get_backend(), code, args, tmp_path, monkeypatch)
            torch.testing.assert_close(actual, torch.full_like(out, capture(x, y)()))


@onlyBackends(["triton", "cute"])
@skipIfRefEager("checks a stride read from a lifted cell")
@pytest.mark.parametrize("concrete", [False, True])
def test_helper_concrete_stride_in_aliased_capture(concrete, tmp_path, monkeypatch):
    @helion.kernel(static_shapes=False, autotune_effort="none")
    def read(x, fn, out):
        for i in hl.grid(out.size(0)):
            out[i] = fn()
        return out

    def capture(x, y):
        # Keep x captured so CuTe's input alignment guard has the same sources.
        if concrete:
            return lambda: int(x.stride(0)) + int(y.stride(0))
        return lambda: x.stride(0) + y.stride(0)

    x, out = torch.empty(8), torch.empty(2, dtype=torch.int32)
    other = torch.empty(16)[::2]
    with cpu_render_target():
        bindings = {}
        pairs = [(x, x), (x, other)]
        if not concrete:
            pairs.extend([(other, other), (x, torch.empty(24)[::3])])
        for a, b in pairs:
            args = (a, capture(a, b), out)
            bound = read.bind(args)
            if bound not in bindings:
                bindings[bound] = bound.to_code(bound.config_spec.default_config())
            actual = run_on_cpu(
                _get_backend(), bindings[bound], args, tmp_path, monkeypatch
            )
            torch.testing.assert_close(
                actual, torch.full_like(out, a.stride(0) + b.stride(0))
            )
            assert read.bind((a, capture(a, b), out)) is bound
        if _get_backend() == "triton":
            assert len(bindings) == 2


@onlyBackends(["triton", "cute"])
@skipIfRefEager("checks the dynamic sizes of lifted cells")
@pytest.mark.parametrize("nested", [False, True])
def test_helper_size_in_aliased_capture(nested, tmp_path, monkeypatch):
    @helion.kernel(static_shapes=False, autotune_effort="none")
    def read(x, fn, out):
        for i in hl.grid(out.size(0)):
            out[i] = fn()
        return out

    def capture(x, y):
        if nested:
            pair = (x, y)

            def inner():
                return pair[0].shape[0] - pair[1].size(0)

            return lambda: inner()
        return lambda: x.size(0) - y.size(0)

    x = torch.empty(32)[8:16]
    other = torch.empty(32)
    out = torch.empty(2, dtype=torch.int32)
    with (
        cpu_render_target(),
        patch.object(
            HostFunction,
            "_suppress_guards_if_profiler_enabled",
            lambda env: env.shape_env.suppress_guards(),
        ),
    ):
        bindings = {}
        for y in (x, other[16:24], other[:8], other[8:15], other[16:21], x):
            args = (x, capture(x, y), out)
            bound = read.bind(args)
            if bound not in bindings:
                bindings[bound] = bound.to_code(bound.config_spec.default_config())
            actual = run_on_cpu(
                _get_backend(), bindings[bound], args, tmp_path, monkeypatch
            )
            torch.testing.assert_close(
                actual, torch.full_like(out, x.size(0) - y.size(0))
            )
            if _get_backend() == "triton" and y.size(0) == x.size(0):
                assert bound is next(iter(bindings))
        if _get_backend() == "triton":
            # One variant for equal sizes and another for unequal sizes.
            assert len(bindings) == 2


@onlyBackends(["triton", "cute"])
@skipIfRefEager("checks both comparisons of a captured size")
@pytest.mark.parametrize("suppress", [False, True])
@pytest.mark.parametrize("aliased_first", [True, False])
@pytest.mark.parametrize("divide", [False, True])
def test_captured_size_zero_and_equality(suppress, aliased_first, divide):
    @helion.kernel(static_shapes=False, autotune_effort="none")
    def add_flag(x, fn):
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = x[tile] + fn(x.size(0))
        return out

    def capture(y):
        if divide:
            # The operands can cancel before a comparison sees them.
            # The cache must also respect Python's short-circuit at zero.
            def quotient(n):
                m = y.size(0)
                return 1 if m != 0 and n // m == 1 else 0

            return quotient

        def flag(n):
            m = y.size(0)
            return 1 if m != 0 and m == n else 0

        return flag

    x, other = torch.empty(8), torch.empty(12 if divide else 7)
    with (
        cpu_render_target(),
        patch.object(
            HostFunction,
            "_suppress_guards_if_profiler_enabled",
            lambda env: env.shape_env.suppress_guards(),
        )
        if suppress
        else nullcontext(),
    ):
        pair = (x, other) if aliased_first else (other, x)
        for y in (*pair, torch.empty(8), torch.empty(0), other, x):
            bound = add_flag.bind((x, capture(y)))
            assert _offset(bound) == [capture(y)(x.size(0))]


@onlyBackends(["triton", "cute"])
@skipIfRefEager("checks layout reads after a helper returned a captured alias")
def test_returned_capture_layout(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=False, autotune_effort="none")
    def read(x, fn, out):
        y = fn()
        for i in hl.grid(out.size(0)):
            out[i, 0] = y.shape[0] - x.size(0)
            out[i, 1] = y.storage_offset() - x.storage_offset()
        return out

    def capture(y):
        return lambda: y

    x = torch.empty(32)[8:16]
    other = torch.empty(32)
    out = torch.empty((2, 2), dtype=torch.int32)
    with cpu_render_target():
        bindings = {}
        for y in (x, other[16:24], other[8:15], other[16:21], x):
            args = (x, capture(y), out)
            bound = read.bind(args)
            if bound not in bindings:
                bindings[bound] = bound.to_code(bound.config_spec.default_config())
            actual = run_on_cpu(
                _get_backend(), bindings[bound], args, tmp_path, monkeypatch
            )
            expected = torch.tensor(
                (y.size(0) - x.size(0), y.storage_offset() - x.storage_offset()),
                dtype=out.dtype,
            )
            torch.testing.assert_close(actual, expected.expand_as(out))


def _captured_size_flag(x):
    return lambda: 1 if x.size(0) == 0 else 0


@onlyBackends(["triton", "cute"])
@skipIfRefEager("checks a compiled helper's zero guard")
@pytest.mark.parametrize(
    "prop",
    ["stride", "offset", "captured_size", "captured_view_stride", "captured_offset"],
)
def test_helper_zero_guard(prop, tmp_path, monkeypatch):
    def stride(x, out):
        for i in hl.grid(out.size(0)):
            out[i] = _zero_stride(x)
        return out

    def offset(x, out):
        for i in hl.grid(out.size(0)):
            out[i] = _zero_offset(x)
        return out

    def captured(flag, out):
        for i in hl.grid(out.size(0)):
            out[i] = flag()
        return out

    storage = torch.empty(24)
    if prop == "captured_size":
        inputs = (torch.empty(4), torch.empty(0), torch.empty(1))
    elif prop.endswith("stride"):
        # CuTe also keys unit stride for vectorization. Stay in its class.
        other = storage[8:] if _get_backend() == "cute" else storage[::2]
        inputs = (torch.empty(8), torch.empty(1).expand(8), other)
    else:
        inputs = (storage[8:16], storage[:8], storage[16:])

    def argument(x):
        if prop == "captured_size":
            return _captured_size_flag(x)
        if prop == "captured_view_stride":
            return lambda: 1 if torch.ops.aten.sym_stride.int(x[:], 0) == 0 else 0
        if prop == "captured_offset":
            return lambda: int(x.storage_offset() == 0)
        return x

    fn = {"stride": stride, "offset": offset}.get(prop, captured)
    kernel = helion.kernel(fn, static_shapes=False, autotune_effort="none")
    out = torch.empty(3, dtype=torch.int32)
    with (
        cpu_render_target(),
        patch.object(
            HostFunction,
            "_suppress_guards_if_profiler_enabled",
            lambda env: env.shape_env.suppress_guards(),
        )
        if prop.endswith("offset")
        else nullcontext(),
    ):
        # Exercise both directions of a zero transition.
        order = (
            (1, 0) if prop in ("captured_view_stride", "captured_offset") else (0, 1)
        )
        bindings = {}
        for expected in order:
            value = argument(inputs[expected])
            bindings[expected] = bound = kernel.bind((value, out))
            code = bound.to_code(bound.config_spec.default_config())
            actual = run_on_cpu(
                _get_backend(), code, (value, out), tmp_path, monkeypatch
            )
            torch.testing.assert_close(actual, torch.full_like(out, expected))
        assert bindings[0] is not bindings[1]
        assert kernel.bind((argument(inputs[2]), out)) is bindings[0]
        assert kernel.bind((argument(inputs[1]), out)) is bindings[1]
        if prop == "captured_size":
            # An offset or stride change alone does not affect this helper.
            assert kernel.bind((argument(storage[8:9].expand(4)), out)) is bindings[0]


@onlyBackends(["triton", "cute"])
@skipIfRefEager("checks the compiled binding selected by a retained call")
@pytest.mark.parametrize("offset", [False, True])
def test_nested_capture_zero_guard_when_initially_aliased(offset):
    @helion.kernel(static_shapes=False, autotune_effort="none")
    def add_flag(x, flag):
        out = torch.empty_like(x)
        for i in hl.tile(x.size(0)):
            out[i] = x[i] + flag()
        return out

    def nested(x):
        if offset:

            def at_start():
                return int(x.storage_offset() == 0)

            return lambda: at_start()

        def inner():
            return 1 if torch.ops.aten.sym_size.default(x)[0] == 0 else 0

        return lambda: inner()

    x = torch.empty(24)[16:] if offset else torch.empty(8)
    zero = torch.empty(8 if offset else 0)
    with (
        cpu_render_target(),
        patch.object(BoundKernel, "ensure_config_exists", _compile_observer),
    ):
        # The converter first sees the captured tensor as the argument x.
        full = add_flag(x, nested(x))
        assert _offset(full) == [0]
        assert add_flag(x, nested(torch.empty(16)[8:12])) is full
        empty = full(x, nested(zero))
        assert empty is not full
        assert _offset(empty) == [1]
        assert add_flag(x, nested(torch.empty_like(zero))) is empty
        # The unaliased trace can also publish a vector alignment guard.
        again = empty(x, nested(torch.empty(12)[8:] if offset else torch.empty(4)))
        assert _offset(again) == [0]
        assert add_flag(x, nested(x)) is again


@helion.kernel(autotune_effort="none")
def _selected_input_container(x, values: hl.constexpr, index: hl.constexpr):
    selected = values[index]
    out = torch.empty_like(x)
    for tile in hl.tile(x.numel()):
        if selected is values[0]:
            out[tile] = x[tile] + 2.0
        else:
            out[tile] = x[tile] + 5.0
    return out


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_complete_partition_keeps_specialized_source_selection():
    kernel = helion.kernel(_selected_input_container.fn, autotune_effort="none")
    x = torch.empty(17)
    left, right = tuple([4, 8]), tuple([4, 8])
    calls = [
        ((x, (left, right), 0), 2.0),
        ((x, (left, right), 1), 5.0),
        ((x, (left, left), 1), 2.0),
    ]
    with (
        cpu_render_target(),
        patch.object(BoundKernel, "ensure_config_exists", _compile_observer),
    ):
        bounds = []
        for args, expected in calls:
            bound = kernel(*args)
            assert _offset(bound) == [expected]
            bounds.append(bound)
        for (args, expected), bound in zip(calls, bounds, strict=True):
            assert kernel(*args) is bound
            assert _offset(bounds[0](*args)) == [expected]


def test_binding_anchor_witness_retains_identity_without_repr_or_equality():
    class Anchor:
        def __eq__(self, other):
            raise AssertionError("anchor equality is not a semantic identity")

        def __repr__(self):
            raise AssertionError("anchor is not persistent metadata")

    anchor = Anchor()
    reference = weakref.ref(anchor)
    specialization = RuntimeInputSpecialization(
        sources=(),
        classifier_identity="anchor",
        classifier=lambda values: True,
        binding_anchors=(anchor,),
    )
    same = RuntimeInputSpecialization(
        sources=(),
        classifier_identity="anchor",
        classifier=lambda values: True,
        binding_anchors=(anchor,),
    )
    different = RuntimeInputSpecialization(
        sources=(),
        classifier_identity="anchor",
        classifier=lambda values: True,
        binding_anchors=(Anchor(),),
    )
    assert specialization.same_binding_semantics(same)
    assert not specialization.same_binding_semantics(different)
    assert repr(specialization) == repr(different)
    del anchor, same
    gc.collect()
    assert reference() is not None
    del specialization
    gc.collect()
    assert reference() is None


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_multi_shape_keeps_selection_after_later_guard_requires_fresh_binding():
    tensor = torch.empty(17)
    shallow_args = (tensor, BooleanFragment(), FIRST)
    deep_args = (tensor, SELECTOR, FIRST)

    def compile_observer(bound, config, *, allow_print=True):
        ast.parse(bound.to_code(config))
        return lambda *args: bound

    with (
        cpu_render_target(),
        patch.object(BoundKernel, "compile_config", compile_observer),
        patch(
            "helion.runtime.kernel._canonicalize_multi_shape_device",
            return_value=torch.device("cuda", 0),
        ),
        patch("helion.runtime.kernel._current_device_index", return_value=0),
    ):
        kernel = helion.kernel(_selected_anchor.fn)
        initial = kernel.bind(shallow_args)
        probe = kernel.bind(deep_args)
        assert not initial.env.requires_fresh_binding
        assert probe.env.requires_fresh_binding
        assert (
            kernel._get_bound_kernel_cache_key(
                deep_args, kernel._base_specialization_key(deep_args)
            )
            is not None
        )
        with probe.env:
            selected = probe.config_spec.default_config()
        selected.config["block_sizes"] = [64]
        with patch.object(
            type(probe.env.backend), "autotune", return_value=selected
        ) as tune:
            assert (
                kernel.autotune_multi([deep_args], cache_tag="later-guard") == selected
            )
            assert len(kernel._fresh_selections) == 1
            assert kernel(*deep_args)._config == selected
            assert kernel(*deep_args)._config == selected
            assert tune.call_count == 1


@helion.kernel(static_shapes=False, autotune_effort="none")
def _specialized_offset(x, value: int, scale: int = 1):
    offset = hl.specialize(value)
    out = torch.empty_like(x)
    for tile in hl.tile(x.numel()):
        out[tile] = x[tile] * scale + offset
    return out


def _bind_with_fired_facts(kernel, args, *facts):
    """Bind ``args``; a binding that the bind traces has fired seed families
    with ``facts`` (``CACHE_SPECIALIZATION_FACTS``), beside what its backend
    registers."""
    with patch(
        "helion.runtime.kernel.compiler_seed_specialization_facts",
        return_value=frozenset(facts),
    ):
        return kernel.bind(args)


@onlyBackends(["triton", "cute"])
@pytest.mark.parametrize("route", ["canonical", "alias", "alias-after-canonical"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_later_binding_keys_its_signature_on_its_compiler_facts(route):
    """The first binding of a signature does not register the exact metadata
    of its inputs, and one of another ``hl.specialize``d value does: its
    seeds and its code are for their sizes and strides.  That one must not
    serve inputs of another size, by the full signature or by the one that
    leaves the default out, and the first binding keeps its place for the
    inputs that it was bound with."""
    kernel = helion.kernel(
        _specialized_offset.fn, static_shapes=False, autotune_effort="none"
    )
    short, long = torch.empty(8), torch.empty(16)
    full = (1,) if route == "canonical" else ()
    first = (1,) if route != "alias" else ()
    with cpu_render_target():
        plain = _bind_with_fired_facts(kernel, (short, 0, *first))
        keyed = _bind_with_fired_facts(
            kernel, (short, 1, *first), "input_tensor_metadata"
        )
        assert keyed is not plain
        assert kernel.bind((short, 0, *full)) is plain
        assert kernel.bind((short, 1, *full)) is keyed
        other = _bind_with_fired_facts(
            kernel, (long, 1, *full), "input_tensor_metadata"
        )
        assert other is not keyed
        assert kernel.bind((long, 1, *full)) is other
        assert kernel.bind((short, 1, *full)) is keyed
        assert kernel.bind((short, 0, *full)) is plain
    # Every key that the cache holds is one of its signature's schema.
    schemas = kernel._compiler_seed_specialize_extra
    assert "input_tensor_metadata" in {
        extractor.fact for extractor in schemas[keyed._base_spec_key]
    }
    for key in kernel._bound_kernels:
        assert [fact for fact, _ in key.compiler_seed_results] == [
            extractor.fact for extractor in schemas[key.specialization_key]
        ]


_DEFAULT_INPUT = torch.empty(8)


@helion.kernel(static_shapes=False, autotune_effort="none")
def _offset_of_default(value: int, x=_DEFAULT_INPUT):
    offset = hl.specialize(value)
    out = torch.empty_like(x)
    for tile in hl.tile(x.numel()):
        out[tile] = x[tile] + offset
    return out


@onlyBackends(["triton", "cute"])
@pytest.mark.parametrize("first", [(), ("device_num_sm",)])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_omitted_default_signature_reads_compiler_facts_with_its_defaults(first):
    """The call leaves out its only tensor, a default.  The SM count of its
    device and the metadata of its inputs are read from the arguments with
    their defaults, whether the first binding of the signature registers
    them or a later one.  A tensor keys differently once it is resized, so
    the call is keyed as the one that passes it, under one key."""
    kernel = helion.kernel(
        _offset_of_default.fn, static_shapes=False, autotune_effort="none"
    )
    facts = ("device_num_sm", "input_tensor_metadata")
    with cpu_render_target():
        plain = _bind_with_fired_facts(kernel, (0,), *first)
        keyed = _bind_with_fired_facts(kernel, (1,), *facts)
        assert keyed is not plain
        assert kernel.bind((0,)) is plain
        assert kernel.bind((1,)) is keyed
        assert kernel.bind((1, _DEFAULT_INPUT)) is keyed
        assert kernel.bind((1, torch.empty(16))) is not keyed
        # A call reads the facts of its binding with the defaults as well,
        # through the kernel and on the binding itself.
        with patch.object(BoundKernel, "ensure_config_exists", _compile_observer):
            assert kernel(1) is keyed
            assert keyed(1) is keyed
            assert plain(1) is keyed
            assert kernel(0) is plain
    keys = [key for key, bound in kernel._bound_kernels.items() if bound is keyed]
    assert len(keys) == 1
    assert set(facts) <= {fact for fact, _ in keys[0].compiler_seed_results}
    assert not kernel._specialization_aliases


_DEFAULT_DEVICE = torch.device("cpu")


@helion.kernel(
    static_shapes=False,
    autotune_effort="none",
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def _offset_on_default_device(value: int, device: torch.device = _DEFAULT_DEVICE):
    offset = hl.specialize(value)
    out = torch.zeros([8], device=device)
    for tile in hl.tile(out.numel()):
        out[tile] = out[tile] + offset
    return out


@onlyBackends(["triton", "cute"])
@pytest.mark.parametrize("first", [(), ("device_num_sm",)])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_alias_reads_the_device_of_its_compiler_facts_from_its_defaults(first):
    """The call leaves out its device, a default that keys the same in
    every call, so its signature is an alias of the one with the default.
    The SM count of that device is read from the arguments with the
    default, as the extras of an alias are: the arguments as given name no
    device."""
    kernel = helion.kernel(
        _offset_on_default_device.fn,
        static_shapes=False,
        autotune_effort="none",
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    with cpu_render_target():
        plain = _bind_with_fired_facts(kernel, (0,), *first)
        keyed = _bind_with_fired_facts(kernel, (1,), "device_num_sm")
        assert keyed is not plain
        assert kernel.bind((0,)) is plain
        assert kernel.bind((1,)) is keyed
        assert kernel.bind((1, _DEFAULT_DEVICE)) is keyed
        with patch.object(BoundKernel, "ensure_config_exists", _compile_observer):
            assert kernel(1) is keyed
            assert keyed(1) is keyed
            assert kernel(0) is plain
    # The key without the default holds what the key with it does.
    assert len(kernel._specialization_aliases) == 1
    keys = [key for key, bound in kernel._bound_kernels.items() if bound is keyed]
    assert len(keys) == 2
    assert len({key.compiler_seed_results for key in keys}) == 1
    assert "device_num_sm" in {fact for fact, _ in keys[0].compiler_seed_results}


def _add_one_to_default(default, **settings):
    """A kernel that adds one to a tensor which it has as a default."""

    def add_one(anchor, x=default):
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = x[tile] + 1
        return out

    return helion.kernel(add_one, autotune_effort="none", **settings)


@onlyBackends(["triton", "cute"])
@pytest.mark.parametrize("static_shapes", [True, False])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_call_is_keyed_on_a_tensor_default_that_it_leaves_out(static_shapes):
    """The call leaves out a tensor, a default, which is then resized in
    place.  The call must get the binding of the tensor as it is now, as
    the call that passes the default does: a static-shape binding is traced
    for its sizes, and a dynamic-shape one that registers the exact
    metadata of its inputs generates code for them.  The second and third
    calls of each size go by the prepared call and the dispatch cache."""
    default = torch.empty(8)
    kernel = _add_one_to_default(default, static_shapes=static_shapes)
    anchor = torch.empty(4)

    def traced_size(bound):
        return int(bound.fake_args[1].size(0)) if static_shapes else None

    with (
        cpu_render_target(),
        patch.object(BoundKernel, "ensure_config_exists", _compile_observer),
        patch(
            "helion.runtime.kernel.compiler_seed_specialization_facts",
            return_value=frozenset({"input_tensor_metadata"}),
        ),
    ):
        first = kernel(anchor)
        assert kernel(anchor) is first
        assert kernel._prepared_call is not None
        kernel._prepared_call = None
        assert kernel(anchor) is first
        assert kernel.bind((anchor,)) is first
        assert kernel.bind((anchor, default)) is first
        default.resize_(16)
        resized = kernel(anchor)
        assert resized is not first
        assert traced_size(first) == (8 if static_shapes else None)
        assert traced_size(resized) == (16 if static_shapes else None)
        assert kernel(anchor) is resized
        kernel._prepared_call = None
        assert kernel(anchor) is resized
        assert kernel.bind((anchor,)) is resized
        assert kernel.bind((anchor, default)) is resized
        full_key = kernel.specialization_key((anchor, default))
        for arguments in ((anchor,), [anchor], [anchor, default]):
            assert kernel.specialization_key(arguments) == full_key
        # A call on the binding that leaves the default out is the call
        # that passes it as well: once the binding has a prepared call of
        # its own (where the kernel keys extras), it does not bind again.
        assert resized(anchor) is resized
        with patch.object(
            kernel, "bind", side_effect=AssertionError("the call bound again")
        ):
            assert resized(anchor) is resized
            assert resized(anchor, default) is resized
        default.resize_(8)
        assert kernel(anchor) is first
        assert kernel.bind((anchor,)) is first
    assert not kernel._specialization_aliases
    assert set(kernel._bound_kernels.values()) == {first, resized}


def _rebound_offset():
    """A function that adds what its cell holds, and what rebinds the cell."""
    offset = 1

    def add(value):
        return value + offset

    def rebind(value):
        nonlocal offset
        offset = value

    return add, rebind


@onlyBackends(["triton", "cute"])
@pytest.mark.parametrize("default", ["list", "closure", "kwdefaults", "holder"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_call_is_keyed_on_a_default_that_changes_in_place(default):
    """A list default that grows, a function default whose cell is rebound
    and one whose own keyword default is replaced key differently
    afterwards, as a resized tensor does.  So does a function default with
    a default of its own that holds a function whose cell is rebound: the
    key of the call that passes it reads what such a holder holds
    (``_constant_key``).  The call that leaves the default out gets the
    binding of the call that passes it, before the change and after."""
    if default == "holder":
        read, rebind = _rebound_offset()

        def add(value, table=(read,)):
            return table[0](value)

        def change():
            rebind(2.5)

        def apply(x, add=add):
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = add(x[tile])
            return out

    elif default == "kwdefaults":

        def add(value, *, offset=1):
            return value + offset

        def change():
            add.__kwdefaults__["offset"] = 2

        def apply(x, add=add):
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = add(x[tile])
            return out

    elif default == "list":
        offsets = [1, 2]

        def change():
            offsets.append(3)

        def apply(x, offsets=offsets):
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] + offsets[0]
            return out

    else:
        add, rebind = _rebound_offset()

        def change():
            rebind(2.5)

        def apply(x, add=add):
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = add(x[tile])
            return out

    kernel = helion.kernel(apply, autotune_effort="none")
    x = torch.empty(16)
    (value,) = apply.__defaults__
    with (
        cpu_render_target(),
        patch.object(BoundKernel, "ensure_config_exists", _compile_observer),
    ):
        first = kernel(x)
        assert kernel(x) is first
        assert kernel.bind((x,)) is first
        assert kernel.bind((x, value)) is first
        change()
        changed = kernel(x)
        assert changed is not first
        assert kernel(x) is changed
        assert kernel.bind((x,)) is changed
        assert kernel.bind((x, value)) is changed
    assert not kernel._specialization_aliases


def test_default_whose_key_is_fixed_keeps_its_alias():
    """Which defaults a call can leave out under a signature of its own:
    those that give the signature the same part in every call.  The count
    is of the arguments below which a call leaves another kind out."""
    is_fixed = _default_key_is_fixed
    add, _rebind = _rebound_offset()
    for value in (
        1,
        2.5,
        True,
        "mean",
        None,
        torch.float32,
        torch.device("cpu"),
        torch.device("cuda", 1),
        (1, (2.5, None)),
        torch.add,
        lambda value: value + 1,
        # A Helion API function keys by itself, as a builtin does.
        hl.atomic_add,
        (1, (hl.atomic_add,)),
    ):
        assert is_fixed(value), value
    for value in (
        torch.empty(2),
        torch.nn.Parameter(torch.empty(2)),
        [1],
        {"a": 1},
        (1, [2]),
        torch.device("cuda"),
        add,
        lambda value, offset=1: value + offset,
        lambda value, *, offset=1: value + offset,
        (1, lambda value, offset=1: value + offset),
        BooleanFragment(),
    ):
        assert not is_fixed(value), value

    # A function among its own defaults has defaults, and that is all that
    # is asked of it.
    def fallback(value, *, other=None):
        return value

    fallback.__kwdefaults__["other"] = fallback
    assert not is_fixed(fallback)

    def fixed(x, scale=2.0, epilogue=lambda value: value, dims=(0, 1)):
        return x

    def mixed(x, scale=2.0, bias=torch.empty(2), mode="mean"):  # noqa: B008
        return x

    assert helion.kernel(fixed)._keyed_default_args == 0
    assert helion.kernel(mixed)._keyed_default_args == 3

    # Of the defaults that keep a signature of their own, a function is the
    # one whose part of the key an assignment can replace: its code
    # object.  The kernel records each with its position, through the
    # tuples of a tuple default, and once for a parameter however many
    # places of its default hold the function, in the order of the first
    # of them; not a builtin, which has none, not a Helion API function,
    # which keys by itself, and not a function at a constexpr parameter,
    # whose key holds the function by its identity.  A kernel without
    # such a default records nothing.
    def plain(value):
        return value

    def other(value):
        return value

    pair = (plain, other)

    def coded(
        x,
        epilogue=plain,
        hooks=(1, (plain, torch.add, hl.atomic_add)),
        fold: hl.constexpr = plain,
        update=hl.atomic_add,
        held_twice=(pair, other, (pair, plain)),
    ):
        return x

    assert helion.kernel(coded)._default_codes == (
        (1, plain, plain.__code__),
        (2, plain, plain.__code__),
        (5, plain, plain.__code__),
        (5, other, other.__code__),
    )
    assert helion.kernel(coded)._keyed_default_args == 0
    assert helion.kernel(mixed)._default_codes == ()


def test_classifying_a_default_runs_no_code_of_its_class():
    """The defaults are classified where the kernel is made, also those that
    every call passes, so the reading asks a default for nothing that its
    class answers.  A class is compared by identity: its ``==`` is its
    metaclass's.  And the cells and the defaults of a function default are
    not asked for their length or their truth where they are of a subclass
    of tuple or dict.  Such defaults are of the changing kind."""

    class Meta(type):
        def __eq__(cls, other):
            raise AssertionError("the class was compared")

        def __hash__(cls):
            raise AssertionError("the class was hashed")

    class Odd(metaclass=Meta):
        pass

    class Loud(tuple):
        __slots__ = ()

        def __len__(self):
            raise AssertionError("the tuple was asked for its length")

        def __bool__(self):
            raise AssertionError("the tuple was asked for its truth")

    class LoudDict(dict):
        def __len__(self):
            raise AssertionError("the dict was asked for its length")

        def __bool__(self):
            raise AssertionError("the dict was asked for its truth")

    def with_defaults(value, offset=1):
        return value + offset

    def with_keyword_defaults(value, *, offset=1):
        return value + offset

    def captures():
        return odd

    odd = Odd()
    with_defaults.__defaults__ = Loud((1,))
    with_keyword_defaults.__kwdefaults__ = LoudDict(offset=1)
    with_cells = types.FunctionType(
        captures.__code__,
        captures.__globals__,
        "with_cells",
        None,
        Loud(captures.__closure__),
    )
    assert type(with_cells.__closure__) is Loud
    for default in (odd, (1, odd), with_defaults, with_keyword_defaults, with_cells):
        assert not _default_key_is_fixed(default)

    # The mark of an API function is an entry of the function's ``__dict__``,
    # where the caller can have put a key that compares as it likes.
    class Key:
        def __hash__(self):
            return hash("_helion_api_function")

        def __eq__(self, other):
            raise AssertionError("the key was compared")

    def with_key(value):
        return value

    with_key.__dict__[Key()] = with_key
    assert _default_key_is_fixed(with_key)
    assert list(_default_functions((1, with_key))) == [with_key]

    # And a function that has the mark stays an API function beside such
    # keys: fixed although it has cells, and not recorded.
    compared = []

    class Counted:
        def __hash__(self):
            return hash("_helion_api_function")

        def __eq__(self, other):
            compared.append(other)
            return False

    def marked():
        return odd

    marked.__dict__[Counted()] = None
    marked.__dict__[1] = None
    marked._helion_api_function = marked
    compared.clear()
    assert marked.__closure__
    assert _default_key_is_fixed(marked)
    assert list(_default_functions((marked, with_key))) == [with_key]
    assert compared == []

    # What holds nothing is fixed: no defaults, and the empty ones.
    def plain(value):
        return value

    assert _default_key_is_fixed(plain)
    plain.__defaults__ = ()
    plain.__kwdefaults__ = {}
    assert _default_key_is_fixed(plain)

    def add_one(x, odd=odd, add=with_defaults, then=with_key):
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = x[tile] + 1
        return out

    kernel = helion.kernel(add_one, autotune_effort="none")
    assert kernel._keyed_default_args == 3
    assert kernel._default_codes == (
        (2, with_defaults, with_defaults.__code__),
        (3, with_key, with_key.__code__),
    )


def test_specialization_key_of_arguments_whose_iteration_does_not_end():
    """``Kernel.specialization_key`` takes its arguments as a tuple before
    it counts them, and the iteration of the caller's sequence is its
    class's.  One that does not end is the refusal of the arguments, as
    where the key reads them."""

    class Endless(list):
        def __iter__(self):
            return iter(self)

    def add_one(x, scale=2):
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = x[tile] * scale
        return out

    kernel = helion.kernel(add_one, autotune_effort="none")
    x = torch.empty(8)
    hash(kernel.specialization_key([x]))
    with pytest.raises(
        TypeError,
        match="unsupported arguments of kernel 'add_one': one of them holds "
        "itself or holds a value that does",
    ) as raised:
        kernel.specialization_key(Endless([x]))
    assert isinstance(raised.value.__cause__, RecursionError)


@onlyBackends(["triton", "cute"])
@pytest.mark.parametrize("fixed", [True, False])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_default_nested_past_the_recursion_limit_is_refused_at_its_bind(fixed):
    """The defaults are classified, and the functions among them recorded,
    where the kernel is made, by loops: a tuple default that is nested
    deeper than Python's recursion limit decorates, and a call that leaves
    it out is refused by the name of its parameter where its bind keys the
    default.  Such a default of the fixed kind leaves the call a signature
    of its own, which has a key; one of the changing kind, a list at the
    bottom, is refused by ``specialization_key`` as well, which keys the
    call with its defaults."""

    def plain(value):
        return value

    depth = sys.getrecursionlimit() + 100
    deep: object = (2, plain) if fixed else [2]
    for _ in range(depth):
        deep = (deep,)
    assert _default_key_is_fixed(deep) is fixed

    def add_one(x, nested=deep):
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = x[tile] + 1
        return out

    kernel = helion.kernel(add_one, autotune_effort="none")
    refusal = (
        "unsupported argument 'nested' of kernel 'add_one': it holds itself "
        "or holds a value that does, or it is nested too deep to read"
    )
    x = torch.empty(16)
    if fixed:
        assert kernel._keyed_default_args == 0
        assert kernel._default_codes == ((1, plain, plain.__code__),)
        hash(kernel.specialization_key((x,)))
    else:
        assert kernel._keyed_default_args == 2
        assert kernel._default_codes == ()
        with pytest.raises(TypeError, match=refusal):
            kernel.specialization_key((x,))
    with cpu_render_target():
        with pytest.raises(TypeError, match=refusal) as raised:
            kernel.bind((x,))
        assert isinstance(raised.value.__cause__, RecursionError)
        with pytest.raises(TypeError, match=refusal):
            kernel(x)


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_default_that_shares_its_tuples_is_read_once_for_each_tuple():
    """A tuple default whose tuples each hold the one before twice has 41
    tuples, and 2 ** 40 paths to what the first of them holds.  The
    defaults are classified, and the functions among them recorded, where
    the kernel is made and again for a call that leaves a default out,
    whose own signature holds nothing of a default of the fixed kind.
    Both read each tuple once: the kernel is made, and the call is keyed,
    in the time of the tuples and not of the paths, and a function that
    such a default holds is recorded once.  (A key that holds such a
    default reads it by path: ``KNOWN_GAPS.md``,
    ``shared-holders-keyed-per-path``.)"""

    def plain(value):
        return value

    numbers: object = (1, 2.5)
    functions: object = (plain, torch.add)
    for _ in range(40):
        numbers = (numbers, numbers)
        functions = (functions, functions)
    assert _default_key_is_fixed(numbers)
    assert _default_key_is_fixed(functions)
    # A list that is read behind the shared tuples.
    assert not _default_key_is_fixed(([1], numbers))

    def add_one(x, numbers=numbers, functions=functions):
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = x[tile] + 1
        return out

    kernel = helion.kernel(add_one, autotune_effort="none")
    record = ((2, plain, plain.__code__),)
    assert kernel._keyed_default_args == kernel._count_keyed_default_args() == 0
    assert kernel._default_codes == kernel._read_default_codes() == record
    x = torch.empty(16)
    assert kernel._default_codes_hold(1)
    assert kernel.specialization_key((x,)) == kernel._base_specialization_key((x,))


def _update_with(out, x, update=hl.atomic_add):
    for tile in hl.tile(x.size(0)):
        update(out, [tile], x[tile])
    return out


@onlyBackends(["triton", "cute"])
@pytest.mark.parametrize("static_shapes", [True, False])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_call_that_leaves_an_api_function_out_keeps_its_alias(static_shapes):
    """A Helion API function keys by itself and the trace takes it as it
    is, so it is a default of the fixed kind, although it has cells, its
    decorator's: a call that leaves it out keeps a signature of its own
    and an alias to the binding of the call that passes it, and the kernel
    records no code object for it.  That binding's record of the exact
    metadata of its inputs holds the two tensors and nothing of the
    function, whose cells hold the function itself."""
    kernel = helion.kernel(
        _update_with, autotune_effort="none", static_shapes=static_shapes
    )
    assert kernel._keyed_default_args == 0
    assert kernel._default_codes == ()
    out, x = torch.zeros(16), torch.empty(16)
    with (
        cpu_render_target(),
        patch.object(BoundKernel, "ensure_config_exists", _compile_observer),
    ):
        short = kernel(out, x)
        assert kernel(out, x) is short
        assert kernel.bind((out, x)) is short
        assert kernel.bind((out, x, hl.atomic_add)) is short
        assert kernel.bind((out, x, hl.atomic_max)) is not short
    (alias,) = kernel._specialization_aliases.values()
    assert alias.canonical_signature == short._base_spec_key
    assert alias.trailing_defaults == (hl.atomic_add,)
    assert short._bind_input_tensor_metadata == (
        None
        if static_shapes
        else (
            ((("sequence", tuple, 0),), (16,), (1,)),
            ((("sequence", tuple, 1),), (16,), (1,)),
        )
    )


@onlyBackends(["triton", "cute"])
@pytest.mark.parametrize("keyed", [False, True])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_function_default_given_defaults_before_the_first_call(keyed):
    """The function that a kernel has as a default gets a default of its
    own after the kernel is made and before its first call, which needs
    it.  The bind of that call classifies the default as it is then, and
    the call follows a later change of it.  That first call is launched
    and published with its defaults too: a key function of the kernel
    takes all its arguments."""

    def add(value, *, offset=0):
        return value + offset

    add.__kwdefaults__.clear()

    def apply(x, add=add):
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = add(x[tile])
        return out

    kernel = helion.kernel(
        apply,
        autotune_effort="none",
        **({"key": lambda x, add: 0} if keyed else {}),
    )
    assert kernel._keyed_default_args == 0
    x = torch.empty(16)
    with (
        cpu_render_target(),
        patch.object(BoundKernel, "ensure_config_exists", _compile_observer),
    ):
        add.__kwdefaults__["offset"] = 1
        first = kernel(x)
        assert _offset(first) == [1]
        assert kernel(x) is first
        add.__kwdefaults__["offset"] = 2
        changed = kernel(x)
        assert _offset(changed) == [2]
        assert kernel(x) is changed
        assert kernel.bind((x,)) is changed
        assert kernel.bind((x, add)) is changed
    assert not kernel._specialization_aliases


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_call_follows_bind_once_a_function_default_has_defaults():
    """A function default without defaults of its own is called with all
    its arguments, and a call that leaves it out has a signature of its
    own and a prepared call.  Once the function is given a default, a bind
    of that call reads it and gives the binding of the call that passes
    the function, whose key holds the default.  The call gets that binding
    from then on, from the kernel and from the first binding, not the one
    of a prepared call that was built before, and builds no fast path
    from the arguments that it gives."""

    def add(value, offset):
        return value + 2 * offset

    def apply(x, add=add):
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = add(x[tile], 1)
        return out

    kernel = helion.kernel(apply, autotune_effort="none", static_shapes=False)
    x = torch.empty(16)
    with (
        cpu_render_target(),
        patch.object(BoundKernel, "ensure_config_exists", _compile_observer),
        # The kernel keys extras, so that a binding has a prepared call of
        # its own and sends a call to the binding of its arguments.
        patch(
            "helion.runtime.kernel.compiler_seed_specialization_facts",
            return_value=frozenset({"input_tensor_metadata"}),
        ),
    ):
        first = kernel(x)
        assert kernel(x) is first
        assert kernel._prepared_call is not None
        assert first(x) is first
        assert first._direct_prepared_call is not None
        assert len(kernel._specialization_aliases) == 1
        add.__defaults__ = (5,)
        assert kernel(x) is first
        changed = kernel.bind((x,))
        assert changed is not first
        assert _offset(first) == _offset(changed) == [2]
        assert kernel._keyed_default_args == 2
        assert kernel(x) is changed
        assert kernel(x) is changed
        assert kernel.bind((x, add)) is changed
        assert first(x) is changed
        assert first(x, add) is changed
        # A call that set out before that bind comes to publish itself
        # with the arguments that it gave.
        entry = kernel._fast_dispatch_key_and_guards((x,))
        assert entry is not None
        assert kernel._prepare_dispatch_entry((x,), first, entry) is None
        # ``specialization_key`` reads the defaults outside a bind.  It
        # holds the bind lock from the reading to what it writes, so that
        # it cannot write an older count over the one of a bind between.
        held = []
        count = kernel._count_keyed_default_args

        def counted():
            def probe():
                free = kernel._bind_lock.acquire(blocking=False)
                if free:
                    kernel._bind_lock.release()
                held.append(not free)

            thread = threading.Thread(target=probe)
            thread.start()
            thread.join()
            return count()

        with patch.object(kernel, "_count_keyed_default_args", counted):
            assert kernel.specialization_key((x,)) == kernel.specialization_key(
                (x, add)
            )
        assert held == [True]


def _applies_a_function_default():
    """A kernel function that applies a function which it has as a default,
    that function, and one whose code adds another constant."""

    def add(value):
        return value + 1

    def add_two(value):
        return value + 2

    def apply(x, add=add):
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = add(x[tile])
        return out

    return apply, add, add_two


@onlyBackends(["triton", "cute"])
@pytest.mark.parametrize("route", ["prepared", "bind", "dispatch"])
@skipIfRefEager("observes the code of the selected binding")
def test_incoming_marker_changes_an_omitted_function_on_a_cache_hit(route):
    apply, add, add_two = _applies_a_function_default()

    class ChangeDefault:
        reads = 0

        def __iter__(self):
            self.reads += 1
            if self.reads == (2 if route == "dispatch" else 1):
                add.__code__ = add_two.__code__
                y._dynamo_static_indices = set()
            return iter(())

    kernel = helion.kernel(apply, autotune_effort="none", static_shapes=True)
    x, y = torch.empty(16), torch.empty(16)
    x._dynamo_static_indices = set()
    y._dynamo_static_indices = marker = ChangeDefault()
    with (
        cpu_render_target(),
        patch.object(BoundKernel, "ensure_config_exists", _compile_observer),
    ):
        first = kernel(x)
        assert _offset(first) == [1]
        prepared = kernel._prepared_call
        assert prepared is not None
        assert prepared.matches(kernel, (x,))
        assert not prepared.matches(kernel, (y,))
        assert marker.reads == 0
        changed = kernel.bind((y,)) if route == "bind" else kernel(y)
        assert add.__code__ is add_two.__code__
        assert marker.reads == (2 if route == "dispatch" else 1)
        assert changed is not first
        assert _offset(changed) == [2]
        assert kernel.bind((y, add)) is changed
        assert kernel(x) is changed


@onlyBackends(["triton", "cute"])
@pytest.mark.parametrize("route", ["bind", "dispatch"])
@skipIfRefEager("observes the code of the selected binding")
def test_custom_key_changes_an_omitted_function_on_a_cache_hit(route):
    apply, add, add_two = _applies_a_function_default()
    armed = False

    def key(x, *defaults):
        nonlocal armed
        if armed:
            armed = False
            add.__code__ = add_two.__code__
        return 0

    kernel = helion.kernel(apply, autotune_effort="none", static_shapes=True, key=key)
    x = torch.empty(16)
    with (
        cpu_render_target(),
        patch.object(BoundKernel, "ensure_config_exists", _compile_observer),
    ):
        first = kernel(x)
        armed = True
        changed = kernel.bind((x,)) if route == "bind" else kernel(x)
        assert not armed
        assert changed is not first
        assert _offset(changed) == [2]
        assert kernel.bind((x, add)) is changed
        assert kernel(x) is changed


@onlyBackends(["triton", "cute"])
@pytest.mark.parametrize("route", ["keyed", "capture"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_dispatch_cache_follows_the_code_of_a_function_default(route):
    """The fast key of a call that leaves a function default out holds
    nothing of the function.  Two routes launch what the dispatch cache
    holds under that key without a prepared call and without the alias of
    the call: the direct dispatch of a kernel with a ``key=`` function,
    and every hit under capture.  ``Kernel.__call__`` compares the code
    object that the entries are of (``Kernel._default_codes``) ahead of
    the cache, so that after an assignment to ``__code__`` the call goes
    on to a bind of the new code; and the bind that reads the new code
    takes the entries of the old one out, which a call under capture
    would launch once the record is of the new code."""
    apply, add, add_two = _applies_a_function_default()
    kernel = helion.kernel(
        apply,
        autotune_effort="none",
        static_shapes=True,
        **({"key": lambda x, add=None: 0} if route == "keyed" else {}),
    )
    x = torch.empty(16)

    def call():
        with (
            patch.object(torch.compiler, "is_compiling", return_value=True)
            if route == "capture"
            else nullcontext()
        ):
            return kernel(x)

    with (
        cpu_render_target(),
        patch.object(BoundKernel, "ensure_config_exists", _compile_observer),
    ):
        first = kernel(x)
        assert kernel(x) is first
        # The dispatch cache serves the call.  (The CuTe backend keys an
        # extra that capture cannot read, so that a call under capture
        # binds for itself there, before the assignment and after; every
        # other backend this test runs under serves it, TileIR as Triton.)
        served = route == "keyed" or _get_backend() != "cute"
        with (
            patch.object(
                kernel, "bind", side_effect=AssertionError("the call bound again")
            )
            if served
            else nullcontext()
        ):
            assert (call() is first) is served
        add.__code__ = add_two.__code__
        changed = call()
        assert changed is not first
        assert _offset(first) == [1]
        assert _offset(changed) == [2]
        # (Under capture a bind is of the one call.)
        assert changed._cache_managed is (route == "keyed")
        renewed = kernel.bind((x,))
        assert _offset(renewed) == [2]
        assert kernel.bind((x, add)) is renewed
        again = call()
        assert again is not first
        assert _offset(again) == [2]
        if route == "keyed":
            assert changed is renewed is again


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_call_on_a_binding_follows_the_code_of_a_function_default():
    """A binding has a prepared call of its own for the call that leaves a
    function default out, where the kernel keys extras.  After an
    assignment to the ``__code__`` of that function it no longer matches
    (``Kernel._default_codes``), and the call goes to the binding that the
    kernel gives its arguments, the one of the new code, as the call that
    passes the function does.  Until a bind has read the new code, the key
    of the call is the key of all its arguments, and no fast path is built
    for the binding of the old code.  The bind that reads it takes every
    binding of the old code from under the key of the arguments as given:
    the one of another size as well, which that bind does not replace."""
    apply, add, add_two = _applies_a_function_default()
    kernel = helion.kernel(apply, autotune_effort="none", static_shapes=False)
    x = torch.empty(16)
    with (
        cpu_render_target(),
        patch.object(BoundKernel, "ensure_config_exists", _compile_observer),
        # The kernel keys extras, so that a binding has a prepared call of
        # its own and sends a call to the binding of its arguments.
        patch(
            "helion.runtime.kernel.compiler_seed_specialization_facts",
            return_value=frozenset({"input_tensor_metadata"}),
        ),
    ):
        first = kernel(x)
        assert kernel(x) is first
        assert first(x) is first
        assert first._direct_prepared_call is not None
        with patch.object(
            kernel, "bind", side_effect=AssertionError("the call bound again")
        ):
            assert first(x) is first
        # (Dynamic shapes: one signature, and the exact sizes in its key.)
        wider = torch.empty(32)
        first_wider = kernel.bind((wider,))
        assert first_wider is not first
        assert first_wider._base_spec_key == first._base_spec_key
        assert kernel.specialization_key((x,)) != kernel.specialization_key((x, add))
        add.__code__ = add_two.__code__
        assert kernel.specialization_key((x,)) == kernel.specialization_key((x, add))
        entry = kernel._fast_dispatch_key_and_guards((x,))
        assert entry is not None
        assert kernel._prepare_dispatch_entry((x,), first, entry) is None
        changed = first(x)
        assert changed is not first
        assert _offset(first) == [1]
        assert _offset(changed) == [2]
        assert first(x, add) is changed
        assert kernel(x) is changed
        assert kernel.bind((x,)) is changed
        changed_wider = kernel.bind((wider,))
        assert changed_wider is not first_wider
        assert _offset(changed_wider) == [2]
        assert kernel.bind((wider, add)) is changed_wider
        # The call has a key of its own again, with the alias of the new
        # code, and the binding of that code has its fast path.
        assert kernel.specialization_key((x,)) != kernel.specialization_key((x, add))
        (alias,) = kernel._specialization_aliases.values()
        assert alias.canonical_signature == changed._base_spec_key
        entry = kernel._fast_dispatch_key_and_guards((x,))
        assert entry is not None
        assert kernel._prepare_dispatch_entry((x,), changed, entry) is not None


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_cached_binding_writes_nothing_for_a_default_that_changed():
    """``Kernel._cached_binding`` answers, behind a launch, what ``_bind``
    would return from the cache, and makes and writes nothing.  ``_bind``
    first reads the defaults of a call that leaves one out: it renews the
    record of a function default whose code object is another by now
    (``_renew_default_codes``), and it binds the call with its defaults
    where one of them keys differently by now
    (``_read_keyed_default_args``).  For such arguments the cached binding
    is None, not the binding that the key of the arguments as given still
    finds, and the record, the count, the aliases and the generation are
    left as they were."""
    apply, add, add_two = _applies_a_function_default()
    kernel = helion.kernel(apply, autotune_effort="none", static_shapes=False)
    x = torch.empty(16)
    with (
        cpu_render_target(),
        patch.object(BoundKernel, "ensure_config_exists", _compile_observer),
    ):
        first = kernel(x)
        assert kernel._cached_binding((x,)) is first
        assert kernel._cached_binding((x, add)) is first

        def state():
            return (
                kernel._default_codes,
                kernel._keyed_default_args,
                kernel._specialization_generation,
                dict(kernel._specialization_aliases),
                dict(kernel._bound_kernels),
            )

        add.__code__ = add_two.__code__
        before = state()
        assert kernel._cached_binding((x,)) is None
        assert state() == before
        changed = kernel.bind((x,))
        assert changed is not first
        assert _offset(changed) == [2]
        assert kernel._cached_binding((x,)) is changed
        # A default that keys differently by now: the function default is
        # given a default of its own.
        add.__defaults__ = (5,)
        before = state()
        assert kernel._keyed_default_args == 0
        assert kernel._count_keyed_default_args() == 2
        assert kernel._cached_binding((x,)) is None
        assert state() == before
        assert kernel._cached_binding((x, add)) is None
        rebound = kernel.bind((x,))
        assert kernel._keyed_default_args == 2
        assert kernel._cached_binding((x, add)) is rebound


@onlyBackends(["triton", "cute"])
@pytest.mark.parametrize("fast_path", ["binding", "kernel"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_schema_that_a_new_default_code_took_comes_back_with_a_generation(fast_path):
    """The bind that reads another code object of a function default takes
    the schema of every signature that leaves the function out, and each
    is without one until its own next bind.  A call of another such
    signature that is past its bind and its launch on a second thread
    computes its fast key meanwhile, from no schema: without the value
    that the kernel specializes, and without a guard for it.  The bind
    that publishes the schema again advances the generation
    (``Kernel._renewed_signatures``), so that no prepared call is built
    from that key, the binding's own or the kernel's.  One that was would
    serve a call that differs in the specialized value alone."""

    def add(value):
        return value + 1

    def apply(x, n, add=add):
        n = hl.specialize(n)
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = add(x[tile]) + n
        return out

    kernel = helion.kernel(apply, autotune_effort="none", static_shapes=True)
    x, wider = torch.empty(8), torch.empty(16)
    launched, renewed = threading.Event(), threading.Event()
    prepare = BoundKernel._prepare_direct_call
    results = []

    def hold():
        launched.set()
        assert renewed.wait(60)

    def held_prepare(self, args):
        # The second thread has bound and launched its call.  It is held
        # ahead of the fast key of its binding's own prepared call, or
        # behind that and ahead of the fast key of the kernel's.
        held = threading.current_thread() is second
        if held and fast_path == "binding":
            hold()
        prepare(self, args)
        if held and fast_path == "kernel":
            hold()

    def call():
        try:
            results.append(kernel(wider, 3))
        finally:
            launched.set()

    second = threading.Thread(target=call)
    with (
        cpu_render_target(),
        patch.object(BoundKernel, "ensure_config_exists", _compile_observer),
    ):
        first = kernel(x, 3)
        assert kernel(x, 3) is first
        with patch.object(BoundKernel, "_prepare_direct_call", held_prepare):
            second.start()
            try:
                assert launched.wait(60)
                # An equal code object that is another object, as a reload
                # of a module assigns: the bind of the first size reads it,
                # and finds its binding again.
                add.__code__ = add.__code__.replace()
                assert kernel(x, 3) is first
            finally:
                renewed.set()
                second.join()
        (of_3,) = results
        assert _offset(of_3) == [1, 3]
        of_5 = kernel(wider, 5)
        assert _offset(of_5) == [1, 5]
        assert of_3(wider, 5) is of_5
        assert kernel(wider, 3) is of_3
        assert of_5(wider, 3) is of_3
        assert kernel.bind((wider, 5)) is of_5
        # Each signature has its schema again, and none is left to come.
        assert not kernel._renewed_signatures
        assert len(kernel._specialization_aliases) == 2
        # A signature that is left to come has no alias and no schema
        # until its own next bind: its key is that of the call which
        # passes its defaults, with the value that the kernel specializes.
        # It goes with a reset, as the schemas do.
        add.__code__ = add.__code__.replace()
        assert kernel.bind((x, 3)) is first
        assert len(kernel._renewed_signatures) == 1
        assert kernel.specialization_key((wider, 3)) == kernel.specialization_key(
            (wider, 3, add)
        )
        assert kernel.specialization_key((wider, 3)) != kernel.specialization_key(
            (wider, 5)
        )
        kernel.reset()
        assert not kernel._renewed_signatures


@onlyBackends(["triton", "cute"])
@pytest.mark.parametrize(
    "schema",
    [
        "left_out",
        "published_again",
        "renewed_twice",
        "renewed_behind",
        "code_assigned",
    ],
)
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_specialization_key_keys_again_once_a_new_default_code_took_its_schema(
    schema,
):
    """``Kernel.specialization_key`` reads outside a bind: it chooses the
    signature of a call that leaves a function default out, and then reads
    the schema of that signature.  A bind on a second thread that reads
    another code object of the function between the two takes the schema
    (``Kernel._renew_default_codes``).  The results are then of no schema,
    and the key would be the bare signature, without the value that the
    kernel specializes: the key of every call of that size.  The call is
    keyed once more, as the call that passes its defaults, which is its
    key in every reading until its next bind.  So it is where a bind of
    the call on the second thread has published a schema for the
    signature again by the time the first looks: the signature is no
    longer among the renewed ones, and has a schema that was not read.
    The first thread reads both in one step: between two looks, a
    second renewal would take the signature's schema again once it is
    off the renewed ones.  So it is, too, where the renewal comes once
    the schema is read, which leaves the call without the alias that the
    results are of.  And so it is where the second thread has assigned
    another code object once the schema is read, and no bind has read
    it: the schema is of the code that the record holds, which the
    function no longer has."""

    def add(value):
        return value + 1

    def add_two(value):
        return value + 2

    def apply(x, n, add=add):
        n = hl.specialize(n)
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = add(x[tile]) + n
        return out

    kernel = helion.kernel(apply, autotune_effort="none", static_shapes=True)
    x, wider = torch.empty(8), torch.empty(16)
    results = Kernel._stable_schema_results
    holds = Kernel._default_codes_hold
    armed, again, bound = [], [], []
    first_thread = threading.current_thread()
    looks = []

    class Watched(set):
        """The renewed signatures, and whether the first thread holds the
        schema lock where it looks a signature up among them."""

        def __contains__(self, signature):
            if threading.current_thread() is first_thread:
                looks.append(kernel._specialize_extra_lock.locked())
            return super().__contains__(signature)

        def union(self, *others):
            # (A renewal stages its marks in a set of their own.)
            return Watched(super().union(*others))

    kernel._renewed_signatures = Watched()

    def on_a_second_thread(step):
        second = threading.Thread(target=step)
        second.start()
        second.join()

    def renew():
        # An equal code object that is another object: the bind of the
        # other size reads it, and takes the schema of both signatures.
        add.__code__ = add.__code__.replace()
        bound.append(kernel.bind((x, 3)))

    def assign():
        add.__code__ = add_two.__code__

    def renewing_results(self, args, signature, **kwargs):
        if not armed:
            return results(self, args, signature, **kwargs)
        armed.pop()
        if schema in ("renewed_behind", "code_assigned"):
            # The second thread, once this one has read the schema.
            read = results(self, args, signature, **kwargs)
            on_a_second_thread(assign if schema == "code_assigned" else renew)
            return read
        # The second thread, once this one has chosen its signature ...
        on_a_second_thread(renew)
        read = results(self, args, signature, **kwargs)
        if schema != "left_out":
            # ... and once this one has read the schema that was gone ...
            on_a_second_thread(lambda: bound.append(kernel.bind((wider, 3))))
            again.append(schema == "renewed_twice")
        return read

    def renewing_holds(self, given):
        # ... and between two looks of this one at what became of the
        # signature, were the record compared between them.
        if again and again.pop():
            on_a_second_thread(renew)
        return holds(self, given)

    with (
        cpu_render_target(),
        patch.object(BoundKernel, "ensure_config_exists", _compile_observer),
    ):
        first = kernel(x, 3)
        of_3 = kernel(wider, 3)
        assert kernel(wider, 5) is not of_3
        # The call has a key of its own, with the value in it.
        short = kernel.specialization_key((wider, 3))
        assert short != kernel.specialization_key((wider, 3, add))
        assert short != kernel.specialization_key((wider, 5))
        with (
            patch.object(Kernel, "_stable_schema_results", renewing_results),
            patch.object(Kernel, "_default_codes_hold", renewing_holds),
        ):
            armed.append(True)
            looks.clear()
            key = kernel.specialization_key((wider, 3))
            again.clear()
        assert not armed
        if schema in ("left_out", "published_again", "renewed_twice"):
            # No schema was read: one look, under the schema lock.
            assert looks == [True]
        assert key != short
        # (The bare signature is that of a call with another value.)
        assert key != kernel._base_specialization_key((wider, 5))
        assert key == kernel.specialization_key((wider, 3, add))
        if schema == "code_assigned":
            # No bind has read the new code: the next one does.
            assert bound == []
            changed = kernel.bind((wider, 3))
            assert changed is not of_3
            assert _offset(of_3) == [1, 3]
            assert _offset(changed) == [2, 3]
        else:
            published = schema in ("published_again", "renewed_twice")
            assert bound == [first, of_3][: 1 + published]
            assert len(kernel._renewed_signatures) == (not published)
            assert key != kernel.specialization_key((wider, 5, add))
            assert kernel.bind((wider, 3)) is of_3
            assert kernel.specialization_key((wider, 3)) == short


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_specialization_key_reads_a_key_that_resets_the_kernel_once():
    """A ``key=`` function runs in every reading of a key, and one that
    resets the kernel advances the specialization generation each time.
    ``Kernel.specialization_key`` reads the key of a call that leaves a
    function default out once, and once more only where a bind has read
    a new code object of that function meanwhile: no other change of the
    generation makes it read again, so the call gets its key."""
    apply, _add, _add_two = _applies_a_function_default()
    readings = []

    def key(x, add=None):
        readings.append(None)
        assert len(readings) < 8, "the key of one call is read again and again"
        kernel.reset()
        return 0

    kernel = helion.kernel(apply, key=key, autotune_effort="none", static_shapes=True)
    x = torch.empty(16)
    with cpu_render_target():
        generation = kernel._specialization_generation
        key_of_call = kernel.specialization_key((x,))
        assert len(readings) == 1
        assert kernel._specialization_generation > generation
        assert key_of_call == kernel._base_specialization_key((x,))


@onlyBackends(["triton", "cute"])
@pytest.mark.parametrize("alias", ["made", "reused"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_no_alias_for_a_code_that_was_assigned_inside_the_bind(alias):
    """A bind compares the record of a function default's code object with
    the function, and then keys the call with its defaults, which reads
    the function again.  Where another thread assigns to ``__code__``
    between the two and takes the assignment back afterwards, the bind
    has the binding of the code in between, and every later comparison
    finds the record and the function in agreement.  The bind gives the
    call that binding without an alias and without an entry under the
    signature of the call (``Kernel._keyed_over_default_codes``): the
    next bind is of the code that the function has, as that of the call
    which passes the function is.  So it is where the signature has its
    alias already, from a call of another size."""
    apply, add, add_two = _applies_a_function_default()
    kernel = helion.kernel(apply, autotune_effort="none", static_shapes=False)
    x = torch.empty(32)
    code = add.__code__
    key = Kernel._base_specialization_key
    init = BoundKernel.__init__
    assigned = []

    def assigning_key(self, args, **kwargs):
        # What the other thread does, ahead of the key of the call with
        # its defaults ...
        if len(args) == 2 and not assigned:
            assigned.append(True)
            add.__code__ = add_two.__code__
        return key(self, args, **kwargs)

    def restoring_init(self, *args, **kwargs):
        # ... and when the binding has been traced.
        init(self, *args, **kwargs)
        add.__code__ = code

    with (
        cpu_render_target(),
        patch.object(BoundKernel, "ensure_config_exists", _compile_observer),
        # (Dynamic shapes and the exact sizes in the key: two sizes share a
        # signature, and with it an alias, and have a binding each.)
        patch(
            "helion.runtime.kernel.compiler_seed_specialization_facts",
            return_value=frozenset({"input_tensor_metadata"}),
        ),
    ):
        if alias == "reused":
            narrow = kernel.bind((torch.empty(16),))
            assert _offset(narrow) == [1]
        aliases = dict(kernel._specialization_aliases)
        assert len(aliases) == (alias == "reused")
        with (
            patch.object(Kernel, "_base_specialization_key", assigning_key),
            patch.object(BoundKernel, "__init__", restoring_init),
        ):
            between = kernel.bind((x,))
        assert _offset(between) == [2]
        assert add.__code__ is code
        assert kernel._default_codes_hold(1)
        assert kernel._specialization_aliases == aliases
        bound = kernel(x)
        assert bound is not between
        assert _offset(bound) == [1]
        assert kernel(x) is bound
        assert kernel.bind((x,)) is bound
        assert kernel.bind((x, add)) is bound
        (held,) = kernel._specialization_aliases.values()
        assert held.canonical_signature == bound._base_spec_key


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_no_alias_for_a_code_that_one_place_of_a_default_was_keyed_with():
    """The record has a function default once, and the key of the call
    with its defaults reads the code object of the function at each of its
    places in a tuple default: here two, through a tuple that the default
    holds twice.  Where another thread assigns to ``__code__`` between
    the two readings and takes the assignment back afterwards, the first
    place of the key agrees with the record and the second holds the code
    in between, which the binding is traced over.  The bind compares every
    place (``Kernel._keyed_over_default_codes``): the call gets that
    binding without an alias, and its next bind is of the code that the
    function has."""

    def add(value):
        return value + 1

    def add_two(value):
        return value + 2

    pair = (add,)

    def apply(x, adds=(pair, pair)):
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = adds[1][0](x[tile])
        return out

    kernel = helion.kernel(apply, autotune_effort="none", static_shapes=True)
    code = add.__code__
    assert kernel._default_codes == ((1, add, code),)
    x = torch.empty(16)
    function_key = _specialization_extractors[types.FunctionType]
    init = BoundKernel.__init__
    readings = []

    def assigning_key(fn, obj):
        # What the other thread does, between the two readings of the
        # function in the key of the call with its defaults ...
        readings.append(obj)
        if len(readings) == 2:
            add.__code__ = add_two.__code__
        return function_key(fn, obj)

    def restoring_init(self, *args, **kwargs):
        # ... and when the binding has been traced.
        init(self, *args, **kwargs)
        add.__code__ = code

    with (
        cpu_render_target(),
        patch.object(BoundKernel, "ensure_config_exists", _compile_observer),
    ):
        with (
            patch.dict(_specialization_extractors, {types.FunctionType: assigning_key}),
            patch.object(BoundKernel, "__init__", restoring_init),
        ):
            between = kernel.bind((x,))
        assert readings[:2] == [add, add]
        assert between._keyed_argument(1) == (
            tuple,
            ((tuple, (code,)), (tuple, (add_two.__code__,))),
        )
        assert _offset(between) == [2]
        assert add.__code__ is code
        assert kernel._default_codes_hold(1)
        assert not kernel._specialization_aliases
        bound = kernel(x)
        assert bound is not between
        assert _offset(bound) == [1]
        assert kernel(x) is bound
        assert kernel.bind((x,)) is bound
        assert kernel.bind((x, (pair, pair))) is bound
        (held,) = kernel._specialization_aliases.values()
        assert held.canonical_signature == bound._base_spec_key


@dataclass(eq=False)
class _Marked:
    """A constexpr whose ``==`` with another one of its class does not end
    while ``endless`` is set, as another thread can set it."""

    value: int = 0
    endless = False

    def __hash__(self):
        return 7

    def __eq__(self, other):
        if other is self:
            return True
        if _Marked.endless:
            return self == other
        return False


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_renewal_whose_selection_does_not_end_is_refused_and_changes_nothing():
    """The renewal of the recorded code objects selects what goes by the
    signatures of earlier calls, which it hashes and compares, and they
    hold values of the caller's: here a constexpr whose ``==`` with the
    constexpr of another call does not end while the renewal runs.  The
    bind is refused, as a read of the arguments that does not end is, and
    nothing has changed by then: the alias, the lists that are published,
    the bindings and the record, which still disagrees with the function,
    so that the next bind renews.  (Selected while it deletes, the renewal
    would have taken the alias and left its record as it was.)"""

    def add(value):
        return value + 1

    def add_two(value):
        return value + 2

    def apply(x, marked: hl.constexpr, add=add):
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = add(x[tile])
        return out

    kernel = helion.kernel(apply, autotune_effort="none", static_shapes=True)
    x = torch.empty(16)
    first, second = _Marked(), _Marked()
    renew = Kernel._renew_default_codes

    def endless_renewal(self):
        _Marked.endless = True
        try:
            renew(self)
        finally:
            _Marked.endless = False

    def held():
        return (
            list(kernel._specialization_aliases.items()),
            list(kernel._specialize_extra),
            list(kernel._compiler_seed_specialize_extra),
            list(kernel._bound_kernels.items()),
            list(kernel._dispatch_cache.items()),
            set(kernel._renewed_signatures),
            kernel._specialization_generation,
            kernel._default_codes,
        )

    with (
        cpu_render_target(),
        patch.object(BoundKernel, "ensure_config_exists", _compile_observer),
    ):
        short = kernel(x, first)
        assert _offset(short) == [1]
        full = kernel.bind((x, second, add))
        # As a launch of the full call leaves the kernel: its binding in
        # the dispatch cache, under a signature that is the canonical one
        # of the short call but for the constexpr.
        kernel._dispatch_cache["fast key of the full call"] = full
        assert len(kernel._specialization_aliases) == 1
        before = held()
        add.__code__ = add_two.__code__
        with (
            patch.object(Kernel, "_renew_default_codes", endless_renewal),
            pytest.raises(
                TypeError,
                match="unsupported arguments of kernel 'apply': one of them "
                "holds itself or holds a value that does",
            ) as raised,
        ):
            kernel.bind((x, first))
        assert isinstance(raised.value.__cause__, RecursionError)
        assert held() == before
        assert not kernel._default_codes_hold(2)
        renewed = kernel.bind((x, first))
        assert renewed is not short
        assert _offset(renewed) == [2]
        assert kernel._default_codes == ((2, add, add_two.__code__),)
        assert kernel.bind((x, first)) is renewed
        (alias,) = kernel._specialization_aliases.values()
        assert alias.canonical_signature == renewed._base_spec_key
        assert "fast key of the full call" in kernel._dispatch_cache


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_bind_behind_a_renewal_compares_its_signature_inside_the_boundary():
    """A renewal remembers the signatures whose lists it took, and the bind
    that publishes a list again looks its own signature up among them.
    That lookup compares signatures, which hold what the kernel's ``key=``
    function returned: where the ``==`` of two such results does not end,
    the bind is refused as where it looks its key up among the published
    lists, and it leaves no list behind.  The next bind is of the code
    that the function has."""

    def add(value):
        return value + 1

    def add_two(value):
        return value + 2

    def apply(x, add=add):
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = add(x[tile])
        return out

    kernel = helion.kernel(
        apply, autotune_effort="none", static_shapes=True, key=lambda *args: _Marked()
    )
    x = torch.empty(16)
    with (
        cpu_render_target(),
        patch.object(BoundKernel, "ensure_config_exists", _compile_observer),
    ):
        short = kernel.bind((x,))
        assert _offset(short) == [1]
        add.__code__ = add_two.__code__
        _Marked.endless = True
        try:
            with pytest.raises(
                TypeError,
                match="unsupported arguments of kernel 'apply': one of them "
                "holds itself or holds a value that does",
            ) as raised:
                kernel.bind((x,))
        finally:
            _Marked.endless = False
        assert isinstance(raised.value.__cause__, RecursionError)
        # The renewal is done, and the refused bind published nothing.
        assert kernel._default_codes == ((1, add, add_two.__code__),)
        assert len(kernel._renewed_signatures) == 1
        assert not kernel._specialization_aliases
        renewed = kernel.bind((x,))
        assert _offset(renewed) == [2]


class _EqualResult:
    """What a ``key=`` function returns for a short call: every one equals
    every other, with one hash, and their ``==`` does not end while
    ``endless`` is set, as another thread can set it."""

    endless = False

    def __hash__(self):
        return 7

    def __eq__(self, other):
        if _EqualResult.endless:
            return self == other
        return type(other) is _EqualResult


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_publication_behind_a_renewal_advances_the_generation_first():
    """The bind that gives a signature its list again, behind a renewal,
    advances the generation and takes the signature off the remembered
    ones.  Taking it off compares signatures once more, which hold what the
    kernel's ``key=`` function returned: where that ``==`` has stopped
    ending by then, the bind is refused, with the generation advanced.  The
    mark stays: ``specialization_key`` then keys the short call as the call
    that passes its defaults, whose binding it gets."""

    def add(value):
        return value + 1

    def add_two(value):
        return value + 2

    def apply(x, add=add):
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = add(x[tile])
        return out

    armed = []

    def key(*args):
        if len(args) == 1:
            return _EqualResult()
        if armed:
            # While the call with its defaults is keyed, behind the lookup
            # of the short signature among the remembered ones.
            armed.pop()
            _EqualResult.endless = True
        return 0

    kernel = helion.kernel(apply, autotune_effort="none", static_shapes=True, key=key)
    x = torch.empty(16)
    with (
        cpu_render_target(),
        patch.object(BoundKernel, "ensure_config_exists", _compile_observer),
    ):
        short = kernel.bind((x,))
        assert _offset(short) == [1]
        add.__code__ = add_two.__code__
        generation = kernel._specialization_generation
        armed.append(True)
        try:
            with pytest.raises(
                TypeError,
                match="unsupported arguments of kernel 'apply': one of them "
                "holds itself or holds a value that does",
            ) as raised:
                kernel.bind((x,))
        finally:
            _EqualResult.endless = False
        assert isinstance(raised.value.__cause__, RecursionError)
        assert not armed
        # One generation for the renewal and one for the publication.
        assert kernel._specialization_generation == generation + 2
        assert len(kernel._renewed_signatures) == 1
        assert _offset(kernel.bind((x,))) == [2]


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_publication_reads_the_mark_of_a_renewal_made_inside_its_bind():
    """A ``key=`` function can bind its kernel again while a call is bound:
    the bind lock is re-entrant.  Here it replaces the code object of a
    function default and binds another size, while the call with its
    defaults is keyed for a short call of a new value.  That bind renews
    the default codes and takes the list of the short call's signature,
    after the short call looked itself up among the remembered ones.  The
    short call reads the mark again before it publishes: the generation
    advances, the mark is taken off, and ``specialization_key`` of the
    short call is the key of its own signature again."""

    def add(value):
        return value + 1

    def apply(x, n: int, add=add):
        offset = hl.specialize(n)
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = add(x[tile]) + offset
        return out

    armed = []
    small, wide = torch.empty(8), torch.empty(16)

    def key(*args):
        if armed and len(args) == 3:
            armed.pop()
            add.__code__ = add.__code__.replace()
            kernel.bind((small, 1))
        return 0

    kernel = helion.kernel(apply, autotune_effort="none", static_shapes=True, key=key)
    with (
        cpu_render_target(),
        patch.object(BoundKernel, "ensure_config_exists", _compile_observer),
    ):
        kernel.bind((small, 1))
        kernel.bind((wide, 1))
        assert len(kernel._specialization_aliases) == 2
        generation = kernel._specialization_generation
        armed.append(True)
        bound = kernel.bind((wide, 2))
        assert not armed
        assert not kernel._renewed_signatures
        # The renewal, and the publications of the two short signatures.
        assert kernel._specialization_generation == generation + 3
        assert kernel.bind((wide, 2)) is bound
        assert kernel.specialization_key((wide, 2)) != kernel.specialization_key(
            (wide, 2, add)
        )


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_renewal_compares_the_records_by_parameter_and_function():
    """The mark of an API function is an attribute that the caller can
    assign, so a function can come into the record of the code objects, or
    leave it, between two readings.  The renewal compares the two records
    by parameter and function, not by their place: here a default loses
    the mark while another default's code object is replaced, and the bind
    renews and records both."""

    def plain(value):
        return value

    def add(value):
        return value + 1

    def add_two(value):
        return value + 2

    plain._helion_api_function = plain

    def apply(x, update=plain, add=add):
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = add(x[tile])
        return out

    kernel = helion.kernel(apply, autotune_effort="none", static_shapes=True)
    assert kernel._default_codes == ((2, add, add.__code__),)
    x = torch.empty(16)
    with (
        cpu_render_target(),
        patch.object(BoundKernel, "ensure_config_exists", _compile_observer),
    ):
        short = kernel.bind((x,))
        assert _offset(short) == [1]
        del plain._helion_api_function
        add.__code__ = add_two.__code__
        renewed = kernel.bind((x,))
        assert renewed is not short
        assert _offset(renewed) == [2]
        assert kernel._default_codes == (
            (1, plain, plain.__code__),
            (2, add, add_two.__code__),
        )
        assert kernel.bind((x,)) is renewed


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_renewal_whose_marks_do_not_end_changes_nothing():
    """A renewal marks the signatures whose lists it takes, in a set that
    holds the marks of earlier renewals: making it compares signatures,
    which hold what the kernel's ``key=`` function returned.  The marks are
    staged before anything changes, so where that comparison does not end
    the bind is refused with every list, alias and binding in place, and
    the next bind renews."""

    def add(value):
        return value + 1

    def add_two(value):
        return value + 2

    def add_three(value):
        return value + 3

    def apply(x, add=add):
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = add(x[tile])
        return out

    kernel = helion.kernel(
        apply, autotune_effort="none", static_shapes=True, key=lambda *args: _Marked()
    )
    x = torch.empty(16)
    renew = Kernel._renew_default_codes

    def endless_renewal(self):
        _Marked.endless = True
        try:
            renew(self)
        finally:
            _Marked.endless = False

    with (
        cpu_render_target(),
        patch.object(BoundKernel, "ensure_config_exists", _compile_observer),
    ):
        kernel.bind((x,))
        add.__code__ = add_two.__code__
        # This renewal marks the first signature, which no later call has:
        # every call has a key of its own.
        second = kernel.bind((x,))
        assert _offset(second) == [2]
        assert len(kernel._renewed_signatures) == 1
        ((signature, alias),) = kernel._specialization_aliases.items()
        marks = kernel._renewed_signatures
        generation = kernel._specialization_generation
        add.__code__ = add_three.__code__
        with (
            patch.object(Kernel, "_renew_default_codes", endless_renewal),
            pytest.raises(
                TypeError,
                match="unsupported arguments of kernel 'apply': one of them "
                "holds itself or holds a value that does",
            ) as raised,
        ):
            kernel.bind((x,))
        assert isinstance(raised.value.__cause__, RecursionError)
        assert kernel._renewed_signatures is marks and len(marks) == 1
        assert list(kernel._specialization_aliases.items()) == [(signature, alias)]
        assert any(published is signature for published in kernel._specialize_extra)
        assert kernel._specialization_generation == generation
        assert kernel._default_codes == ((1, add, add_two.__code__),)
        assert _offset(kernel.bind((x,))) == [3]


def _adds_and_specializes():
    """A kernel that specializes ``n`` and applies a function default, and
    that default: the signature of a call that leaves the default out has
    a list with an extractor of its own (``_SpecializationAlias``)."""

    def add(value):
        return value + 1

    def apply(x, n: int, add=add):
        offset = hl.specialize(n)
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = add(x[tile]) + offset
        return out

    return apply, add


@onlyBackends(["triton", "cute"])
@skipIfRefEager("checks the selected specialization and its scalar additions")
def test_arity_mismatch_retires_an_existing_function_alias():
    apply, add = _adds_and_specializes()
    calls = []

    def key(x, n, *defaults):
        calls.append(defaults)
        return x.group if defaults else 0

    kernel = helion.kernel(apply, static_shapes=True, autotune_effort="none", key=key)
    a, b = torch.empty(16), torch.empty(16)
    a.group, b.group = 0, 1
    with (
        cpu_render_target(),
        patch.object(BoundKernel, "ensure_config_exists", _compile_observer),
    ):
        first = kernel(a, 1)
        short = kernel._base_specialization_key((a, 1))
        assert kernel._specialization_aliases[short].canonical_signature == (
            first._base_spec_key
        )
        fast = kernel._fast_dispatch_key((a, 1))
        assert kernel._dispatch_cache[fast] is first
        wide = torch.empty(32)
        wide.group = 0
        wider = kernel.bind((wide, 1))
        wide_short = kernel._base_specialization_key((wide, 1))
        assert wide_short in kernel._specialization_aliases
        # A miss for another specialized value reveals that the key
        # distinguishes groups only when given the function default.
        two = kernel.bind((b, 2))
        assert two._base_spec_key[-1] == 1
        calls.clear()
        one = kernel.bind((b, 1))
        assert one is not first
        assert calls == [(add,)]
        assert one._base_spec_key[-1] == 1
        assert _offset(one) == [1, 1]
        assert _offset(two) == [1, 2]
        assert kernel.bind((b, 1, add)) is kernel(b, 1) is one
        assert kernel.bind((b, 2, add)) is kernel(b, 2) is two
        assert kernel.bind((a, 1)) is kernel(a, 1) is first
        assert kernel.specialization_key((b, 1)) == kernel.specialization_key(
            (b, 1, add)
        )
        assert kernel.specialization_key((b, 1)) != kernel.specialization_key((a, 1))
        assert kernel.bind((wide, 1)) is wider
        assert wide_short not in kernel._specialization_aliases
        assert all(
            k.specialization_key not in (short, wide_short)
            for k in kernel._bound_kernels
        )
        assert fast not in kernel._dispatch_cache


@onlyBackends(["triton", "cute"])
@skipIfRefEager("checks persistent keys across an arity mismatch")
def test_specialization_key_follows_an_arity_mismatch_during_schema_read():
    apply, add = _adds_and_specializes()
    kernel = helion.kernel(
        apply,
        static_shapes=True,
        key=lambda x, n, *defaults: x.group if defaults else 0,
    )
    a, b = torch.empty(16), torch.empty(16)
    a.group, b.group = 0, 1
    results = kernel._stable_schema_results

    def read(args, signature, *, persistent=False):
        if persistent and len(args) == 2:
            kernel.bind((b, 2))
        return results(args, signature, persistent=persistent)

    with cpu_render_target():
        kernel.bind((a, 1))
        kernel.bind((b, 1, add))
        with patch.object(kernel, "_stable_schema_results", read):
            key = kernel.specialization_key((b, 1))
        assert key == kernel.specialization_key((b, 1, add))
        assert key != kernel.specialization_key((b, 2))
        assert key != kernel.specialization_key((a, 1))


@onlyBackends(["triton", "cute"])
@skipIfRefEager("checks a normalized dispatch across a function default change")
def test_different_key_arities_track_an_omitted_function_and_scalar():
    apply, add = _adds_and_specializes()

    def add_two(value):
        return value + 2

    kernel = helion.kernel(
        apply, static_shapes=True, autotune_effort="none", key=lambda *args: len(args)
    )
    x = torch.empty(16)
    with (
        cpu_render_target(),
        patch.object(BoundKernel, "ensure_config_exists", _compile_observer),
    ):
        # The only schema available to the short call is the one compiled
        # with the default passed explicitly.
        first = kernel(x, 3, add)
        assert kernel.specialization_key((x, 3)) == kernel.specialization_key(
            (x, 3, add)
        )
        assert kernel.specialization_key((x, 3)) != kernel.specialization_key((x, 4))
        assert kernel(x, 3) is first
        with patch.object(kernel, "_bind", side_effect=AssertionError("dispatch miss")):
            assert kernel(x, 3) is first
        add.__code__ = add_two.__code__
        second = kernel(x, 3)
        assert second is not first
        assert _offset(first) == [1, 3]
        assert _offset(second) == [2, 3]
        assert kernel.bind((x, 3)) is second
        assert kernel.bind((x, 3, add)) is second
        assert kernel.specialization_key((x, 3)) != kernel.specialization_key((x, 4))
        with patch.object(kernel, "_bind", side_effect=AssertionError("dispatch miss")):
            assert kernel(x, 3) is second


@onlyBackends(["triton", "cute"])
@skipIfRefEager("checks the schema of an omitted function default")
def test_omitted_function_alias_waits_for_matching_custom_keys():
    apply, add = _adds_and_specializes()
    x = torch.empty(16)
    calls = []
    x.group = 0

    def key(tensor, n, *defaults):
        if defaults and len(calls) == 1:
            tensor.group = 1
        calls.append(tensor.group)
        return tensor.group

    kernel = helion.kernel(apply, static_shapes=True, key=key)
    with cpu_render_target():
        other = kernel.bind((x, 1))
        assert calls == [0, 1]
        x.group = 0
        short = kernel._base_specialization_key((x, 1))
        assert all(k.specialization_key != short for k in kernel._bound_kernels)
        entry = kernel._fast_dispatch_key_and_guards((x, 1))
        assert entry is not None
        assert kernel._prepare_dispatch_entry((x, 1), other, entry) is None

        # Even a group whose keys would match now uses canonical guards.
        # The short entry remains a renewal record only.
        original = kernel.bind((x, 1))
        assert original is not other
        assert kernel._prepare_dispatch_entry((x, 1), original, entry) is None
        assert kernel.bind((x, 1, add)) is original
        assert kernel.bind((x, 2)) is not original
        calls.clear()
        assert kernel.bind((x, 1)) is original
        assert calls == [0]
        assert kernel._specialization_aliases[short].canonical_signature is None
        assert all(k.specialization_key != short for k in kernel._bound_kernels)


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_publication_behind_a_renewal_advances_the_generation_with_the_list():
    """The bind that gives a signature its list again, behind a renewal,
    advances the generation in the step that installs the list, ahead of
    the extractors that then read the arguments.  One of them that raises
    leaves the list in place, and the next bind finds it and publishes
    nothing: the generation has moved by then."""
    apply, add = _adds_and_specializes()

    def add_two(value):
        return value + 2

    def failing(self, args):
        raise RuntimeError("an extractor that fails")

    kernel = helion.kernel(apply, autotune_effort="none", static_shapes=True)
    x = torch.empty(16)
    with (
        cpu_render_target(),
        patch.object(BoundKernel, "ensure_config_exists", _compile_observer),
    ):
        short = kernel.bind((x, 1))
        add.__code__ = add_two.__code__
        generation = kernel._specialization_generation
        with (
            patch.object(_SpecializationAlias, "__call__", failing),
            pytest.raises(RuntimeError, match="an extractor that fails"),
        ):
            kernel.bind((x, 1))
        # One generation for the renewal and one for the list.
        assert kernel._specialization_generation == generation + 2
        assert len(kernel._renewed_signatures) == 1
        renewed = kernel.bind((x, 1))
        assert renewed is not short
        assert _offset(renewed) == [2, 1]
        assert kernel._specialization_generation == generation + 2


@onlyBackends(["triton", "cute"])
@pytest.mark.parametrize("reread", ["mark", "key that does not end"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_bind_reads_again_what_a_bind_inside_it_changed(reread):
    """Code of the caller's can bind the kernel again while a call is
    bound, at any point where the bind runs such code: the bind lock is
    re-entrant.  Here that happens behind the lookups of a short call's
    signature and ahead of the bind of the call with its defaults, where
    the class of the arguments or a ``key=`` function can run: another
    size is bound with another code object of the function default, which
    renews and takes the list of the short call's signature.  The
    generation is noted ahead of those lookups, so the short call reads its
    key and its mark again, and publishes its list as a signature that a
    renewal emptied.  That second reading is a lookup like the first: one
    that does not end is the refusal of the bind."""
    apply, add = _adds_and_specializes()
    kernel = helion.kernel(apply, autotune_effort="none", static_shapes=True)
    small, wide = torch.empty(8), torch.empty(16)
    normalize = Kernel.normalize_args
    key_of = Kernel._get_bound_kernel_cache_key
    armed, readings = [], []

    def renewing_normalize(self, *args):
        if armed and len(args) == 2 and args[0] is wide:
            armed.pop()
            add.__code__ = add.__code__.replace()
            kernel.bind((small, 1))
        return normalize(self, *args)

    def counted_key(self, args, signature, **kwargs):
        if len(args) == 2 and args[0] is wide:
            readings.append(None)
            if reread == "key that does not end" and len(readings) == 2:
                raise RecursionError("a comparison that does not end")
        return key_of(self, args, signature, **kwargs)

    with (
        cpu_render_target(),
        patch.object(BoundKernel, "ensure_config_exists", _compile_observer),
    ):
        kernel.bind((small, 1))
        of_1 = kernel.bind((wide, 1))
        generation = kernel._specialization_generation
        armed.append(True)
        with (
            patch.object(Kernel, "normalize_args", renewing_normalize),
            patch.object(Kernel, "_get_bound_kernel_cache_key", counted_key),
        ):
            if reread == "mark":
                bound = kernel.bind((wide, 2))
            else:
                with pytest.raises(
                    TypeError,
                    match="unsupported arguments of kernel 'apply': one of "
                    "them holds itself or holds a value that does",
                ) as raised:
                    kernel.bind((wide, 2))
                assert isinstance(raised.value.__cause__, RecursionError)
        assert not armed
        # The first reading, and the one behind the bind that renewed.
        assert len(readings) == 2
        if reread == "mark":
            assert not kernel._renewed_signatures
            # The renewal, and the lists of the two short signatures.
            assert kernel._specialization_generation == generation + 3
            assert kernel.bind((wide, 2)) is bound
            # (The code object is an equal one: its bindings are found
            # again.)
            assert kernel.bind((wide, 1)) is of_1
            assert kernel.specialization_key((wide, 2)) != kernel.specialization_key(
                (wide, 2, add)
            )


@onlyBackends(["triton", "cute"])
@pytest.mark.parametrize("assigned", ["ahead", "behind"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_renewal_reads_each_function_default_once(assigned):
    """The bind that finds another code object in a function default takes
    out the aliases that leave the function out and records the code
    objects anew (``Kernel._renew_default_codes``), both from one reading
    of the functions.  Another thread can assign to the ``__code__`` of a
    second function default inside that renewal.  Ahead of the reading,
    the aliases that leave the second function alone out go as well.
    Behind it, the record keeps the code object that those aliases were
    made for, which the function no longer has, and their next bind takes
    them out.  Either way the call that passes the first function and
    leaves the second out gets a binding of the second function's new
    code.  (Read once for the aliases and once more for the record, the
    second function could be recorded with its new code and leave the
    alias of its old code in place: every later comparison would pass.)"""

    def add(value):
        return value + 1

    def add_two(value):
        return value + 2

    def then(value):
        return value + 10

    def then_twenty(value):
        return value + 20

    def apply(x, add=add, then=then):
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = then(add(x[tile]))
        return out

    kernel = helion.kernel(apply, autotune_effort="none", static_shapes=True)
    x = torch.empty(16)
    read = Kernel._read_default_codes
    armed = []

    def assigning_read(self):
        # What the other thread does, on either side of the first reading
        # that the renewal makes.
        if not armed:
            return read(self)
        armed.pop()
        if assigned == "ahead":
            then.__code__ = then_twenty.__code__
        codes = read(self)
        if assigned == "behind":
            then.__code__ = then_twenty.__code__
        return codes

    with (
        cpu_render_target(),
        patch.object(BoundKernel, "ensure_config_exists", _compile_observer),
    ):
        first = kernel(x)
        assert _offset(first) == [1, 10]
        add.__code__ = add_two.__code__
        # The call that passes ``add`` holds its new code in its signature,
        # and has an alias for ``then``, which it leaves out.
        passed = kernel(x, add)
        assert _offset(passed) == [2, 10]
        assert kernel(x, add) is passed
        assert len(kernel._specialization_aliases) == 2
        with patch.object(Kernel, "_read_default_codes", assigning_read):
            armed.append(True)
            short = kernel(x)
        assert not armed
        assert _offset(short) == [2, 20]
        for call in (
            lambda: kernel(x, add),
            lambda: kernel(x, add),
            lambda: kernel.bind((x, add)),
            lambda: kernel(x),
            lambda: kernel.bind((x,)),
            lambda: kernel(x, add, then),
        ):
            assert call() is short
        assert kernel._default_codes_hold(1)
        assert {
            alias.canonical_signature
            for alias in kernel._specialization_aliases.values()
        } == {short._base_spec_key}


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_call_that_passes_a_function_in_the_place_of_a_default_keeps_its_alias():
    """The record of a function default's code object is for the calls
    that leave the function out.  A call that passes another function in
    its place and leaves a later default out is keyed over the function
    that it passes: it has its alias and its fast paths, and keeps them
    when the default is assigned another code object."""

    def add(value):
        return value + 1

    def add_two(value):
        return value + 2

    def add_three(value):
        return value + 3

    def apply(x, add=add, flag: hl.constexpr = False):
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = add(x[tile])
        return out

    kernel = helion.kernel(apply, autotune_effort="none", static_shapes=True)
    x = torch.empty(16)
    with (
        cpu_render_target(),
        patch.object(BoundKernel, "ensure_config_exists", _compile_observer),
    ):
        passed = kernel(x, add_two)
        assert _offset(passed) == [2]
        (alias,) = kernel._specialization_aliases.values()
        assert alias.canonical_signature == passed._base_spec_key
        add.__code__ = add_three.__code__
        with patch.object(
            kernel, "bind", side_effect=AssertionError("the call bound again")
        ):
            assert kernel(x, add_two) is passed
            kernel._prepared_call = None
            assert kernel(x, add_two) is passed
        assert kernel.bind((x, add_two)) is passed
        assert kernel._specialization_aliases == {
            kernel._base_specialization_key((x, add_two)): alias
        }


@onlyBackends(["triton", "cute"])
def test_bind_time_metadata_of_an_argument_that_holds_itself_is_refused():
    """A binding that the cache manages records the exact metadata of its
    inputs at its construction, ahead of its compile, by a walk that does
    not remember the values it is inside.  For a bound kernel that is built
    with its key, that walk is the first read of a list that holds itself:
    the construction refuses the arguments, as it does where it records
    nothing (a static-shape kernel, a binding outside the cache) and a later
    read of the construction is the first."""
    x = torch.empty(8)
    items: list[object] = [0]
    items.append(items)
    for static_shapes in (False, True):
        kernel = helion.kernel(
            _specialized_offset.fn, static_shapes=static_shapes, autotune_effort="none"
        )
        key = kernel._base_specialization_key((x, 0, 1))
        for cache_managed in (True, False):
            with pytest.raises(
                TypeError,
                match="unsupported arguments of kernel '_specialized_offset': "
                "one of them holds itself",
            ) as raised:
                BoundKernel(
                    kernel,
                    (x, items, 1),
                    base_spec_key=key,
                    is_distributed=False,
                    cache_managed=cache_managed,
                )
            assert isinstance(raised.value.__cause__, RecursionError)


@dataclass(eq=False)
class _HeldByItsFunction:
    """An argument that the trace takes by its ``fn``
    (``CompileEnvironment.to_fake``): no trace converts ``payload``."""

    fn: object
    payload: object


@dataclass(eq=False)
class _HeldByACall:
    """An argument of a constexpr parameter that the trace types as a
    callable (``TypeInfo.from_example``): nothing types ``payload``."""

    payload: object

    def __call__(self, value):
        return value


def _fill_with(device, value: int, held):
    offset = hl.specialize(value)
    out = torch.empty(8, device=device)
    for tile in hl.tile(8):
        out[tile] = offset
    return out


def _fill_with_constexpr(device, value: int, held: hl.constexpr):
    offset = hl.specialize(value)
    out = torch.empty(8, device=device)
    for tile in hl.tile(8):
        out[tile] = offset
    return out


@onlyBackends(["triton", "cute"])
@pytest.mark.parametrize("answers", ["no strides", "no sizes"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_exact_metadata_of_a_tensor_that_does_not_answer(answers):
    """The walk of a call's arguments reaches tensors that nothing else in
    a dynamic-shape bind reads: a field beside the function of an argument
    that the trace takes by that function, and a field of a callable
    argument of a constexpr parameter.  A sparse CSR tensor there raises
    when it is asked for its strides and a nested tensor when it is asked
    for its sizes, and the call binds.  The exact metadata holds None for
    what such a tensor does not answer, in the record of a bind and in the
    fact that a later binding of the signature registers: the first binding
    keeps its place, under a key that the same arguments compute."""
    cpu = torch.device("cpu")
    if answers == "no strides":
        tensor = torch.eye(2).to_sparse_csr()
        with pytest.raises(RuntimeError, match="do not have strides"):
            tensor.stride()
        held = _HeldByItsFunction(_ordinary.fn, tensor)
        answering = _HeldByItsFunction(_ordinary.fn, torch.eye(2))
        fn, sizes = _fill_with, (2, 2)
    else:
        tensor = torch.nested.nested_tensor([torch.zeros(2), torch.zeros(3)])
        with pytest.raises(RuntimeError):
            tensor.size()
        held = _HeldByACall(tensor)
        answering = _HeldByACall(torch.eye(2))
        fn, sizes = _fill_with_constexpr, None
    path = (("sequence", tuple, 2), ("dataclass", type(held), "payload"))
    exact = ((path, sizes, None),)
    assert _input_tensor_metadata((cpu, 0, held)) == exact
    assert _input_tensor_metadata((cpu, 0, answering)) == ((path, (2, 2), (2, 1)),)
    kernel = helion.kernel(fn, static_shapes=False, autotune_effort="none")
    with cpu_render_target():
        plain = _bind_with_fired_facts(kernel, (cpu, 0, held))
        assert plain._bind_input_tensor_metadata == exact
        keyed = _bind_with_fired_facts(kernel, (cpu, 1, held), "input_tensor_metadata")
        assert keyed is not plain
        assert kernel.bind((cpu, 0, held)) is plain
        assert kernel.bind((cpu, 1, held)) is keyed
    for bound in (plain, keyed):
        (key,) = [
            key for key, held_by in kernel._bound_kernels.items() if held_by is bound
        ]
        assert ("input_tensor_metadata", exact) in key.compiler_seed_results


class _AnswersNothing(torch.Tensor):
    """A tensor of a class that refuses every question torch asks it."""

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        raise RuntimeError("this tensor answers nothing")


@onlyBackends(["triton", "cute"])
@pytest.mark.parametrize("answers", ["no strides", "no sizes", "nothing"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_a_keyed_call_takes_a_tensor_that_does_not_answer(answers):
    """A kernel with a ``key=`` function notes the layouts of a call's
    tensors ahead of its launch, for the read behind the launch that asks
    the function again.  The walk reaches the tensors of the test above,
    which do not answer for their strides or for their sizes, and a tensor
    of the caller's own class that raises for its dtype and device as well:
    the layouts hold None for what such a tensor does not answer, as the
    exact metadata does, and the call launches."""
    cpu = torch.device("cpu")
    if answers == "no strides":
        held = _HeldByItsFunction(_ordinary.fn, torch.eye(2).to_sparse_csr())
        fn = _fill_with
    elif answers == "no sizes":
        nested = torch.nested.nested_tensor([torch.zeros(2), torch.zeros(3)])
        held = _HeldByACall(nested)
        fn = _fill_with_constexpr
    else:
        silent = torch.zeros(2).as_subclass(_AnswersNothing)
        with pytest.raises(RuntimeError, match="answers nothing"):
            silent.dtype  # noqa: B018
        held = _HeldByACall(silent)
        fn = _fill_with_constexpr
    args = (cpu, 0, held)
    layouts = _input_tensor_layouts(args)
    ((kind, (_path, sizes, strides)),) = layouts
    assert strides is None
    assert (sizes is None) == (answers != "no strides")
    assert kind == (None if answers == "nothing" else (torch.float32, cpu))
    assert _input_tensors_laid_out_as(args, layouts)

    def launch(bound, *args):
        # In the place of the compile of a config and the launch.
        bound._run = lambda *args: "ran"
        return "ran"

    kernel = helion.kernel(
        fn, static_shapes=False, autotune_effort="none", key=lambda *args: 0
    )
    with cpu_render_target(), patch.object(BoundKernel, "__call__", launch):
        assert kernel(*args) == "ran"


def _unread_constexpr(x, extra: hl.constexpr):
    out = torch.empty_like(x)
    for tile in hl.tile(x.numel()):
        out[tile] = x[tile] + 2.0
    return out


@onlyBackends(["triton", "cute"])
def test_reference_mode_bind_records_no_metadata():
    """A binding of reference mode traces nothing, so no binding of its
    kernel registers a compiler fact, and it records no metadata of its
    inputs: no later binding would key it on them.  Its bind asks an input
    for what the key reads and no more.  A nested tensor in the argument
    of a constexpr parameter, which the key holds as it is and which has
    no sizes to give, binds as it did."""
    kernel = helion.kernel(
        _ordinary.fn, static_shapes=False, ref_mode=helion.RefMode.EAGER
    )
    assert kernel.bind((torch.empty(8),))._bind_input_tensor_metadata is None
    nested = torch.nested.nested_tensor([torch.zeros(2), torch.zeros(3)])
    with pytest.raises(RuntimeError):
        nested.size()
    kernel = helion.kernel(
        _unread_constexpr, static_shapes=False, ref_mode=helion.RefMode.EAGER
    )
    args = (torch.empty(8), (nested,))
    bound = kernel.bind(args)
    assert bound._bind_input_tensor_metadata is None
    assert kernel.bind(args) is bound


@contextmanager
def _multi_shape_on_cpu(kernel, *facts):
    """``autotune_multi`` of ``kernel`` without a device: its search returns
    the anchor's default config and no config is compiled.  Yields the
    workload keys of the searches.  The bindings that the call traces fire
    seed families with ``facts``, one set for each binding in turn."""
    workload_keys = []

    def tuned(backend, anchor, multi_args, **options):
        workload_keys.append(multi_args.workload_key)
        with anchor.env:
            return anchor.config_spec.default_config()

    with (
        cpu_render_target(),
        patch.object(BoundKernel, "compile_config", lambda *args, **kwargs: None),
        patch(
            "helion.runtime.kernel._canonicalize_multi_shape_device",
            return_value=torch.device("cuda", 0),
        ),
        patch("helion.runtime.kernel._current_device_index", return_value=0),
        patch.object(get_backend_class(kernel.settings.backend), "autotune", tuned),
        patch(
            "helion.runtime.kernel.compiler_seed_specialization_facts",
            side_effect=[frozenset(fact) for fact in facts],
        ),
    ):
        yield workload_keys


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_multi_shape_configures_the_bindings_that_a_later_case_leaves():
    """The bind of the third case keys the signature of the first two on
    the exact metadata of their inputs.  Their one binding is then that of
    the first case's inputs, and the second case gets a binding of its
    own, which the call configures as well.  The workload key holds the
    metadata for every case, as it does when the call is repeated."""
    kernel = helion.kernel(_specialized_offset.fn, static_shapes=False)
    x, longer = torch.empty(8), torch.empty(16)
    arg_sets = [(x, 0), (longer, 0), (x, 1)]
    # One answer for each binding, the third for the second case's own: the
    # repeated call binds nothing.
    facts = ((), ("input_tensor_metadata",), ())
    with _multi_shape_on_cpu(kernel, *facts) as workload_keys:
        selected = kernel.autotune_multi(arg_sets, cache_tag="later-fact")
        bounds = [kernel.bind(args) for args in arg_sets]
        assert len({id(bound) for bound in bounds}) == 3
        assert [bound._config for bound in bounds] == [selected] * 3
        assert kernel.autotune_multi(arg_sets, cache_tag="later-fact") == selected
        assert [kernel.bind(args) for args in arg_sets] == bounds
    first, repeated = workload_keys
    assert first == repeated
    for _signature, _extras, compiler_seed_results in first[-1]:
        assert "input_tensor_metadata" in {fact for fact, _ in compiler_seed_results}


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_multi_shape_binds_again_after_a_reset_between_its_binds():
    """``reset``, as another thread can call it, retires the first case's
    binding and the schema of its signature before the case is keyed.  The
    cases are bound again, and the call configures the bindings that the
    kernel has for them afterwards."""
    kernel = helion.kernel(_specialized_offset.fn, static_shapes=False)
    arg_sets = [(torch.empty(8), 0), (torch.empty(8), 1)]
    bind = kernel.bind
    retired = []

    def bind_then_reset(args):
        bound = bind(args)
        if not retired:
            retired.append(bound)
            kernel.reset()
        return bound

    # The first case is bound twice.
    with (
        _multi_shape_on_cpu(kernel, (), (), ()),
        patch.object(kernel, "bind", bind_then_reset),
    ):
        selected = kernel.autotune_multi(arg_sets, cache_tag="reset")
        bounds = [kernel.bind(args) for args in arg_sets]
    assert retired[0] not in bounds and retired[0]._config is None
    assert [bound._config for bound in bounds] == [selected] * 2


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_multi_shape_does_not_bind_again_for_a_key_function_that_varies():
    """A ``key=`` function that answers differently for the same arguments
    leaves the bound case without a key, and no ``reset`` retired its
    binding.  The call fails at once and does not bind the case again: the
    one binding has the one answer.  The failure is raised, not asserted,
    so that ``python -O`` does not bind without end."""
    kernel = helion.kernel(
        _specialized_offset.fn, static_shapes=False, key=lambda *args: object()
    )
    with (
        _multi_shape_on_cpu(kernel, ()),
        pytest.raises(helion.exc.InvalidAPIUsage, match="key= function"),
    ):
        kernel.autotune_multi([(torch.empty(8), 0)], cache_tag="varying-key")


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_multi_shape_refuses_a_key_whose_read_does_not_end():
    """A case is keyed behind its bind, in every pass, and the reads of its
    key are reads of the call's arguments as those of the bind are: one
    that does not end is the refusal of the arguments, where the bind would
    have made it.  The bind comes first and refuses what does not end by
    then, so this takes a value that changes between the two, as another
    thread can change it: a constexpr that holds itself once the case is
    bound, which the walk for the tensors of the signature does not come
    back from."""

    @dataclass(eq=False)
    class Held:
        items: list[object]

    def unread(x, held: hl.constexpr):
        out = torch.empty_like(x)
        for tile in hl.tile(x.numel()):
            out[tile] = x[tile] + 2.0
        return out

    held = Held([1])
    kernel = helion.kernel(unread)
    bind = kernel.bind
    bounds = []

    def bind_then_hold(args):
        bounds.append(bind(args))
        held.items.append(held)
        return bounds[-1]

    with (
        _multi_shape_on_cpu(kernel, ()),
        patch.object(kernel, "bind", bind_then_hold),
        pytest.raises(
            TypeError,
            match="unsupported arguments of kernel 'unread': one of them holds "
            "itself or holds a value that does",
        ) as raised,
    ):
        kernel.autotune_multi([(torch.empty(8), held)], cache_tag="endless-key")
    assert isinstance(raised.value.__cause__, RecursionError)
    assert len(bounds) == 1 and bounds[0]._config is None


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_multi_shape_binds_a_fresh_case_again_after_a_reset():
    """The second case gets a fresh binding, and ``reset``, as another
    thread can call it, retires that binding before the call tunes.  The
    case is bound again: the selection is that of a binding which the
    kernel still answers for."""
    kernel = helion.kernel(_selected_anchor.fn)
    tensor = torch.empty(17)
    arg_sets = [(tensor, BooleanFragment(), FIRST), (tensor, SELECTOR, FIRST)]
    bind = kernel.bind
    retired = []

    def bind_then_reset(args):
        bound = bind(args)
        if bound.env.requires_fresh_binding and not retired:
            retired.append(bound)
            kernel.reset()
        return bound

    # Both cases are bound twice.
    with (
        _multi_shape_on_cpu(kernel, (), (), (), ()),
        patch.object(kernel, "bind", bind_then_reset),
    ):
        kernel.autotune_multi(arg_sets, cache_tag="fresh-reset")
    assert len(retired) == 1 and retired[0]._config is None
    assert len(kernel._fresh_selections) == 1


@onlyBackends(["triton", "cute"])
@skipIfRefEager("checks a function default shared across shapes")
def test_multi_shape_rechecks_a_function_in_its_own_default_holder():
    registry = {}

    def act(v, table=registry):
        return v + 2

    registry["act"] = act

    def epilogue(v, f=act):
        return f(v)

    @helion.kernel(static_shapes=False)
    def apply(x, op):
        out = torch.empty_like(x)
        for t in hl.tile(x.numel()):
            out[t] = op(x[t])
        return out

    args = [(torch.empty(n), epilogue) for n in (8, 16)]
    with _multi_shape_on_cpu(apply, (), ()) as calls:
        apply.autotune_multi(args, cache_tag="recursive-holder")
        assert len(calls) == 1
        bound = apply.bind(args[0])
        assert apply.bind(args[1]) is bound
        # A single-shape bind rechecks the same walk when a subclass
        # can run caller code. It still shares the dynamic binding.
        assert apply.bind((torch.empty(32).as_subclass(_Derived), epilogue)) is bound
        assert _offset(bound) == [2]


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
@pytest.mark.parametrize("change", ["layout", "default"])
def test_multi_shape_retry_keeps_the_first_snapshot_of_a_reused_fresh_case(change):
    @helion.kernel
    def kernel(x, selector: hl.constexpr, value: hl.constexpr, read):
        out = torch.empty_like(x)
        for tile in hl.tile(x.numel()):
            anchors = (FIRST,) if selector == SELECTOR else (SECOND,)
            for anchor in anchors:
                if value == anchor:
                    out[tile] = x[tile] + read()
                else:
                    out[tile] = x[tile] + 5.0
        return out

    def make_reader(cfg):
        return lambda items=cfg: items[0]

    cfg = [2]
    x, y = torch.empty(32), torch.empty(32)
    arg_sets = [
        (x, BooleanFragment(), FIRST, make_reader([2])),
        (y, SELECTOR, FIRST, make_reader(cfg)),
    ]
    bind = kernel.bind
    fresh = []

    def bind_then_change(args):
        if fresh and args[0] is x:
            if change == "layout":
                y.resize_(64)
            else:
                cfg[0] = 7
        bound = bind(args)
        if bound.env.requires_fresh_binding and not fresh:
            fresh.append(bound)
            # Model a subsequent binding extending the specialization
            # schema without resetting the invocation-local binding.
            kernel._specialization_generation += 1
        return bound

    message = (
        "input tensor layout changed" if change == "layout" else "argument key changed"
    )
    with (
        _multi_shape_on_cpu(kernel, (), (), (), ()) as calls,
        patch.object(kernel, "bind", bind_then_change),
        pytest.raises(helion.exc.InvalidAPIUsage, match=message),
    ):
        kernel.autotune_multi(arg_sets, cache_tag="fresh-retry")
    if change == "layout":
        assert y.size() == (64,)
    else:
        assert cfg == [7]
    assert len(fresh) == 1
    assert _offset(fresh[0]) == [2]
    assert not calls


@helion.kernel(autotune_effort="none")
def _selected_offset(x, i: int, a: int = 10, b: int = 20):
    value = hl.specialize((a, b)[hl.specialize(i)])
    out = torch.empty_like(x)
    for tile in hl.tile(x.numel()):
        out[tile] = x[tile] + value
    return out


@onlyBackends(["triton", "cute"])
@pytest.mark.parametrize("route", ["canonical", "alias"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_later_binding_keys_the_value_that_its_trace_specializes(route):
    """The first binding of the signature specializes ``i`` and ``a``, and
    the one of the other ``i`` specializes ``b``, which the schema of the
    signature does not key.  A call with another ``b`` must not get the
    code that adds the first one, by the full signature or by the one
    that leaves the defaults out."""
    kernel = helion.kernel(_selected_offset.fn, autotune_effort="none")
    x = torch.empty(17)
    defaults = () if route == "alias" else (10, 20)
    with (
        cpu_render_target(),
        patch.object(BoundKernel, "ensure_config_exists", _compile_observer),
    ):
        assert _offset(kernel(x, 0, *defaults)) == [10]
        second = kernel(x, 1, *defaults)
        assert _offset(second) == [20]
        third = kernel(x, 1, 10, 30)
        assert third is not second
        assert _offset(third) == [30]
        # The fast paths of a repeated call, and a call on a binding.
        assert kernel(x, 1, 10, 30) is third
        assert kernel(x, 1, *defaults) is second
        assert second(x, 1, 10, 30) is third
        first = kernel(x, 0, *defaults)
        assert _offset(first) == [10]
        assert kernel.bind((x, 0, 10, 20)) is first
        assert _offset(kernel(x, 0, 40, 20)) == [40]
    for key in kernel._bound_kernels:
        if key.specialization_key == second._base_spec_key:
            assert len(key.extra_results) == len(
                kernel._specialize_extra[key.specialization_key]
            )


def _value_name(parameter):
    """The name that a key which names its extras gives the value of
    ``parameter`` that a trace specializes."""
    return repr(("value", LocalSource(parameter, is_input=True)))


def _named_extras(extra_results):
    """The extras of a key that names them, by name."""
    ((tag, named),) = extra_results
    assert tag == "named extras"
    assert all(name is not None for name, _result in named)
    return dict(named)


def _autotune_cache_key(bound, args):
    """The key of the autotune cache for ``bound`` without a device: only the
    hardware query is modelled."""
    with (
        patch(
            "helion.autotuner.local_cache.extract_device",
            return_value=torch.device("cuda:0"),
        ),
        patch(
            "helion.autotuner.local_cache.get_device_name",
            return_value="cpu-test-target",
        ),
        patch("torch.cuda.is_available", return_value=True),
    ):
        return LocalAutotuneCache(BaseSearch(bound, args)).key


@onlyBackends(["triton"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_grid_device_fact_partitions_persistent_keys():
    args = (torch.empty(17), 0, 1)

    def keys(mixed):
        with patch(
            "helion.autotuner.config_spec.ConfigSpec.grid_needs_device_key",
            return_value=mixed,
        ):
            kernel = helion.kernel(_specialized_offset.fn, autotune_effort="none")
            bound = _bind_with_fired_facts(kernel, args)
            cache_key = _autotune_cache_key(bound, args)
            return cache_key.stable_hash(), kernel.specialization_key(args)

    with cpu_render_target():
        same = keys(False)
        different = keys(True)
        assert same[0] != different[0]
        assert same[1] != different[1]
        assert same == keys(False)


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_keys_that_outlive_the_process_name_the_extras_of_a_grown_schema():
    """Two processes bind the two values of ``i`` in opposite orders: the
    schema of the one holds ``i``, ``a`` and then ``b``, that of the other
    ``i``, ``b`` and then ``a``.  The results of ``(1, a=10, b=20)`` in the
    one are those of ``(1, a=20, b=10)`` in the other, for code that adds 20
    and code that adds 10.  A key of the autotune cache and a
    specialization key name every extra of a schema that a later binding
    added to, so that the two share neither; a call that leaves the
    defaults out packs the same named results.  A schema that no later
    binding added to holds its results as they are."""
    x = torch.empty(17)
    i, a, b = (_value_name(parameter) for parameter in "iab")
    with cpu_render_target():
        forward = helion.kernel(_selected_offset.fn, autotune_effort="none")
        forward.bind((x, 0, 10, 20))
        added_b = forward.bind((x, 1, 10, 20))
        backward = helion.kernel(_selected_offset.fn, autotune_effort="none")
        only_b = backward.bind((x, 1, 20, 10))
        bare_key = _autotune_cache_key(only_b, (x, 1, 20, 10))
        assert bare_key.extra_results[:2] == (1, 10)
        backward.bind((x, 0, 20, 10))
        added_a = backward.bind((x, 1, 20, 10))
        assert (_offset(added_b), _offset(added_a)) == ([20], [10])
        forward_key = forward.specialization_key((x, 1, 10, 20))
        backward_key = backward.specialization_key((x, 1, 20, 10))
        forward_cache = _autotune_cache_key(added_b, (x, 1, 10, 20))
        backward_cache = _autotune_cache_key(added_a, (x, 1, 20, 10))
        assert forward.bind((x, 1)) is added_b
        short_key = forward.specialization_key((x, 1))
    assert forward_key != backward_key
    assert forward_cache.stable_hash() != backward_cache.stable_hash()
    forward_extras = _named_extras(forward_cache.extra_results)
    backward_extras = _named_extras(backward_cache.extra_results)
    assert [forward_extras[name] for name in (i, a, b)] == [1, 10, 20]
    assert [backward_extras[name] for name in (i, a, b)] == [1, 20, 10]
    assert forward_key[-1:] == forward_cache.extra_results
    assert short_key[-1] == forward_cache.extra_results


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_later_binding_whose_extension_fails_is_added_by_the_next_bind():
    """The bind of the binding that specializes ``b`` fails while it
    publishes ``b``.  The schema is as it was, and so is what the signature
    is known to key: the next bind of those arguments adds ``b``."""
    kernel = helion.kernel(_selected_offset.fn, autotune_effort="none")
    x = torch.empty(17)
    with cpu_render_target():
        kernel.bind((x, 0, 10, 20))
        with (
            patch.object(
                kernel,
                "_extend_bound_kernel_specializations",
                side_effect=RuntimeError("no extension"),
            ),
            pytest.raises(RuntimeError, match="no extension"),
        ):
            kernel.bind((x, 1, 10, 20))
        second = kernel.bind((x, 1, 10, 20))
        assert kernel.bind((x, 1, 10, 30)) is not second
        assert kernel.bind((x, 1, 10, 20)) is second


@helion.kernel(static_shapes=False, autotune_effort="none")
def _scaled_by_row_plus_offset(x, row, value: int):
    offset = hl.specialize(value)
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile(x.size()):
        out[tile_m, tile_n] = x[tile_m, tile_n] * row[tile_m, tile_n] + offset
    return out


def _render_ahead_of_every_bind(kernel, args):
    """Generate the code of a bound kernel that no bind of ``kernel`` made.
    Its guard facts become the schema of a signature that has none; the
    signature is returned."""
    direct = BoundKernel(kernel, args)
    signature = direct._base_spec_key
    assert signature not in kernel._specialize_extra
    direct.to_code()
    facts = kernel._specialize_extra[signature]
    assert facts and all(
        isinstance(fact, PreparedMetadataSpecializationExtractor)
        and isinstance(fact.extractor, _GuardedInputFact)
        for fact in facts
    )
    return signature


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_first_binding_adds_its_trace_to_a_schema_of_guard_facts():
    """The code of a bound kernel that no bind made broadcasts the one row
    of ``row``, a guard fact, and the facts are published as the schema of
    its signature.  The first bind of the signature must not take them for
    what its trace keys: it adds the value that it specializes, so that a
    call with another value does not get its code.  A key that outlives
    the process names the extras of such a schema, which holds them in the
    order of this process."""
    kernel = helion.kernel(
        _scaled_by_row_plus_offset.fn, static_shapes=False, autotune_effort="none"
    )
    x, row = torch.empty(8, 16), torch.empty(1, 16)
    with cpu_render_target():
        signature = _render_ahead_of_every_bind(kernel, (x, row, 3))
        first = kernel.bind((x, row, 3))
        second = kernel.bind((x, row, 5))
        assert second is not first
        assert (_offset(first), _offset(second)) == ([3], [5])
        assert kernel.bind((x, row, 3)) is first
        key = _autotune_cache_key(second, (x, row, 5))
        schema = kernel._specialize_extra[signature]
    assert _named_extras(key.extra_results)[_value_name("value")] == 5
    assert {len(key.extra_results) for key in kernel._bound_kernels} == {len(schema)}


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_first_binding_of_a_schema_of_guard_facts_is_cached_under_its_facts():
    """The first bind of a signature whose schema code generation published
    extends that schema while the signature has no compiler facts.  It
    publishes its own ahead of the extension, so that the cache holds the
    binding under one key, of both schemas; a later binding that registers
    another fact merges it into that key, and failed on one without facts."""
    kernel = helion.kernel(
        _scaled_by_row_plus_offset.fn, static_shapes=False, autotune_effort="none"
    )
    x, row, rows = torch.empty(8, 16), torch.empty(1, 16), torch.empty(8, 16)
    with cpu_render_target():
        signature = _render_ahead_of_every_bind(kernel, (x, row, 3))
        first = _bind_with_fired_facts(kernel, (x, row, 3), "device_num_sm")
        (key,) = kernel._bound_kernels
        assert [fact for fact, _ in key.compiler_seed_results] == ["device_num_sm"]
        # Another class of the guard facts, with one more compiler fact.
        second = _bind_with_fired_facts(
            kernel, (x, rows, 3), "device_num_sm", "input_tensor_metadata"
        )
        assert second is not first
        assert kernel.bind((x, row, 3)) is first
        assert kernel.bind((x, rows, 3)) is second
    facts = [
        extractor.fact
        for extractor in kernel._compiler_seed_specialize_extra[signature]
    ]
    assert facts == ["device_num_sm", "input_tensor_metadata"]
    for key in kernel._bound_kernels:
        assert [fact for fact, _ in key.compiler_seed_results] == facts


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_keys_name_runtime_and_guard_extras_of_a_grown_schema():
    """A schema that a later binding added a value to also holds what its
    bindings append in the order of the process: runtime input
    specializations and guard facts.  Its keys name those as well.  A
    compiler fact that a later binding registers changes the schema in
    the same way."""
    kernel = helion.kernel(
        _row_copy_of_selected_columns.fn,
        static_shapes=False,
        disable_autotuner_heuristics=True,
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    storage = torch.empty(3, 16)
    with cpu_render_target():
        kernel.bind((storage[:, :5], 0))
        # Collapses the one column under CuTe, which keys a guard fact.
        kernel.bind((storage[:, :1], 0))
        added = kernel.bind((storage[:, :5], 1))
        key = kernel.specialization_key((storage[:, :5], 1))
        schema = kernel._specialize_extra[added._base_spec_key]
    names = _named_extras(key[-1:])
    assert len(names) == len(schema)
    runtime = [
        extractor
        for extractor in schema
        if isinstance(extractor, _RuntimeInputSpecializationExtractor)
    ]
    facts = [
        extractor
        for extractor in schema
        if isinstance(extractor, PreparedMetadataSpecializationExtractor)
        and isinstance(extractor.extractor, _GuardedInputFact)
    ]
    assert len(runtime) == sum(name.startswith("runtime input: ") for name in names)
    assert len(facts) == sum(name.startswith("_GuardedInputFact(") for name in names)
    if _get_backend() == "cute":
        assert runtime and facts

    offsets = helion.kernel(
        _specialized_offset.fn, static_shapes=False, autotune_effort="none"
    )
    short = torch.empty(8)
    with cpu_render_target():
        _bind_with_fired_facts(offsets, (short, 0, 1))
        bare = offsets.specialization_key((short, 0, 1))
        _bind_with_fired_facts(offsets, (short, 1, 1), "input_tensor_metadata")
        named = offsets.specialization_key((short, 0, 1))
    assert 0 in bare
    assert _named_extras(named[-1:])[_value_name("value")] == 0


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_key_is_of_one_schema_generation_when_a_bind_merges_a_fact_meanwhile():
    """While a specialization key is read, a bind on another thread, as the
    read of a compiler fact stands in for here, makes a later binding that
    registers one more fact.  The key holds the extras and the facts of the
    schemas after that bind, not the bare extras of the one before it with
    the facts of the one after it."""
    kernel = helion.kernel(
        _specialized_offset.fn, static_shapes=False, autotune_effort="none"
    )
    short = torch.empty(8)
    evaluate = _CompilerSeedSpecializationExtractor.__call__
    merged = []

    def merge_then_evaluate(extractor, values):
        if not merged:
            merged.append(True)
            _bind_with_fired_facts(
                kernel, (short, 1, 1), "device_num_sm", "input_tensor_metadata"
            )
        return evaluate(extractor, values)

    with cpu_render_target():
        _bind_with_fired_facts(kernel, (short, 0, 1), "device_num_sm")
        with patch.object(
            _CompilerSeedSpecializationExtractor, "__call__", merge_then_evaluate
        ):
            key = kernel.specialization_key((short, 0, 1))
    assert merged
    tag, facts = key[-2]
    assert tag == "compiler_seed_results"
    assert "input_tensor_metadata" in {fact for fact, _value in facts}
    assert _named_extras(key[-1:])[_value_name("value")] == 0


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_autotune_cache_key_names_its_extras_when_a_reset_lands_meanwhile():
    """``reset``, as another thread can call it, lands while the key of the
    autotune cache is read for a binding of a grown schema.  The key is of
    the schema that its results were read from, and names them as that
    schema's keys do."""
    kernel = helion.kernel(_selected_offset.fn, autotune_effort="none")
    x = torch.empty(17)
    args = (x, 1, 10, 20)
    evaluate = _CompilerSeedSpecializationExtractor.__call__
    resets = []

    def reset_then_evaluate(extractor, values):
        if not resets:
            resets.append(True)
            kernel.reset()
        return evaluate(extractor, values)

    with cpu_render_target():
        _bind_with_fired_facts(kernel, (x, 0, 10, 20), "device_num_sm")
        added_b = _bind_with_fired_facts(kernel, args, "device_num_sm")
        with patch.object(
            _CompilerSeedSpecializationExtractor, "__call__", reset_then_evaluate
        ):
            key = kernel._create_bound_kernel_cache_key(
                added_b, args, added_b._base_spec_key, persistent=True
            )
    assert resets
    assert _named_extras(key.extra_results)[_value_name("b")] == 20


class _HookedLock:
    """A lock that calls ``before`` ahead of each acquisition: what another
    thread does between two critical sections."""

    def __init__(self, lock, before):
        self.lock = lock
        self.before = before

    def __enter__(self):
        self.before()
        return self.lock.__enter__()

    def __exit__(self, *error):
        return self.lock.__exit__(*error)


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_autotune_cache_key_of_a_binding_retired_between_two_reads_is_its_own():
    """While the key of the autotune cache is read for a binding of a grown
    schema, a bind on another thread changes the schema, so that the read
    starts again, and ``reset`` lands before it does.  The binding is
    retired then, and its key holds the results of its own extractors, in
    the order of its trace, not those of the schema that the reset took."""
    kernel = helion.kernel(
        _selected_offset.fn, static_shapes=False, autotune_effort="none"
    )
    x = torch.empty(17)
    args = (x, 1, 10, 20)
    evaluate = _CompilerSeedSpecializationExtractor.__call__
    lock = kernel._specialize_extra_lock
    steps = []

    def extend_then_evaluate(extractor, values):
        if not steps:
            steps.append("extending")
            _bind_with_fired_facts(
                kernel,
                (x, 1, 10, 30),
                "device_num_sm",
                "input_tensor_metadata",
            )
            steps.append("extended")
        return evaluate(extractor, values)

    def reset_before_the_second_read():
        if steps[-1:] == ["extended"]:
            steps.append("validating")
        elif steps[-1:] == ["validating"]:
            steps.append("reset")
            kernel.reset()

    with cpu_render_target():
        _bind_with_fired_facts(kernel, (x, 0, 10, 20), "device_num_sm")
        added_b = _bind_with_fired_facts(kernel, args, "device_num_sm")
        own = added_b._specialize_extra()
        published = kernel._specialize_extra[added_b._base_spec_key]
        assert len(published) == len(own) + 1
        kernel._specialize_extra_lock = _HookedLock(lock, reset_before_the_second_read)
        with patch.object(
            _CompilerSeedSpecializationExtractor, "__call__", extend_then_evaluate
        ):
            key = kernel._create_bound_kernel_cache_key(
                added_b, args, added_b._base_spec_key, persistent=True
            )
        kernel._specialize_extra_lock = lock
    assert steps == ["extending", "extended", "validating", "reset"]
    assert key.extra_results == tuple(extractor(args) for extractor in own)


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_late_descriptor_has_its_name_when_its_schema_is_published():
    """Code generation publishes a descriptor to a grown schema, twice in
    one call, as two plans of one layout give it.  The schema gets a slot
    for each, as it did, and a key that is read as soon as the schema holds
    them, as another thread can read it, names both."""
    kernel = helion.kernel(_selected_offset.fn, autotune_effort="none")
    x = torch.empty(17)
    args = (x, 1, 10, 20)
    publish = kernel._extend_bound_kernel_specializations
    keys = []

    def publish_then_read(*positional, **keywords):
        published = publish(*positional, **keywords)
        keys.append(kernel.specialization_key(args))
        return published

    with cpu_render_target():
        kernel.bind((x, 0, 10, 20))
        added_b = kernel.bind(args)
        slots = len(kernel._specialize_extra[added_b._base_spec_key])
        with patch.object(
            kernel, "_extend_bound_kernel_specializations", publish_then_read
        ):
            added_b._extend_descriptor_specializations(
                {},
                ["late", "late"],
                lambda descriptor: PreparedMetadataSpecializationExtractor(
                    lambda values: 7
                ),
            )
        assert len(kernel._specialize_extra[added_b._base_spec_key]) == slots + 2
    (key,) = keys
    ((_tag, named),) = key[-1:]
    assert named[-2:] == (("generated code: 'late'", 7),) * 2


@helion.kernel(static_shapes=False, autotune_effort="none")
def _offset_or_rows(x, i: int):
    count = (x.size(0), x.storage_offset())[hl.specialize(i)]
    n = hl.specialize(count)
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + n
    return out


@onlyBackends(["triton", "cute"])
@pytest.mark.parametrize("first", [1, 0])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_binding_that_specializes_a_storage_offset_is_refused(first):
    """``hl.specialize`` takes a size or a stride of an input: the
    extractors of a specialized value read nothing else of a tensor.  A
    binding whose trace specializes a storage offset is refused with that
    error, as the first binding of its signature, which failed an
    assertion, and as a later one, which bound without a key for the
    offset."""
    kernel = helion.kernel(
        _offset_or_rows.fn, static_shapes=False, autotune_effort="none"
    )
    x = torch.ones(16)[4:12]
    with cpu_render_target():
        rows = kernel.bind((x, 0)) if first == 0 else None
        generation = kernel._specialization_generation
        facts = dict(kernel._compiler_seed_specialize_extra)
        # The refused trace registers a compiler fact as well.
        with pytest.raises(helion.exc.SpecializeArgType):
            _bind_with_fired_facts(kernel, (x, 1), "input_tensor_metadata")
        # The refused bind leaves the schemas and the cache as they were.
        assert kernel._specialization_generation == generation
        assert kernel._compiler_seed_specialize_extra == facts
        assert rows is None or kernel.bind((x, 0)) is rows


def _captured_rows(x, pick):
    n = hl.specialize(pick().size(0))
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + n
    return out


class _PickedRows(NamedTuple):
    """A callable record whose captured tensor is one of two fields, chosen
    by a third: its key and its prepared guard read the fields (the bool by
    type), not what its ``__closure__`` property returns."""

    second: bool
    rows: tuple[torch.Tensor, torch.Tensor]

    @property
    def fn(self):
        r = self.rows[self.second]
        return lambda: r

    def __call__(self):
        return self.fn()

    @property
    def __closure__(self):
        return self.fn.__closure__


def _zero_size(x):
    return 1 if x.size(0) == 0 else 0


def _rank_stride(x):
    if x.ndim < 2:
        return 7
    return int(x.stride(1))


@onlyBackends(["triton", "cute"])
@skipIfRefEager("checks prepared calls and the fast dispatch key")
@pytest.mark.parametrize(
    "read,case",
    [
        (_zero_size, "zero"),
        (_zero_stride, "zero"),
        (_stride_index, "stride"),
        (_stride_index, "shared"),
        (_rank_stride, "drop_axis"),
        (_rank_stride, "add_axis"),
        (_rank_stride, "shared_add_axis"),
        (_zero_size, "drop_axis"),
    ],
)
def test_callable_record_metadata_dispatch(read, case):
    """The record's fields match even when its selected cell has changed."""

    @helion.kernel(static_shapes=False, autotune_effort="none")
    def add(explicit, x, pick, helper):
        y = pick()
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = x[tile] + helper(y)
        return out

    explicit = torch.empty(17)
    if case == "shared_add_axis":
        rows = (explicit, torch.empty(17, 2))
    elif case in ("drop_axis", "add_axis"):
        # A helper's recorded axis can disappear or an axis can appear.
        # Both inputs are legal, even for a read of size(0) that returns
        # the same number.
        rows = (torch.empty(17, 2), torch.empty(17))
        if case == "add_axis":
            rows = rows[::-1]
    else:
        # A shared first argument makes the cell's stride an alias of explicit's.
        start = explicit if case == "shared" else torch.empty(17)
        if read is _zero_size:
            rows = (start, torch.empty(0))
        elif read is _zero_stride:
            rows = (start, torch.empty(1).expand(17))
        else:
            rows = (start, torch.empty(34)[::2])
    # The explicit input can supply the cell's fake tensor without
    # a device load that would separately guard identity.
    data = torch.empty_like(explicit)
    first = (explicit, data, _PickedRows(False, rows), read)
    second = (explicit, data, _PickedRows(True, rows), read)
    with (
        cpu_render_target(),
        patch.object(BoundKernel, "ensure_config_exists", _compile_observer),
    ):
        warm = add(*first)
        assert _offset(warm) == [read(rows[0])]
        prepared = add._prepared_call
        direct = warm._direct_prepared_call
        assert prepared is not None and prepared.matches(add, first)
        assert direct is not None and direct.matches(add, first)
        assert not prepared.matches(add, second)
        assert not direct.matches(add, second)
        assert add._fast_dispatch_key(first) != add._fast_dispatch_key(second)
        expected = [read(rows[1])]
        assert _offset(add(*second)) == expected
        assert _offset(warm(*second)) == expected
        add._prepared_call = None
        assert _offset(add(*first)) == [read(rows[0])]


class _CellMetadata(NamedTuple):
    second: bool
    rows: tuple[torch.Tensor, torch.Tensor]
    read: str

    @property
    def fn(self):
        r = self.rows[self.second]
        if self.read == "shape":
            return lambda: 1 if 0 in r.shape else 0
        if self.read == "input":
            return lambda: 1 if torch.numel(input=r) == 0 else 0
        if self.read == "ndim":
            return lambda: r.ndim
        if self.read == "dim":
            return lambda: r.dim()
        if self.read == "stride":
            return lambda: len(r.stride())
        return lambda: 1 if r.shape[-1] == 0 else 0

    def __call__(self):
        return self.fn()

    @property
    def __closure__(self):
        return self.fn.__closure__


@onlyBackends(["triton", "cute"])
@skipIfRefEager("checks cached and direct dispatch")
@pytest.mark.parametrize("read", ["last", "shape", "ndim", "dim", "stride", "input"])
def test_callable_record_reads_its_cell_metadata(read):
    @helion.kernel(static_shapes=False, autotune_effort="none")
    def add(x, pick):
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = x[tile] + pick()
        return out

    x = torch.empty(17)
    if read in ("shape", "stride", "input"):
        rows = (torch.empty(()), torch.empty(0))
    else:
        rows = (torch.empty(17), torch.empty(17, 0))
    first = (x, _CellMetadata(False, rows, read))
    second = (x, _CellMetadata(True, rows, read))
    with (
        cpu_render_target(),
        patch.object(BoundKernel, "ensure_config_exists", _compile_observer),
    ):
        warm = add(*first)
        assert _offset(warm) == [first[1]()]
        assert _offset(add(*second)) == [second[1]()]
        assert _offset(warm(*second)) == [second[1]()]
        assert add._fast_dispatch_key(first) != add._fast_dispatch_key(second)
        assert _offset(add(*first)) == [first[1]()]


@onlyBackends(["triton", "cute"])
@pytest.mark.parametrize("owner", ["function", "record"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_binding_that_specializes_a_captured_tensors_size_is_refused(owner):
    """``hl.specialize`` takes a size or a stride of an input.  A tensor
    that a callable argument captures is read through the callable's closure
    cell, which a backend's runtime input specialization may name; a
    specialized size of it is still refused.  The prepared paths skip a
    specialized size where the argument guard pins the tensor's metadata,
    and the guard of a callable record does not walk what its
    ``__closure__`` returns."""
    r = torch.ones(16)
    pick = (lambda: r) if owner == "function" else _PickedRows(False, (r, r))
    kernel = helion.kernel(_captured_rows, static_shapes=False, autotune_effort="none")
    with cpu_render_target(), pytest.raises(helion.exc.SpecializeArgType):
        kernel.bind((torch.ones(8), pick))


@helion.kernel(backend="cute", static_shapes=False, disable_autotuner_heuristics=True)
def _row_copy(x):
    out = torch.empty((x.size(0), x.size(1)), device=x.device, dtype=x.dtype)
    for row in hl.tile(x.size(0)):
        out[row, :] = x[row, :] + 1
    return out


@onlyBackends(["cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_later_singleton_binding_leaves_the_earlier_ones_in_the_cache():
    """A later binding whose trace collapses a size of 1 specializes that
    size, and a guard fact keys it for every binding of the signature.  The
    exact size is not added to the schema for it: the binding of the wider
    input stays in the cache."""
    kernel = helion.kernel(
        _row_copy.fn,
        backend="cute",
        static_shapes=False,
        disable_autotuner_heuristics=True,
    )
    storage = torch.empty(3, 16)
    with cpu_render_target():
        wide = kernel.bind((storage[:, :5],))
        single = kernel.bind((storage[:, :1],))
        assert single is not wide
        assert single.env.singleton_vars
        assert kernel.bind((storage[:, :5],)) is wide
        assert kernel.bind((storage[:, :1],)) is single


@helion.kernel(
    static_shapes=False,
    disable_autotuner_heuristics=True,
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def _row_copy_of_selected_columns(x, i: int):
    source = (x, x[:, ::8])[hl.specialize(i)]
    out = torch.empty((source.size(0), source.size(1)), device=x.device, dtype=x.dtype)
    for row in hl.tile(source.size(0)):
        out[row, :] = source[row, :] + 1
    return out


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_later_singleton_binding_keys_a_size_that_no_guard_fact_pins():
    """The later binding reads every eighth column: one column at a width
    of 5, which its trace collapses as a singleton.  That size is
    ``(width + 7) // 8``, and no guard fact pins the width, so the width is
    added to the schema like any value that a trace specializes: the
    binding must not serve a width of 13, which has two columns."""
    kernel = helion.kernel(
        _row_copy_of_selected_columns.fn,
        static_shapes=False,
        disable_autotuner_heuristics=True,
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    storage = torch.empty(3, 16)
    with cpu_render_target():
        kernel.bind((storage[:, :5], 0))
        single = kernel.bind((storage[:, :5], 1))
        assert single.env.singleton_vars
        double = kernel.bind((storage[:, :13], 1))
        assert double is not single
        assert not double.env.singleton_vars
        assert kernel.bind((storage[:, :5], 1)) is single
        assert kernel.bind((storage[:, :13], 1)) is double


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_later_singleton_binding_keys_a_size_under_a_fact_that_is_false():
    """The same later binding also keys "the width is 0", as a masked load
    of the columns does: an equality fact of the width whose answer at a
    width of 5 is no.  That fact says what the width is not, and the width
    is still added to the schema."""
    kernel = helion.kernel(
        _row_copy_of_selected_columns.fn,
        static_shapes=False,
        disable_autotuner_heuristics=True,
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    facts = BoundKernel._guarded_input_facts

    def with_zero_width_fact(bound):
        bound.env.keyed_size_equalities.update(
            (symbol, sympy.Integer(0)) for symbol in bound.env.singleton_vars
        )
        return facts(bound)

    storage = torch.empty(3, 16)
    with (
        cpu_render_target(),
        patch.object(BoundKernel, "_guarded_input_facts", with_zero_width_fact),
    ):
        kernel.bind((storage[:, :5], 0))
        single = kernel.bind((storage[:, :5], 1))
        assert single.env.singleton_vars and single.env.keyed_size_equalities
        assert kernel.bind((storage[:, :13], 1)) is not single
        assert kernel.bind((storage[:, :5], 1)) is single


@helion.kernel(
    backend="triton",
    static_shapes=False,
    config=helion.Config(indexing="tensor_descriptor", block_sizes=[16, 16]),
)
def _add_selected_rows(x, y, i: int):
    other = (x, y)[hl.specialize(i)]
    m, n = x.size()
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile([m, n]):
        out[tile_m, tile_n] = x[tile_m, tile_n] + other[tile_m, tile_n]
    return out


@onlyBackends(["triton"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_later_binding_keys_its_tensor_descriptor_guard():
    """The first binding loads ``x`` alone through a tensor descriptor, and
    the one of the other ``i`` loads ``y`` as well, whose layout the schema
    of the signature does not key.  A ``y`` of another layout class must
    not get the code of the contiguous one."""
    kernel = helion.kernel(
        _add_selected_rows.fn,
        backend="triton",
        static_shapes=False,
        config=helion.Config(indexing="tensor_descriptor", block_sizes=[16, 16]),
    )
    x, y = torch.empty(256, 256), torch.empty(256, 256)
    strided = torch.empty(256, 512)[:, ::2]
    with (
        cpu_render_target(),
        patch("helion._compat._supports_tensor_descriptor", return_value=True),
    ):
        kernel.bind((x, y, 0))
        contiguous = kernel.bind((x, y, 1))
        assert len(contiguous.env.tensor_descriptor_layout_guards) == 2
        other = kernel.bind((x, strided, 1))
        assert other is not contiguous
        assert kernel.bind((x, y, 1)) is contiguous
        assert kernel.bind((x, strided, 1)) is other


@helion.kernel(
    static_shapes=False,
    autotune_effort="none",
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def _copy_of_selected_host_call(x, i: int):
    x = (torch.Tensor.detach, torch.ops.aten.clone)[hl.specialize(i)](x)
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile]
    return out


class _PassthroughMode(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        return func(*args, **(kwargs or {}))


@onlyBackends(["triton"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_later_binding_keys_the_host_modes_of_its_torch_call():
    """The first binding makes no ``torch.ops`` call on the host, and the
    one of the other ``i`` makes one, which a torch mode of the user can
    answer: whether one is active is part of its key, and the schema of the
    signature does not hold it.  A bind under such a mode must not get the
    binding that was made outside it."""
    kernel = helion.kernel(
        _copy_of_selected_host_call.fn,
        static_shapes=False,
        autotune_effort="none",
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    x = torch.empty(4, 8)
    with cpu_render_target():
        assert not kernel.bind((x, 0)).env.torch_mode_sensitive
        outside = kernel.bind((x, 1))
        assert outside.env.torch_mode_sensitive
        with _PassthroughMode():
            under_mode = kernel.bind((x, 1))
            assert under_mode is not outside
            assert kernel.bind((x, 1)) is under_mode
        assert kernel.bind((x, 1)) is outside


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_multi_shape_binds_again_the_case_that_a_later_value_takes_out():
    """The bind of the second case keys the signature on ``b``, and the
    binding of the first case leaves the cache with the old schema.  The
    first case is bound again, and the call configures the binding that the
    kernel has for it afterwards."""
    kernel = helion.kernel(_selected_offset.fn)
    x = torch.empty(17)
    arg_sets = [(x, 0, 10, 20), (x, 1, 10, 20)]
    # One answer for each binding, the third for the first case's second.
    with _multi_shape_on_cpu(kernel, (), (), ()) as workload_keys:
        selected = kernel.autotune_multi(arg_sets, cache_tag="later-value")
        bounds = [kernel.bind(args) for args in arg_sets]
        assert [bound._config for bound in bounds] == [selected] * 2
        assert kernel.autotune_multi(arg_sets, cache_tag="later-value") == selected
        assert [kernel.bind(args) for args in arg_sets] == bounds
    first, repeated = workload_keys
    assert first == repeated
    # Both cases are keyed on ``i`` and on the ``b`` that the second added,
    # which the workload key names.
    named = [_named_extras(extras) for _signature, extras, _facts in first[-1]]
    assert [
        (extras[_value_name("i")], extras[_value_name("b")]) for extras in named
    ] == [(0, 20), (1, 20)]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _normalized_rows(x: torch.Tensor, strided: int) -> torch.Tensor:
    source = (x, x[:, ::2])[hl.specialize(strided)]
    m, n = source.size()
    out = torch.empty_like(source)
    for rows in hl.tile(m):
        value = source[rows, :].to(torch.float32)
        scale = torch.rsqrt(torch.mean(value * value, -1) + 1e-6)
        out[rows, :] = (value * scale[:, None]).to(x.dtype)
    return out


@onlyBackends(["cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_later_binding_keys_its_signature_on_the_sm_count_of_its_seeds():
    """A row reduction of 120 rows gets its cluster seeds on a device of 132
    SMs and none on one of 114.  Its signature's first binding is of the
    strided rows, which register no fact.  The binding that was seeded for
    132 SMs must not serve the device of 114, and the first binding keeps
    its place on the device that it was bound for."""
    kernel = helion.kernel(
        _normalized_rows.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        ignore_warnings=[helion.exc.FastMathUnused],
    )
    x = torch.empty((120, 7168), dtype=torch.bfloat16)

    def bind(strided, num_sm):
        with cpu_render_target(
            fake_device_sm_count=num_sm,
            num_sm=num_sm,
            reduction_smem_budget_bytes=232448,
        ):
            return kernel.bind((x, strided))

    def cluster_seeds(bound):
        return sum(
            seed.config.get("cute_cluster_n", 1) != 1
            for seed in bound.config_spec.compiler_seed_configs
        )

    strided = bind(1, 132)
    assert strided._compiler_seed_specialization_extractors == ()
    seeded = bind(0, 132)
    assert cluster_seeds(seeded) > 0
    assert [
        extractor.fact for extractor in seeded._compiler_seed_specialization_extractors
    ] == ["device_num_sm"]
    unseeded = bind(0, 114)
    assert unseeded is not seeded
    assert cluster_seeds(unseeded) == 0
    assert bind(0, 132) is seeded
    assert bind(0, 114) is unseeded
    assert bind(1, 132) is strided


@helion.kernel(static_shapes=False, autotune_effort="none")
def _row_sum_plus_callable(x, addend_of):
    m, _n = x.size()
    out = torch.empty([m], dtype=x.dtype, device=x.device)
    for rows in hl.tile(m):
        out[rows] = x[rows, :].sum(-1) + addend_of(rows)
    return out


def _rows_of(table, nested=False):
    """A function that reads the rows of ``table``, which it captures in a
    cell of its own or, ``nested``, in the cell of a function that it
    calls."""

    def direct(rows):
        return table[rows]

    return (lambda rows: direct(rows)) if nested else direct


@onlyBackends(["triton", "cute"])
@pytest.mark.parametrize("nested", [False, True])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_exact_input_metadata_holds_the_tensors_that_a_callable_captures(nested):
    """The trace lifts the tensor in the closure of a function argument as
    an input of the kernel, and a binding that registers the exact metadata
    of its inputs holds that tensor's sizes for facts of every call.  Its
    key must hold them: the binding for a captured table of 512 elements
    is not the one for a table of 384."""
    kernel = helion.kernel(
        _row_sum_plus_callable.fn, static_shapes=False, autotune_effort="none"
    )
    x = torch.empty(64, 512)

    def call(elements):
        with patch(
            "helion.runtime.kernel.compiler_seed_specialization_facts",
            return_value=frozenset({"input_tensor_metadata"}),
        ):
            return kernel(x, _rows_of(torch.empty(elements), nested))

    with (
        cpu_render_target(),
        patch.object(BoundKernel, "ensure_config_exists", _compile_observer),
    ):
        wide = call(512)
        if _get_backend() == "cute":
            # The row sum registers the fact itself, and holds the hints of
            # its trace for the sizes of every call.
            assert wide.env.exact_input_metadata_holds()
        narrow = call(384)
        assert narrow is not wide
        assert call(512) is wide
        assert call(384) is narrow
    (metadata,) = (
        metadata
        for key, bound in kernel._bound_kernels.items()
        if bound is narrow
        for fact, metadata in key.compiler_seed_results
        if fact == "input_tensor_metadata"
    )
    callable_path = (("sequence", tuple, 1), *[("closure", 0)] * (1 + nested))
    assert metadata == (
        ((("sequence", tuple, 0),), (64, 512), (512, 1)),
        (callable_path, (384,), (1,)),
    )


@dataclass
class _Hooks:
    rows: object


def test_closure_tensors_are_in_the_exact_metadata():
    """The exact metadata names a captured tensor by the index of its cell,
    through the containers and the functions that a cell holds and in the
    containers that hold a function.  The tensors of the arguments have
    the roles that the walk without closures gives them."""
    x, y = torch.empty(4, 6), torch.empty(8)
    plain = (x, [y, {"b": x, "a": (y,)}], _Hooks([x]), ConstExpr(y), 3)
    assert [path for path, _size, _stride in _input_tensor_metadata(plain)] == [
        path for path, _tensor in _walk_input_tensors(plain)
    ]
    assert len(_input_tensor_metadata(plain)) == 5
    for holder, step in (
        ({"rows": _rows_of(x)}, ("mapping", dict, str, "rows")),
        (_Hooks(_rows_of(x)), ("dataclass", _Hooks, "rows")),
    ):
        assert _input_tensor_metadata((holder,)) == (
            ((("sequence", tuple, 0), step, ("closure", 0)), (4, 6), (6, 1)),
        )

    def cells():
        if False:
            unset = None
        pair = (x, _rows_of(y))
        return lambda: (pair, unset, y)

    assert _input_tensor_metadata((y, _rows_of(x), cells())) == (
        ((("sequence", tuple, 0),), (8,), (1,)),
        ((("sequence", tuple, 1), ("closure", 0)), (4, 6), (6, 1)),
        (
            (("sequence", tuple, 2), ("closure", 0), ("sequence", tuple, 0)),
            (4, 6),
            (6, 1),
        ),
        (
            (
                ("sequence", tuple, 2),
                ("closure", 0),
                ("sequence", tuple, 1),
                ("closure", 0),
            ),
            (8,),
            (1,),
        ),
        ((("sequence", tuple, 2), ("closure", 2)), (8,), (1,)),
    )
    # A function that calls itself captures itself: the walk does not
    # enter it again.

    def countdown(n):
        return y if n == 0 else countdown(n - 1)

    assert _input_tensor_metadata((countdown,)) == (
        ((("sequence", tuple, 0), ("closure", 1)), (8,), (1,)),
    )
    # So can a list, a dict or a dataclass in a cell hold itself; a tensor
    # that is reached twice without a cycle has both its paths.
    items = [y]
    items.append(items)
    assert _input_tensor_metadata((lambda: items, [y, y])) == (
        (
            (("sequence", tuple, 0), ("closure", 0), ("sequence", list, 0)),
            (8,),
            (1,),
        ),
        ((("sequence", tuple, 1), ("sequence", list, 0)), (8,), (1,)),
        ((("sequence", tuple, 1), ("sequence", list, 1)), (8,), (1,)),
    )
    shared = [y]
    pair = (shared, shared)
    assert [
        path[2:] for path, _size, _stride in _input_tensor_metadata((lambda: pair,))
    ] == [
        (("sequence", tuple, 0), ("sequence", list, 0)),
        (("sequence", tuple, 1), ("sequence", list, 0)),
    ]
    loop = {"y": y}
    loop["loop"] = loop
    node = _Hooks(None)
    node.rows = [node, y]
    assert _input_tensor_metadata((lambda: (loop, node),)) == (
        (
            (("sequence", tuple, 0), ("closure", 0), ("mapping", dict, str, "y")),
            (8,),
            (1,),
        ),
        (
            (
                ("sequence", tuple, 0),
                ("closure", 1),
                ("dataclass", _Hooks, "rows"),
                ("sequence", list, 1),
            ),
            (8,),
            (1,),
        ),
    )
    # A Helion API function is flat to the walk, as the argument and in a
    # cell: the trace takes it as it is and lifts none of its cells.  (The
    # mark is what ``api`` leaves on a function that it made.)
    marked = _rows_of(x)
    assert _input_tensor_metadata((y, marked, lambda: marked)) == (
        ((("sequence", tuple, 0),), (8,), (1,)),
        ((("sequence", tuple, 1), ("closure", 0)), (4, 6), (6, 1)),
        (
            (("sequence", tuple, 2), ("closure", 0), ("closure", 0)),
            (4, 6),
            (6, 1),
        ),
    )
    marked._helion_api_function = marked
    assert _input_tensor_metadata((y, marked, lambda: marked)) == (
        ((("sequence", tuple, 0),), (8,), (1,)),
    )
    assert _input_tensor_metadata((y, hl.atomic_add, [hl.atomic_add])) == (
        ((("sequence", tuple, 0),), (8,), (1,)),
    )
    # The argument of a constexpr parameter, named by its position, is read
    # without its closures, in a container as well: the trace takes it as
    # it is.  Its tensors have the roles that they had.
    assert _input_tensor_metadata(
        (y, _rows_of(x), [x, _rows_of(y)]), frozenset({1, 2})
    ) == (
        ((("sequence", tuple, 0),), (8,), (1,)),
        ((("sequence", tuple, 2), ("sequence", list, 0)), (4, 6), (6, 1)),
    )
    # A captured tensor of a layout without strides has None for them.  One
    # of another class than torch.Tensor and nn.Parameter is left out, a
    # subclass of nn.Parameter as well, and so is one that holds a stride
    # or a size of its own, and one of torch.Tensor that asks Python for
    # its strides.
    compressed = _sparse_csr()
    derived = torch.empty(3).as_subclass(_Derived)
    weight = torch.nn.Parameter(torch.empty(5))
    shadowed = torch.empty(7)
    shadowed.stride = lambda: (2,)
    sized = torch.empty(9)
    sized.size = lambda: torch.Size((3,))
    restrided = _RestridedParameter(torch.empty(11))
    dispatched = tensor_that_dispatches_its_strides(13)
    assert _input_tensor_metadata(
        (
            y,
            lambda: (
                compressed,
                derived,
                weight,
                shadowed,
                sized,
                restrided,
                dispatched,
            ),
        )
    ) == (
        ((("sequence", tuple, 0),), (8,), (1,)),
        ((("sequence", tuple, 1), ("closure", 0)), (2, 2), None),
        ((("sequence", tuple, 1), ("closure", 6)), (5,), (1,)),
    )
    assert _input_tensor_metadata((derived,)) == (
        ((("sequence", tuple, 0),), (3,), (1,)),
    )


class _Derived(torch.Tensor):
    pass


@onlyBackends(["triton"])
def test_xpu_tensor_subclass_keys_do_not_invoke_device_overrides(monkeypatch):
    class Wrapper(torch.Tensor):
        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            raise AssertionError("dispatch should not run while reading a device")

    @helion.kernel(
        backend="triton", static_shapes=True, disable_autotuner_heuristics=True
    )
    def kernel(shape, x):
        return x

    shape = torch.empty(4)
    left = torch.empty(4).as_subclass(_Derived)
    right = torch.empty(4).as_subclass(_Derived)
    devices = (torch.device("xpu", 0), torch.device("xpu", 1))
    monkeypatch.setattr(torch.version, "xpu", "test")
    monkeypatch.setattr(
        sys.modules["helion.runtime.kernel"],
        "xpu_model",
        lambda device: ("test", str(device.index)),
    )
    with patch(
        "helion.runtime.kernel._native_device",
        side_effect=lambda tensor: (
            devices[0]
            if tensor is left
            else devices[1]
            if tensor is right
            else tensor.device
        ),
    ):
        assert kernel._base_specialization_key(
            (shape, left)
        ) != kernel._base_specialization_key((shape, right))
    # A wrapper has an XPU storage and dispatch key even on a CPU build.
    wrappers = [
        torch.Tensor._make_wrapper_subclass(
            Wrapper, (4,), device=d, dtype=torch.float32, dispatch_device=True
        )
        for d in devices
    ]
    assert kernel._base_specialization_key(
        (shape, wrappers[0])
    ) != kernel._base_specialization_key((shape, wrappers[1]))


class _RestridedParameter(torch.nn.Parameter):
    def stride(self, *args):
        return (2,)


def _sparse_csr():
    with warnings.catch_warnings():
        # (Torch warns that the layout is in beta.)
        warnings.simplefilter("ignore", UserWarning)
        return torch.eye(2).to_sparse_csr()


@helion.kernel(static_shapes=False, autotune_effort="none")
def _add_one_beside(x, unused: hl.constexpr):
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + 1
    return out


@onlyBackends(["triton", "cute"])
@pytest.mark.parametrize("cycle", ["function", "list"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_binding_with_a_function_whose_cells_hold_a_cycle(cycle):
    """A constexpr argument keys a function by its identity, whatever its
    cells hold, and the trace takes those cells as they are.  The record
    of the inputs' exact metadata that a dynamic-shape binding takes at
    its bind does not look into them either: a function that calls itself
    and one whose cell holds a list that holds itself bind as they did."""
    if cycle == "function":

        def unused(n):
            return 0 if n == 0 else unused(n - 1)

    else:
        items = []
        items.append(items)

        def unused():
            return items

    kernel = helion.kernel(
        _add_one_beside.fn, static_shapes=False, autotune_effort="none"
    )
    x = torch.empty(8)
    with cpu_render_target():
        bound = kernel.bind((x, unused))
        assert kernel.bind((x, unused)) is bound


def _add_one_beside_and_flag(x, unused: hl.constexpr, flag: hl.constexpr = False):
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + 1
    return out


def _add_one_beside_a_function_and_flag(x, unused, flag: hl.constexpr = False):
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + 1
    return out


@onlyBackends(["triton", "cute"])
@pytest.mark.parametrize(
    "route",
    [
        "constexpr",
        "torch_function",
        "torch_dispatch",
        "metaclass",
        "instance_attribute",
        "dispatch_key",
        "mode",
        "class_property",
    ],
)
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_exact_metadata_runs_no_code_of_a_captured_tensor(route):
    """Reading exact input metadata must not introduce calls to the
    caller's code. A stride or layout override on a captured tensor could
    resize ``x`` after its metadata was read, as it would here.

    The trace takes the cells of a function that is the argument of a
    constexpr parameter as they are, and the key holds that function by
    its identity: a tensor in those cells is in no key, whatever its
    class.  A tensor in a cell of another function argument is an input,
    which the key asks for its sizes and, with dynamic shapes, never for
    its strides or its layout.  One of a class of the caller's could
    answer through its ``__torch_function__``, a method of its own or its
    ``__torch_dispatch__``, and is left out, also where its class says
    that it is ``torch.Tensor``; so is a tensor that holds a ``stride`` of
    its own, and one of ``torch.Tensor`` that asks Python for its strides,
    which a torch dispatch mode of the caller's would answer.  Another one
    of ``torch.Tensor`` is held, and a torch function mode of the caller's
    must not see what it is asked; nor is it asked through what the caller
    has assigned to its class, as a ``layout`` property on
    ``nn.Parameter``."""
    asked = []
    resizes = []

    def ask(name):
        asked.append(name)
        if resizes:
            resizes.pop()()

    def named(func):
        # (The getter of a property is named for the property.)
        return func.__self__.__name__ if func.__name__ == "__get__" else func.__name__

    class Recording(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            if named(func) in ("stride", "layout"):
                ask(named(func))
            return super().__torch_function__(func, types, args, kwargs)

        def stride(self, *args):
            ask("stride")
            return super().stride(*args)

    class Dispatching(torch.Tensor):
        # Strides of its own: asked for them, the tensor answers in
        # ``__torch_dispatch__``.
        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            ask(str(func))
            return (1,)

    class SaysTensor(type(torch.Tensor)):
        # ``==`` among classes is the metaclass's to answer.
        def __eq__(cls, other):
            return other is torch.Tensor or type.__eq__(cls, other)

        def __hash__(cls):
            return hash(torch.Tensor)

    class Posing(torch.Tensor, metaclass=SaysTensor):
        def stride(self, *args):
            ask("stride")
            return super().stride(*args)

    class Mode(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            if args and args[0] is captured and named(func) in ("stride", "layout"):
                ask(named(func))
            return func(*args, **(kwargs or {}))

    class DispatchMode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if args and args[0] is captured:
                ask(str(func))
                return (1,)
            return func(*args, **(kwargs or {}))

    def own_layout(self):
        # (The property is of every ``nn.Parameter`` while it is assigned.)
        if self is captured:
            ask("layout")
        return torch._C.TensorBase.__dict__["layout"].__get__(self)

    if route == "torch_dispatch":
        captured = torch.Tensor._make_wrapper_subclass(
            Dispatching,
            (4,),
            dtype=torch.float32,
            dispatch_sizes_strides_policy="strides",
        )
    elif route == "class_property":
        captured = torch.nn.Parameter(torch.zeros(4))
    elif route == "torch_function":
        captured = torch.zeros(4).as_subclass(Recording)
    elif route == "metaclass":
        captured = torch.zeros(4).as_subclass(Posing)
    elif route == "dispatch_key":
        captured = tensor_that_dispatches_its_strides(4)
    else:
        captured = torch.zeros(4)
        if route == "instance_attribute":
            # A non-contiguous view would need its strides for the width
            # key of a tensor argument, but it is in a closure here.
            captured = torch.zeros(8)[::2]

            def own_stride(*args):
                ask("stride")
                return torch.Tensor.stride(captured, *args)

            captured.stride = own_stride

    def unused():
        return captured

    kernel = helion.kernel(
        _add_one_beside_and_flag
        if route == "constexpr"
        else _add_one_beside_a_function_and_flag,
        static_shapes=False,
        autotune_effort="none",
    )
    with (
        cpu_render_target(),
        patch(
            "helion.runtime.kernel.compiler_seed_specialization_facts",
            return_value=frozenset({"input_tensor_metadata"}),
        ),
        Mode() if route in ("constexpr", "mode") else nullcontext(),
        DispatchMode() if route == "dispatch_key" else nullcontext(),
        patch.object(torch.nn.Parameter, "layout", property(own_layout))
        if route == "class_property"
        else nullcontext(),
    ):
        short = kernel.bind((torch.empty(8), unused))
        of_16 = kernel.bind((torch.empty(16), unused, False))
        of_32 = kernel.bind((torch.empty(32), unused, False))
        assert len({short, of_16, of_32}) == 3
        x = torch.empty(16)
        resizes.append(lambda: x.resize_(32))
        assert kernel.bind((x, unused)) is of_16
        assert kernel.bind((torch.empty(16), unused)) is of_16
    assert x.shape == (16,)
    assert asked == []
    # The keys of that binding, with the flag and without it, hold the
    # sizes of ``x`` and those of a captured tensor that is an input and
    # of ``torch.Tensor``.  So does the record that it took at its bind.
    in_cell = ((("sequence", tuple, 1), ("closure", 0)), (4,), (1,))
    held = (
        ((("sequence", tuple, 0),), (16,), (1,)),
        *((in_cell,) if route in ("mode", "class_property") else ()),
    )
    assert {
        metadata
        for key, bound in kernel._bound_kernels.items()
        if bound is of_16
        for fact, metadata in key.compiler_seed_results
        if fact == "input_tensor_metadata"
    } == {held}
    assert of_16._bind_input_tensor_metadata == held


# What a caller can do around the import of Helion: assign a ``size`` and a
# ``stride`` to the class ``torch.Tensor`` ahead of it, and take them back
# afterwards.  A module that binds ``torch.Tensor.stride`` when it is
# imported keeps the caller's method.  Then the sequence of
# ``test_exact_metadata_runs_no_code_of_a_captured_tensor``.
_ASSIGNED_TO_THE_CLASS_AHEAD_OF_THE_IMPORT = """
from unittest.mock import patch

import torch

captured = torch.zeros(4)
asked = []
resizes = []
methods = {name: torch._C.TensorBase.__dict__[name] for name in ("size", "stride")}


def assigned(name):
    def method(self, *args):
        if self is captured:
            asked.append(name)
            if resizes:
                resizes.pop()()
        return methods[name](self, *args)

    return method


for name in methods:
    setattr(torch.Tensor, name, assigned(name))
import helion
from helion._testing import cpu_render_target
import helion.language as hl

for name in methods:
    delattr(torch.Tensor, name)


def add_one_beside(x, unused, flag: hl.constexpr = False):
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + 1
    return out


def capturing(tensor):
    def unused():
        return tensor

    return unused


unused = capturing(captured)
kernel = helion.kernel(add_one_beside, static_shapes=False, autotune_effort="none")
with (
    cpu_render_target(),
    patch(
        "helion.runtime.kernel.compiler_seed_specialization_facts",
        return_value=frozenset({"input_tensor_metadata"}),
    ),
):
    short = kernel.bind((torch.empty(8), unused))
    of_16 = kernel.bind((torch.empty(16), unused, False))
    of_32 = kernel.bind((torch.empty(32), unused, False))
    assert len({short, of_16, of_32}) == 3
    del asked[:]
    x = torch.empty(16)
    resizes.append(lambda: x.resize_(32))
    assert kernel.bind((x, unused)) is of_16
    assert kernel.bind((torch.empty(16), unused)) is of_16
assert x.shape == (16,), x.shape
assert asked == [], asked
assert of_16._bind_input_tensor_metadata == (
    ((("sequence", tuple, 0),), (16,), (1,)),
    ((("sequence", tuple, 1), ("closure", 0)), (4,), (1,)),
)
"""


@pytest.mark.slow
@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_exact_metadata_reads_a_captured_tensor_by_the_c_base_class(tmp_path):
    """The sizes and the strides of a captured ``torch.Tensor`` are read by
    the methods of ``torch._C.TensorBase``, which cannot be assigned to,
    and not by what ``torch.Tensor.size`` and ``torch.Tensor.stride`` are
    when Helion is imported: a caller can have assigned those ahead of the
    import, and such a method would run in every reading of a key, also
    once the caller has taken it back.  (In a fresh interpreter: the
    import of this process is over.  And from a file: a kernel is bound
    from its source, which code that is given with ``-c`` has none of
    before Python 3.13.)"""
    script = tmp_path / "assigned_ahead_of_the_import.py"
    script.write_text(_ASSIGNED_TO_THE_CLASS_AHEAD_OF_THE_IMPORT)
    done = subprocess.run(
        [sys.executable, str(script)],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-4000:]


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_exact_input_metadata_leaves_out_a_captured_tensor_of_a_subclass():
    """KNOWN_GAPS.md,
    exact-metadata-does-not-ask-a-captured-tensor-through-caller-code.
    The trace lifts a captured tensor of a class of the caller's as an
    input, like one of ``torch.Tensor``, and the key of the binding holds
    its size bucket and nothing of its exact sizes, which cannot be asked
    without code of that class: the binding for a table of 512 elements
    serves one of 384, and answers, where it registers the fact itself,
    that the exact metadata holds."""
    kernel = helion.kernel(
        _row_sum_plus_callable.fn, static_shapes=False, autotune_effort="none"
    )
    x = torch.empty(64, 512)

    def call(elements):
        with patch(
            "helion.runtime.kernel.compiler_seed_specialization_facts",
            return_value=frozenset({"input_tensor_metadata"}),
        ):
            return kernel(x, _rows_of(torch.empty(elements).as_subclass(_Derived)))

    with (
        cpu_render_target(),
        patch.object(BoundKernel, "ensure_config_exists", _compile_observer),
    ):
        wide = call(512)
        if _get_backend() == "cute":
            assert wide.env.exact_input_metadata_holds()
        assert call(384) is wide


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_exact_input_metadata_does_not_ask_a_torch_mode_for_a_captured_tensor():
    """KNOWN_GAPS.md,
    exact-metadata-does-not-ask-a-captured-tensor-through-caller-code.
    A torch function mode of the caller's answers for the strides of a
    captured ``torch.Tensor`` where the trace asks for them, and the key
    holds the strides that ``torch.Tensor`` has for it, read with torch
    functions disabled.  Two tables of 384 elements and stride 1, for
    which the mode answers 2 and 3, have one key: the binding whose trace
    took the stride 2 serves the other table, and answers, where it
    registers the fact itself, that the exact metadata holds."""
    answers = {}

    class Answering(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            if func.__name__ == "stride" and args and id(args[0]) in answers:
                return answers[id(args[0])]
            return func(*args, **(kwargs or {}))

    kernel = helion.kernel(
        _row_sum_plus_callable.fn, static_shapes=False, autotune_effort="none"
    )
    x = torch.empty(64, 512)
    # (Each on storage that the answered strides stay inside.)
    tables = [torch.empty(1152)[:384], torch.empty(1152)[:384]]
    answers[id(tables[0])] = (2,)
    answers[id(tables[1])] = (3,)
    with (
        cpu_render_target(),
        patch(
            "helion.runtime.kernel.compiler_seed_specialization_facts",
            return_value=frozenset({"input_tensor_metadata"}),
        ),
        Answering(),
    ):
        bound = kernel.bind((x, _rows_of(tables[0])))
        if _get_backend() == "cute":
            assert bound.env.exact_input_metadata_holds()
        assert kernel.bind((x, _rows_of(tables[1]))) is bound
    assert {
        tuple(int(stride) for stride in fake.stride())
        for fake in bound.host_function.tensor_to_origin
        if fake.dim() == 1 and int(fake.size(0)) == 384
    } == {(2,)}
    assert bound._bind_input_tensor_metadata == (
        ((("sequence", tuple, 0),), (64, 512), (512, 1)),
        ((("sequence", tuple, 1), ("closure", 0)), (384,), (1,)),
    )


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_index_width_of_a_dataclass_field():
    @helion.kernel(static_shapes=False, index_dtype=None)
    def copy_field(out, holder):
        for tile in hl.tile(out.size(0)):
            out[tile] = holder.a[0][tile]

    meta = torch.device("meta")
    out = torch.empty(5, device=meta)
    near = _DataclassPair([torch.empty_like(out)], 0)
    far = _DataclassPair([torch.empty_strided((5,), (2**29,), device=meta)], 0)
    with cpu_render_target():
        assert copy_field.bind((out, near)).env.index_dtype == torch.int32
        assert copy_field.bind((out, far)).env.index_dtype == torch.int64


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_index_width_of_an_argument_keyed_while_reading_a_closure():
    # The inner call takes wide as an argument. Only the captured
    # tensor that calls it may omit the stride check.
    inner = helion.kernel(_ordinary.fn, static_shapes=False)
    outer = helion.kernel(_add_one_beside_a_function_and_flag, static_shapes=False)
    meta = torch.device("meta")
    wide = torch.empty_strided((4,), (2**30,), device=meta)
    keys = []

    class Reenter(torch.Tensor):
        def size(self, *args):
            keys.append(inner.specialization_key((wide,)))
            return super().size(*args)

    captured = torch.empty(4).as_subclass(Reenter)

    def unused():
        return captured

    with cpu_render_target():
        expected = inner.specialization_key((wide,))
        assert expected != inner.specialization_key((torch.empty(4, device=meta),))
        outer.specialization_key((torch.empty(8), unused))
        assert keys and all(key == expected for key in keys)


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_binding_with_a_function_that_captures_a_tensor_without_strides():
    """The key of a function argument takes a captured tensor that has
    sizes and no strides: a sparse CSR tensor, which raises when it is
    asked for them.  The record of the inputs' exact metadata that a
    dynamic-shape binding takes at its bind must take it as well."""
    compressed = _sparse_csr()

    def unused():
        return compressed

    kernel = helion.kernel(
        _add_one_beside_a_function_and_flag,
        static_shapes=False,
        autotune_effort="none",
    )
    x = torch.empty(8)
    with cpu_render_target():
        bound = kernel.bind((x, unused))
        assert kernel.bind((x, unused)) is bound


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_binding_with_a_function_that_captures_a_tensor_without_sizes():
    """The key of a function argument asks a captured tensor for its sizes
    through the torch function modes of the caller's, and the record of the
    inputs' exact metadata reads it with torch functions disabled.  A
    nested tensor has no sizes to give: under a mode that answers for them
    the key takes it, the trace of a function that is never called lifts no
    cell of it, and the call binds.  The record holds None for what the
    tensor does not give it."""
    with warnings.catch_warnings():
        # (Torch warns that nested tensors are a prototype.)
        warnings.simplefilter("ignore", UserWarning)
        nested = torch.nested.nested_tensor([torch.zeros(2), torch.zeros(3)])
    with pytest.raises(RuntimeError):
        nested.size()

    class Answering(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            if getattr(func, "__name__", "") == "size" and args[0] is nested:
                return torch.Size((2, 3))
            return func(*args, **(kwargs or {}))

    def unused():
        return nested

    kernel = helion.kernel(
        _add_one_beside_a_function_and_flag,
        static_shapes=False,
        autotune_effort="none",
        index_dtype=torch.int64,
    )
    x = torch.empty(8)
    with cpu_render_target(), Answering():
        bound = kernel.bind((x, unused))
        assert kernel.bind((x, unused)) is bound
    assert bound._bind_input_tensor_metadata == (
        ((("sequence", tuple, 0),), (8,), (1,)),
        ((("sequence", tuple, 1), ("closure", 0)), None, None),
    )


def _fill_on(device: torch.device, x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + 1
    return out


def _fill_on_first(where: list, x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + 1
    return out


_INDEXLESS_DEVICE = torch.device("cuda")


def _fill_on_default(n: int, device: torch.device = _INDEXLESS_DEVICE) -> torch.Tensor:
    out = torch.empty([n], device=device)
    for tile in hl.tile(n):
        out[tile] = 1.0
    return out


@onlyBackends(["triton", "cute"])
@pytest.mark.parametrize("differs", ["capability", "sm_count"])
@pytest.mark.parametrize("form", ["argument", "in_list", "default"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_call_on_an_indexless_device_follows_the_current_device(differs, form):
    """``torch.device("cuda")`` ahead of every tensor is the device of the
    call, resolved against the one that is current at the call: as an
    argument, in a list, and as a default that the call leaves out where
    it passes no tensor.  Two devices are modelled that differ in their
    compute capability, which the signature of a binding holds, or in
    their SM count, a compiler fact: with the other one current, the call
    gets the binding that ``bind`` gets, by the prepared call and by the
    dispatch cache.  (The call that passes no tensor has neither fast
    path: it is bound each time.)"""
    current = [0]
    capabilities = {0: (10, 0), 1: (9, 0)}
    sm_counts = {0: 148, 1: 132}

    def capability(device=None):
        if device is None or device.type != "cuda":
            return None
        return capabilities[current[0] if device.index is None else device.index]

    def num_sm(device, *, reserved_sms=0):
        assert device.type == "cuda" and device.index is not None
        return sm_counts[device.index] - reserved_sms

    if differs == "capability":
        apart = patch("helion.runtime.kernel.target_device_capability", capability)
        facts = frozenset()
    else:
        apart = patch("helion.runtime.get_num_sm", num_sm)
        facts = frozenset({"device_num_sm"})
    x = torch.empty(64)
    cuda = torch.device("cuda")
    function, args = {
        "argument": (_fill_on, (cuda, x)),
        "in_list": (_fill_on_first, ([cuda, 3], x)),
        "default": (_fill_on_default, (64,)),
    }[form]
    kernel = helion.kernel(function, autotune_effort="none")
    with (
        # A CUDA target for the trace; the device of the arguments is the
        # one that the lookup finds, not the fixture's ``cuda:0``.
        cpu_render_target(fake_device_sm_count=148),
        patch("helion.runtime.kernel._find_device", _find_argument_device),
        patch(
            "helion._argument_device._current_device_index",
            lambda device_type: current[0],
        ),
        apart,
        patch(
            "helion.runtime.kernel.compiler_seed_specialization_facts",
            return_value=facts,
        ),
        patch.object(BoundKernel, "ensure_config_exists", _compile_observer),
    ):
        first = kernel(*args)
        assert kernel(*args) is first
        assert form == "default" or kernel._prepared_call is not None
        current[0] = 1
        other = kernel(*args)
        assert other is not first
        assert kernel.bind(args) is other
        assert kernel(*args) is other
        for index, bound in ((0, first), (1, other), (0, first)):
            current[0] = index
            assert kernel(*args) is bound
            kernel._prepared_call = None
            assert kernel(*args) is bound
            assert kernel.bind(args) is bound
    assert set(kernel._bound_kernels.values()) == {first, other}
