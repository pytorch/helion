"""Tests for ``Kernel._fast_dispatch_key``, the cheap dispatch key that backs
the ``Kernel.__call__`` fast-path cache (``_dispatch_cache``).

The correctness argument for the cache is that the fast key refines the full
specialization key: any two argument lists that produce different full keys also
produce different fast keys, so a fast-key hit can never dispatch to a
BoundKernel that a full ``bind()`` would not have resolved for those arguments.
The fast key remains strictly finer for exact tensor metadata that the dynamic
specialization key deliberately buckets together.

These tests pin down:
1. Refinement: across a matrix of dtype/shape/stride variants, distinct full
   keys always imply distinct fast keys.
2. Runtime scalar values share a key, while constexpr values remain distinct.
3. Strictness under dynamic-shape bucketing.
4. The documented ``None`` returns: unhandled argument types and the
   no-tensor-to-pin-the-device case.
5. ``key=`` functions feed into the fast key.
6. The per-prefix schema memo (``Kernel._fast_dispatch_schemas``) leaves the
   key's value unchanged while skipping the base specialization key and every
   extractor exact metadata implies.
7. A prepared call's extra guards (``_partition_prepared_extra_guards``) drop
   the same extractors, looking through omitted-default aliases.
8. The device of the call is in the key and in the prepared argument guard
   where the arguments leave it open: an index-less accelerator device, or a
   dict whose insertion order decides among several devices.
9. Namedtuple and dataclass arguments key, and are guarded, by their type and
   every field.

The key checks run on CPU. Fragment integration tests also bind kernels and
render generated source under a CPU target; callable-default checks inspect
traced device graphs. None compile or launch GPU code.
"""

from __future__ import annotations

import array
import ast
import collections
import collections.abc
import dataclasses
import enum
import functools
import gc
import importlib
import inspect
import operator
import os
import struct
import sys
import types
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import NoReturn
from typing import cast
import unittest
from unittest.mock import Mock
from unittest.mock import patch
import weakref

import numpy as np
import pytest
import sympy
import torch
from torch._dynamo.source import LocalSource
from torch._dynamo.source import TensorProperty
from torch._dynamo.source import TensorPropertySource
import torch.distributed._symmetric_memory as symm_mem

import helion
from helion._argument_device import _ArgumentDeviceResolver
from helion._argument_device import _find_argument_device
from helion._compat import _CudaUnavailable
from helion._compiler.compile_environment import RuntimeInputSpecialization
from helion._compiler.compile_environment import (
    _concrete_tensor_satisfies_alignment_guard,
)
from helion._compiler.cute.grouped_static_tail import make_tail_extractor
from helion._compiler.cute.runtime_hooks import _CuteReductionExtent
from helion._compiler.cute.runtime_hooks import _CuteReductionExtentExtractor
from helion._testing import cpu_render_target
from helion._testing import onlyBackends
from helion._testing import skipIfRefEager
from helion._testing.binding_observation import observe_compiled_binding
from helion._testing.cute_codegen import cpu_bind
from helion.autotuner import AOTAutotuneCache
from helion.autotuner import EnumFragment
from helion.autotuner import IntegerFragment
from helion.autotuner import LFBOTreeSearch
from helion.autotuner import LocalAutotuneCache
from helion.autotuner.aot_cache import ShapeKey
from helion.autotuner.aot_cache import _serialize_value
from helion.autotuner.base_search import BaseSearch
from helion.autotuner.base_search import _normalize_spec_key_str
from helion.autotuner.config_fragment import BooleanFragment
from helion.autotuner.config_fragment import NumThreadsFragment
import helion.language as hl
from helion.language._decorators import is_api_func
from helion.language.constexpr import ConstExpr
from helion.runtime.kernel import _HELD_DEPTH
from helion.runtime.kernel import PreparedMetadataSpecializationExtractor
from helion.runtime.kernel import _constant_key
from helion.runtime.kernel import _contains_tensor
from helion.runtime.kernel import _DefaultNode
from helion.runtime.kernel import _EqualityKey
from helion.runtime.kernel import _GuardedInputFact
from helion.runtime.kernel import _IdentityKey
from helion.runtime.kernel import _implied_by_exact_metadata
from helion.runtime.kernel import _make_prepared_arg_guard
from helion.runtime.kernel import _ReadOrderNode
from helion.runtime.kernel import _RuntimeInputSpecializationExtractor
from helion.runtime.kernel import _SpecializationAlias
from helion.runtime.kernel import _TensorDescriptorAlignmentExtractor

pytestmark = pytest.mark.cpu_only

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Hashable
    from collections.abc import Iterator
    from collections.abc import Sequence

kernel_module = importlib.import_module("helion.runtime.kernel")

_MODULE_SCALE = 2


@pytest.mark.parametrize("kind", ["tensor_list", "constexpr", "callable"])
def test_fast_key_skips_fragment_walk_without_fragments(kind):
    kernel = helion.kernel(lambda x, value: x)
    tensor = torch.empty(3)

    def scalar_default(x, scale=3):
        return x * scale

    values = {
        "tensor_list": [tensor] * 64,
        "constexpr": hl.constexpr(4),
        "callable": scalar_default,
    }
    with patch.object(
        kernel_module,
        "_input_fragment_aliases",
        side_effect=AssertionError("unexpected fragment walk"),
    ):
        assert kernel._fast_dispatch_key((tensor, values[kind])) is not None


@pytest.mark.parametrize("kind", ["closure", "default", "keyword_default"])
def test_callable_fast_key_keeps_fragment_alias_relationships(kind):
    kernel = helion.kernel(lambda x, value: x)
    tensor = torch.empty(3)

    def args(shared):
        first = BooleanFragment()
        fragments = (first, first if shared else BooleanFragment())
        if kind == "closure":
            value = hl.constexpr(fragments)

            def fn(x):
                return x, value
        elif kind == "default":

            def fn(x, value=fragments):
                return x, value
        else:

            def fn(x, *, value=fragments):
                return x, value

        return tensor, fn

    same, distinct = args(True), args(False)
    assert kernel._base_specialization_key(same) != kernel._base_specialization_key(
        distinct
    )
    first = kernel._fast_dispatch_key(same)
    second = kernel._fast_dispatch_key(distinct)
    assert first is not None and second is not None and first != second
    assert kernel._fast_dispatch_key(args(True)) == first
    assert kernel._fast_dispatch_key(args(False)) == second


@onlyBackends(["triton", "cute"])
@pytest.mark.parametrize("nested", [False, True])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_callable_float_defaults_preserve_signed_zero_in_cached_programs(nested):
    @helion.kernel(autotune_effort="none")
    def apply_default(x, fn):
        out = torch.empty_like(x)
        for tile in hl.tile(x.numel()):
            out[tile] = fn(x[tile])
        return out

    def with_default(bias):
        if nested:

            def fn(value, bias=(bias,)):
                return value + bias[0]

        else:

            def fn(value, bias=bias):
                return value + bias

        return fn

    def offsets(bound):
        return [
            node.args[1].hex()
            for graph in bound.host_function.device_ir.graphs
            for node in graph.graph.nodes
            if node.target is torch.ops.aten.add.Tensor
        ]

    tensor = torch.empty(17)
    positive, negative = with_default(0.0), with_default(-0.0)
    with cpu_render_target():
        first = apply_default.bind((tensor, positive))
        second = apply_default.bind((tensor, negative))
        fresh = helion.kernel(apply_default.fn, autotune_effort="none").bind(
            (tensor, with_default(-0.0))
        )
        assert second is not first
        assert offsets(first) == ["0x0.0p+0"]
        assert offsets(second) == offsets(fresh) == ["-0x0.0p+0"]
        assert apply_default.bind((tensor, with_default(0.0))) is first
        assert apply_default.bind((tensor, with_default(-0.0))) is second
        assert apply_default._fast_dispatch_key(
            (tensor, positive)
        ) != apply_default._fast_dispatch_key((tensor, negative))
        guard = _make_prepared_arg_guard(apply_default, (tensor, positive))
        assert guard((tensor, with_default(0.0)))
        assert not guard((tensor, negative))


@onlyBackends(["triton", "cute"])
@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("nested", [False, True])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_constexpr_bool_and_integer_bind_to_their_own_program(wrapped, nested):
    def add_direct(x, scalar: hl.constexpr):
        out = torch.empty_like(x, dtype=torch.int64)
        for tile in hl.tile(x.numel()):
            out[tile] = x[tile] + scalar
        return out

    def add_nested(x, scalar: hl.constexpr):
        out = torch.empty_like(x, dtype=torch.int64)
        for tile in hl.tile(x.numel()):
            out[tile] = x[tile] + scalar[0][0]
        return out

    add = helion.kernel(add_nested if nested else add_direct, autotune_effort="none")
    tensor = torch.ones(17, dtype=torch.bool)

    def args(value):
        if nested:
            value = ((value,),)
        return tensor, hl.constexpr(value) if wrapped else value

    with cpu_render_target():
        boolean = add.bind(args(True))
        integer = add.bind(args(1))
        assert boolean is not integer
        assert add.bind(args(True)) is boolean
        assert add.bind(args(1)) is integer
        assert add._fast_dispatch_key(args(True)) != add._fast_dispatch_key(args(1))
        for value, bound in ((True, boolean), (1, integer)):
            additions = [
                node
                for graph in bound.host_function.device_ir.graphs
                for node in graph.graph.nodes
                if node.target is torch.ops.aten.add.Tensor
            ]
            assert len(additions) == 1
            assert type(additions[0].args[1]) is type(value)
            assert additions[0].args[1] == value
            expected_dtype = torch.bool if type(value) is bool else torch.int64
            assert additions[0].meta["val"].dtype == expected_dtype
            ast.parse(bound.to_code())
        assert boolean.to_code() != integer.to_code()
        guard = _make_prepared_arg_guard(add, args(True))
        assert guard(args(True))
        assert not guard(args(1))


@onlyBackends(["triton", "cute"])
@pytest.mark.parametrize("wrapped", [False, True])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_constexpr_float_binding_preserves_signed_zero(wrapped):
    fn = _dynamic_add_scalar.fn if wrapped else _dynamic_add_constexpr.fn
    kernel = helion.kernel(fn, autotune_effort="none")
    tensor = torch.empty(17)

    def args(value):
        return tensor, hl.constexpr(value) if wrapped else value

    with cpu_render_target():
        positive = kernel.bind(args(0.0))
        negative = kernel.bind(args(-0.0))
        assert negative is not positive
        for value, bound in ((0.0, positive), (-0.0, negative)):
            offsets = [
                node.args[1]
                for graph in bound.host_function.device_ir.graphs
                for node in graph.graph.nodes
                if node.target is torch.ops.aten.add.Tensor
            ]
            assert [struct.pack("!d", offset) for offset in offsets] == [
                struct.pack("!d", value)
            ]
            ast.parse(bound.to_code())
            assert kernel.bind(args(value)) is bound
        assert kernel._fast_dispatch_key(args(0.0)) != kernel._fast_dispatch_key(
            args(-0.0)
        )
        guard = _make_prepared_arg_guard(kernel, args(0.0))
        assert guard(args(0.0))
        assert not guard(args(-0.0))


@onlyBackends(["triton", "cute"])
@pytest.mark.parametrize("wrapped", [False, True])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_constexpr_float_keys_preserve_nan_payloads(wrapped):
    fn = _dynamic_add_scalar.fn if wrapped else _dynamic_add_constexpr.fn
    kernel = helion.kernel(fn, autotune_effort="none")
    tensor = torch.empty(17)
    payloads = ("7ff8000000000001", "7ff8000000000002", "fff8000000000001")

    def args(payload):
        value = struct.unpack("!d", bytes.fromhex(payload))[0]
        return tensor, hl.constexpr(value) if wrapped else value

    with cpu_render_target():
        bounds = [kernel.bind(args(payload)) for payload in payloads]
        assert len({id(bound) for bound in bounds}) == len(payloads)
        for payload, bound in zip(payloads, bounds, strict=True):
            assert kernel.bind(args(payload)) is bound
            offsets = [
                node.args[1]
                for graph in bound.host_function.device_ir.graphs
                for node in graph.graph.nodes
                if node.target is torch.ops.aten.add.Tensor
            ]
            assert [struct.pack("!d", offset).hex() for offset in offsets] == [payload]
        assert len({kernel._fast_dispatch_key(args(p)) for p in payloads}) == 3
        with pytest.raises(TypeError, match="constexpr NaN"):
            _make_prepared_arg_guard(kernel, args(payloads[0]))


def _reads_module_global(t: torch.Tensor) -> torch.Tensor:
    return t * _MODULE_SCALE


@helion.kernel(static_shapes=True)
def _static_add1(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + 1
    return out


@helion.kernel(static_shapes=False)
def _dynamic_add1(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + 1
    return out


@helion.kernel(static_shapes=False)
def _dynamic_add_scalar(x: torch.Tensor, s: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + s
    return out


def _dynamic_add_default(x: torch.Tensor, s: int = 2) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + s
    return out


@helion.kernel(static_shapes=False)
def _dynamic_add_constexpr(x: torch.Tensor, s: hl.constexpr) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + s
    return out


@helion.kernel(static_shapes=False)
def _nested_constexpr_float(x: torch.Tensor, values: hl.constexpr) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + values[0][0]
    return out


@onlyBackends(["triton", "cute"])
@pytest.mark.parametrize("wrapped", [False, True])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_nested_constexpr_float_identity(wrapped):
    kernel = helion.kernel(_nested_constexpr_float.fn, autotune_effort="none")
    tensor = torch.empty(17)
    payloads = (
        "0000000000000000",
        "8000000000000000",
        "7ff8000000000001",
        "fff8000000000002",
    )

    def args(payload):
        value = ((struct.unpack("!d", bytes.fromhex(payload))[0],),)
        return tensor, hl.constexpr(value) if wrapped else value

    def observe_bound(bound, *call_args):
        bound._run = lambda *run_args: bound
        return bound._run(*call_args)

    with (
        cpu_render_target(),
        patch.object(kernel_module.BoundKernel, "__call__", observe_bound),
    ):
        bounds = [kernel.bind(args(payload)) for payload in payloads]
        assert len({id(bound) for bound in bounds}) == len(payloads)
        for payload, bound in zip(payloads, bounds, strict=True):
            offsets = [
                node.args[1]
                for graph in bound.host_function.device_ir.graphs
                for node in graph.graph.nodes
                if node.target is torch.ops.aten.add.Tensor
            ]
            assert [struct.pack("!d", offset).hex() for offset in offsets] == [payload]
            assert kernel.bind(args(payload)) is bound
        assert len({kernel._fast_dispatch_key(args(p)) for p in payloads}) == len(
            payloads
        )
        guard = _make_prepared_arg_guard(kernel, args(payloads[0]))
        assert guard(args(payloads[0]))
        assert not guard(args(payloads[1]))
        for payload, bound in zip(payloads[:2], bounds[:2], strict=True):
            assert kernel(*args(payload)) is bound
            assert kernel._prepared_call is not None
            assert kernel._prepared_call.bound is bound
        with patch.object(kernel, "bind", side_effect=AssertionError("cache miss")):
            for payload, bound in zip(payloads[:2], bounds[:2], strict=True):
                assert kernel(*args(payload)) is bound
        for _ in range(2):
            for payload, bound in zip(payloads[2:], bounds[2:], strict=True):
                assert kernel(*args(payload)) is bound


@helion.kernel(static_shapes=False)
def _dynamic_add_scalar_list(x: torch.Tensor, values: list[int]) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + values[0]
    return out


@onlyBackends(["triton", "cute"])
@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("float_first", [False, True])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_nested_finite_constexpr_preserves_type_in_both_cache_orders(
    wrapped, float_first
):
    kernel = helion.kernel(_nested_constexpr_float.fn, autotune_effort="none")
    tensor = torch.empty(17, dtype=torch.int32)

    def args(value):
        nested = ((value,),)
        return tensor, hl.constexpr(nested) if wrapped else nested

    def observe_bound(bound, *call_args):
        bound._run = lambda *run_args: bound
        return bound._run(*call_args)

    values = (1.0, 1) if float_first else (1, 1.0)
    with (
        cpu_render_target(),
        patch.object(kernel_module.BoundKernel, "__call__", observe_bound),
    ):
        bounds = [kernel.bind(args(value)) for value in values]
        assert bounds[0] is not bounds[1]
        generated = []
        for value, bound in zip(values, bounds, strict=True):
            additions = [
                node
                for graph in bound.host_function.device_ir.graphs
                for node in graph.graph.nodes
                if node.target is torch.ops.aten.add.Tensor
            ]
            assert len(additions) == 1
            assert type(additions[0].args[1]) is type(value)
            assert additions[0].meta["val"].dtype == (
                torch.float32 if type(value) is float else torch.int32
            )
            generated.append(bound.to_code())
            assert kernel.bind(args(value)) is bound
            guard = _make_prepared_arg_guard(kernel, args(value))
            assert guard(args(value))
            assert not guard(args(1 if type(value) is float else 1.0))
        assert generated[0] != generated[1]
        assert kernel._fast_dispatch_key(args(1)) != kernel._fast_dispatch_key(
            args(1.0)
        )
        for value, bound in zip(values, bounds, strict=True):
            assert kernel(*args(value)) is bound
            assert kernel._prepared_call is not None
            assert kernel._prepared_call.bound is bound
        with patch.object(kernel, "bind", side_effect=AssertionError("cache miss")):
            for value, bound in zip(values, bounds, strict=True):
                assert kernel(*args(value)) is bound


def _flatten_key(key: object):
    if isinstance(key, (tuple, list)):
        yield key
        for item in key:
            yield from _flatten_key(item)
    else:
        yield key


def _names_itself(k: object, d: object):
    def apply(t: torch.Tensor, d: object = d) -> torch.Tensor:
        return t + k + d if apply is not None else t  # type: ignore[operator]

    return apply


def _two_that_hold_each_other(k: object, d: object):
    def apply(t: torch.Tensor, d: object = d) -> torch.Tensor:
        return second(t) + d  # type: ignore[operator]

    def second(t: torch.Tensor) -> torch.Tensor:
        return t + k if apply is not None else t  # type: ignore[operator]

    return apply


def _decorators_wrapper(k: object, d: object):
    def decorator(fn: Callable[[torch.Tensor], torch.Tensor]):
        def wrapper(t: torch.Tensor, d: object = d) -> torch.Tensor:
            return fn(t) + d if wrapper is not None else t  # type: ignore[operator]

        return wrapper

    @decorator
    def apply(t: torch.Tensor) -> torch.Tensor:
        return t + k  # type: ignore[operator]

    return apply


def _container_with_itself(k: object, d: object):
    holder: list[object] = []

    def apply(t: torch.Tensor, d: object = d) -> torch.Tensor:
        return t + k + d + len(holder)  # type: ignore[operator]

    holder.append(apply)
    return apply


def _default_with_a_cell_of_it(k: object, d: object):
    def via(t: torch.Tensor) -> torch.Tensor:
        return apply(t, False)

    def apply(t: torch.Tensor, outer: bool = True, inner: object = via) -> torch.Tensor:
        return inner(t) if outer else t + k + d  # type: ignore[operator]

    return apply


def _default_with_a_default_of_it(k: object, d: object):
    def via(t: torch.Tensor, back: object = None) -> torch.Tensor:
        return back(t, False)  # type: ignore[operator]

    def apply(t: torch.Tensor, outer: bool = True, inner: object = via) -> torch.Tensor:
        return inner(t) if outer else t + k + d  # type: ignore[operator]

    via.__defaults__ = (apply,)
    return apply


def _cell_with_a_default_of_it(k: object, d: object):
    def via(t: torch.Tensor, back: object = None) -> torch.Tensor:
        return back(t, False)  # type: ignore[operator]

    def apply(t: torch.Tensor, outer: bool = True) -> torch.Tensor:
        return via(t) if outer else t + k + d  # type: ignore[operator]

    via.__defaults__ = (apply,)
    return apply


def _helper_that_names_itself(k: object, d: object):
    def count(n: int) -> int:
        return 0 if n == 0 else 1 + count(n - 1)

    def apply(t: torch.Tensor, d: object = d) -> torch.Tensor:
        return t + k + d + count(2)  # type: ignore[operator]

    return apply


# Function arguments whose closure cells or defaults reach a function that
# reaches itself: the argument, or (the last) a helper in a cell of it; ``k``
# and ``d`` are cells or defaults of each
_SELF_REACHING = {
    "names itself": _names_itself,
    "two that hold each other": _two_that_hold_each_other,
    "a decorator's wrapper": _decorators_wrapper,
    "a container with itself": _container_with_itself,
    "a default with a cell of it": _default_with_a_cell_of_it,
    "a default with a default of it": _default_with_a_default_of_it,
    "a cell with a default of it": _cell_with_a_default_of_it,
    "a helper that names itself": _helper_that_names_itself,
}


class _Point(NamedTuple):
    a: int
    b: int


class _Mode(enum.Enum):
    A = 1
    B = 2


class _Pair(NamedTuple):
    first: object
    second: object


class _OtherPair(NamedTuple):
    first: object
    second: object


class _FirstItemPair(NamedTuple):
    """A namedtuple whose every index reads its first field."""

    first: object
    second: object

    def __getitem__(self, index: object) -> object:  # type: ignore[override]
        return tuple.__getitem__(self, 0)


class _ReversedPair(NamedTuple):
    """A namedtuple that iterates its fields in reverse."""

    first: object
    second: object

    def __iter__(self) -> Iterator[object]:  # type: ignore[override]
        return iter((tuple.__getitem__(self, 1), tuple.__getitem__(self, 0)))


class _RedirectedPair(NamedTuple):
    """A namedtuple that looks an attribute up its own way."""

    first: object
    second: object

    def __getattribute__(self, name: str) -> object:
        if name == "_asdict":
            return lambda: {"first": self[0], "second": str(self[1])}
        return tuple.__getattribute__(self, name)


class _RenderedPair(_Pair):
    """A subclass of a namedtuple with an ``_asdict`` of its own.  A
    subclass can change what its instances answer for the names that the
    full key and the trace read (``_fields`` through a descriptor or an
    instance ``__dict__``), so none has a fast key."""

    __slots__ = ()

    def _asdict(self) -> dict[str, object]:  # type: ignore[override]
        return {"first": self.first, "second": str(self.second)}


class _SubPair(_Pair):
    """A subclass of a namedtuple that changes nothing."""


class _HandBuiltPair(tuple):  # type: ignore[type-arg]  # noqa: SLOT001
    """A direct tuple subclass assembled from a generated namedtuple's
    parts, without ``__slots__``: an instance has a ``__dict__``, in which
    it can shadow the ``_fields`` that the full key reads."""

    _fields = _Pair._fields
    _asdict = _Pair._asdict
    __new__ = _Pair.__new__
    first = _Pair.first
    second = _Pair.second


@dataclasses.dataclass
class _Record:
    first: object
    second: object


@dataclasses.dataclass
class _TurningRecord:
    """A dataclass whose ``first`` answers each read with the next of the
    objects it was given, and with the last of them from then on."""

    first: object
    second: object

    def __getattribute__(self, name: str) -> object:
        value = object.__getattribute__(self, name)
        if name != "first":
            return value
        assert type(value) is list
        return value.pop(0) if len(value) > 1 else value[0]


class _IsNestedAnsweredFalsely(torch.overrides.TorchFunctionMode):
    """A mode that answers ``Tensor.is_nested`` with False and forwards the
    rest."""

    def __torch_function__(
        self,
        func: Callable[..., object],
        types: object,
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> object:
        if getattr(func, "__self__", None) is torch.Tensor.is_nested:
            return False
        return func(*args, **(kwargs or {}))


@dataclasses.dataclass
class _ListRecord(list):  # type: ignore[type-arg]
    first: object = None


@dataclasses.dataclass
class _ClosureRecord:
    __closure__: object


@dataclasses.dataclass
class _ClosurePrefixRecord:
    """A field whose guard path, ``.__closure__tensor__``, reads like a
    function's cells (``_is_input_path``)."""

    __closure__tensor__: object


class _CallableRecord(NamedTuple):
    """A callable argument that pickles: the kernel lifts ``fn``."""

    offset: torch.Tensor

    @property
    def fn(self) -> Callable[[torch.Tensor, object], torch.Tensor]:
        offset = self.offset

        def apply(t: torch.Tensor, tile: object) -> torch.Tensor:
            return t + offset[tile]

        return apply

    def __call__(self, t: torch.Tensor, tile: object) -> torch.Tensor:
        return self.fn(t, tile)

    @property
    def __closure__(self) -> tuple[object, ...] | None:
        return self.fn.__closure__


class _TensorSubclass(torch.Tensor):
    pass


class _TupleSubclass(tuple):  # type: ignore[type-arg]
    __slots__ = ()


@dataclasses.dataclass
class _Holder:
    h: object
    n: object = 0


@dataclasses.dataclass(frozen=True)
class _FrozenHolder:
    h: object
    n: object = 0


@dataclasses.dataclass
class _UnsetField:
    h: object
    later: object = dataclasses.field(init=False)


@dataclasses.dataclass(eq=False)
class _UnsetNoEq:
    h: object
    later: object = dataclasses.field(init=False)


@dataclasses.dataclass(frozen=True)
class _UnsetFrozen:
    h: object
    later: object = dataclasses.field(init=False)


@dataclasses.dataclass(frozen=True)
class _Uncompared:
    n: int
    h: object = dataclasses.field(compare=False, default=None)


class _RaisingHash:
    def __hash__(self) -> int:
        raise RuntimeError("no hash")


class _RaisingEq:
    __hash__ = object.__hash__

    def __eq__(self, other: object) -> bool:
        raise RuntimeError("no equality")


class _RaisingRepr:
    def __repr__(self) -> str:
        raise RuntimeError("no repr")


def _no_method(*args: object, **kwargs: object) -> NoReturn:
    raise RuntimeError("a method of the subclass ran")


class _RaisingList(list):
    __iter__ = __len__ = __getitem__ = __eq__ = __repr__ = _no_method


class _RaisingTuple(tuple):
    __slots__ = ()
    __iter__ = __len__ = __getitem__ = __eq__ = __hash__ = __repr__ = _no_method


class _RaisingSet(set):
    __iter__ = __len__ = __contains__ = __eq__ = __repr__ = _no_method


class _RaisingDict(dict):
    __iter__ = __len__ = __getitem__ = __eq__ = __repr__ = _no_method
    items = keys = values = _no_method


class _RaisingMapping(collections.abc.Mapping):
    def __getitem__(self, key: object) -> int:
        return 2

    def __iter__(self) -> NoReturn:
        raise RuntimeError("no iteration")

    def __len__(self) -> int:
        return 1


def _adding(k: object):
    """A helper that closes over ``k``, and what rebinds that cell."""

    def helper(t: torch.Tensor) -> torch.Tensor:
        return t + k  # type: ignore[operator]

    def rebind(value: object) -> None:
        nonlocal k
        k = value

    return helper, rebind


class _Partial(functools.partial):
    pass


class _Bag(list):
    pass


def _with_default(value: object):
    def apply(t: torch.Tensor, scale: object = value) -> torch.Tensor:
        return t

    return apply


def _with_kwdefault(value: object):
    def apply(t: torch.Tensor, *, scale: object = value) -> torch.Tensor:
        return t

    return apply


class _Counted:
    """An extractor that counts its evaluations."""

    def __init__(self, fn: Callable[[Sequence[object]], Hashable]) -> None:
        self.fn = fn
        self.calls = 0

    def __call__(self, values: Sequence[object]) -> Hashable:
        self.calls += 1
        return self.fn(values)


def _make_extras_kernel(key: Callable[..., Hashable] | None = None) -> helion.Kernel:
    @helion.kernel(static_shapes=False, key=key)
    def scale(x: torch.Tensor, y: torch.Tensor, n: int) -> torch.Tensor:
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = x[tile] * n
        return out

    return scale


def _storage_offset_is_zero_fact(name: str, params: tuple[str, ...]) -> Hashable:
    """A guard fact over a storage-offset symbol (exact metadata omits it)."""
    offset = sympy.Symbol(f"{name}_offset", integer=True)
    return PreparedMetadataSpecializationExtractor(
        _GuardedInputFact(
            offset,
            sympy.Integer(0),
            (
                (
                    offset,
                    TensorPropertySource(
                        LocalSource(name), TensorProperty.STORAGE_OFFSET
                    ),
                ),
            ),
            False,
            True,
            params,
        )
    )


def _publish(
    kernel: helion.Kernel,
    args: tuple[object, ...],
    extractors: Sequence[Callable[[Sequence[object]], Hashable]],
) -> tuple[Hashable, ...]:
    """Publish ``extractors`` as the schema of ``args``' signature the way a
    first bind does: into a missing slot, without a generation bump."""
    signature = kernel._base_specialization_key(args)
    kernel._specialize_extra.setdefault(signature, list(extractors))
    kernel._has_specialization_extras = True
    return signature


def _unmemoized_key_and_guards(
    kernel: helion.Kernel, args: tuple[object, ...]
) -> tuple[
    tuple[Hashable, ...] | None,
    tuple[tuple[Callable[[Sequence[object]], Hashable], Hashable], ...],
]:
    """The fast key and its extra guards without the memo: an explicit
    signature never reads it."""
    guards: list[tuple[Callable[[Sequence[object]], Hashable], Hashable]] = []
    key = kernel._fast_dispatch_key(
        args, signature=kernel._base_specialization_key(args), _extra_guards=guards
    )
    return key, tuple(guards)


def _unmemoized_key(
    kernel: helion.Kernel, args: tuple[object, ...]
) -> tuple[Hashable, ...] | None:
    """The fast key without the memo."""
    return _unmemoized_key_and_guards(kernel, args)[0]


class TestFastDispatchKey(unittest.TestCase):
    def _defer_collection_at_recursion_limit(self) -> None:
        # These tests intentionally run out of Python frames. A cyclic
        # collection there can fail to enter a GC callback, leaving pytest
        # an unraisable RecursionError unrelated to the argument refusal.
        # Run the callbacks with room on the stack, even if a test fails.
        if gc.isenabled():
            self.addCleanup(gc.collect)
            self.addCleanup(gc.enable)
            gc.disable()

    def test_argument_device_discovery_preserves_precedence(self) -> None:
        cpu = torch.device("cpu")
        meta = torch.device("meta")
        cpu_tensor = torch.empty(1)
        meta_tensor = torch.empty(1, device=meta)
        cases = (
            ((cpu_tensor, meta_tensor), cpu),
            ((meta_tensor, cpu_tensor), meta),
            ((meta, cpu_tensor), meta),
            ((None, [meta_tensor], cpu_tensor), meta),
            (({"empty": None, "device": meta}, cpu_tensor), meta),
            ((ConstExpr(meta_tensor), cpu_tensor), cpu),
        )
        for index, (args, expected) in enumerate(cases):
            with self.subTest(case=index):
                self.assertEqual(_find_argument_device(args), expected)
                self.assertEqual(
                    _ArgumentDeviceResolver.from_values(args)(args), expected
                )

    def test_argument_device_resolver_iterates_tuple_subclasses(self) -> None:
        class Record(NamedTuple):
            x: torch.Tensor

            def __getitem__(self, key):
                raise AssertionError("device discovery should use tuple iteration")

        record = Record(torch.empty(1))
        meta = torch.device("meta")
        other = Record(torch.empty(1, device=meta))
        for args, changed in ((record, other), ((record,), (other,))):
            resolver = _ArgumentDeviceResolver.from_values(args)
            learned = resolver.path
            self.assertEqual(_find_argument_device(args), torch.device("cpu"))
            self.assertEqual(resolver(args), torch.device("cpu"))
            self.assertEqual(resolver(changed), meta)
            self.assertIs(resolver.path, learned)

    def test_device_resolver_checks_earlier_mapping_items(self) -> None:
        class Mapping(dict):
            def values(self):
                raise AssertionError("discovery walks items")

        cpu = torch.empty(1)
        meta = torch.empty(1, device=torch.device("meta"))
        resolver = _ArgumentDeviceResolver.from_values(({"p": Mapping(), "q": cpu},))
        changed = ({"p": Mapping(a=meta), "q": cpu},)
        self.assertEqual(resolver(changed), meta.device)
        self.assertEqual(resolver(changed), _find_argument_device(changed))

    def test_refinement_across_dtype_shape_stride(self) -> None:
        """Every pair of argument lists with different *full* keys must also
        have different *fast* keys -- the property that makes a fast-key hit
        safe to dispatch directly to a previously-bound BoundKernel."""
        variants = {
            "f32_64": (torch.empty(64, dtype=torch.float32),),
            "f64_64": (torch.empty(64, dtype=torch.float64),),
            "f32_128": (torch.empty(128, dtype=torch.float32),),
            "f32_8x16T": (torch.empty(8, 16, dtype=torch.float32).transpose(0, 1),),
            "f32_8x16": (torch.empty(8, 16, dtype=torch.float32),),
        }
        full = {
            name: _static_add1.specialization_key(a) for name, a in variants.items()
        }
        fast = {
            name: _static_add1._fast_dispatch_key(a) for name, a in variants.items()
        }

        names = list(variants)
        # There must be at least one distinct pair, else the test is vacuous.
        saw_distinct_full = False
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                if full[a] != full[b]:
                    saw_distinct_full = True
                    self.assertNotEqual(
                        fast[a],
                        fast[b],
                        msg=f"{a} vs {b}: full keys differ but fast keys collide",
                    )
        self.assertTrue(saw_distinct_full)

    def test_runtime_scalar_values_share_fast_key(self) -> None:
        x = torch.empty(64, dtype=torch.float32)
        a = (x, 1)
        b = (x, 2)
        self.assertEqual(
            _dynamic_add_scalar.specialization_key(a),
            _dynamic_add_scalar.specialization_key(b),
        )
        self.assertEqual(
            _dynamic_add_scalar._fast_dispatch_key(a),
            _dynamic_add_scalar._fast_dispatch_key(b),
        )
        self.assertEqual(
            len(
                {
                    _dynamic_add_scalar._fast_dispatch_key((x, value))
                    for value in (True, 1, 1.0)
                }
            ),
            3,
        )

    def test_default_dtype_is_in_the_keys_of_a_call(self) -> None:
        kernel = _dynamic_add_scalar
        args = (torch.empty(64, dtype=torch.float32), 1)
        guard = _make_prepared_arg_guard(kernel, args)
        self.assertTrue(guard(args))
        saved = kernel.specialization_key(args)
        base = {kernel._base_specialization_key(args)}
        fast = {kernel._fast_dispatch_key(args)}
        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        for count, dtype in enumerate((torch.float16, torch.float64), 2):
            torch.set_default_dtype(dtype)
            self.assertFalse(guard(args))
            base.add(kernel._base_specialization_key(args))
            fast.add(kernel._fast_dispatch_key(args))
            self.assertEqual((len(base), len(fast)), (count, count))
            # A config that was saved under one default dtype is found under any.
            self.assertEqual(kernel.specialization_key(args), saved)

    def test_calls_that_may_export_have_one_key_for_all_default_dtypes(self) -> None:
        # A standalone file has one program for all of them.
        args = (torch.empty(64, dtype=torch.float32), 1)
        # Not as the environment sets them.
        plain = {
            "autotune_cache": "LocalAutotuneCache",
            "autotune_effort": "quick",
            "force_autotune": False,
        }
        aot = {**plain, "autotune_cache": "AOTAutotuneCache"}
        built = {**plain, "autotuner_fn": AOTAutotuneCache[LFBOTreeSearch]}
        given = {**aot, "config": helion.Config(block_sizes=[16])}
        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        for mode, options, count in (
            ("compile", aot, 1),
            ("compile", built, 1),
            ("compile", plain, 2),
            ("compile", given, 2),
            ("compile", {**aot, "autotune_effort": "none"}, 2),
            ("evaluate", aot, 2),
            ("", aot, 2),
        ):
            kernel = helion.kernel(
                _dynamic_add_scalar.fn, static_shapes=False, **options
            )
            base, fast = set(), set()
            with (
                self.subTest(mode=mode, options=options),
                patch.dict(os.environ, {"HELION_AOT_MODE": mode}),
            ):
                for dtype in (torch.float32, torch.float64):
                    torch.set_default_dtype(dtype)
                    base.add(kernel._base_specialization_key(args))
                    fast.add(kernel._fast_dispatch_key(args))
                self.assertEqual((len(base), len(fast)), (count, count))

    def test_what_outlives_the_process_leaves_the_default_dtype_out(self) -> None:
        kernel = helion.kernel(_dynamic_add_scalar.fn, static_shapes=False)
        args = (torch.empty(64, dtype=torch.float32), 1)
        with cpu_render_target():
            bound = cpu_bind(kernel, args)
        search = Mock(args=args, kernel=bound)
        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        in_process, saved, warm = set(), set(), set()
        for dtype in (torch.float32, torch.float64):
            torch.set_default_dtype(dtype)
            base = kernel._base_specialization_key(args)
            for keys, persistent in ((in_process, False), (saved, True)):
                keys.add(
                    kernel._create_bound_kernel_cache_key(
                        bound, args, base, persistent=persistent
                    )
                )
            # The key under which a search finds its warm starts.
            _, key = BaseSearch._get_current_hardware_and_specialization(search)
            warm.add(key)
        self.assertEqual((len(in_process), len(saved), len(warm)), (2, 1, 1))

    def test_constexpr_scalar_values_have_distinct_fast_keys(self) -> None:
        x = torch.empty(64, dtype=torch.float32)
        self.assertNotEqual(
            _dynamic_add_constexpr._fast_dispatch_key((x, 1)),
            _dynamic_add_constexpr._fast_dispatch_key((x, 2)),
        )
        self.assertNotEqual(
            _dynamic_add_scalar._fast_dispatch_key((x, hl.constexpr(1))),
            _dynamic_add_scalar._fast_dispatch_key((x, hl.constexpr(2))),
        )

    def test_nested_runtime_scalar_values_share_fast_key(self) -> None:
        x = torch.empty(64, dtype=torch.float32)
        self.assertEqual(
            _dynamic_add_scalar_list._fast_dispatch_key((x, [1, 2])),
            _dynamic_add_scalar_list._fast_dispatch_key((x, [3, 4])),
        )

    def test_prepared_guard_preserves_nested_constexpr_values(self) -> None:
        x = torch.empty(64, dtype=torch.float32)
        guard = _make_prepared_arg_guard(_dynamic_add_constexpr, (x, (1, 2)))

        self.assertTrue(guard((x, (1, 2))))
        self.assertFalse(guard((x, (3, 4))))

    def test_prepared_guard_supports_constexpr_wrapped_values(self) -> None:
        x = torch.empty(64, dtype=torch.float32)
        guard = _make_prepared_arg_guard(_dynamic_add_scalar, (x, hl.constexpr(2)))

        self.assertTrue(guard((x, hl.constexpr(2))))
        self.assertFalse(guard((x, hl.constexpr(3))))
        self.assertFalse(guard((x, 2)))

        fguard = _make_prepared_arg_guard(_dynamic_add_scalar, (x, hl.constexpr(0.0)))
        self.assertTrue(fguard((x, hl.constexpr(0.0))))
        self.assertFalse(fguard((x, hl.constexpr(-0.0))))
        with self.assertRaises(TypeError):
            _make_prepared_arg_guard(
                _dynamic_add_scalar, (x, hl.constexpr(float("nan")))
            )

    def test_constexpr_container_with_tensor_returns_none(self) -> None:
        """A constexpr-annotated container specializes on the raw argument, so
        tensor identity drives the full key; a metadata fast key would conflate
        keys the full key distinguishes, so there must be no fast key."""
        x = torch.empty(64, dtype=torch.float32)
        t = torch.empty(8, dtype=torch.float32)
        self.assertIsNone(_dynamic_add_constexpr._fast_dispatch_key((x, (t, 1))))
        self.assertIsNone(
            _dynamic_add_constexpr._fast_dispatch_key((x, {"weights": t}))
        )

    def test_strictly_finer_via_dynamic_shape_bucketing(self) -> None:
        """Second strictness witness: under ``static_shapes=False`` two nearby
        sizes bucket to the same full key, but the fast key records the exact
        shape and keeps them apart."""
        a = (torch.empty(4096, dtype=torch.float32),)
        b = (torch.empty(4097, dtype=torch.float32),)
        self.assertEqual(
            _dynamic_add1.specialization_key(a),
            _dynamic_add1.specialization_key(b),
        )
        self.assertNotEqual(
            _dynamic_add1._fast_dispatch_key(a),
            _dynamic_add1._fast_dispatch_key(b),
        )

    def test_fast_key_records_exact_tensor_metadata(self) -> None:
        """The per-tensor entry is exactly (dtype, shape, stride, device,
        static-indices) with the raw ``torch.Size`` -- i.e. finer than any
        bucketed/normalized form."""
        x = torch.empty(64, dtype=torch.float32)
        key = _static_add1._fast_dispatch_key((x,))
        assert isinstance(key, tuple)
        entry = key[0]
        self.assertEqual(
            entry,
            (x.dtype, x.shape, x.stride(), x.device, None),
        )
        self.assertIs(type(entry[1]), torch.Size)

    def test_returns_none_for_unhandled_arg_type(self) -> None:
        """An unsupported nested argument forces the slow ``bind()`` path."""
        x = torch.empty(64, dtype=torch.float32)
        self.assertIsNone(_static_add1._fast_dispatch_key((x, [object()])))
        self.assertIsNone(_static_add1._fast_dispatch_key((x, object())))

    def test_nested_containers_record_structure_and_tensor_metadata(self) -> None:
        x = torch.empty(64, dtype=torch.float32)
        y = torch.empty(128, dtype=torch.float32)

        tuple_key = _static_add1._fast_dispatch_key(((x, y),))
        list_key = _static_add1._fast_dispatch_key(([x, y],))
        dict_key = _static_add1._fast_dispatch_key(({"x": x, "y": y},))
        reordered_dict_key = _static_add1._fast_dispatch_key(({"y": y, "x": x},))
        nested_key = _static_add1._fast_dispatch_key(({"pair": [x, y]},))

        self.assertIsNotNone(tuple_key)
        self.assertIsNotNone(list_key)
        self.assertIsNotNone(nested_key)
        self.assertNotEqual(tuple_key, list_key)
        self.assertEqual(dict_key, reordered_dict_key)
        self.assertNotEqual(
            tuple_key,
            _static_add1._fast_dispatch_key(((x, torch.empty_like(x)),)),
        )

    def test_nested_container_without_tensor_returns_none(self) -> None:
        self.assertIsNone(_dynamic_add_scalar._fast_dispatch_key((([1, 2],),)))

    def test_prepared_guard_recurses_through_nested_containers(self) -> None:
        x = torch.empty(64, dtype=torch.float32)
        y = torch.empty(128, dtype=torch.float32)
        args = ({"pair": [x, y], "scale": 2},)
        guard = _make_prepared_arg_guard(_static_add1, args)

        self.assertTrue(
            guard(
                (
                    {
                        "scale": 3,
                        "pair": [torch.empty_like(x), torch.empty_like(y)],
                    },
                )
            )
        )
        self.assertFalse(guard(({"pair": (x, y), "scale": 2},)))
        self.assertFalse(guard(({"pair": [x], "scale": 2},)))
        self.assertFalse(guard(({"pair": [x, y], "other": 2},)))
        self.assertFalse(guard(({"pair": [x, torch.empty_like(x)], "scale": 2},)))

    def test_prepared_guard_checks_a_parameter_in_the_tensor_guard(self) -> None:
        """A ``Parameter`` reads its metadata as the tensor it wraps does, so
        the one C++ guard of the plain tensors checks it too, with its exact
        type and ``requires_grad`` as for a plain tensor: the generated guard
        compares none of its metadata in Python."""
        x = torch.empty(64)
        weight = torch.nn.Parameter(torch.empty(64))
        guard = _make_prepared_arg_guard(_static_add1, ([x, weight],))
        names = guard.__globals__
        self.assertIn("cxx_tensor_check", names)
        self.assertFalse(
            [
                name
                for name in names
                if name.startswith(("dtype_", "shape_", "stride_", "device_"))
            ]
        )

        def parameter(data: torch.Tensor, **kwargs: bool) -> torch.nn.Parameter:
            return torch.nn.Parameter(data, **kwargs)

        self.assertTrue(guard(([torch.empty(64), parameter(torch.empty(64))],)))
        for other in (
            # A plain tensor in the Parameter's place, and the reverse.
            [x, torch.empty(64)],
            [parameter(torch.empty(64)), weight],
            # A Parameter that autograd does not track.
            [x, parameter(torch.empty(64), requires_grad=False)],
            # Another dtype, shape and strides.
            [x, parameter(torch.empty(64, dtype=torch.float64))],
            [x, parameter(torch.empty(65))],
            [x, parameter(torch.empty(128)[::2])],
        ):
            self.assertFalse(guard((other,)))
        # Static indices keep a Parameter on the Python comparisons, as they
        # keep a plain tensor there.
        marked = parameter(torch.empty(64))
        marked._dynamo_static_indices = {0}  # type: ignore[attr-defined]
        python_guard = _make_prepared_arg_guard(_static_add1, ([x, marked],))
        self.assertTrue(
            [name for name in python_guard.__globals__ if name.startswith("dtype_")]
        )
        again = parameter(torch.empty(64))
        again._dynamo_static_indices = {0}  # type: ignore[attr-defined]
        self.assertTrue(python_guard(([torch.empty(64), again],)))
        self.assertFalse(python_guard(([torch.empty(64), parameter(torch.empty(64))],)))

    def test_prepared_guard_does_not_retain_tensors_with_gc_disabled(self) -> None:
        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            x = torch.empty(64)
            y = torch.empty(64)
            x_ref = weakref.ref(x)
            y_ref = weakref.ref(y)
            args = ({"pair": [x, y], "alias": (x,)},)
            guard = _make_prepared_arg_guard(_static_add1, args)
            self.assertTrue(guard(args))

            del args, x, y
            # Check before any cyclic collection, while the guard stays alive.
            self.assertIsNone(x_ref())
            self.assertIsNone(y_ref())

            replacement = torch.empty(64)
            self.assertTrue(
                guard(
                    ({"pair": [replacement, torch.empty(64)], "alias": (replacement,)},)
                )
            )
        finally:
            if gc_was_enabled:
                gc.enable()

    def test_prepared_guard_error_does_not_retain_tensors_with_gc_disabled(
        self,
    ) -> None:
        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            x = torch.empty(64)
            x_ref = weakref.ref(x)
            with self.assertRaisesRegex(
                TypeError, "unsupported prepared-call argument"
            ):
                _make_prepared_arg_guard(
                    _static_add1, ({"tensor": x, "unsupported": object()},)
                )

            del x
            self.assertIsNone(x_ref())
        finally:
            if gc_was_enabled:
                gc.enable()

    def test_prepared_guard_preserves_nested_tensor_identity_relations(self) -> None:
        x = torch.empty(64)
        y = torch.empty(64)
        guard = _make_prepared_arg_guard(
            _static_add1, ({"pair": [x, y], "alias": (x,)},)
        )

        replacement = torch.empty_like(x)
        other = torch.empty_like(y)
        self.assertTrue(
            guard(({"pair": [replacement, other], "alias": (replacement,)},))
        )
        self.assertFalse(
            guard(({"pair": [replacement, replacement], "alias": (replacement,)},))
        )
        self.assertFalse(
            guard(({"pair": [replacement, other], "alias": (torch.empty_like(x),)},))
        )

    def test_returns_none_without_tensor_to_pin_device(self) -> None:
        """With no tensor argument there is nothing to pin the device, so the
        key is ``None`` even though the scalars are individually handled."""
        self.assertIsNone(_dynamic_add_scalar._fast_dispatch_key((1, 2)))
        self.assertIsNone(_dynamic_add_scalar._fast_dispatch_key(()))

    def test_scalar_and_none_entries(self) -> None:
        """Runtime scalars contribute their type and ``None`` stays bare."""
        x = torch.empty(64, dtype=torch.float32)
        key = _dynamic_add_scalar._fast_dispatch_key((x, 7))
        assert isinstance(key, tuple)
        self.assertIs(key[1], int)

        none_key = _static_add1._fast_dispatch_key((x, None))
        assert isinstance(none_key, tuple)
        self.assertIsNone(none_key[1])

    def test_key_fn_feeds_into_fast_key(self) -> None:
        """A user ``key=`` function participates in the fast key, so two calls
        the user marks distinct get distinct fast keys."""

        state = {"v": 0}

        @helion.kernel(static_shapes=True, key=lambda x: state["v"])
        def _with_key(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] + 1
            return out

        x = torch.empty(64, dtype=torch.float32)
        state["v"] = 0
        k0 = _with_key._fast_dispatch_key((x,))
        state["v"] = 1
        k1 = _with_key._fast_dispatch_key((x,))
        self.assertNotEqual(k0, k1)

    def test_key_fn_is_evaluated_once_with_specialization_extras(self) -> None:
        calls = 0

        def user_key(x: torch.Tensor) -> int:
            nonlocal calls
            calls += 1
            return int(x.numel())

        @helion.kernel(static_shapes=True, key=user_key)
        def _with_key(x: torch.Tensor) -> torch.Tensor:
            return x

        args = (torch.empty(64),)
        signature = _with_key._base_specialization_key(args)
        _with_key._specialize_extra[signature] = [lambda values: len(values)]
        _with_key._has_specialization_extras = True
        calls = 0

        key = _with_key._fast_dispatch_key(args)

        self.assertIsNotNone(key)
        self.assertEqual(calls, 1)
        assert isinstance(key, tuple)
        self.assertEqual(key[-2:], (64, (1,)))

    def test_function_argument_keys_by_code_object(self) -> None:
        """Callable arguments key by code object (as ``_function_key`` does), so
        a per-call rebuilt function object with the same code keeps the fast
        key, while a different function changes it."""

        def make_double():
            def double(t: torch.Tensor) -> torch.Tensor:
                return t * 2

            return double

        def triple(t: torch.Tensor) -> torch.Tensor:
            return t * 3

        x = torch.empty(64, dtype=torch.float32)
        first = make_double()
        second = make_double()
        self.assertIsNot(first, second)
        key_first = _static_add1._fast_dispatch_key((x, first))
        key_second = _static_add1._fast_dispatch_key((x, second))
        key_triple = _static_add1._fast_dispatch_key((x, triple))
        self.assertIsNotNone(key_first)
        self.assertEqual(key_first, key_second)
        self.assertNotEqual(key_first, key_triple)
        assert isinstance(key_first, tuple)
        self.assertEqual(key_first[1], (types.FunctionType, first.__code__))
        self.assertEqual(
            _static_add1._fast_dispatch_key((x, [first]))[1],  # type: ignore[index]
            (list, ((types.FunctionType, first.__code__),)),
        )
        builtin_key = _static_add1._fast_dispatch_key((x, torch.relu))
        assert isinstance(builtin_key, tuple)
        self.assertEqual(builtin_key[1], (types.BuiltinFunctionType, torch.relu))
        self.assertNotEqual(
            builtin_key, _static_add1._fast_dispatch_key((x, torch.sigmoid))
        )

    def test_function_closure_cells_refine_full_key(self) -> None:
        """Closure cells follow the per-type rules of top-level arguments:
        tensors contribute exact metadata (finer than the full key), runtime
        numbers contribute only their type (matching the full key)."""

        def closing_over(value: object):
            def apply(t: torch.Tensor) -> torch.Tensor:
                return t + value  # type: ignore[operator]

            return apply

        x = torch.empty(64, dtype=torch.float32)
        f32 = closing_over(torch.empty(8, dtype=torch.float32))
        f16 = closing_over(torch.empty(8, dtype=torch.float16))
        wide = closing_over(torch.empty(16, dtype=torch.float32))
        self.assertNotEqual(
            _dynamic_add_scalar.specialization_key((x, f32)),
            _dynamic_add_scalar.specialization_key((x, f16)),
        )
        self.assertNotEqual(
            _static_add1._fast_dispatch_key((x, f32)),
            _static_add1._fast_dispatch_key((x, f16)),
        )
        # Static shapes: the full key already separates the extents, and the
        # fast key must as well.
        self.assertNotEqual(
            _static_add1._fast_dispatch_key((x, f32)),
            _static_add1._fast_dispatch_key((x, wide)),
        )
        two = closing_over(2)
        three = closing_over(3)
        self.assertEqual(
            _dynamic_add_scalar.specialization_key((x, two)),
            _dynamic_add_scalar.specialization_key((x, three)),
        )
        self.assertEqual(
            _static_add1._fast_dispatch_key((x, two)),
            _static_add1._fast_dispatch_key((x, three)),
        )
        self.assertNotEqual(
            _static_add1._fast_dispatch_key((x, two)),
            _static_add1._fast_dispatch_key((x, closing_over(2.0))),
        )
        # Unsupported closure contents keep the slow path.
        self.assertIsNone(_static_add1._fast_dispatch_key((x, closing_over(object()))))
        # A function closing over a tensor pins the device on its own.
        self.assertIsNotNone(_dynamic_add_scalar._fast_dispatch_key((f32, 1)))

    def test_function_default_values_refine_the_keys(self) -> None:
        """Default values are baked into the traced kernel: a rebuilt function
        with a new default is a new specialization in the full key, the fast
        key and the prepared guard, while the same defaults share them; a
        default the constexpr rules cannot key is keyed by identity in the
        full key and keeps the fast path off."""

        def with_defaults(value: object, *, offset: object = 0):
            def apply(
                t: torch.Tensor, scale: object = value, *, shift: object = offset
            ) -> torch.Tensor:
                return t * scale + shift  # type: ignore[operator]

            return apply

        x = torch.empty(64, dtype=torch.float32)
        two = with_defaults(2)
        three = with_defaults(3)
        self.assertIs(two.__code__, three.__code__)
        full_two = _dynamic_add_scalar.specialization_key((x, two))
        self.assertEqual(
            full_two, _dynamic_add_scalar.specialization_key((x, with_defaults(2)))
        )
        self.assertNotEqual(
            full_two, _dynamic_add_scalar.specialization_key((x, three))
        )
        self.assertNotEqual(
            full_two, _dynamic_add_scalar.specialization_key((x, with_defaults(2.0)))
        )
        self.assertNotEqual(
            full_two,
            _dynamic_add_scalar.specialization_key((x, with_defaults(2, offset=1))),
        )
        fast_two = _static_add1._fast_dispatch_key((x, two))
        self.assertIsNotNone(fast_two)
        self.assertEqual(
            fast_two, _static_add1._fast_dispatch_key((x, with_defaults(2)))
        )
        self.assertNotEqual(fast_two, _static_add1._fast_dispatch_key((x, three)))
        self.assertNotEqual(
            fast_two, _static_add1._fast_dispatch_key((x, with_defaults(2.0)))
        )
        self.assertNotEqual(
            fast_two, _static_add1._fast_dispatch_key((x, with_defaults(2, offset=1)))
        )
        tensor = torch.empty(8)
        full_tensor = _dynamic_add_scalar.specialization_key((x, with_defaults(tensor)))
        assert isinstance(full_tensor, tuple)
        # The tensor default keys by identity; its position in the nested key
        # depends on the backend's own key entries, so search for it.
        self.assertTrue(
            any(
                isinstance(entry, _IdentityKey) and entry.value is tensor
                for entry in _flatten_key(full_tensor)
            ),
            full_tensor,
        )
        self.assertEqual(
            full_tensor,
            _dynamic_add_scalar.specialization_key((x, with_defaults(tensor))),
        )
        self.assertIsNone(_static_add1._fast_dispatch_key((x, with_defaults(tensor))))

        guard = _make_prepared_arg_guard(_dynamic_add_scalar, (x, two))
        self.assertTrue(guard((x, two)))
        self.assertTrue(guard((x, with_defaults(2))))
        self.assertFalse(guard((x, three)))
        self.assertFalse(guard((x, with_defaults(2.0))))
        self.assertFalse(guard((x, with_defaults(2, offset=1))))
        with self.assertRaises(TypeError):
            _make_prepared_arg_guard(_dynamic_add_scalar, (x, with_defaults(tensor)))

    def test_tensor_holding_and_unhashable_defaults_key_by_identity(self) -> None:
        """A default that cannot key by its own equality (a container holding
        a tensor, whose ``==`` is not a bool; an unhashable object) keys by
        identity: the full key stays hashable, repeats for the same function
        object, differs for a rebuilt one, and the fast path stays off. A
        container the constexpr rules can key keeps keying by value."""

        @dataclasses.dataclass(frozen=True)
        class Holder:
            weight: torch.Tensor

            def act(self, t: torch.Tensor) -> torch.Tensor:
                return t

        x = torch.empty(64, dtype=torch.float32)
        tensor = torch.empty(8)
        holder = Holder(tensor)
        plain = object()
        # (a default, the same value rebuilt as another object)
        by_identity = (
            ([tensor], [tensor]),
            ({"scale": tensor}, {"scale": tensor}),
            ((tensor,), (tensor,)),
            (frozenset({tensor}), frozenset({tensor})),
            (holder, Holder(tensor)),
            (holder.act, holder.act),
            ([plain], [plain]),
            ({"scale": plain}, {"scale": plain}),
        )
        for factory in (_with_default, _with_kwdefault):
            for value, rebuilt in by_identity:
                self.assertIsNot(value, rebuilt)
                fn = factory(value)
                full = _dynamic_add_scalar.specialization_key((x, fn))
                hash(full)
                self.assertEqual(full, _dynamic_add_scalar.specialization_key((x, fn)))
                self.assertNotEqual(
                    full,
                    _dynamic_add_scalar.specialization_key((x, factory(rebuilt))),
                    value,
                )
                self.assertTrue(
                    any(
                        isinstance(entry, _IdentityKey) and entry.value is value
                        for entry in _flatten_key(full)
                    ),
                    full,
                )
                self.assertIsNone(_static_add1._fast_dispatch_key((x, fn)))
                with self.assertRaises(TypeError):
                    _make_prepared_arg_guard(_dynamic_add_scalar, (x, fn))
            self.assertEqual(
                _dynamic_add_scalar.specialization_key((x, factory([1, 2]))),
                _dynamic_add_scalar.specialization_key((x, factory([1, 2]))),
            )
            self.assertNotEqual(
                _dynamic_add_scalar.specialization_key((x, factory([1, 2]))),
                _dynamic_add_scalar.specialization_key((x, factory([1, 3]))),
            )
            self.assertIsNotNone(_static_add1._fast_dispatch_key((x, factory([1, 2]))))

    def test_cyclic_defaults_key_by_identity(self) -> None:
        """A default that reaches itself (a dataclass whose parent link is
        itself, hashable by identity or not, a tree whose kid points back at
        the root) keys by identity without walking the cycle: the full key
        repeats for the same object, differs for a rebuilt one, and a tensor
        behind the cycle is still found. The fast path stays off."""

        @dataclasses.dataclass
        class Node:
            parent: object = None

        @dataclasses.dataclass(eq=False)
        class Link:
            parent: object = None
            weight: object = None

        @dataclasses.dataclass
        class Tree:
            kids: list[object]
            up: object = None

        def self_parent(cls: type, **fields: object) -> object:
            value = cls(**fields)
            value.parent = value
            return value

        def tree() -> object:
            root = Tree([])
            root.kids.append(Tree([], root))
            return root

        x = torch.empty(64, dtype=torch.float32)
        tensor = torch.empty(8)
        # (builder, keyed through an _IdentityKey wrapper)
        builders = (
            (lambda: self_parent(Node), True),  # unhashable
            (lambda: self_parent(Link), False),  # hashable by identity
            (lambda: self_parent(Link, weight=tensor), True),  # holds a tensor
            (tree, True),  # unhashable, the cycle sits one level down
        )
        self.assertFalse(_contains_tensor(self_parent(Link), set()))
        self.assertTrue(_contains_tensor(self_parent(Link, weight=tensor), set()))
        self.assertFalse(_contains_tensor(tree(), set()))
        for factory in (_with_default, _with_kwdefault):
            for builder, wrapped in builders:
                value = builder()
                fn = factory(value)
                full = _dynamic_add_scalar.specialization_key((x, fn))
                hash(full)
                self.assertEqual(full, _dynamic_add_scalar.specialization_key((x, fn)))
                self.assertNotEqual(
                    full,
                    _dynamic_add_scalar.specialization_key((x, factory(builder()))),
                )
                self.assertEqual(
                    any(
                        isinstance(entry, _IdentityKey) and entry.value is value
                        for entry in _flatten_key(full)
                    ),
                    wrapped,
                    full,
                )
                self.assertIsNone(_static_add1._fast_dispatch_key((x, fn)))
                with self.assertRaises(TypeError):
                    _make_prepared_arg_guard(_dynamic_add_scalar, (x, fn))

    def test_argument_that_holds_itself_is_refused(self) -> None:
        """An argument whose read does not end is refused, by its name where
        the read was its own.  A read goes through a container's items, a
        dataclass's fields and a function's closure cells and defaults level
        by level and remembers none of the values it is inside, and a
        constexpr keys by the value itself, so that a key's lookup asks for
        its hash: an argument that holds itself ended in ``RecursionError``.
        Each form of one, at each entry that reads the arguments ahead of a
        compile, for a kernel that was called before and for one that was
        not: the specialization key names the argument that it reads and
        refuses, without a name, the one whose hash its lookup asks for;
        the fast key is None; a bind, the bind of a capture, a call, an
        autotune and the construction of a bound kernel refuse.  So does a
        container nested deeper than a read goes.  A container that two
        items hold, without a cycle, keys."""
        self._defer_collection_at_recursion_limit()
        x = torch.empty(64, dtype=torch.float32)
        items: list[object] = [2]
        items.append(items)

        def in_a_cell(t: torch.Tensor) -> torch.Tensor:
            return t * len(items)

        def as_a_default(t: torch.Tensor, others: object = items) -> torch.Tensor:
            return t

        def in_cell(value: object):
            def reads(t: torch.Tensor) -> object:
                return value

            return reads

        @dataclasses.dataclass
        class Holder:
            held: list[object]

        @dataclasses.dataclass(frozen=True)
        class Frozen:
            held: object

        def entries(
            kernel: helion.Kernel, args: tuple[object, ...]
        ) -> dict[str, Callable[[], object]]:
            return {
                "bind": lambda: kernel.bind(args),
                "bind of a capture": lambda: kernel._bind_isolated(args),
                "call": lambda: kernel(*args),
                "autotune": lambda: kernel.autotune(args),
                "bound kernel": lambda: kernel_module.BoundKernel(kernel, args),
            }

        mapping: dict[str, object] = {"a": 2}
        mapping["self"] = mapping
        inner: list[object] = []
        pair = (2, inner)
        inner.append(pair)
        holder = Holder([2])
        holder.held.append(holder)
        # Hashed by its fields, so its hash has no end: the key of a default
        # and the key of a constexpr ask for it.
        knot = Frozen(2)
        object.__setattr__(knot, "held", knot)
        deep: object = 2
        for _ in range(5_000):  # Python's recursion limit is 1,000 frames
            deep = [deep]
        scalar, annotated = _dynamic_add_scalar.fn, _dynamic_add_constexpr.fn
        fragment = EnumFragment((items,))
        named = (
            r"unsupported argument 's' of kernel '\w+': it holds itself or "
            "holds a value that does, or it is nested too deep to read"
        )
        unnamed = (
            r"unsupported arguments of kernel '\w+': one of them holds itself "
            "or holds a value that does, or is nested too deep to read"
        )
        refused = (
            r"unsupported arguments? ('s' )?of kernel '\w+': (it|one of them) "
            "holds itself or holds a value that does, or (it )?is nested too "
            "deep to read"
        )
        # (the form, the kernel, the argument, whether its key reads it)
        for name, fn, argument, read in (
            ("a list", scalar, items, True),
            ("a list in a closure cell", scalar, in_a_cell, True),
            ("a list as a default", scalar, as_a_default, True),
            ("a dict", scalar, mapping, True),
            ("a tuple through a list", scalar, pair, True),
            ("a dataclass through a list", scalar, holder, True),
            ("a list below a list", scalar, [items], True),
            ("a frozen dataclass as a default", scalar, _with_default(knot), True),
            ("a list in an annotated fragment", annotated, fragment, True),
            ("a list nested too deep", scalar, deep, True),
            # A constexpr keys by the value itself: its key reads nothing,
            # and the lookup of the key asks for the hash.  The bind of a
            # capture and a bound kernel built by hand look no key up.
            ("a frozen dataclass as a constexpr", scalar, ConstExpr(knot), False),
            ("in a tuple, as a constexpr", scalar, ConstExpr((2, knot)), False),
            ("as a constexpr in a list", scalar, [ConstExpr(knot)], False),
            ("as a constexpr in a cell", scalar, in_cell(ConstExpr(knot)), False),
        ):
            kernel = helion.kernel(fn, static_shapes=False)
            before = kernel.specialization_key((x, 2))
            before_fast = kernel._fast_dispatch_key((x, 2))
            args = (x, argument)
            with self.subTest(kind=name):
                with self.assertRaisesRegex(
                    TypeError, named if read else unnamed
                ) as raised:
                    kernel.specialization_key(args)
                self.assertIsInstance(raised.exception.__cause__, RecursionError)
                self.assertIsNone(kernel._fast_dispatch_key(args))
                self.assertIsNone(kernel._fast_dispatch_key_and_guards(args))
                # ``Kernel.__call__`` asks the fast key first once its
                # dispatch cache holds something.
                for called_before in (False, True):
                    cache = {"an earlier call": None} if called_before else {}
                    for entry, run in entries(kernel, args).items():
                        if not read and entry in ("bind of a capture", "bound kernel"):
                            continue
                        with (
                            self.subTest(entry=entry, again=called_before),
                            patch.object(kernel, "_dispatch_cache", cache),
                            self.assertRaisesRegex(TypeError, refused),
                        ):
                            run()
                # The next argument keys as before.
                self.assertEqual(kernel.specialization_key((x, 2)), before)
                self.assertEqual(kernel._fast_dispatch_key((x, 2)), before_fast)

        # No cycle: a container that two items hold keys like two equal
        # ones, and a list nested 100 deep keys.
        full = _dynamic_add_scalar.specialization_key
        fast = _dynamic_add_scalar._fast_dispatch_key
        shared = [2, 3]
        self.assertEqual(full((x, [shared, shared])), full((x, [[2, 3], [2, 3]])))
        self.assertEqual(fast((x, [shared, shared])), fast((x, [[2, 3], [2, 3]])))
        nested: object = 2
        for _ in range(100):
            nested = [nested]
        hash(full((x, nested)))
        self.assertIsNotNone(fast((x, nested)))

    def test_read_of_the_arguments_together_that_does_not_end_is_refused(
        self,
    ) -> None:
        """A read that takes the arguments together refuses without a name.
        The bind of a ``torch.compile`` capture looks no key up, so an
        unhashable constexpr that holds itself is first read by the bound
        kernel's walks.  The lookup of a key compares it with the keys of
        earlier calls by a constexpr's own ``==``, which has no end for two
        pairs of values that hold each other: the specialization key, the
        bind and the call of a kernel, keyed or not, refuse the second.
        The same value again is found, since a lookup compares by identity
        first."""
        self._defer_collection_at_recursion_limit()
        x = torch.empty(64, dtype=torch.float32)
        items: list[object] = [2]
        items.append(items)
        unnamed = (
            "unsupported arguments of kernel '_dynamic_add_scalar': one of "
            "them holds itself or holds a value that does, or is nested too "
            "deep to read"
        )
        with self.assertRaisesRegex(TypeError, unnamed) as raised:
            _dynamic_add_scalar._bind_isolated((x, ConstExpr(items)))
        self.assertIsInstance(raised.exception.__cause__, RecursionError)

        @dataclasses.dataclass(eq=True)
        class Ring:
            other: object

            def __hash__(self) -> int:
                return 7

        def ring() -> Ring:
            one, two = Ring(None), Ring(None)
            one.other, two.other = two, one
            return one

        first, second = ring(), ring()
        for keyed in (False, True):
            kernel = helion.kernel(
                _dynamic_add_scalar.fn,
                static_shapes=False,
                key=(lambda t, s: 0) if keyed else None,
            )
            key = kernel._base_specialization_key((x, ConstExpr(first)))
            fast_key = kernel._fast_dispatch_key((x, ConstExpr(first)))
            # As a bind of the first value leaves the kernel: its key among
            # the published schemas, its fast key in the dispatch cache.
            with (
                self.subTest(keyed=keyed),
                patch.object(kernel, "_specialize_extra", {key: []}),
                patch.object(kernel, "_dispatch_cache", {fast_key: None}),
            ):
                hash(kernel.specialization_key((x, ConstExpr(first))))
                for entry in (kernel.specialization_key, kernel.bind):
                    with self.assertRaisesRegex(TypeError, unnamed) as raised:
                        entry((x, ConstExpr(second)))
                    self.assertIsInstance(raised.exception.__cause__, RecursionError)
                with self.assertRaisesRegex(TypeError, unnamed):
                    kernel(x, ConstExpr(second))

    @unittest.skipUnless(
        hasattr(symm_mem, "is_symm_mem_tensor"), "requires symm_mem.is_symm_mem_tensor"
    )
    def test_argument_that_holds_itself_is_refused_in_a_process_group(self) -> None:
        """In a process group the walk for symmetric-memory tensors comes
        ahead of the key and reads every argument at once: a bind, the bind
        of a capture and the call of a keyed kernel that was called before
        refuse without a name."""
        self._defer_collection_at_recursion_limit()
        x = torch.empty(64, dtype=torch.float32)
        items: list[object] = [2]
        items.append(items)
        unnamed = (
            "unsupported arguments of kernel '_dynamic_add_scalar': one of "
            "them holds itself or holds a value that does"
        )
        kernel = helion.kernel(
            _dynamic_add_scalar.fn, static_shapes=False, key=lambda t, s: 0
        )
        with patch.object(kernel_module.dist, "is_initialized", return_value=True):
            for entry in (kernel.bind, kernel._bind_isolated):
                with self.assertRaisesRegex(TypeError, unnamed):
                    entry((x, items))
            with (
                patch.object(kernel, "_dispatch_cache", {"an earlier call": None}),
                self.assertRaisesRegex(TypeError, unnamed),
            ):
                kernel(x, items)

    @skipIfRefEager("the compile types an argument; ref mode does not compile")
    def test_argument_that_holds_itself_is_refused_by_its_typing(self) -> None:
        """An argument that holds itself and has a key is refused where the
        compile types it, the last read of an argument ahead of the kernel's
        body: a constexpr dataclass hashed by identity whose field is
        itself, in an eager bind and in the bind of a capture, and one that
        is unhashable in the bind of a capture, which hashes no key.  The
        typing went through the fields by recursion (``RecursionError``).
        The same dataclass without the cycle is typed.  The call of a bound
        kernel compares the arguments with those it was bound for, and
        refuses another list, one that holds itself, there."""

        self._defer_collection_at_recursion_limit()

        @dataclasses.dataclass(eq=False)
        class Link:
            parent: object = None

        @dataclasses.dataclass
        class Holder:
            held: list[object]

        def unread(x: torch.Tensor, value: object) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] * 2
            return out

        x = torch.empty(64, dtype=torch.float32)
        link = Link()
        link.parent = link
        holder = Holder([2])
        holder.held.append(holder)
        refusal = (
            "unsupported argument 'value' of kernel 'unread': it holds "
            "itself or holds a value that does"
        )
        kernel = helion.kernel(unread, static_shapes=False)
        hash(kernel.specialization_key((x, ConstExpr(link))))
        for bind in (kernel.bind, kernel._bind_isolated):
            with self.assertRaisesRegex(TypeError, refusal) as raised:
                bind((x, ConstExpr(link)))
            self.assertIsInstance(raised.exception.__cause__, RecursionError)
        with self.assertRaisesRegex(TypeError, refusal):
            kernel._bind_isolated((x, ConstExpr(holder)))
        kernel._bind_isolated((x, ConstExpr(Link())))

        items: list[object] = [2]
        items.append(items)
        bound = kernel.bind((x, [2, 3]))
        metadata = kernel_module._CompilerSeedSpecializationExtractor(
            "input_tensor_metadata", 0
        )
        with (
            patch.object(
                bound, "_compiler_seed_specialization_extractors", (metadata,)
            ),
            self.assertRaisesRegex(
                TypeError, "unsupported arguments of kernel 'unread': one of them"
            ),
        ):
            bound(x, items)

    def test_error_that_is_no_read_of_an_argument_stays(self) -> None:
        """What is not a read of the arguments keeps its error.  The
        application's ``key=`` function raises what it raised, from one
        call of the function, at each entry and for a kernel that was
        called before: a ``RecursionError`` of its own, a ``TypeError``
        that it chains to one, and the refusal of another kernel that it
        calls.  So after the kernel has run, where a call asks the function
        once more, for the fast key: the arguments are as they were passed
        (test_arguments_the_launch_changed_publish_nothing_and_fail_nothing
        changes one).  Behind the run it is not asked again: a kernel with
        specialization extras takes the binding that the cache holds and
        binds none.  (A function stands in the launch's place here; the
        launch of such a kernel binds once more ahead of its run, which
        asks the function too.)  A constexpr whose hash raises another error
        raises it, and an unhashable constexpr raises that it is
        unhashable, also one that holds itself: at the first lookup of the
        key, as before."""
        self._defer_collection_at_recursion_limit()
        x = torch.empty(64, dtype=torch.float32)
        items: list[object] = [2]
        items.append(items)
        calls: list[int] = []

        def too_deep(depth: int = 0) -> int:
            return too_deep(depth + 1)

        def chained() -> int:
            raise TypeError("invalid key") from RecursionError("cause")

        def relayed() -> int:
            return hash(_dynamic_add1.specialization_key((items,)))

        # (what the function does, the error, the call of it that raises)
        fails: list[tuple[Callable[[], int], type[Exception], int]] = []

        def key(t: torch.Tensor, s: int) -> int:
            calls.append(s)
            fail, _raised, nth = fails[0]
            return fail() if len(calls) >= nth else 0

        def raises_once(run: Callable[[], object], count: int) -> None:
            fail, raised, _nth = fails[0]
            calls.clear()
            with self.assertRaises(raised) as caught:
                run()
            self.assertEqual(len(calls), count)
            if fail is chained:
                self.assertIs(type(caught.exception), TypeError)
                self.assertEqual(str(caught.exception), "invalid key")
            elif fail is relayed:
                self.assertIn("kernel '_dynamic_add1'", str(caught.exception))

        kernel = helion.kernel(_dynamic_add_scalar.fn, static_shapes=False, key=key)
        for fail, raised in (
            (too_deep, RecursionError),
            (chained, TypeError),
            (relayed, TypeError),
        ):
            fails[:] = [(fail, raised, 1)]
            for called_before in (False, True):
                cache = {"an earlier call": None} if called_before else {}
                for entry in (
                    lambda: kernel.specialization_key((x, 2)),
                    lambda: kernel.bind((x, 2)),
                    lambda: kernel._bind_isolated((x, 2)),
                    lambda: kernel(x, 2),
                    lambda: kernel_module.BoundKernel(kernel, (x, 2)),
                ):
                    with patch.object(kernel, "_dispatch_cache", cache):
                        raises_once(entry, 1)

            def bound_call(bound: object, *args: object) -> str:
                # In the place of the compile of a config and the launch.
                bound._run = lambda *args: "ran"  # type: ignore[attr-defined]
                return "ran"

            # After the run: the function's second call (the fast key).
            # There is no third, also for a kernel with extras, which
            # takes its binding from the cache.
            with patch.object(kernel_module.BoundKernel, "__call__", bound_call):
                for extras, nth in ((False, 2), (True, 2), (False, 3), (True, 3)):
                    fails[:] = [(fail, raised, nth)]
                    ran = helion.kernel(
                        _dynamic_add_scalar.fn, static_shapes=False, key=key
                    )
                    ran._has_specialization_extras = extras
                    if nth == 2:
                        raises_once(lambda: ran(x, 2), nth)  # noqa: B023
                    else:
                        calls.clear()
                        self.assertEqual(ran(x, 2), "ran")
                        self.assertEqual(len(calls), 2)

        class RaisingHash:
            def __hash__(self) -> int:
                raise ValueError("no hash")

        full = _dynamic_add_scalar.specialization_key
        for entry in (full, _dynamic_add_scalar.bind):
            with self.assertRaisesRegex(ValueError, "no hash"):
                entry((x, ConstExpr(RaisingHash())))
        for unhashable in ([2, 3], items):
            with self.assertRaisesRegex(TypeError, "unhashable"):
                full((x, ConstExpr(unhashable)))
            self.assertIsNone(
                _dynamic_add_scalar._fast_dispatch_key((x, ConstExpr(unhashable)))
            )

    def test_error_behind_the_launch_of_a_call_that_leaves_a_default_out_stays(
        self,
    ) -> None:
        """A call that leaves a default out is bound as the call that passes
        its defaults, under the ``key=`` function's key for that call, and
        has a signature of its own under the function's key for the
        arguments as given.  The function can tell the two apart: here it
        returns their count.  Where the launch left the arguments as they
        were passed, an error of the function behind the launch is the
        call's for such a call too, with and without specialization extras:
        the binding that ran is looked up as the call with its defaults."""
        x = torch.empty(64, dtype=torch.float32)
        launched: list[int] = []

        def key(*args: object) -> int:
            if launched:
                raise IndexError("no key behind the launch")
            return len(args)

        def bound_call(bound: object, *args: object) -> str:
            # In the place of the compile of a config and the launch.
            bound._run = lambda *args: "ran"  # type: ignore[attr-defined]
            launched.append(1)
            return "ran"

        with patch.object(kernel_module.BoundKernel, "__call__", bound_call):
            for extras in (False, True):
                launched.clear()
                kernel = helion.kernel(
                    _dynamic_add_default, static_shapes=False, key=key
                )
                kernel._has_specialization_extras = extras
                with self.assertRaisesRegex(IndexError, "no key behind the launch"):
                    kernel(x)
                self.assertFalse(kernel._dispatch_cache)

    def test_arguments_the_launch_changed_publish_nothing_and_fail_nothing(
        self,
    ) -> None:
        """After the kernel has run the fast key is read from the arguments
        as the launch left them, and the ``key=`` function is asked about
        them.  Its error is the call's while they still select the binding
        that ran (the test above).  Where host code gave one another layout
        (in the place of the launch here: a ``set_`` to a tensor of one
        dimension less), they select another binding or none, and the
        function need not take what the argument has become: the call
        returns its result and publishes nothing, with and without a
        ``key=`` function and specialization extras.  The next call passes
        the argument as it is and fails in the function, ahead of any
        launch.  (With a launch: test_prepared_call.py.)"""
        calls: list[int] = []

        def key(t: torch.Tensor, s: int) -> int:
            calls.append(s)
            return t.size(1)

        def bound_call(bound: object, *args: object) -> str:
            # In the place of the compile of a config and the launch.
            bound._run = lambda *args: "ran"  # type: ignore[attr-defined]
            cast("torch.Tensor", args[0]).set_(torch.empty(64))
            return "ran"

        cases = [
            (static_shapes, extras, keyed)
            for static_shapes in (True, False)
            for extras in (False, True)
            for keyed in (False, True)
        ]
        with patch.object(kernel_module.BoundKernel, "__call__", bound_call):
            for static_shapes, extras, keyed in cases:
                x = torch.empty(1, 64, dtype=torch.float32)
                kernel = helion.kernel(
                    _dynamic_add_scalar.fn,
                    static_shapes=static_shapes,
                    key=key if keyed else None,
                )
                kernel._has_specialization_extras = extras
                calls.clear()
                self.assertEqual(kernel(x, 2), "ran", (static_shapes, extras, keyed))
                self.assertEqual(x.dim(), 1)
                self.assertFalse(kernel._dispatch_cache)
                self.assertIsNone(kernel._prepared_call)
                if keyed:
                    self.assertEqual(len(calls), 2)
                    with self.assertRaises(IndexError):
                        kernel(x, 2)
                    self.assertEqual(len(calls), 3)

    def test_length_the_launch_changed_inside_its_size_class_is_told_by_the_layout(
        self,
    ) -> None:
        """Under dynamic shapes a length that host code changed in place
        (in the place of the launch here: a ``set_`` to a longer tensor)
        keeps the base key, and with no ``hl.specialize`` of the length the
        arguments still select the binding that ran.  The tensor's layout,
        taken ahead of the launch, tells that the launch changed it: a
        ``key=`` function that rejects the new length ends the publication
        and not the call, with and without specialization extras.  The next
        call passes the argument as it is and fails in the function, ahead
        of any launch."""
        calls: list[int] = []

        def key(t: torch.Tensor, s: int) -> int:
            calls.append(s)
            if t.size(0) != 64:
                raise IndexError("no key for this length")
            return 0

        def bound_call(bound: object, *args: object) -> str:
            # In the place of the compile of a config and the launch.
            bound._run = lambda *args: "ran"  # type: ignore[attr-defined]
            cast("torch.Tensor", args[0]).set_(torch.empty(128))
            return "ran"

        with patch.object(kernel_module.BoundKernel, "__call__", bound_call):
            for extras in (False, True):
                x = torch.empty(64, dtype=torch.float32)
                kernel = helion.kernel(
                    _dynamic_add_scalar.fn, static_shapes=False, key=key
                )
                kernel._has_specialization_extras = extras
                calls.clear()
                self.assertEqual(kernel(x, 2), "ran", extras)
                self.assertEqual(x.size(0), 128)
                self.assertEqual(len(calls), 2)
                self.assertFalse(kernel._dispatch_cache)
                self.assertIsNone(kernel._prepared_call)
                with self.assertRaises(IndexError):
                    kernel(x, 2)
                self.assertEqual(len(calls), 3)

    @skipIfRefEager("the binding traces the kernel; ref mode does not")
    def test_length_the_launch_changed_is_told_by_a_specialization_extra(
        self,
    ) -> None:
        """Under dynamic shapes a length that host code changed in place
        (in the place of the launch here: a ``set_`` to a longer tensor)
        keeps the base key, and a specialization extra alone, the
        ``hl.specialize`` of the length, sets the arguments apart from the
        binding that ran.  That tells them changed too: the call binds
        nothing for them, publishes nothing and returns its result, also
        where a ``key=`` function rejects the new length.  Arguments that
        the launch left alone publish their fast path."""
        calls: list[int] = []
        launch = {"changes": False}

        def scaled(
            x: torch.Tensor, scratch: torch.Tensor, fresh: torch.Tensor, value: int
        ) -> torch.Tensor:
            n = hl.specialize(x.size(0))
            out = torch.empty([n], dtype=x.dtype, device=x.device)
            for tile in hl.tile(n):
                out[tile] = x[tile] * value
            return out

        def key(x: torch.Tensor, *rest: object) -> int:
            calls.append(1)
            if x.size(0) != 64:
                raise IndexError("no key for this length")
            return 0

        def bound_call(bound: object, *args: object) -> str:
            # In the place of the compile of a config and the launch.
            bound._run = lambda *args: "ran"  # type: ignore[attr-defined]
            if launch["changes"]:
                cast("torch.Tensor", args[1]).set_(cast("torch.Tensor", args[2]))
            return "ran"

        cases = [
            (static_shapes, keyed, changes)
            for static_shapes in (True, False)
            for keyed in (False, True)
            for changes in (False, True)
        ]
        with (
            cpu_render_target(),
            patch.object(kernel_module.BoundKernel, "__call__", bound_call),
        ):
            for static_shapes, keyed, changes in cases:
                kernel = helion.kernel(
                    scaled,
                    static_shapes=static_shapes,
                    autotune_effort="none",
                    key=key if keyed else None,
                )
                launch["changes"] = changes
                x = torch.empty(64, dtype=torch.float32)
                calls.clear()
                with patch.object(kernel, "_bind", wraps=kernel._bind) as bind:
                    result = kernel(x, x, torch.empty(128), 3)
                case = (static_shapes, keyed, changes)
                self.assertEqual(result, "ran", case)
                self.assertEqual(x.size(0), 128 if changes else 64, case)
                self.assertEqual(bind.call_count, 1, case)
                self.assertEqual(len(calls), 2 * keyed, case)
                self.assertEqual(bool(kernel._dispatch_cache), not changes, case)
                if not static_shapes:
                    self.assertTrue(kernel._has_specialization_extras, case)

    def test_call_does_not_fail_after_its_kernel_has_run(self) -> None:
        """Once a call's kernel has run, a read that does not end refuses
        nothing: the fast paths are not published.  A call asks for the fast
        key again after the run, and for a kernel with specialization extras
        that reads the specialization key a frame deeper than the call's
        bind read it.  For a list nested right at the depth that read still
        goes, from two depths of the caller (a level takes two frames), with
        and without extras, a first call and a later one: the call returns
        the kernel's result, or is refused before the kernel runs.  So for a
        dispatch cache whose store does not end: nothing is published and
        the call returns."""
        self._defer_collection_at_recursion_limit()
        x = torch.empty(64, dtype=torch.float32)
        runs: list[int] = []

        def launcher(*args: object) -> str:
            runs.append(1)
            return "ran"

        def bound_call(bound: object, *args: object) -> str:
            # In the place of the compile of a config and the launch.
            bound._run = launcher  # type: ignore[attr-defined]
            return launcher(*args)

        def unread(x: torch.Tensor, value: object) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] * 2
            return out

        def nested(depth: int) -> object:
            value: object = 2
            for _ in range(depth):
                value = [value]
            return value

        def reads(depth: int) -> bool:
            try:
                _dynamic_add_scalar.specialization_key((x, nested(depth)))
            except TypeError:
                return False
            return True

        def call(kernel: helion.Kernel, argument: object, frames: int) -> object:
            if frames:
                return call(kernel, argument, frames - 1)
            return kernel(x, argument)

        low, high = 1, 2_000
        while high - low > 1:
            middle = (low + high) // 2
            low, high = (middle, high) if reads(middle) else (low, middle)
        ran = refused = 0
        with patch.object(kernel_module.BoundKernel, "__call__", bound_call):
            cases = [
                (extras, frames, depth)
                for extras in (False, True)
                for frames in (0, 1)
                for depth in (100, low - 2, low - 1, low)
            ]
            for extras, frames, depth in cases:
                kernel = helion.kernel(unread, static_shapes=False)
                kernel._has_specialization_extras = extras
                argument = nested(depth)
                for _again in range(2):
                    runs.clear()
                    try:
                        result = call(kernel, argument, frames)
                    except TypeError as error:
                        self.assertIn("nested too deep to read", str(error))
                        self.assertEqual(runs, [], (extras, frames, depth))
                        refused += 1
                    else:
                        self.assertEqual(result, "ran")
                        ran += 1
            self.assertGreater(ran, 0)
            self.assertGreater(refused, 0)

            class Endless(dict):
                def __setitem__(self, key: object, value: object) -> None:
                    raise RecursionError("the comparison of two keys")

            kernel = helion.kernel(_dynamic_add_scalar.fn, static_shapes=False)
            with patch.object(kernel, "_dispatch_cache", Endless()):
                self.assertEqual(kernel(x, 2), "ran")
                self.assertIsNone(kernel._prepared_call)

            # With specialization extras the call asks once more after
            # the run for the bound kernel to publish, the one that the
            # cache holds for the arguments, and binds none: so for that
            # read of the cache's key.
            kernel = helion.kernel(_dynamic_add_scalar.fn, static_shapes=False)
            kernel._has_specialization_extras = True
            bind = kernel._bind
            binds: list[int] = []
            cache_key = kernel._get_bound_kernel_cache_key

            def counted_bind(args: tuple[object, ...]) -> object:
                binds.append(1)
                return bind(args)

            def key_until_the_run(
                args: tuple[object, ...], signature: tuple[Hashable, ...]
            ) -> object:
                if runs:
                    raise kernel._endless_argument(1) from RecursionError("later")
                return cache_key(args, signature)

            runs.clear()
            with (
                patch.object(kernel, "_bind", counted_bind),
                patch.object(kernel, "_get_bound_kernel_cache_key", key_until_the_run),
            ):
                self.assertEqual(kernel(x, 2), "ran")
                self.assertIsNone(kernel._prepared_call)
                self.assertFalse(kernel._dispatch_cache)
                self.assertEqual(binds, [1])

    def test_hashable_tensor_free_defaults_key_by_value(self) -> None:
        """A hashable default with no tensor inside keys by its own equality,
        like a constexpr: a frozenset, namedtuple, frozen dataclass, enum
        member, bound method or complex rebuilt per call shares the key (no
        recompile, no pinned object per call) and a different value changes
        it; an object with default equality therefore keys by identity without
        a wrapper. The fast path stays off for all of them."""

        @dataclasses.dataclass(frozen=True)
        class Cfg:
            scale: float

        class Owner:
            def act(self, t: torch.Tensor) -> torch.Tensor:
                return t

        owner = Owner()
        x = torch.empty(64, dtype=torch.float32)
        pairs: list[tuple[object, object, object]] = [
            (frozenset({1, 2}), frozenset({1, 2}), frozenset({1, 3})),
            (_Point(1, 2), _Point(1, 2), _Point(2, 1)),
            (Cfg(0.5), Cfg(0.5), Cfg(0.25)),
            (_Mode.A, _Mode.A, _Mode.B),
            (owner.act, owner.act, Owner().act),
            (complex(1, 2), complex(1, 2), complex(1, 3)),
            ((_Point(1, 2), "a"), (_Point(1, 2), "a"), (_Point(1, 2), "b")),
        ]
        for factory in (_with_default, _with_kwdefault):
            for value, same, other in pairs:
                full = _dynamic_add_scalar.specialization_key((x, factory(value)))
                hash(full)
                self.assertEqual(
                    full,
                    _dynamic_add_scalar.specialization_key((x, factory(same))),
                    value,
                )
                self.assertNotEqual(
                    full,
                    _dynamic_add_scalar.specialization_key((x, factory(other))),
                    value,
                )
                self.assertFalse(
                    any(
                        isinstance(entry, _IdentityKey) for entry in _flatten_key(full)
                    ),
                    full,
                )
                self.assertIsNone(_static_add1._fast_dispatch_key((x, factory(value))))
                with self.assertRaises(TypeError):
                    _make_prepared_arg_guard(_dynamic_add_scalar, (x, factory(value)))
            # a namedtuple is not the plain tuple of its fields
            self.assertNotEqual(
                _dynamic_add_scalar.specialization_key((x, factory(_Point(1, 2)))),
                _dynamic_add_scalar.specialization_key((x, factory((1, 2)))),
            )
            plain = object()
            full = _dynamic_add_scalar.specialization_key((x, factory(plain)))
            self.assertEqual(
                full, _dynamic_add_scalar.specialization_key((x, factory(plain)))
            )
            self.assertNotEqual(
                full, _dynamic_add_scalar.specialization_key((x, factory(object())))
            )

    def test_function_defaults_key_like_function_arguments(self) -> None:
        """A function-valued default keys through ``_function_key``: a lambda
        rebuilt by a factory shares the full key (no recompile per factory
        call) and another code object changes it. The default's closure cells
        are baked into the kernel with it (``lift_closures`` never lifts a
        default), so they key by value: another cell value is another
        specialization. The fast path stays off."""

        def with_scale(scale_fn: object):
            def apply(t: torch.Tensor, scale: object = scale_fn) -> torch.Tensor:
                return scale(t)  # type: ignore[operator]

            return apply

        def make_double():
            return lambda t: t * 2

        def closing_over(value: object):
            return lambda t: t * value

        def closing_over_fn(inner: object):
            return lambda t: inner(t)  # type: ignore[operator]

        x = torch.empty(64, dtype=torch.float32)
        first = with_scale(make_double())
        second = with_scale(make_double())
        assert first.__defaults__ is not None and second.__defaults__ is not None
        self.assertIsNot(first.__defaults__[0], second.__defaults__[0])
        full = _dynamic_add_scalar.specialization_key((x, first))
        hash(full)
        self.assertEqual(full, _dynamic_add_scalar.specialization_key((x, second)))
        self.assertNotEqual(
            full, _dynamic_add_scalar.specialization_key((x, with_scale(lambda t: t)))
        )
        self.assertTrue(
            any(
                entry is first.__defaults__[0].__code__ for entry in _flatten_key(full)
            ),
            full,
        )
        scale_2 = _dynamic_add_scalar.specialization_key(
            (x, with_scale(closing_over(2)))
        )
        self.assertEqual(
            scale_2,
            _dynamic_add_scalar.specialization_key((x, with_scale(closing_over(2)))),
        )
        for other in (3, 2.0, 7.5, "2"):
            self.assertNotEqual(
                scale_2,
                _dynamic_add_scalar.specialization_key(
                    (x, with_scale(closing_over(other)))
                ),
                other,
            )
        scale_7_5 = _dynamic_add_scalar.specialization_key(
            (x, with_scale(closing_over(7.5)))
        )
        self.assertIn((float, struct.pack("!d", 7.5)), list(_flatten_key(scale_7_5)))
        self.assertNotEqual(
            scale_7_5,
            _dynamic_add_scalar.specialization_key((x, with_scale(closing_over(2.5)))),
        )
        # a function in a default function's cell is baked too, cells and all
        nested_2 = with_scale(closing_over_fn(closing_over(2)))
        self.assertEqual(
            _dynamic_add_scalar.specialization_key((x, nested_2)),
            _dynamic_add_scalar.specialization_key(
                (x, with_scale(closing_over_fn(closing_over(2))))
            ),
        )
        self.assertNotEqual(
            _dynamic_add_scalar.specialization_key((x, nested_2)),
            _dynamic_add_scalar.specialization_key(
                (x, with_scale(closing_over_fn(closing_over(3))))
            ),
        )
        # a cell of the argument itself stays a runtime input, keyed by type
        self.assertEqual(
            _dynamic_add_scalar.specialization_key((x, closing_over(2))),
            _dynamic_add_scalar.specialization_key((x, closing_over(3))),
        )
        self.assertIsNone(_static_add1._fast_dispatch_key((x, first)))
        with self.assertRaises(TypeError):
            _make_prepared_arg_guard(_dynamic_add_scalar, (x, first))

    def test_function_globals_are_not_keyed(self) -> None:
        """Module globals a callable reads follow the kernel's own global rule
        (read from the module when the kernel runs, specialized on the first
        call's values): rebinding one changes neither key nor the guard."""
        global _MODULE_SCALE
        x = torch.empty(64, dtype=torch.float32)
        full = _dynamic_add_scalar.specialization_key((x, _reads_module_global))
        fast = _static_add1._fast_dispatch_key((x, _reads_module_global))
        guard = _make_prepared_arg_guard(_dynamic_add_scalar, (x, _reads_module_global))
        saved = _MODULE_SCALE
        try:
            _MODULE_SCALE = saved + 1
            self.assertEqual(
                _dynamic_add_scalar.specialization_key((x, _reads_module_global)),
                full,
            )
            self.assertEqual(
                _static_add1._fast_dispatch_key((x, _reads_module_global)), fast
            )
            self.assertTrue(guard((x, _reads_module_global)))
        finally:
            _MODULE_SCALE = saved

    def test_constexpr_function_argument_returns_none(self) -> None:
        """A constexpr-annotated callable specializes on the raw object, which
        a code-object key would conflate."""

        def ident(t: torch.Tensor) -> torch.Tensor:
            return t

        x = torch.empty(64, dtype=torch.float32)
        self.assertIsNone(_dynamic_add_constexpr._fast_dispatch_key((x, ident)))
        self.assertIsNone(_dynamic_add_constexpr._fast_dispatch_key((x, (ident,))))
        with self.assertRaises(TypeError):
            _make_prepared_arg_guard(_dynamic_add_constexpr, (x, ident))

    def test_prepared_guard_function_argument(self) -> None:
        """The prepared guard re-reads the code object and every closure cell."""
        scale = torch.empty(8, dtype=torch.float32)

        def closing_over(value: object):
            def apply(t: torch.Tensor) -> torch.Tensor:
                return t * value  # type: ignore[operator]

            return apply

        def rebinding():
            cell_value: object = scale

            def apply(t: torch.Tensor) -> torch.Tensor:
                return t * cell_value  # type: ignore[operator]

            def rebind(new_value: object) -> None:
                nonlocal cell_value
                cell_value = new_value

            return apply, rebind

        x = torch.empty(64, dtype=torch.float32)
        prepared = closing_over(scale)
        guard = _make_prepared_arg_guard(_dynamic_add_scalar, (x, prepared))
        self.assertTrue(guard((x, prepared)))
        self.assertTrue(guard((x, closing_over(torch.empty_like(scale)))))
        self.assertFalse(guard((x, closing_over(scale.to(torch.float16)))))
        self.assertFalse(guard((x, closing_over(torch.empty(16)))))
        self.assertFalse(guard((x, closing_over(2))))
        self.assertFalse(guard((x, torch.relu)))
        self.assertFalse(guard((x, None)))

        apply, rebind = rebinding()
        guard = _make_prepared_arg_guard(_dynamic_add_scalar, (x, apply))
        self.assertTrue(guard((x, apply)))
        rebind(scale.to(torch.float16))
        self.assertFalse(guard((x, apply)))
        rebind(torch.empty_like(scale))
        self.assertTrue(guard((x, apply)))

        guard = _make_prepared_arg_guard(_dynamic_add_scalar, (x, torch.relu))
        self.assertTrue(guard((x, torch.relu)))
        self.assertFalse(guard((x, torch.sigmoid)))
        guard = _make_prepared_arg_guard(_dynamic_add_scalar, (x, closing_over(2)))
        self.assertTrue(guard((x, closing_over(3))))
        self.assertFalse(guard((x, closing_over(3.0))))

    def test_function_argument_that_reaches_itself_is_refused(self) -> None:
        """A function argument can reach itself through its closure cells and
        defaults, or reach a helper that does.  The walk of them had no end
        (``RecursionError`` in the full key, the fast key and the prepared
        guard).  It stops at a function it is inside, and such an argument
        has no key: the full key refuses it by name, the fast key is None
        and the guard is not built.  A function that holds another function
        of its own code is no cycle and keys as it did."""
        x = torch.empty(64, dtype=torch.float32)

        def full(fn: object) -> Hashable:
            return _dynamic_add_scalar.specialization_key((x, fn))

        def fast(fn: object) -> Hashable:
            return _static_add1._fast_dispatch_key((x, fn))

        def plain(k: object):
            def apply(t: torch.Tensor) -> torch.Tensor:
                return t + k  # type: ignore[operator]

            return apply

        before = full(plain(2))
        before_fast = fast(plain(2))
        for name, make in _SELF_REACHING.items():
            with self.subTest(kind=name):
                refused = make(2, 10)
                with self.assertRaisesRegex(
                    TypeError, "unsupported function argument .* reaches itself"
                ):
                    full(refused)
                self.assertIsNone(fast(refused))
                with self.assertRaises(TypeError):
                    _make_prepared_arg_guard(_dynamic_add_scalar, (x, refused))
                # Beside another argument, and in a list: refused as well.
                with self.assertRaisesRegex(TypeError, "reaches itself"):
                    _dynamic_add_scalar.specialization_key((x, [plain(2), refused]))
                # The walk is left as it was: the next argument keys as before.
                self.assertEqual(full(plain(2)), before)
                self.assertEqual(fast(plain(2)), before_fast)

        # The refusal names the argument and the function the walk met again.
        with self.assertRaisesRegex(
            TypeError, r"argument '\S+\.apply': .* comes back to '\S+\.count'"
        ):
            full(_helper_that_names_itself(2, 10))

        # A cell that holds another function of the same code is that
        # function, not a cycle: the walk knows a function by identity.
        def holding(k: object, other: object = None):
            def apply(t: torch.Tensor) -> torch.Tensor:
                return t + k if other is not None else t  # type: ignore[operator]

            if other is None:
                other = apply
            return apply

        with self.assertRaisesRegex(TypeError, "reaches itself"):
            full(holding(2))
        beside = holding(2, holding(2.5, 0))
        assert beside.__closure__ is not None
        held = beside.__closure__[beside.__code__.co_freevars.index("other")]
        self.assertIs(held.cell_contents.__code__, beside.__code__)
        self.assertEqual(full(beside), full(holding(2, holding(2.5, 0))))
        self.assertNotEqual(full(beside), full(holding(2, holding(2, 0))))
        self.assertIsNotNone(fast(beside))
        guard = _make_prepared_arg_guard(_dynamic_add_scalar, (x, beside))
        self.assertTrue(guard((x, holding(2, holding(2.5, 0)))))
        self.assertFalse(guard((x, holding(2, holding(2, 0)))))

    def test_function_met_again_the_other_way_is_no_cycle(self) -> None:
        """The specialization key reads the cells of the argument by type and
        what a default reaches by value.  A helper in a list or tuple of the
        argument's cell whose default is the argument brings the walk back
        to the argument, by value: there the container is keyed whole, the
        helper in it is not read, and the key ends, as it did.  A walk that
        stopped at the function alone refused an argument that had a key."""
        x = torch.empty(64, dtype=torch.float32)

        def make(hold: Callable[[object], object]):
            def apply(t: torch.Tensor) -> torch.Tensor:
                return helpers[0](t)  # type: ignore[index]

            def helper(t: torch.Tensor, back: object = None) -> torch.Tensor:
                return t + 1

            helpers = hold(helper)
            helper.__defaults__ = (apply,)
            return apply

        for name, hold in (
            ("a list", lambda helper: [helper]),
            ("a tuple", lambda helper: (helper,)),
        ):
            with self.subTest(held=name):
                fn = make(hold)
                key = _dynamic_add_scalar.specialization_key((x, fn))
                self.assertEqual(key, _dynamic_add_scalar.specialization_key((x, fn)))
                # A function default: no fast key and no prepared call, as
                # before.
                self.assertIsNone(_static_add1._fast_dispatch_key((x, fn)))
                with self.assertRaisesRegex(TypeError, "callable default"):
                    _make_prepared_arg_guard(_dynamic_add_scalar, (x, fn))

    def test_container_default_keys_what_it_holds(self) -> None:
        """What a default holds is baked into the kernel.  A container
        default keeps its own key, by equality or identity, and beside it
        stand the keys of the functions it holds, read like a default that
        is a function, and of the items of a list, dict, set or dataclass
        that is not frozen.  The container alone kept the key after a cell
        of a function in it was rebound or an item was replaced, and the
        call reused the old kernel."""
        x = torch.empty(64, dtype=torch.float32)

        def full(fn: object) -> Hashable:
            return _dynamic_add_scalar.specialization_key((x, fn))

        def holding(k: object, hold: Callable[[object], object]):
            def helper(t: torch.Tensor) -> torch.Tensor:
                return t + k  # type: ignore[operator]

            def apply(t: torch.Tensor, others: object = ()) -> torch.Tensor:
                return t

            def rebind(value: object) -> None:
                nonlocal k
                k = value

            apply.__defaults__ = (hold(helper),)
            return apply, rebind

        # A function in a container: its cell rebound is another key, and
        # the cell bound back is the key it was (the container is the same).
        for name, hold in (
            ("a tuple", lambda helper: (helper,)),
            ("a list", lambda helper: [helper]),
            ("a set", lambda helper: {helper}),
            ("a frozenset", lambda helper: frozenset({helper})),
            ("a dict", lambda helper: {"h": helper}),
            ("a frozen dataclass", lambda helper: _FrozenHolder(helper)),
            ("a dataclass", lambda helper: _Holder(helper)),
            ("a bound method", lambda helper: types.MethodType(helper, x)),
            ("a partial", lambda helper: functools.partial(helper)),
            ("a list in a tuple", lambda helper: ([helper],)),
            ("a tuple in a dict", lambda helper: {"h": (helper,)}),
            ("a subclass of partial", lambda helper: _Partial(helper)),
        ):
            with self.subTest(held=name):
                kept, rebind = holding(2, hold)
                before = full(kept)
                self.assertEqual(full(kept), before)
                rebind(5)
                self.assertNotEqual(full(kept), before)
                rebind(2)
                self.assertEqual(full(kept), before)
                # The container built again is the key it was on its own:
                # a new function in a new container, another key.
                self.assertNotEqual(full(holding(2, hold)[0]), before)

        # An item of a container that can change in place.  A tensor beside
        # the number keeps each container keyed by identity.
        def with_default(default: object):
            def apply(t: torch.Tensor, others: object = default) -> torch.Tensor:
                return t

            return apply

        box = [x, 2]
        table = {"t": x, "n": 2}
        items = {x, 2}
        holder = _Holder(x, 2)
        inner = (x, [x, 2])
        bag = _Bag([x, 2])
        for name, default, change in (
            ("a list's item", box, lambda: box.__setitem__(1, 3)),
            ("a dict's value", table, lambda: table.__setitem__("n", 3)),
            ("a set's item", items, lambda: items.add(3)),
            ("a dataclass's field", holder, lambda: setattr(holder, "n", 3)),
            ("a list in a tuple", inner, lambda: inner[1].__setitem__(1, 3)),
            ("an item of a subclass of list", bag, lambda: bag.__setitem__(1, 3)),
        ):
            with self.subTest(changed=name):
                fn = with_default(default)
                before = full(fn)
                self.assertEqual(full(fn), before)
                change()
                self.assertNotEqual(full(fn), before)

        # A container that keys by its equality and is built again from the
        # same functions is the key it was.  A frozenset's members are read
        # in its iteration order, as a trace reads them: one built again
        # in another order is the same key where it iterates the same.
        first, _ = holding(2, lambda helper: helper)
        second, _ = holding(3, lambda helper: helper)
        (one,) = first.__defaults__
        (two,) = second.__defaults__
        for name, build in (
            ("a tuple", lambda: (one, two)),
            ("a frozenset", lambda: frozenset([("a", one), ("b", two)])),
            ("a frozenset", lambda: frozenset([("b", two), ("a", one)])),
            ("a frozen dataclass", lambda: _FrozenHolder((one,), (two,))),
        ):
            with self.subTest(rebuilt=name):
                self.assertEqual(
                    full(with_default(build())), full(with_default(build()))
                )
        forward = frozenset([("a", one), ("b", two)])
        backward = frozenset([("b", two), ("a", one)])
        self.assertEqual(
            full(with_default(forward)) == full(with_default(backward)),
            list(forward) == list(backward),
        )
        self.assertNotEqual(
            full(with_default(frozenset([("a", one), ("b", two)]))),
            full(with_default(frozenset([("a", two), ("b", one)]))),
        )

        # What had a key keeps one: the reads go where the walk did not go
        # before, and nothing they meet there refuses the argument.
        def in_its_own_default(t: torch.Tensor, others: object = ()) -> torch.Tensor:
            return t

        in_its_own_default.__defaults__ = ((in_its_own_default,),)

        def names_itself(t: torch.Tensor) -> torch.Tensor:
            return names_itself(t)

        ring: list[object] = [x]
        ring.append(ring)

        def holds_a_ring(t: torch.Tensor) -> torch.Tensor:
            return t + len(ring)

        def closing_over(update: object):
            def helper(t: torch.Tensor) -> object:
                return update

            return helper

        loop = _Holder(x)
        loop.n = loop  # type: ignore[assignment]
        knot = _FrozenHolder(x)
        object.__setattr__(knot, "n", knot)
        for name, default in (
            ("the argument in its own default", None),
            ("a helper that names itself", (names_itself,)),
            ("a list that holds itself, in a helper's cell", (holds_a_ring,)),
            ("an API function in a helper's cell", (closing_over(hl.atomic_add),)),
            ("a dataclass that holds itself", loop),
            ("a frozen one that does, in a helper's cell", (closing_over(knot),)),
            (
                "a dataclass with a field never assigned, in a partial",
                functools.partial(closing_over(2), _UnsetField(x)),
            ),
        ):
            with self.subTest(kept=name):
                fn = in_its_own_default if default is None else with_default(default)
                self.assertEqual(full(fn), full(fn))
        # An argument that reaches itself is refused as before, with a
        # container default too.
        with self.assertRaisesRegex(TypeError, "reaches itself"):
            full(_names_itself(2, (names_itself,)))

    def test_holder_default_reads_each_member_as_a_node(self) -> None:
        """What a holder holds is in the key as one node a member, in the
        order a trace reads the holder.  Two helpers of one factory have one
        code object: counted, or run together into one sequence, their keys
        were the same after the cells of the two were swapped."""
        x = torch.empty(64, dtype=torch.float32)

        def full(default: object) -> Hashable:
            return _dynamic_add_scalar.specialization_key((x, _with_default(default)))

        first, rebind_first = _adding(2)
        second, rebind_second = _adding(5)
        holders = {
            "a tuple": (first, second),
            "a list": [first, second],
            "a dict's values": {"a": first, "b": second},
            "a dict's keys": {first: 0, second: 1},
            "a set": {first, second},
            "a frozenset": frozenset({first, second}),
            "a frozenset of tuples": frozenset({("a", first), ("b", second)}),
            "a namedtuple": _Point(first, second),  # type: ignore[arg-type]
            "a frozen dataclass": _FrozenHolder(first, second),
            "a dataclass": _Holder(first, second),
            "a partial's arguments": functools.partial(first, first, second),
            "a partial's keywords": functools.partial(first, a=first, b=second),
            "a bound method": types.MethodType(first, (second,)),
            "a deque": collections.deque([first, second]),
            "a list in a tuple": ([first], [second]),
        }
        for name, holder in holders.items():
            with self.subTest(cells_swapped=name):
                before = full(holder)
                rebind_first(5)
                rebind_second(2)
                self.assertNotEqual(full(holder), before)
                rebind_first(2)
                rebind_second(5)
                self.assertEqual(full(holder), before)
        # The members themselves swapped in place, where the holder has an
        # order of its own.
        pair = [first, second]
        table = {"a": first, "b": second}
        fields = _Holder(first, second)
        queue = collections.deque([first, second])
        for name, holder, swap in (
            ("a list", pair, pair.reverse),
            ("a dict", table, lambda: table.update(a=table["b"], b=table["a"])),
            (
                "a dataclass",
                fields,
                lambda: fields.__init__(fields.n, fields.h),  # type: ignore[misc]
            ),
            ("a deque", queue, queue.reverse),
        ):
            with self.subTest(members_swapped=name):
                before = full(holder)
                swap()
                self.assertNotEqual(full(holder), before)
                swap()
                self.assertEqual(full(holder), before)
        # A set has none: its members are read in the order it iterates
        # in, so two equal frozensets are one key where they iterate alike.
        forward = frozenset([first, second])
        backward = frozenset([second, first])
        self.assertEqual(
            full(forward) == full(backward), list(forward) == list(backward)
        )

    def test_holder_default_names_what_a_reference_comes_back_to(self) -> None:
        """A holder or a function that the read of a default's holders meets
        again is named by its place among those read.  Named by its type or
        its code object alone, a reference that was moved from one enclosing
        value to another kept the key."""
        x = torch.empty(64, dtype=torch.float32)
        tensor = torch.empty(2)

        def full(default: object) -> Hashable:
            return _dynamic_add_scalar.specialization_key((x, _with_default(default)))

        # A list that holds a list that holds one of the two.
        child: list[object] = []
        outer: list[object] = [tensor, child]
        child.append(outer)
        before = full(outer)
        child[0] = child
        self.assertNotEqual(full(outer), before)
        child[0] = outer
        self.assertEqual(full(outer), before)

        # A helper's cell that holds one of the lists the helper is in.
        helper, rebind = _adding(None)
        inner: list[object] = [helper]
        outer = [inner, 1, 2]
        rebind(outer)
        before = full(outer)
        rebind(inner)
        self.assertNotEqual(full(outer), before)
        rebind(outer)
        self.assertEqual(full(outer), before)

        # Two helpers of one factory, one's cell bound to the other or to
        # itself.
        one, rebind_one = _adding(None)
        two, rebind_two = _adding(None)
        rebind_one(two)
        rebind_two(one)
        before = full((one, two))
        rebind_two(two)
        self.assertNotEqual(full((one, two)), before)

        # Each depth of the read: the innermost list holds one of the lists
        # around it.
        levels: list[list[object]] = [[tensor] for _ in range(4)]
        for depth in range(3):
            levels[depth].append(levels[depth + 1])
        levels[3].append(None)
        keys = []
        for target in levels:
            levels[3][1] = target
            keys.append(full(levels[0]))
        self.assertEqual(len(set(keys)), 4)

        # A holder that two places share is read once: the key of a call
        # whose default is lists that each hold the one before twice is
        # linear in their count, 60 here, and not in their 2 ** 60 paths.
        shared: list[object] = [helper]
        for _ in range(60):
            shared = [shared, shared]
        self.assertEqual(full(shared), full(shared))
        self.assertEqual(
            _constant_key(_dynamic_add_scalar, shared),
            _constant_key(_dynamic_add_scalar, shared),
        )
        deep: list[object] = [tensor]
        for _ in range(200):
            deep = [deep]
        self.assertEqual(full(deep), full(deep))

    def test_holder_default_asks_no_hash_of_what_it_holds(self) -> None:
        """Origin/main keyed a holder by its identity or its equality and
        never looked at what an unhashable holder holds.  The read of it
        asks a holder below the default for no hash and no equality: what
        had a key keeps one.  The default's own hash is asked as before,
        and an error of it is raised as before."""
        x = torch.empty(64, dtype=torch.float32)
        tensor = torch.empty(2)

        def full(default: object) -> Hashable:
            return _dynamic_add_scalar.specialization_key((x, _with_default(default)))

        helper, _ = _adding(2)
        hazards = {
            "a hash that raises": _RaisingHash,
            "an equality that raises": _RaisingEq,
            "a field that does not compare": lambda: _Uncompared(1, helper),
            "an unhashable item": lambda: [tensor, {}],
        }
        holders = {
            "a list": lambda item: [helper, item],
            "a dict": lambda item: {"h": helper, "i": item},
            "a tuple with a list": lambda item: ([helper], item),
            "a partial": lambda item: functools.partial(helper, item),
            "a dataclass": lambda item: _Holder(helper, item),
            "a deque": lambda item: collections.deque([helper, item]),
            "a bound method": lambda item: types.MethodType(helper, [item]),
            "a helper's cell": lambda item: [_adding(item)[0]],
            # Hashable holders: the default's own key hashes them, as
            # origin/main did, and an error of that hash is raised.
            "a tuple": lambda item: (helper, item),
            "a frozen dataclass": lambda item: _FrozenHolder(helper, item),
            "a namedtuple": lambda item: _Point(helper, item),
        }
        hashed = ("a tuple", "a frozen dataclass", "a namedtuple")
        for hazard, make in hazards.items():
            for holder, hold in holders.items():
                with self.subTest(hazard=hazard, holder=holder):
                    default = hold(make())
                    if holder in hashed and hazard == "a hash that raises":
                        with self.assertRaises(RuntimeError):
                            full(default)
                    else:
                        self.assertEqual(full(default), full(default))
        # A default whose own hash raises has no key, as before: an
        # identity would not follow what it holds.
        with self.assertRaises(RuntimeError):
            full(_RaisingHash())

    def test_default_that_raised_raises_what_it_raised(self) -> None:
        """A default for which the call raised before raises the same error:
        the read of what a default holds gives no key to a default that had
        none.  A dataclass with a field that was never assigned raises
        ``AttributeError``: in the default's hash where it is hashed by its
        fields, in the walk for tensors where it is hashed by identity, in
        the walk for tunable fragments where it is unhashable.  A hashable
        holder that holds itself raises ``RecursionError`` in its hash,
        which the specialization key refuses by name, as it does a list
        that holds itself (``_endless_argument_error``).

        Where such an object had a key it keeps one, and the key reads what
        the default holds: in a ``collections.deque``, which those walks do
        not enter, and a holder that holds itself beside an unhashable
        item, on which its hash ends."""
        self._defer_collection_at_recursion_limit()
        x = torch.empty(64, dtype=torch.float32)

        def full(default: object) -> Hashable:
            return _dynamic_add_scalar.specialization_key((x, _with_default(default)))

        places = {
            "the default": lambda held: held,
            "in a list": lambda held: [held, 1.5],
            "in a tuple": lambda held: (held, 1.5),
            "in a dict": lambda held: {"options": held},
        }
        for make in (_UnsetField, _UnsetNoEq, _UnsetFrozen):
            for place, hold in places.items():
                with (
                    self.subTest(unset=make.__name__, place=place),
                    self.assertRaisesRegex(AttributeError, "no attribute 'later'"),
                ):
                    full(hold(make(2)))
            with self.subTest(unset=make.__name__, place="in a deque"):
                held = make(2)
                default = collections.deque([held])
                before = full(default)
                self.assertEqual(full(default), before)
                object.__setattr__(held, "h", 3)
                self.assertNotEqual(full(default), before)
        knot = _FrozenHolder(2)
        object.__setattr__(knot, "n", knot)
        for place in ("the default", "in a tuple"):
            with (
                self.subTest(knot=place),
                self.assertRaisesRegex(
                    TypeError, "holds itself or holds a value that does"
                ) as refused,
            ):
                full(places[place](knot))
            self.assertIsInstance(refused.exception.__cause__, RecursionError)
        items = [2]
        knot = _FrozenHolder(items)
        object.__setattr__(knot, "n", knot)
        before = full(knot)
        self.assertEqual(full(knot), before)
        items[0] = 5
        self.assertNotEqual(full(knot), before)

    def test_holders_nested_past_the_recursion_limit(self) -> None:
        """Hashable holders nested too deep for the default's hash or for
        its walk for tensors had no key and have none: those two go by
        recursion, and their ``RecursionError`` is the specialization
        key's refusal by name of an argument that is nested too deep
        (``_endless_argument_error``).  Unhashable holders nested deeper
        than the read goes had a key and keep one: what is below has its
        identity and is not read (``KNOWN_GAPS.md``), and what was read
        beside it keeps its key.

        The read of what a default holds does not recurse.  It enters
        ``_HELD_DEPTH`` holders and functions below one another, whatever
        the recursion limit and the frames that the test's runner has
        taken: half of that is read whole, three times that is past the
        read.  A function that is the default of another counts as a
        holder does.  The key of one default is one key however deep the
        call stands: a read by recursion ended where the stack ended,
        which is another holder or function from a call that stands
        deeper, down to the last frames of the stack."""
        self._defer_collection_at_recursion_limit()
        x = torch.empty(64, dtype=torch.float32)
        limit = sys.getrecursionlimit()
        room = limit - len(inspect.stack(0))
        inside, past = _HELD_DEPTH // 2, 3 * _HELD_DEPTH

        def full(default: object) -> Hashable:
            return _dynamic_add_scalar.specialization_key((x, _with_default(default)))

        def nest(wrap: Callable[[object], object], depth: int):
            helper, rebind = _adding(2)
            value: object = helper
            for _ in range(depth):
                value = wrap(value)
            return value, rebind

        def deque(value: object) -> object:
            return collections.deque([value])

        def deque_and_function(value: object) -> object:
            return collections.deque([_with_default(value)])

        # The walk for tensors takes two frames a holder.
        for depth in (room, 3 * limit):
            default, _ = nest(_FrozenHolder, depth)
            with (
                self.subTest(frozen=depth),
                self.assertRaisesRegex(TypeError, "nested too deep to read"),
            ):
                full(default)

        # The key of one default is one key however deep the call stands: a
        # dispatch that asks it twice, from two depths, finds its kernel.
        def from_deeper(frames: int, default: object) -> Hashable:
            if frames == 0:
                return full(default)
            return from_deeper(frames - 1, default)

        def functions(above: int):
            # Each the default of the one before, the first in a list.
            first, rebind = nest(_with_default, above - 1)
            return [first], rebind

        # A helper with ``above`` holders and functions above it.
        chains = {
            "deques": lambda above: nest(deque, above),
            "functions": functions,
            "deques and functions in turn": lambda above: nest(
                deque_and_function, above // 2
            ),
        }
        # Half of what the read enters, three times that, and the two on
        # either side of where it ends: the helper is read where it is one
        # of the ``_HELD_DEPTH`` that the read enters, from here and from
        # deeper in the stack, down to its last 40 frames (the key of a
        # call takes fewer than 20; a read by recursion took one to four
        # for each holder and function).
        for above in (inside, past, _HELD_DEPTH - 1, _HELD_DEPTH):
            for name, chain in chains.items():
                with self.subTest(chain=name, above=above):
                    default, rebind = chain(above)
                    before = full(default)
                    for frames in (1, 50, room // 3, room - 80, room - 40):
                        self.assertEqual(from_deeper(frames, default), before)
                    rebind(5)
                    self.assertEqual(full(default) != before, above < _HELD_DEPTH)
        # Beside a holder that is nested too deep: a helper that the read
        # reached keeps its key, ahead of the deep one and behind it.
        for place in (0, 1):
            deep, _ = nest(deque, past)
            helper, rebind = _adding(2)
            default = [helper, deep] if place == 0 else [deep, helper]
            before = full(default)
            self.assertEqual(full(default), before)
            rebind(5)
            with self.subTest(sibling=place):
                self.assertNotEqual(full(default), before)

    def test_function_in_a_holder_has_the_node_of_a_default_function(self) -> None:
        """The read of what a holder holds reads a function itself, and not
        through ``_function_key``, whose walk goes by recursion and refuses
        a function that it meets again.  The node is the key that
        ``_function_key`` gives a default that is that function: the code
        object, a node for each cell (an empty cell has its own), for each
        default and for each keyword default by its name."""

        def make(empty: bool):
            def helper(
                t: torch.Tensor,
                scale: float = 1.5,
                *,
                shift: int = 2,
                flag: bool = True,
            ) -> torch.Tensor:
                return t * scale + k + later

            k = 2
            if not empty:
                later = 0
            return helper

        for empty in (True, False):
            helper = make(empty)
            alone = _constant_key(_dynamic_add_scalar, helper)
            held = _constant_key(_dynamic_add_scalar, [helper])
            with self.subTest(an_empty_cell=empty):
                assert isinstance(alone, tuple)
                assert isinstance(held, tuple)
                self.assertEqual(held[1], (alone,))
                code, cells, defaults, keywords = alone
                self.assertIs(code, helper.__code__)
                self.assertEqual(len(cells), 2)
                self.assertEqual(cells[1] == (types.CellType,), empty)
                self.assertEqual(len(defaults), 1)
                self.assertEqual([name for name, _ in keywords], ["flag", "shift"])
        # A function without cells and defaults is its code object in both.
        self.assertEqual(
            _constant_key(_dynamic_add_scalar, (_no_method,)),
            (
                _EqualityKey((_no_method,)),
                (_constant_key(_dynamic_add_scalar, _no_method),),
            ),
        )

    def test_holder_default_keys_its_numbers_by_type(self) -> None:
        """A number that a holder holds is a node by the constexpr rules:
        its type and its value.  The holder's own key is an equality or an
        identity, and ``1``, ``1.0`` and ``True``, and ``0.0`` and
        ``-0.0``, were one key in a tuple beside a function, in a
        frozenset, in a frozen dataclass and in a namedtuple."""
        x = torch.empty(64, dtype=torch.float32)

        def full(default: object) -> Hashable:
            return _dynamic_add_scalar.specialization_key((x, _with_default(default)))

        helper, _ = _adding(2)
        holders = {
            "a tuple beside a function": lambda n: (helper, n),
            "a frozenset": lambda n: frozenset({n}),
            "a frozen dataclass": lambda n: _FrozenHolder(n),
            "a namedtuple": lambda n: _Point(n, 0),
            "a partial": lambda n: functools.partial(helper, n),
        }
        for name, hold in holders.items():
            with self.subTest(holder=name):
                self.assertEqual(len({full(hold(n)) for n in (1, 1.0, True)}), 3)
                self.assertNotEqual(full(hold(0.0)), full(hold(-0.0)))
                same = hold(1.0)
                self.assertEqual(full(same), full(same))

    def test_standard_library_holders_are_read(self) -> None:
        """The holders of the standard library whose contents can change
        while the object stays: a buffer has its bytes in the key, the
        others their items in order.  Each kept its identity key after an
        item was replaced in place."""
        x = torch.empty(64, dtype=torch.float32)
        tensor = torch.empty(2)

        def full(default: object) -> Hashable:
            return _dynamic_add_scalar.specialization_key((x, _with_default(default)))

        def setter(holder: object, key: object):
            return lambda n: holder.__setitem__(key, n)  # type: ignore[attr-defined]

        factory, rebind = _adding(2)
        under: dict[str, object] = {"a": 2}
        holders = {
            "a bytearray": (v := bytearray([2, 0]), setter(v, 0)),
            "an array": (v := array.array("i", [2, 0]), setter(v, 0)),
            "a deque": (v := collections.deque([2, 0]), setter(v, 0)),
            "a mappingproxy": (types.MappingProxyType(under), setter(under, "a")),
            "a defaultdict's factory": (collections.defaultdict(factory), rebind),
            "an OrderedDict": (v := collections.OrderedDict(a=2), setter(v, "a")),
            "a Counter": (v := collections.Counter(a=2), setter(v, "a")),
            "a ChainMap": (v := collections.ChainMap({"a": 2}), setter(v, "a")),
            "a UserList": (v := collections.UserList([2, 0]), setter(v, 0)),
            "a UserDict": (v := collections.UserDict(a=2), setter(v, "a")),
        }
        for name, (holder, change) in holders.items():
            for place, default in (
                ("a default", holder),
                ("in a list", [tensor, holder]),
            ):
                with self.subTest(holder=name, place=place):
                    before = full(default)
                    self.assertEqual(full(default), before)
                    change(5)
                    self.assertNotEqual(full(default), before)
                    change(2)
                    self.assertEqual(full(default), before)
        # The order of an OrderedDict's entries is read too.
        ordered = collections.OrderedDict(a=tensor, b=2)
        before = full(ordered)
        ordered.move_to_end("a")
        self.assertNotEqual(full(ordered), before)
        # A NumPy array of objects holds them as a list does: as the default
        # and in a list, a cell of a helper in it rebound is another key,
        # and so is the array with another shape.  The fast key and the
        # prepared guard have none for it.
        helper, rebind_helper = _adding(2)
        objects = np.empty(2, dtype=object)
        objects[0] = helper
        for name, default in (("the default", objects), ("in a list", [objects])):
            with self.subTest(objects=name):
                rebind_helper(2)
                objects.shape = (2,)
                before = full(default)
                self.assertEqual(full(default), before)
                rebind_helper(5)
                after = full(default)
                self.assertNotEqual(after, before)
                objects.shape = (1, 2)
                self.assertNotEqual(full(default), after)
                args = (x, _with_default(default))
                self.assertIsNone(_dynamic_add_scalar._fast_dispatch_key(args))
                with self.assertRaises(TypeError):
                    _make_prepared_arg_guard(_dynamic_add_scalar, args)
        # So does an array of records with a field of objects, whose bytes
        # are addresses too, and one record of it on its own.  A record's
        # field holds one helper and its field of two objects another: a
        # cell of either rebound, a number of the record replaced and a
        # field renamed are each another key.
        in_a_field, rebind_field = _adding(2)
        in_a_subarray, rebind_subarray = _adding(2)
        records = np.empty(1, dtype=[("n", "i4"), ("f", "O"), ("g", "O", (2,))])
        records[0] = (1, in_a_field, (None, in_a_subarray))

        def set_number(n: object) -> None:
            records[0]["n"] = 1 if n == 2 else n

        def rename(n: object) -> None:
            records.dtype.names = ("n", "f" if n == 2 else "h", "g")

        for name, default in (
            ("the default", records),
            ("in a list", [records]),
            ("one record", records[0]),
        ):
            before = full(default)
            for part, change in (
                ("a field's helper", rebind_field),
                ("a subarray's helper", rebind_subarray),
                ("a number", set_number),
                ("a field's name", rename),
            ):
                with self.subTest(records=name, changed=part):
                    self.assertEqual(full(default), before)
                    change(5)
                    self.assertNotEqual(full(default), before)
                    change(2)
                    self.assertEqual(full(default), before)
            args = (x, _with_default(default))
            self.assertIsNone(_dynamic_add_scalar._fast_dispatch_key(args))
            with self.assertRaises(TypeError):
                _make_prepared_arg_guard(_dynamic_add_scalar, args)
        # A memoryview and a NumPy array of numbers are not read (the
        # listed gap): in a list each keeps the key it has, a released view
        # too.
        memory = bytearray([2, 0])
        writable = memoryview(memory)
        released = memoryview(b"x")
        released.release()
        for name, item in (
            ("a memoryview", writable),
            ("a released memoryview", released),
            ("a NumPy array", np.array([2, 0])),
        ):
            with self.subTest(unread=name):
                default = [tensor, item]
                before = full(default)
                memory[0] = 5
                self.assertEqual(full(default), before)
                memory[0] = 2
        # Where the default's own hash reaches a writable or a released
        # memoryview it raises ValueError, and the call has no key, as
        # before: an identity would not say that an item of it changed.
        for name, item in (("writable", writable), ("released", released)):
            for place, default in (
                ("a default", item),
                ("in a tuple", (factory, item)),
            ):
                with (
                    self.subTest(memoryview=name, place=place),
                    self.assertRaises(ValueError),
                ):
                    full(default)

    def test_holder_default_runs_no_method_of_a_subclass(self) -> None:
        """A subclass of a built-in container is read through the built-in
        type's own iterator: no method that the subclass overrides runs,
        so one that raises takes no key away and the items are read all
        the same.  A holder whose own read raises is not read, and what
        stands beside it is.  Lists nested half as deep as the read enters
        are read; nested as deep as the frames that are left let the
        constexpr rules go ahead of the read, they have a key."""
        self._defer_collection_at_recursion_limit()
        x = torch.empty(64, dtype=torch.float32)

        def full(default: object) -> Hashable:
            return _dynamic_add_scalar.specialization_key((x, _with_default(default)))

        helper, rebind = _adding(2)
        holders = {
            "a list": _RaisingList([helper, 2]),
            "a tuple": _RaisingTuple((helper, 2)),
            "a set": _RaisingSet({helper}),
            "a dict": _RaisingDict(a=helper, b=2),
        }
        for name, holder in holders.items():
            for place, default in (("a default", holder), ("in a list", [holder])):
                with self.subTest(holder=name, place=place):
                    if (name, place) == ("a tuple", "a default"):
                        # The default's own hash is the subclass's: it
                        # raises as before.
                        with self.assertRaises(RuntimeError):
                            full(default)
                        continue
                    before = full(default)
                    rebind(5)
                    self.assertNotEqual(full(default), before)
                    rebind(2)
                    self.assertEqual(full(default), before)
        changed = holders["a list"]
        before = full(changed)
        list.__setitem__(changed, 1, 5)
        self.assertNotEqual(full(changed), before)
        # A mapping of the user's behind a mappingproxy: its iteration is
        # the user's code. It is not read, the helper beside it is.
        unread = [helper, types.MappingProxyType(_RaisingMapping())]
        before = full(unread)
        rebind(5)
        self.assertNotEqual(full(unread), before)
        rebind(2)
        # Half of what the read enters is read whole; the frames that are left
        # are as deep as the constexpr rules go ahead of the read.
        room = sys.getrecursionlimit() - len(inspect.stack(0))
        for depth, read in ((_HELD_DEPTH // 2, True), (room - 50, False)):
            deep: list[object] = [helper]
            for _ in range(depth):
                deep = [deep]
            before = full(deep)
            self.assertEqual(full(deep), before)
            if read:
                rebind(5)
                self.assertNotEqual(full(deep), before)
                rebind(2)

    def test_attribute_of_a_default_is_not_in_the_key(self) -> None:
        """Pins a listed gap (``KNOWN_GAPS.md``,
        ``function-argument-key-misses-baked-values``): the key of a default
        reads no attribute of an instance, no element of a NumPy array and
        nothing below 2,000 nested holders. The call after such a change
        reuses the kernel compiled for the old value."""
        x = torch.empty(64, dtype=torch.float32)

        def with_default(default: object):
            def apply(t: torch.Tensor, others: object = default) -> torch.Tensor:
                return t

            return apply

        def adding(k: int):
            def helper(t: torch.Tensor) -> torch.Tensor:
                return t + k

            def rebind(value: int) -> None:
                nonlocal k
                k = value

            return helper, rebind

        scale = types.SimpleNamespace(value=2)
        fn = with_default(scale)
        before = _dynamic_add_scalar.specialization_key((x, fn))
        scale.value = 5
        # The attribute set in place is the key it was.
        self.assertEqual(_dynamic_add_scalar.specialization_key((x, fn)), before)
        table = np.array([2, 3])
        fn = with_default(table)
        before = _dynamic_add_scalar.specialization_key((x, fn))
        table[0] = 5
        # The element of a NumPy array set in place is the key it was.
        self.assertEqual(_dynamic_add_scalar.specialization_key((x, fn)), before)
        helper, rebind = adding(2)
        deep: object = helper
        for _ in range(2000):
            deep = collections.deque([deep])
        fn = with_default(deep)
        before = _dynamic_add_scalar.specialization_key((x, fn))
        rebind(5)
        # The cell of a helper below 2,000 nested deques rebound is the key it was.
        self.assertEqual(_dynamic_add_scalar.specialization_key((x, fn)), before)

    def test_a_list_that_holds_itself_leaves_the_walk_of_functions(self) -> None:
        """A list that holds itself, in a closure cell or as a default of a
        function argument, is refused from inside the walk of that function
        (``_endless_argument_error``).  The error leaves ``_FunctionWalk``
        as it was: the same functions key once the list no longer holds
        itself, where a function left in the walk would be refused as one
        that reaches itself."""
        self._defer_collection_at_recursion_limit()
        x = torch.empty(64, dtype=torch.float32)
        items: list[object] = [2]
        items.append(items)

        def in_a_cell(t: torch.Tensor) -> torch.Tensor:
            return t * len(items)

        def as_a_default(t: torch.Tensor, others: object = items) -> torch.Tensor:
            return t

        for fn in (in_a_cell, as_a_default):
            with self.assertRaisesRegex(TypeError, "holds itself or holds a value"):
                _dynamic_add_scalar.specialization_key((x, fn))
            self.assertIsNone(_static_add1._fast_dispatch_key((x, fn)))
        items.pop()
        for fn in (in_a_cell, as_a_default):
            hash(_dynamic_add_scalar.specialization_key((x, fn)))
        self.assertIsNotNone(_static_add1._fast_dispatch_key((x, in_a_cell)))

    def test_api_function_argument_keys_by_the_function(self) -> None:
        """A Helion API function that is itself an argument, or an element of
        one, is one object for every kernel and keys by itself, as a builtin
        does: its own cells are the decorator's, the function itself among
        them, and the walk of them raised ``RecursionError``.  A function
        argument that holds one in a cell or a default raised it too: it has
        no key and is refused by name, like an argument that holds a helper
        which reaches itself."""
        x = torch.empty(64, dtype=torch.float32)

        def full(fn: object) -> Hashable:
            return _dynamic_add_scalar.specialization_key((x, fn))

        def fast(fn: object) -> Hashable:
            return _static_add1._fast_dispatch_key((x, fn))

        key = fast(hl.atomic_add)
        assert isinstance(key, tuple)
        self.assertEqual(key[1], (types.FunctionType, hl.atomic_add))
        self.assertNotEqual(key, fast(hl.atomic_max))
        self.assertEqual(full(hl.atomic_add), full(hl.atomic_add))
        self.assertNotEqual(full(hl.atomic_add), full(hl.atomic_max))
        guard = _make_prepared_arg_guard(_dynamic_add_scalar, (x, hl.atomic_add))
        self.assertTrue(guard((x, hl.atomic_add)))
        self.assertFalse(guard((x, hl.atomic_max)))
        # An element of a tuple or list argument is an argument too.
        for hold in (tuple, list):
            adds, maxes = hold([hl.atomic_add]), hold([hl.atomic_max])
            self.assertEqual(full(adds), full(hold([hl.atomic_add])))
            self.assertNotEqual(full(adds), full(maxes))

        def closing_over(update: object):
            def apply(out: torch.Tensor, tile: object, t: torch.Tensor) -> None:
                update(out, [tile], t[tile])  # type: ignore[operator]

            return apply

        for name, held in (
            ("a cell", closing_over(hl.atomic_add)),
            ("a default", _with_default(hl.atomic_add)),
            ("a keyword default", _with_kwdefault(hl.atomic_add)),
        ):
            with self.subTest(held=name):
                with self.assertRaisesRegex(
                    TypeError,
                    r"unsupported function argument '\S+\.apply': .* meets the "
                    "Helion API function 'atomic_add'",
                ):
                    full(held)
                self.assertIsNone(fast(held))
                with self.assertRaises(TypeError):
                    _make_prepared_arg_guard(_dynamic_add_scalar, (x, held))
        # The walk is left as it was.
        self.assertEqual(full(hl.atomic_add), full(hl.atomic_add))

    def test_wrapper_of_an_api_function_keys_as_a_function(self) -> None:
        """``functools.wraps`` copies an API function's attributes, its mark
        among them, to a user's wrapper.  The wrapper is not the API
        function: it has a body and closure cells of its own, which the
        kernel reads, and it keys as any function does, by its code and its
        cells.  Keyed by itself, a wrapper built again was another key and a
        rebound cell the same one.  A wrapper that holds the API function in
        a cell is refused like any argument that does."""
        x = torch.empty(64, dtype=torch.float32)

        def scaled(scale: object):
            @functools.wraps(hl.atomic_add)
            def apply(out: torch.Tensor, index: object, value: torch.Tensor) -> None:
                hl.atomic_add(out, index, value * scale)  # type: ignore[arg-type]

            return apply

        def holding(update: Callable[..., object]):
            @functools.wraps(update)
            def apply(out: torch.Tensor, index: object, value: torch.Tensor) -> None:
                update(out, index, value)

            return apply

        def full(fn: object) -> Hashable:
            return _dynamic_add_scalar.specialization_key((x, fn))

        def fast(fn: object) -> Hashable:
            return _static_add1._fast_dispatch_key((x, fn))

        wrapper = scaled(2)
        self.assertTrue(is_api_func(wrapper))
        self.assertEqual(full(wrapper), full(scaled(2)))
        self.assertNotEqual(full(wrapper), full(scaled(2.5)))
        self.assertIsNotNone(fast(wrapper))
        self.assertEqual(fast(wrapper), fast(scaled(2)))
        self.assertNotEqual(fast(wrapper), fast(scaled(2.5)))
        guard = _make_prepared_arg_guard(_dynamic_add_scalar, (x, wrapper))
        self.assertTrue(guard((x, scaled(2))))
        self.assertFalse(guard((x, scaled(2.5))))
        with self.assertRaisesRegex(TypeError, "meets the Helion API function"):
            full(holding(hl.atomic_add))
        self.assertIsNone(fast(holding(hl.atomic_add)))


class TestRecordFastDispatchKey(unittest.TestCase):
    """Namedtuple and dataclass arguments on the fast key and the prepared
    guard: keyed by their type and every field, as the full key keys them."""

    def _variants(self) -> dict[str, tuple[object, ...]]:
        x = torch.empty(64)
        return {
            "pair": (_Pair(x, 2),),
            "pair_f64": (_Pair(torch.empty(64, dtype=torch.float64), 2),),
            "pair_128": (_Pair(torch.empty(128), 2),),
            "pair_float": (_Pair(x, 2.0),),
            "pair_swapped": (_Pair(2, x),),
            "other_pair": (_OtherPair(x, 2),),
            "record": (_Record(x, 2),),
            "record_128": (_Record(torch.empty(128), 2),),
            "record_nested": (_Record(_Pair(x, 2), None),),
            "record_nested_128": (_Record(_Pair(torch.empty(128), 2), None),),
            "tuple": ((x, 2),),
            "list_of_pair": ([_Pair(x, 2)],),
            "dict_of_record": ({"a": _Record(x, 2)},),
        }

    def test_record_fast_keys_refine_full_keys(self) -> None:
        variants = self._variants()
        full = {n: _static_add1.specialization_key(a) for n, a in variants.items()}
        fast = {n: _static_add1._fast_dispatch_key(a) for n, a in variants.items()}
        for name, key in fast.items():
            self.assertIsNotNone(key, msg=name)
        names = list(variants)
        distinct = 0
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                if full[a] != full[b]:
                    distinct += 1
                    self.assertNotEqual(fast[a], fast[b], msg=f"{a} vs {b}")
        # Every variant has a full key of its own.
        self.assertEqual(distinct, len(names) * (len(names) - 1) // 2)

    def test_a_marker_in_a_record_precedes_the_tensors_metadata(self) -> None:
        """A tensor's ``_dynamo_static_indices`` can be an iterator of the
        caller's, whose read resizes an earlier tensor.  In a record's field
        it is read once, ahead of every tensor's metadata, as in a list: the
        key is the resized tensor's."""

        class ResizeOnRead:
            def __init__(self, tensor: torch.Tensor) -> None:
                self.tensor = tensor
                self.reads = 0

            def __iter__(self) -> Iterator[int]:
                self.reads += 1
                if self.reads == 1:
                    self.tensor.resize_(32)
                return iter(())

        def inputs(make: Callable[..., object], size: int, marker: object = None):
            x, trigger = torch.empty(size), torch.empty(1)
            x._dynamo_static_indices = set()  # type: ignore[attr-defined]
            if isinstance(marker, list):
                marker.append(ResizeOnRead(x))
                marker = marker[-1]
            trigger._dynamo_static_indices = (  # type: ignore[attr-defined]
                set() if marker is None else marker
            )
            return (make(x, trigger),)

        key = _static_add1._fast_dispatch_key
        for make in (_Pair, _Record):
            with self.subTest(make=make):
                small, large = key(inputs(make, 16)), key(inputs(make, 32))
                self.assertIsNotNone(small)
                self.assertNotEqual(small, large)
                markers: list[ResizeOnRead] = []
                self.assertEqual(key(inputs(make, 16, markers)), large)
                self.assertEqual(markers[0].reads, 1)

    def test_runtime_values_and_fresh_records_share_the_key(self) -> None:
        x = torch.empty(64)
        for make in (_Pair, _Record):
            with self.subTest(make=make):
                key = _static_add1._fast_dispatch_key((make(x, 2),))
                self.assertEqual(
                    key, _static_add1._fast_dispatch_key((make(torch.empty(64), 3),))
                )
                self.assertEqual(
                    _static_add1.specialization_key((make(x, 2),)),
                    _static_add1.specialization_key((make(torch.empty(64), 3),)),
                )

    def test_records_the_full_key_reads_otherwise_return_none(self) -> None:
        x = torch.empty(64)
        fragment = BooleanFragment()
        for name, args in (
            ("unsupported field", (x, _Pair(object(), 2))),
            ("unsupported nested field", (x, _Record(_Pair(object(), 2), 1))),
            ("fragment field", (x, _Record(fragment, 2))),
            ("fragment", (x, fragment)),
            ("dataclass that is a list", (x, _ListRecord(1))),
            ("tensor subclass field", (x, _Pair(x.as_subclass(_TensorSubclass), 2))),
            ("dataclass type", (x, _Record)),
            ("field named like a function's cells", (x, _ClosureRecord(x))),
            # (its tensor would be left out of the prepared guard's alias
            # partition, which the full key holds)
            ("field named from __closure__ on", (x, _ClosurePrefixRecord(x))),
            ("plain tuple subclass", (x, _TupleSubclass((1, 2)))),
            # The key iterates a record, the prepared guard indexes it and
            # the full key pairs its ``_fields`` with the tuple's items:
            # only a class that Python generated as a namedtuple, with
            # tuple's own access methods, reads the same fields through
            # all three.
            ("namedtuple with its own __getitem__", (x, _FirstItemPair(1, 2))),
            ("namedtuple with its own __iter__", (x, _ReversedPair(1, 2))),
            (
                "namedtuple with its own __getattribute__",
                (x, _RedirectedPair(1, 2)),
            ),
            ("namedtuple subclass with its own _asdict", (x, _RenderedPair(1, 2))),
            ("namedtuple subclass", (x, _SubPair(1, 2))),
            ("hand-built namedtuple with a __dict__", (x, _HandBuiltPair(1, 2))),
        ):
            with self.subTest(name=name):
                self.assertIsNone(_dynamic_add_scalar._fast_dispatch_key(args))
                with self.assertRaisesRegex(TypeError, "prepared-call argument"):
                    _make_prepared_arg_guard(_dynamic_add_scalar, args)

    def test_constexpr_record_returns_none(self) -> None:
        """A constexpr record keys by its own equality in the full key, which
        the fields' keys do not refine."""
        x = torch.empty(64)
        for value in (_Point(1, 2), ConstExpr(_Point(1, 2))):
            with self.subTest(value=value):
                args = (x, value)
                if isinstance(value, ConstExpr):
                    # A ``ConstExpr`` is itself a namedtuple: it keys as one.
                    self.assertEqual(
                        _dynamic_add_scalar._fast_dispatch_key(args)[1],
                        (ConstExpr, _Point(1, 2)),
                    )
                else:
                    self.assertIsNone(_dynamic_add_constexpr._fast_dispatch_key(args))
                    with self.assertRaisesRegex(TypeError, "prepared-call argument"):
                        _make_prepared_arg_guard(_dynamic_add_constexpr, args)

    def test_record_tensors_enter_the_alias_partition(self) -> None:
        x = torch.empty(64)
        y = torch.empty(64)
        for make in (_Pair, _Record):
            with self.subTest(make=make):
                key = _dynamic_add_scalar._fast_dispatch_key
                shared = key((make(x, x), x))
                distinct = key((make(x, y), x))
                apart = key((make(x, y), torch.empty(64)))
                self.assertIn(("input_tensor_aliases", (0, 0, 0)), shared)
                self.assertIn(("input_tensor_aliases", (0, 1, 0)), distinct)
                self.assertFalse(
                    any(
                        type(item) is tuple and item[:1] == ("input_tensor_aliases",)
                        for item in apart
                    )
                )
                self.assertEqual(len({shared, distinct, apart}), 3)

    def test_prepared_guard_checks_record_type_and_fields(self) -> None:
        x = torch.empty(64)
        y = torch.empty(128)
        for make, other in ((_Pair, _OtherPair), (_Record, _Pair)):
            with self.subTest(make=make):
                guard = _make_prepared_arg_guard(
                    _dynamic_add_scalar, (make(x, [y, 2]), make(None, "mode"))
                )
                fresh = (
                    make(torch.empty_like(x), [torch.empty_like(y), 3]),
                    make(None, "mode"),
                )
                self.assertTrue(guard(fresh))
                self.assertFalse(guard((other(x, [y, 2]), make(None, "mode"))))
                self.assertFalse(guard((make(y, [y, 2]), make(None, "mode"))))
                self.assertFalse(guard((make(x, (y, 2)), make(None, "mode"))))
                self.assertFalse(guard((make(x, [y, 2]), make(None, "other"))))
                self.assertFalse(guard((make(x, [x, 2]), make(None, "mode"))))
                self.assertFalse(guard(((x, [y, 2]), make(None, "mode"))))
                # A tensor both records hold is another alias partition.
                z = torch.empty_like(x)
                guard = _make_prepared_arg_guard(
                    _dynamic_add_scalar, (make(x, 1), make(z, 1))
                )
                self.assertTrue(guard((make(z, 1), make(x, 1))))
                self.assertFalse(guard((make(z, 1), make(z, 1))))

    def test_prepared_guard_rereads_a_mutated_dataclass(self) -> None:
        x = torch.empty(64)
        record = _Record(x, 2)
        guard = _make_prepared_arg_guard(_static_add1, (record,))
        self.assertTrue(guard((record,)))
        record.second = 3
        self.assertTrue(guard((record,)))
        record.second = 3.0
        self.assertFalse(guard((record,)))
        record.second = 2
        record.first = torch.empty(128)
        self.assertFalse(guard((record,)))

    def test_prepared_guard_checks_a_namedtuple_length(self) -> None:
        x = torch.empty(64)
        guard = _make_prepared_arg_guard(_static_add1, (_Pair(x, 2),))
        self.assertTrue(guard((_Pair(x, 3),)))
        short = tuple.__new__(_Pair, (x,))
        self.assertFalse(guard((short,)))
        self.assertIsNone(_static_add1._fast_dispatch_key((short,)))

    def test_prepared_guard_does_not_retain_record_tensors(self) -> None:
        x = torch.empty(64)
        reference = weakref.ref(x)
        guard = _make_prepared_arg_guard(_static_add1, (_Pair(x, _Record(x, None)),))
        del x
        gc.collect()
        self.assertIsNone(reference())
        fresh = torch.empty(64)
        self.assertTrue(guard((_Pair(fresh, _Record(fresh, None)),)))
        self.assertFalse(guard((_Pair(fresh, _Record(torch.empty(64), None)),)))

    def test_record_in_a_closure_cell_keys_like_an_argument(self) -> None:
        x = torch.empty(64)

        def closing_over(record: object) -> Callable[[torch.Tensor], torch.Tensor]:
            def apply(t: torch.Tensor) -> torch.Tensor:
                return t + len(record)  # type: ignore[arg-type]

            return apply

        keys = [
            _dynamic_add_scalar._fast_dispatch_key((x, closing_over(record)))
            for record in (_Pair(1, 2), _Pair(3, 4), _Pair(1.0, 2), _Record(1, 2))
        ]
        self.assertIsNotNone(keys[0])
        self.assertEqual(keys[0], keys[1])
        self.assertEqual(len(set(keys)), 3)
        guard = _make_prepared_arg_guard(
            _dynamic_add_scalar, (x, closing_over(_Pair(1, 2)))
        )
        self.assertTrue(guard((x, closing_over(_Pair(3, 4)))))
        self.assertFalse(guard((x, closing_over(_Pair(1.0, 2)))))
        self.assertFalse(guard((x, closing_over(_Record(1, 2)))))

    def test_a_guard_that_reads_a_record_misses_a_nested_tensor(self) -> None:
        """A prepared guard's C++ check raises on a strided nested tensor and
        on a batched one, and a prepared call takes an error of its guard as
        a miss (``_PreparedCall.matches``).  So it is for the tensors that
        the guard of a call with a namedtuple or dataclass argument reads:
        asked as a prepared call asks it, such a guard accepts no call that
        holds a nested tensor, of another element count or of the guard's
        own, or a tensor that ``torch.vmap`` wraps, in a field of the
        record, in a container or a cell there or beside the record, also
        under a ``TorchFunctionMode`` that answers ``is_nested``.  None is
        built for a call that holds a nested tensor, and a field that
        answers one of the guard's reads with a nested tensor is a miss."""
        x = torch.empty(64)
        y = torch.empty(64)
        nested = torch.nested.nested_tensor([torch.empty(3), torch.empty(5)])
        # Of the element count of ``x``: the guard's count check passes it.
        nested64 = torch.nested.nested_tensor([torch.empty(24), torch.empty(40)])

        def asked(
            guard: Callable[[tuple[object, ...]], bool], args: tuple[object, ...]
        ) -> bool:
            # ``_PreparedCall.matches`` takes any error as a miss; the
            # metadata check's error for these tensors is a RuntimeError.
            try:
                return guard(args)
            except RuntimeError:
                return False

        def closing_over(value: object) -> Callable[[], object]:
            return lambda: value

        def asked_in_vmap(
            guard: Callable[[tuple[object, ...]], bool],
            make: Callable[[object, object], object],
            hold: Callable[[object], object],
            batch: torch.Tensor,
            in_record: bool,
        ) -> list[bool]:
            answers = []

            def ask(wrapped: torch.Tensor) -> torch.Tensor:
                answers.append(
                    asked(
                        guard,
                        (x, make(hold(wrapped), 2))
                        if in_record
                        else (wrapped, make(hold(y), 2)),
                    )
                )
                return torch.zeros(())

            torch.vmap(ask)(batch)
            return answers

        for make in (_Pair, _Record):
            for hold in (
                lambda tensor: tensor,
                lambda tensor: [tensor],
                lambda tensor: {"a": (tensor,)},
                closing_over,
            ):
                with self.subTest(make=make, hold=hold(None)):
                    args = (x, make(hold(y), 2))
                    guard = _make_prepared_arg_guard(_dynamic_add_scalar, args)
                    self.assertTrue(guard(args))
                    self.assertTrue(
                        guard((torch.empty(64), make(hold(torch.empty(64)), 2)))
                    )
                    for bad in (nested, nested64):
                        self.assertFalse(asked(guard, (x, make(hold(bad), 2))))
                        self.assertFalse(asked(guard, (bad, make(hold(y), 2))))
                        with torch.device("cpu"):
                            self.assertTrue(guard(args))
                            self.assertFalse(asked(guard, (x, make(hold(bad), 2))))
                        with _IsNestedAnsweredFalsely():
                            self.assertFalse(bad.is_nested)
                            self.assertTrue(guard(args))
                            self.assertFalse(asked(guard, (x, make(hold(bad), 2))))
                            self.assertFalse(asked(guard, (bad, make(hold(y), 2))))
                    # A tensor that ``torch.vmap`` wraps, and the batched
                    # nested tensor it passes for a nested one (which
                    # ``is_nested`` does not name).
                    for batch in (torch.empty(2, 64), nested, nested64):
                        for in_record in (True, False):
                            self.assertEqual(
                                asked_in_vmap(guard, make, hold, batch, in_record),
                                [False],
                            )
                    with self.assertRaisesRegex(RuntimeError, "NestedTensorImpl"):
                        _make_prepared_arg_guard(
                            _dynamic_add_scalar, (x, make(hold(nested), 2))
                        )
        # A dataclass's field can answer every read with another object: the
        # field below answers ``dense`` reads with ``y`` and the later ones
        # with a nested tensor.  The guard accepts the call only where none
        # of its reads gave the nested tensor.
        guard = _make_prepared_arg_guard(
            _dynamic_add_scalar, (x, _TurningRecord([y], 2))
        )
        self.assertTrue(guard((x, _TurningRecord([y], 2))))
        answers = set()
        for dense in range(12):
            for which, bad in enumerate((nested, nested64)):
                with self.subTest(dense=dense, which=which):
                    turning = _TurningRecord([y] * dense + [bad, bad], 2)
                    answer = asked(guard, (x, turning))
                    left = object.__getattribute__(turning, "first")
                    self.assertEqual(answer, len(left) > 1)
                    answers.add(answer)
        self.assertEqual(answers, {False, True})
        # ``is_nested`` assigned on ``torch.Tensor`` is not what is asked.
        with patch.object(torch.Tensor, "is_nested", False):
            self.assertFalse(nested64.is_nested)
            self.assertFalse(asked(guard, (x, _TurningRecord([nested64], 2))))
            self.assertFalse(asked(guard, (nested64, _TurningRecord([y], 2))))
        # The walk of the calls behind the front reads the holders a guard
        # without a record reads, and no record.
        holds = kernel_module._holds_nested_tensor
        self.assertTrue(holds((x, [nested])))
        self.assertFalse(holds((x, _Pair(nested, 2))))
        self.assertFalse(holds((x, _Record(2, nested))))

    @onlyBackends(["triton", "cute"])
    @skipIfRefEager("reads compiler state, which ref mode does not build")
    def test_a_record_call_with_a_nested_tensor_goes_to_its_dispatch(self) -> None:
        """Through ``Kernel.__call__``, with the launches replaced: a call
        that holds a record and a nested tensor, in the record or beside it,
        is refused by its prepared call in the front, and behind the front
        by the one that its hint names, and goes to its dispatch, which
        raises.  The prepared calls stay as they were.  (The steps of
        test_prepared_call.py's
        test_nested_tensor_behind_the_front_goes_to_its_dispatch for a
        record, which runs them on a device.)"""

        def axpy(x, ys, alpha, k: hl.constexpr):
            y = ys.first
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] + y[tile] * alpha * k
            return out

        y = torch.empty(64)

        def nested() -> torch.Tensor:
            return torch.nested.nested_tensor([torch.empty(3), torch.empty(5)])

        with (
            cpu_render_target(),
            patch.object(
                kernel_module.BoundKernel, "__call__", observe_compiled_binding
            ),
            patch.object(kernel_module, "_PREPARED_CALL_FRONT_SIZE", 2),
        ):
            for make in (_Pair, _Record):
                kernel = helion.kernel(
                    axpy,
                    static_shapes=False,
                    config=helion.Config(block_sizes=[64]),
                )

                def call(n: int, k: int, kernel=kernel, make=make) -> object:
                    return kernel(torch.empty(n), make(y[:n], None), 2.0, k)

                def refused(prepared: object, kernel=kernel, make=make) -> None:
                    kept = kernel._prepared_calls
                    for args in (
                        (torch.empty(8), make(nested(), None), 2.0, 3),
                        (nested(), make(y[:8], None), 2.0, 3),
                    ):
                        # (what a direct call of the binding asks its
                        # prepared call)
                        self.assertFalse(prepared.matches(kernel, args))
                        with self.assertRaisesRegex(RuntimeError, "NestedTensorImpl"):
                            kernel(*args)
                    self.assertEqual(kernel._prepared_calls, kept)

                with self.subTest(make=make):
                    # Both bindings first: no later call binds.
                    for k in (3, 4):
                        call(64, k)
                    call(8, 3)
                    of_8 = kernel._prepared_call
                    self.assertIs(of_8, kernel._prepared_front[0])
                    refused(of_8)
                    for n in (16, 24):
                        call(n, 4)
                    hint = kernel._prepared_hint(
                        (torch.empty(8), make(y[:8], None), 2.0, 3)
                    )
                    self.assertEqual(kernel._prepared_index[hint], (of_8,))
                    self.assertIn(of_8, kernel._prepared_back)
                    refused(of_8)
                    # A call without one takes that prepared call.
                    with patch.object(
                        kernel, "bind", side_effect=AssertionError("bound again")
                    ):
                        call(8, 3)
                    self.assertIs(kernel._prepared_call, of_8)

    def test_argument_device_walks_namedtuples_not_dataclasses(self) -> None:
        """As ``_find_device`` does: a namedtuple is a tuple to it, a
        dataclass's fields it does not read."""
        is_fixed = kernel_module._argument_device_is_fixed
        x = torch.empty(64)
        meta = torch.empty(64, device=torch.device("meta"))
        for args, fixed in (
            ((x, _Pair(x, 1)), True),
            ((x, _Pair(meta, 1)), False),
            ((x, [_Pair(1, meta)]), False),
            ((x, _Record(meta, 1)), True),
            ((_Pair(torch.device("cuda"), x),), False),
        ):
            with self.subTest(args=args):
                self.assertIs(is_fixed(args), fixed)
        self.assertEqual(_find_argument_device((_Record(meta, 1), x)), x.device)
        self.assertEqual(_find_argument_device((_Pair(meta, 1), x)), meta.device)

    def test_records_open_the_device_of_the_call_where_the_lookup_walks_them(
        self,
    ) -> None:
        """The key and the prepared guard hold the device of the call where a
        namedtuple, which the lookup walks like a tuple, leaves it open: an
        accelerator device without an index in one ahead of every tensor, or
        namedtuples on two devices as the values of a dict.  A dataclass's
        fields are not the lookup's to read, and open nothing."""

        @helion.kernel(static_shapes=False)
        def fill(holder: object, x: object) -> torch.Tensor:
            out = torch.empty(64)
            for tile in hl.tile(out.size(0)):
                out[tile] = 1.0
            return out

        x = torch.empty(64)
        meta = torch.empty(64, device=torch.device("meta"))
        cuda = torch.device("cuda")
        current = [0]

        def keys_and_guards(
            args: tuple[object, ...],
        ) -> tuple[list[tuple[Hashable, ...] | None], list[bool]]:
            current[0] = 0
            guard = _make_prepared_arg_guard(fill, args)
            keys, guards = [], []
            for index in (0, 1, 0):
                current[0] = index
                keys.append(fill._fast_dispatch_key(args))
                self.assertEqual(keys[-1], _unmemoized_key(fill, args))
                guards.append(guard(args))
            return keys, guards

        differ = kernel_module._dict_devices_differ
        self.assertTrue(differ({"a": _Pair(x, 1), "b": _Pair(meta, 1)}))
        self.assertFalse(differ({"a": _Pair(x, 1), "b": _Pair(x, 2)}))
        self.assertFalse(differ({"a": _Record(x, 1), "b": _Record(meta, 1)}))
        with (
            patch(
                "helion._argument_device._current_device_index",
                lambda device_type: current[0],
            ),
            patch(
                "helion._compat._target_device_capability",
                side_effect=_CudaUnavailable,
            ),
            patch("helion._hardware.get_hardware_info", side_effect=RuntimeError),
        ):
            for args in ((_Pair(cuda, 1), x), ([_Pair(1, cuda)], x)):
                with self.subTest(args=args):
                    keys, guards = keys_and_guards(args)
                    self.assertEqual(keys[0], keys[2])
                    self.assertNotEqual(keys[0], keys[1])
                    for key, index in zip(keys, (0, 1, 0), strict=True):
                        assert key is not None
                        self.assertIn(
                            ("argument_device", torch.device("cuda", index)), key
                        )
                    self.assertEqual(guards, [True, False, True])
            first = {"a": _Pair(x, 1), "b": _Pair(meta, 1)}
            second = {"b": _Pair(meta, 1), "a": _Pair(x, 1)}
            guards = [
                _make_prepared_arg_guard(fill, (order, x)) for order in (first, second)
            ]
            keys = [fill._fast_dispatch_key((order, x)) for order in (first, second)]
            self.assertTrue(guards[0]((first, x)))
            self.assertTrue(guards[1]((second, x)))
            self.assertFalse(guards[0]((second, x)))
            self.assertFalse(guards[1]((first, x)))
            self.assertNotEqual(keys[0], keys[1])
            self.assertIn(("argument_device", x.device), keys[0])  # type: ignore[arg-type]
            self.assertIn(("argument_device", meta.device), keys[1])  # type: ignore[arg-type]
            # A tensor comes first: the device does not follow the current one.
            keys, guards = keys_and_guards((x, _Pair(cuda, 1)))
            self.assertEqual(len(set(keys)), 1)
            self.assertEqual(guards, [True, True, True])
            # The lookup does not enter a dataclass: nothing is looked up for
            # one, nor by the key of a call with a leading tensor.
            with (
                patch.object(
                    kernel_module,
                    "_resolved_argument_device",
                    side_effect=AssertionError("looked up a device that is fixed"),
                ),
                patch.object(
                    kernel_module,
                    "_argument_device",
                    side_effect=AssertionError("looked up a device that is fixed"),
                ),
            ):
                for args in (
                    (_Record(cuda, 1), x),
                    (_Record({"a": x, "b": meta}, _Pair(cuda, 1)), x),
                    ({"a": _Record(x, 1), "b": _Record(meta, 1)}, x),
                ):
                    with self.subTest(args=args):
                        keys, guards = keys_and_guards(args)
                        self.assertIsNotNone(keys[0])
                        self.assertEqual(len(set(keys)), 1)
                        self.assertEqual(guards, [True, True, True])
                self.assertIsNotNone(fill._fast_dispatch_key((x, _Pair(cuda, 1))))

    def test_memoized_key_matches_unmemoized_key_for_records(self) -> None:
        @helion.kernel(static_shapes=False)
        def total(pair: _Pair, n: int) -> torch.Tensor:
            out = torch.empty_like(pair.first)
            for tile in hl.tile(out.size(0)):
                out[tile] = pair.first[tile] + n
            return out

        x = torch.empty(64)
        meta = torch.empty(64, device=torch.device("meta"))
        matrix = [
            (_Pair(x, x), 2),
            (_Pair(x, torch.empty(64)), 2),
            (_Pair(x, torch.empty(32)), 2),
            (_Pair(x, _Record(x, 1)), 2),
            (_OtherPair(x, x), 2),
            (_Pair(x, meta), 2),
        ]
        counted = _Counted(lambda args: args[0].first.size(0) > 32)
        for args in matrix:
            _publish(total, args, [counted])
        for _ in range(2):
            keys = [total._fast_dispatch_key(args) for args in matrix]
            self.assertEqual(keys, [_unmemoized_key(total, args) for args in matrix])
            self.assertEqual(len(set(keys)), len(keys))
        # Tensors on two devices leave the last row's device to the walk.
        self.assertEqual(len(total._fast_dispatch_schemas), len(matrix) - 1)  # type: ignore[attr-defined]

    @onlyBackends(["triton", "cute"])
    @skipIfRefEager("reads compiler state, which ref mode does not build")
    def test_callable_record_dispatches_through_the_prepared_call(self) -> None:
        """A picklable callable (a namedtuple with ``fn``) keeps repeat
        calls off the binding path, through ``Kernel`` and ``BoundKernel``."""

        def apply_fn(x, fn):
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = fn(x[tile], tile)
            return out

        def observe_bound(bound, *call_args):
            bound._run = lambda *run_args: bound
            return bound._run(*call_args)

        x = torch.empty(64)
        args = (x, _CallableRecord(torch.empty(64)))
        with (
            cpu_render_target(),
            patch.object(kernel_module.BoundKernel, "__call__", observe_bound),
        ):
            kernel = helion.kernel(apply_fn, autotune_effort="none")
            bound = kernel(*args)
            self.assertFalse(
                any(
                    key.startswith("fragment_call_input:")
                    for key in bound.env.runtime_input_specializations
                )
            )
            self.assertIs(kernel(*args), bound)
            prepared = kernel._prepared_call
            self.assertIsNotNone(prepared)
            fresh = (torch.empty(64), _CallableRecord(torch.empty(64)))
            self.assertTrue(prepared.matches(kernel, fresh))
            self.assertFalse(
                prepared.matches(kernel, (x, _CallableRecord(torch.empty(32))))
            )
            with patch.object(kernel, "bind", side_effect=AssertionError("cache miss")):
                self.assertIs(kernel(*fresh), bound)
            other = kernel(x, _CallableRecord(torch.empty(64, dtype=torch.float64)))
            self.assertIsNot(other, bound)
            with patch.object(kernel, "bind", side_effect=AssertionError("cache miss")):
                self.assertIs(kernel(*fresh), bound)
        # ``BoundKernel.__call__`` itself, with the prepared call that such a
        # binding makes for its repeats: a fresh record goes straight to the
        # compiled wrapper (``observe_bound`` left one that returns the
        # binding), with no key and no bind.
        bound._direct_prepared_call = prepared
        with (
            patch.object(kernel, "bind", side_effect=AssertionError("bound again")),
            patch.object(
                kernel,
                "_fast_dispatch_key_and_guards",
                side_effect=AssertionError("built the dispatch key again"),
            ),
        ):
            self.assertIs(bound(*fresh), bound)

    def test_a_kernel_with_a_key_function_keeps_records_on_the_full_path(self) -> None:
        """A first call of a kernel with a ``key=`` function reads its fast
        key again behind the launch, which asks the function once more, on
        arguments the kernel may have written (here the launch zeroes ``x``).
        A record among the arguments gets no fast key there, as before
        records had one: the function is not reached, the bind alone asks
        it, ahead of the launch, and nothing is published.  Without a key
        function the same arguments take the fast key."""
        x = torch.empty(64)
        pair = _Pair(x, 2)

        def reads_pair(t):  # a record in a function's cell
            return t + pair.second

        asked: list[int] = []

        def key(*args: object) -> int:
            asked.append(1)
            return 0

        keyed = helion.kernel(_dynamic_add_scalar.fn, static_shapes=False, key=key)
        plain = helion.kernel(_dynamic_add_scalar.fn, static_shapes=False)
        for name, value in (
            ("argument", pair),
            ("dataclass argument", _Record(x, 2)),
            ("in a list", [pair]),
            ("in a dict", {"pair": pair}),
            ("in a function's cell", reads_pair),
        ):
            with self.subTest(name=name):
                self.assertIsNotNone(plain._fast_dispatch_key((x, value)))
                self.assertIsNone(keyed._fast_dispatch_key((x, value)))
        self.assertEqual(asked, [])

        def apply_fn(x, fn):
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = fn(x[tile], tile)
            return out

        events: list[str] = []

        def first_element(x, *rest):
            events.append("key")
            return float(x[0])

        def launch(bound, *call_args):
            events.append("launch")
            call_args[0].zero_()
            bound._run = lambda *run_args: bound
            return bound

        with (
            cpu_render_target(),
            patch.object(kernel_module.BoundKernel, "__call__", launch),
        ):
            kernel = helion.kernel(apply_fn, autotune_effort="none", key=first_element)
            kernel(torch.ones(64), _CallableRecord(torch.empty(64)))
            self.assertEqual(events, ["key", "launch"])
            self.assertEqual(kernel._dispatch_cache, {})


class TestMemoizedFastDispatchKey(unittest.TestCase):
    def _extractors(self) -> dict[str, Callable[[Sequence[object]], Hashable]]:
        params = ("x", "y", "n")
        return {
            "size": PreparedMetadataSpecializationExtractor(
                _Counted(lambda values: values[0].size(0))  # type: ignore[union-attr]
            ),
            "x_offset": _storage_offset_is_zero_fact("x", params),
            "value": _Counted(operator.itemgetter(2)),
            "x_aligned": _TensorDescriptorAlignmentExtractor(
                _Counted(operator.itemgetter(0)), False, LocalSource("x")
            ),
            "y_aligned": _TensorDescriptorAlignmentExtractor(
                operator.itemgetter(1), True, LocalSource("y")
            ),
            "classifier": _RuntimeInputSpecializationExtractor(
                (operator.itemgetter(0),),
                lambda values: values[0].data_ptr() % 32,  # type: ignore[union-attr]
                frozenset(),
            ),
        }

    def test_implied_by_exact_metadata_predicate(self) -> None:
        params = ("x",)
        size = sympy.Symbol("x_size0", integer=True)
        x_size = TensorPropertySource(LocalSource("x"), TensorProperty.SIZE, 0)
        size_fact = _GuardedInputFact(
            size, sympy.Integer(1), ((size, x_size),), False, True, params
        )
        implied = (
            PreparedMetadataSpecializationExtractor(operator.itemgetter(0)),
            PreparedMetadataSpecializationExtractor(size_fact),
            # A CuTe reduction extent's power-of-2 bucket reads input sizes.
            PreparedMetadataSpecializationExtractor(
                _CuteReductionExtentExtractor(
                    _CuteReductionExtent(size, (size,), (x_size,)),
                    params,
                )
            ),
        )
        offset = sympy.Symbol("x_offset", integer=True)
        x_offset = TensorPropertySource(LocalSource("x"), TensorProperty.STORAGE_OFFSET)
        # One storage-offset source makes the whole fact per call.
        offset_equals_size_fact = PreparedMetadataSpecializationExtractor(
            _GuardedInputFact(
                offset - size,
                sympy.Integer(0),
                ((offset, x_offset), (size, x_size)),
                False,
                True,
                params,
            )
        )
        per_call = (
            _storage_offset_is_zero_fact("x", params),
            offset_equals_size_fact,
            _TensorDescriptorAlignmentExtractor(
                operator.itemgetter(0), False, LocalSource("x")
            ),
            operator.itemgetter(0),
            _RuntimeInputSpecializationExtractor(
                (operator.itemgetter(0),), operator.itemgetter(0), frozenset()
            ),
            _SpecializationAlias({}, (), ()),
            # A CuTe grouped static tail reads an int tensor's contents.
            make_tail_extractor(("cute_grouped_static_tail", 0, 2, 64, None, None)),
        )
        for extractor in implied:
            self.assertTrue(_implied_by_exact_metadata(extractor))
        for extractor in per_call:
            self.assertFalse(_implied_by_exact_metadata(extractor))

    def test_alignment_extractor_matches_concrete_guard(self) -> None:
        storage = torch.empty(80)
        half_storage = torch.empty(80, dtype=torch.float16)
        eight_byte_aligned = storage[2:66]
        two_byte_aligned = half_storage[1:65]
        self.assertEqual(eight_byte_aligned.data_ptr() % 16, 8)
        self.assertEqual(two_byte_aligned.data_ptr() % 16, 2)
        views = (
            storage[:64],
            storage[1:65],
            eight_byte_aligned,
            storage[4:68],
            two_byte_aligned,
            half_storage[8:72],
            torch.nn.Parameter(storage[4:68].clone()),
            torch.nn.Parameter(torch.empty(64)),
        )
        for requires_zero_storage_offset in (False, True):
            extractor = _TensorDescriptorAlignmentExtractor(
                operator.itemgetter(0), requires_zero_storage_offset, LocalSource("x")
            )
            for view in views:
                result = extractor((view,))
                self.assertIs(
                    result,
                    _concrete_tensor_satisfies_alignment_guard(
                        view, requires_zero_storage_offset
                    ),
                )

    def _flat_matrix(self) -> tuple[tuple[object, ...], ...]:
        """Arguments for ``_make_extras_kernel``: exact tensors and
        Parameters, input aliasing, specialized scalars and views whose exact
        metadata matches but whose pointer alignment and storage offset
        differ."""
        storage = torch.empty(160)
        x = torch.empty(64)
        misaligned = storage[1:65]
        aligned_offset = storage[4:68]
        parameter = torch.nn.Parameter(torch.empty(64))
        y = torch.empty(8, 8)
        y_offset = storage[16:80].view(8, 8)
        self.assertEqual(misaligned.stride(), x.stride())
        self.assertNotEqual(misaligned.data_ptr() % 16, 0)
        self.assertEqual(aligned_offset.data_ptr() % 16, 0)
        return (
            (x, y, 2),
            (x, y, 3),
            (misaligned, y, 2),
            (aligned_offset, y, 2),
            (x, y_offset, 2),
            (parameter, y, 2),
            (x, x, 2),
            (y, y, 2),
        )

    def _container_kernel(self) -> tuple[helion.Kernel, tuple[tuple[object, ...], ...]]:
        """A kernel over nested containers with a published schema, and
        arguments for it."""

        @helion.kernel(static_shapes=False)
        def total(xs: list[torch.Tensor], scales: dict[str, int]) -> torch.Tensor:
            out = torch.zeros_like(xs[0])
            for tile in hl.tile(out.size(0)):
                out[tile] = xs[0][tile] * scales["a"]
            return out

        storage = torch.empty(80)
        a = torch.empty(64)
        misaligned = storage[1:65]
        extractors = [
            PreparedMetadataSpecializationExtractor(
                lambda values: tuple(t.size(0) for t in values[0])  # type: ignore[union-attr]
            ),
            lambda values: values[1]["a"],  # type: ignore[index]
            _TensorDescriptorAlignmentExtractor(
                lambda values: values[0][0],  # type: ignore[index]
                True,
                LocalSource("x"),
            ),
        ]
        matrix = (
            ([a, a], {"a": 1}),
            ([a, a], {"a": 2}),
            ([misaligned, a], {"a": 1}),
            ([a, torch.empty(64)], {"a": 1}),
            ((a, a), {"a": 1}),
            ([torch.nn.Parameter(torch.empty(64)), a], {"a": 1}),
        )
        for args in matrix:
            _publish(total, args, extractors)
        return total, matrix

    def _indexless_device_kernel(self) -> helion.Kernel:
        """A kernel taking a device argument, with a schema published for the
        index-less and the indexed CUDA device."""

        @helion.kernel(static_shapes=False)
        def fill(device: torch.device, x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile]
            return out

        x = torch.empty(64)
        for device in (torch.device("cuda"), torch.device("cuda", 0)):
            _publish(fill, (device, x), [operator.itemgetter(0)])
        return fill

    def test_memoized_key_matches_unmemoized_key(self) -> None:
        """Across the flat argument matrix, the memoized key equals the
        unmemoized one on the miss and on every hit."""
        matrix = self._flat_matrix()
        for key in (None, lambda x, y, n: x.size(0) > 32):
            kernel = _make_extras_kernel(key)
            for args in matrix:
                _publish(kernel, args, list(self._extractors().values()))
            for _ in range(3):
                keys = []
                for args in matrix:
                    fast_key = kernel._fast_dispatch_key(args)
                    self.assertEqual(fast_key, _unmemoized_key(kernel, args))
                    keys.append(fast_key)
                # A Parameter keys like a plain tensor; every other row
                # differs from (x, y, 2) in one key component.
                self.assertEqual(keys[5], keys[0])
                self.assertEqual(len(set(keys)), len(keys) - 1)
            self.assertEqual(
                len(kernel._fast_dispatch_schemas),  # type: ignore[attr-defined]
                len({kernel._fast_dispatch_key(args)[:-1] for args in matrix}),
            )

    def test_memoized_key_matches_unmemoized_key_for_containers(self) -> None:
        total, matrix = self._container_kernel()
        for _ in range(2):
            keys = [total._fast_dispatch_key(args) for args in matrix]
            self.assertEqual(keys, [_unmemoized_key(total, args) for args in matrix])
            # A Parameter in a list keys like a plain tensor there.
            self.assertEqual(keys[5], keys[3])
            self.assertEqual(len(set(keys)), len(keys) - 1)
        self.assertEqual(len(total._fast_dispatch_schemas), 3)  # type: ignore[attr-defined]

    def test_hit_runs_only_per_call_extractors(self) -> None:
        kernel = _make_extras_kernel()
        extractors = self._extractors()
        args = (torch.empty(64), torch.empty(8, 8), 2)
        _publish(kernel, args, list(extractors.values()))
        miss_key = kernel._fast_dispatch_key(args)
        size = extractors["size"].extractor  # type: ignore[attr-defined]
        value = extractors["value"]
        x_aligned = extractors["x_aligned"].extract_tensor  # type: ignore[attr-defined]
        self.assertEqual((size.calls, value.calls, x_aligned.calls), (1, 1, 1))
        with (
            patch.object(
                kernel,
                "_base_specialization_key",
                side_effect=AssertionError("memoized hit rebuilt the base key"),
            ),
            patch.object(
                kernel_module,
                "_input_tensor_aliases",
                side_effect=AssertionError("flat arguments re-walked for aliases"),
            ),
            patch.object(
                kernel_module,
                "_tensor_aliases",
                wraps=kernel_module._tensor_aliases,
            ) as tensor_aliases,
        ):
            for _ in range(3):
                self.assertEqual(kernel._fast_dispatch_key(args), miss_key)
        self.assertEqual(tensor_aliases.call_count, 3)
        self.assertEqual((size.calls, value.calls, x_aligned.calls), (1, 4, 4))

    def test_key_fn_runs_once_per_key_on_miss_and_hit(self) -> None:
        calls = 0

        def key(x: torch.Tensor, y: torch.Tensor, n: int) -> bool:
            nonlocal calls
            calls += 1
            return x.size(0) > 32

        kernel = _make_extras_kernel(key)
        args = (torch.empty(64), torch.empty(8, 8), 2)
        _publish(kernel, args, list(self._extractors().values()))
        for _ in range(3):
            calls = 0
            fast_key = kernel._fast_dispatch_key(args)
            self.assertEqual(calls, 1)
            assert fast_key is not None
            self.assertIs(fast_key[len(args) + 1], True)

        def raising_key(x: torch.Tensor, y: torch.Tensor, n: int) -> bool:
            nonlocal calls
            calls += 1
            raise RuntimeError("key failed")

        schemas = dict(kernel._fast_dispatch_schemas)  # type: ignore[attr-defined]
        calls = 0
        with (
            patch.object(kernel, "_key_fn", raising_key),
            self.assertRaisesRegex(RuntimeError, "key failed"),
        ):
            kernel._fast_dispatch_key(args)
        self.assertEqual(calls, 1)
        self.assertEqual(kernel._fast_dispatch_schemas, schemas)  # type: ignore[attr-defined]

    def test_unpublished_schema_is_not_memoized(self) -> None:
        kernel = _make_extras_kernel()
        args = (torch.empty(64), torch.empty(8, 8), 2)
        kernel._has_specialization_extras = True  # type: ignore[attr-defined]
        prefix = kernel._fast_dispatch_key(args)
        assert prefix is not None
        self.assertFalse(kernel._fast_dispatch_schemas)  # type: ignore[attr-defined]
        # First publication fills the slot without a generation bump.
        _publish(kernel, args, [operator.itemgetter(2)])
        self.assertEqual(kernel._fast_dispatch_key(args), (*prefix, (2,)))
        self.assertEqual(len(kernel._fast_dispatch_schemas), 1)  # type: ignore[attr-defined]

    def test_stale_generation_rebuilds_schema(self) -> None:
        kernel = _make_extras_kernel()
        args = (torch.empty(64), torch.empty(8, 8), 2)
        signature = _publish(kernel, args, [operator.itemgetter(2)])
        prefix = kernel._fast_dispatch_key(args)[:-1]  # type: ignore[index]
        (schema,) = kernel._fast_dispatch_schemas.values()  # type: ignore[attr-defined]
        # A schema extension: replace the published list, bump the generation.
        kernel._specialize_extra[signature] = [  # type: ignore[attr-defined]
            operator.itemgetter(2),
            PreparedMetadataSpecializationExtractor(
                lambda values: values[0].size(0)  # type: ignore[union-attr]
            ),
        ]
        kernel._specialization_generation += 1  # type: ignore[attr-defined]
        self.assertEqual(kernel._fast_dispatch_key(args), (*prefix, (2, 64)))
        rebuilt = kernel._fast_dispatch_schemas[prefix]  # type: ignore[attr-defined]
        self.assertIsNot(rebuilt, schema)
        self.assertEqual(
            rebuilt.generation,
            kernel._specialization_generation,  # type: ignore[attr-defined]
        )

    def test_memo_keeps_the_prefixes_stored_last(self) -> None:
        """Past ``_DISPATCH_CACHE_SIZE`` prefixes, each one stored drops the
        one stored longest ago, so the memo stays full with the latest; a
        prefix stored again (its schema resolved again after a settings
        change) moves to the end."""
        kernel = _make_extras_kernel()
        matrix = [(torch.empty(64 + i), torch.empty(8, 8), 2) for i in range(7)]
        for args in matrix:
            _publish(kernel, args, [operator.itemgetter(2)])
        with patch.object(kernel_module, "_DISPATCH_CACHE_SIZE", 4):
            prefixes = []
            for args in matrix:
                prefixes.append(kernel._fast_dispatch_key(args)[:-1])  # type: ignore[index]
                self.assertEqual(
                    list(kernel._fast_dispatch_schemas),  # type: ignore[attr-defined]
                    prefixes[-4:],
                )
            kernel.settings.static_shapes = True
            _publish(kernel, matrix[4], [operator.itemgetter(2)])
            self.assertEqual(kernel._fast_dispatch_key(matrix[4])[:-1], prefixes[4])  # type: ignore[index]
            self.assertEqual(
                list(kernel._fast_dispatch_schemas),  # type: ignore[attr-defined]
                [prefixes[3], prefixes[5], prefixes[6], prefixes[4]],
            )

    def test_memo_eviction_survives_a_clear_between_its_steps(self) -> None:
        """The memo is trimmed without a lock, so another thread can empty
        it in place (``Kernel._retain_opaque_binding``) between the check
        of its length and the read of its oldest prefix: the store that
        trims it then stops, and the call gets its key as it would have."""

        class _ClearedWhenIterated(dict[object, object]):
            def __iter__(self) -> Iterator[object]:
                self.clear()
                return super().__iter__()

        kernel = _make_extras_kernel()
        matrix = [(torch.empty(64 + i), torch.empty(8, 8), 2) for i in range(5)]
        for args in matrix:
            _publish(kernel, args, [operator.itemgetter(2)])
        with patch.object(kernel_module, "_DISPATCH_CACHE_SIZE", 4):
            for args in matrix[:4]:
                kernel._fast_dispatch_key(args)  # type: ignore[attr-defined]
            schemas = _ClearedWhenIterated(kernel._fast_dispatch_schemas)  # type: ignore[attr-defined]
            kernel._fast_dispatch_schemas = schemas  # type: ignore[attr-defined]
            self.assertEqual(
                kernel._fast_dispatch_key(matrix[4]),  # type: ignore[attr-defined]
                _unmemoized_key_and_guards(kernel, matrix[4])[0],
            )
            self.assertEqual(dict(schemas), {})

    def test_memo_eviction_that_does_not_end_empties_the_memo(self) -> None:
        """Deleting the oldest prefix hashes it again, which can fail to end
        at the depth of a later call (``RecursionError``, here from the memo
        itself): the memo is emptied, which hashes nothing, so that it stays
        bounded, and the call gets its key as it would have."""

        class _RecursesWhenDeleted(dict[object, object]):
            def __delitem__(self, key: object) -> None:
                raise RecursionError("maximum recursion depth exceeded")

        kernel = _make_extras_kernel()
        matrix = [(torch.empty(64 + i), torch.empty(8, 8), 2) for i in range(5)]
        for args in matrix:
            _publish(kernel, args, [operator.itemgetter(2)])
        with patch.object(kernel_module, "_DISPATCH_CACHE_SIZE", 4):
            for args in matrix[:4]:
                kernel._fast_dispatch_key(args)  # type: ignore[attr-defined]
            schemas = _RecursesWhenDeleted(kernel._fast_dispatch_schemas)  # type: ignore[attr-defined]
            kernel._fast_dispatch_schemas = schemas  # type: ignore[attr-defined]
            self.assertEqual(
                kernel._fast_dispatch_key(matrix[4]),  # type: ignore[attr-defined]
                _unmemoized_key_and_guards(kernel, matrix[4])[0],
            )
            self.assertEqual(dict(schemas), {})

    def test_settings_change_rebuilds_schema(self) -> None:
        kernel = _make_extras_kernel()
        args = (torch.empty(64), torch.empty(8, 8), 2)
        _publish(kernel, args, [operator.itemgetter(2)])
        self.assertEqual(kernel._fast_dispatch_key(args)[-1], (2,))  # type: ignore[index]
        # The static-shape signature has no published schema yet.
        kernel.settings.static_shapes = True
        self.assertEqual(kernel._fast_dispatch_key(args), _unmemoized_key(kernel, args))
        self.assertNotEqual(kernel._fast_dispatch_key(args)[-1], (2,))  # type: ignore[index]

    def test_indexless_device_argument_is_not_memoized(self) -> None:
        fill = self._indexless_device_kernel()
        x = torch.empty(64)
        indexless = (torch.device("cuda"), x)
        # The argument loop decides: such a call costs no memo lookup or
        # schema build on every launch.  (It resolves its device, which the
        # key holds:
        # ``test_device_of_the_call_is_keyed_where_the_arguments_leave_it_open``.)
        with patch.object(
            fill,
            "_memoized_fast_dispatch_key",
            side_effect=AssertionError("index-less device entered the memo"),
        ):
            for _ in range(2):
                self.assertEqual(
                    fill._fast_dispatch_key(indexless),
                    _unmemoized_key(fill, indexless),
                )
        self.assertFalse(fill._fast_dispatch_schemas)  # type: ignore[attr-defined]
        # An indexed device resolves the same way on every call.
        indexed = (torch.device("cuda", 0), x)
        self.assertEqual(
            fill._fast_dispatch_key(indexed), _unmemoized_key(fill, indexed)
        )
        self.assertEqual(len(fill._fast_dispatch_schemas), 1)  # type: ignore[attr-defined]

    def test_indexless_device_behind_a_tensor_is_not_memoized(self) -> None:
        """``_find_device`` finds the tensor first, but the argument loop stays
        conservative rather than tracking which device comes first."""

        @helion.kernel(static_shapes=False)
        def fill(x: torch.Tensor, device: torch.device) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile]
            return out

        args = (torch.empty(64), torch.device("cuda"))
        _publish(fill, args, [operator.itemgetter(1)])
        with patch.object(
            fill,
            "_memoized_fast_dispatch_key",
            side_effect=AssertionError("index-less device entered the memo"),
        ):
            self.assertEqual(fill._fast_dispatch_key(args), _unmemoized_key(fill, args))

    def test_indexless_device_in_container_is_not_memoized(self) -> None:
        @helion.kernel(static_shapes=False)
        def fill(items: list[object]) -> torch.Tensor:
            out = torch.empty_like(items[1])
            for tile in hl.tile(out.size(0)):
                out[tile] = items[1][tile]
            return out

        x = torch.empty(64)
        indexless = ([torch.device("cuda"), x],)
        indexed = ([torch.device("cuda", 0), x],)
        for args in (indexless, indexed):
            _publish(fill, args, [lambda values: values[0][0]])  # type: ignore[index]
        for _ in range(2):
            self.assertEqual(
                fill._fast_dispatch_key(indexless), _unmemoized_key(fill, indexless)
            )
        self.assertFalse(fill._fast_dispatch_schemas)  # type: ignore[attr-defined]
        # (With the CPU tensor that is two devices: not memoized either.)
        self.assertEqual(
            fill._fast_dispatch_key(indexed), _unmemoized_key(fill, indexed)
        )
        self.assertFalse(fill._fast_dispatch_schemas)  # type: ignore[attr-defined]
        cpu = ([torch.device("cpu"), x],)
        _publish(fill, cpu, [lambda values: values[0][0]])  # type: ignore[index]
        self.assertEqual(fill._fast_dispatch_key(cpu), _unmemoized_key(fill, cpu))
        self.assertEqual(len(fill._fast_dispatch_schemas), 1)  # type: ignore[attr-defined]

    def test_device_of_the_call_is_keyed_where_the_arguments_leave_it_open(
        self,
    ) -> None:
        """The device of a call is the first that the lookup finds, and the
        full key reads its capability and its SM count.  The values of the
        arguments leave it open in two cases: an accelerator device without
        an index ahead of every tensor is resolved against the current
        device, and the insertion order of a dict decides which of several
        devices the lookup finds.  The fast key and the prepared guard hold
        the device then, and ask nothing of a call whose arguments fix it."""

        @helion.kernel(static_shapes=False)
        def fill(device: object, x: object) -> torch.Tensor:
            out = torch.empty(64)
            for tile in hl.tile(out.size(0)):
                out[tile] = 1.0
            return out

        x = torch.empty(64)
        meta = torch.empty(64, device=torch.device("meta"))
        cuda = torch.device("cuda")
        cuda0, cuda1 = torch.device("cuda", 0), torch.device("cuda", 1)
        current = [0]

        def keys_and_guards(
            args: tuple[object, ...],
        ) -> tuple[list[tuple[Hashable, ...] | None], list[bool]]:
            current[0] = 0
            guard = _make_prepared_arg_guard(fill, args)
            keys, guards = [], []
            for index in (0, 1, 0):
                current[0] = index
                keys.append(fill._fast_dispatch_key(args))
                self.assertEqual(keys[-1], _unmemoized_key(fill, args))
                guards.append(guard(args))
            return keys, guards

        with (
            patch(
                "helion._argument_device._current_device_index",
                lambda device_type: current[0],
            ),
            # The devices are names here, on a machine with one GPU or none:
            # the key reads no capability and no hardware record of an index
            # the machine may lack (the second for a backend whose heuristics
            # name their targets).
            patch(
                "helion._compat._target_device_capability",
                side_effect=_CudaUnavailable,
            ),
            patch("helion._hardware.get_hardware_info", side_effect=RuntimeError),
        ):
            # The device follows the current one.
            for args in ((cuda, x), ([cuda, 3], x), ({"on": cuda}, x)):
                with self.subTest(args=args):
                    keys, guards = keys_and_guards(args)
                    self.assertEqual(keys[0], keys[2])
                    self.assertNotEqual(keys[0], keys[1])
                    for key, index in zip(keys, (0, 1, 0), strict=True):
                        assert key is not None
                        self.assertIn(
                            ("argument_device", torch.device("cuda", index)), key
                        )
                    self.assertEqual(guards, [True, False, True])
            # It does not: a tensor or a device with an index comes first.
            for args in (
                (x, cuda),
                (cuda1, x),
                ([x, cuda], x),
                (torch.device("cpu"), x),
            ):
                with self.subTest(args=args):
                    keys, guards = keys_and_guards(args)
                    self.assertEqual(len(set(keys)), 1)
                    self.assertEqual(guards, [True, True, True])
            # A dict's insertion order decides which of its devices the
            # lookup finds, and no other check of the guard pins it: the
            # guard and the key of one order are not those of the other,
            # unless both orders come to one device (the second device of
            # the first pair is the one that is current then).
            for first, second, same_device in (
                (
                    {"fixed": cuda1, "current": cuda},
                    {"current": cuda, "fixed": cuda1},
                    (False, True),
                ),
                (
                    {"a": cuda0, "b": cuda1, "c": cuda},
                    {"b": cuda1, "a": cuda0, "c": cuda},
                    (False, False),
                ),
                ({"a": x, "b": meta}, {"b": meta, "a": x}, (False, False)),
                (
                    {"a": [x], "b": {"c": meta}},
                    {"b": {"c": meta}, "a": [x]},
                    (False, False),
                ),
            ):
                with self.subTest(first=first):
                    for index in (0, 1):
                        current[0] = index
                        guards = [
                            _make_prepared_arg_guard(fill, (order, x))
                            for order in (first, second)
                        ]
                        keys = [
                            fill._fast_dispatch_key((order, x))
                            for order in (first, second)
                        ]
                        self.assertTrue(guards[0]((first, x)))
                        self.assertTrue(guards[1]((second, x)))
                        self.assertIs(guards[0]((second, x)), same_device[index])
                        self.assertIs(guards[1]((first, x)), same_device[index])
                        self.assertIs(keys[0] == keys[1], same_device[index])
            # Only a call whose arguments leave its device open pays for the
            # lookup: not one with a leading tensor, a list, or a dict
            # whose values are on one device, whatever comes behind it.
            with (
                patch.object(
                    kernel_module,
                    "_resolved_argument_device",
                    side_effect=AssertionError("looked up a device that is fixed"),
                ),
                patch.object(
                    kernel_module,
                    "_argument_device",
                    side_effect=AssertionError("looked up a device that is fixed"),
                ),
            ):
                for args in (
                    ([x, x], x),
                    ({"a": [x], "b": torch.device("cpu")}, x),
                    ({"a": x, "b": x}, x),
                    ({"a": x, "b": x}, meta),
                    (x, cuda),
                    (x, [cuda]),
                    (x, {"a": x, "b": meta}),
                    (torch.device("cpu"), [x]),
                ):
                    with self.subTest(args=args):
                        self.assertIsNotNone(fill._fast_dispatch_key(args))
                for args in (
                    ([x, x], x),
                    ({"a": x, "b": x}, x),
                    ({"a": x, "b": x}, meta),
                    (x, x),
                ):
                    with self.subTest(args=args):
                        self.assertTrue(_make_prepared_arg_guard(fill, args)(args))

    def test_dict_devices_differ(self) -> None:
        differ = kernel_module._dict_devices_differ
        x = torch.empty(64)
        meta = torch.empty(64, device=torch.device("meta"))
        cuda, cuda0 = torch.device("cuda"), torch.device("cuda", 0)
        for mapping, expected in (
            ({"a": x, "b": x, "n": 3}, False),
            ({"a": x, "b": torch.device("cpu")}, False),
            ({"a": 1, "b": "s"}, False),
            ({"a": x, "b": meta}, True),
            ({"a": cuda0, "n": 3, "b": cuda}, True),
            # Through the containers that the lookup walks.
            ({"a": [x], "b": {"c": (x,)}}, False),
            ({"a": [x], "b": {"c": (meta,)}}, True),
            # ``_find_device`` skips what a ConstExpr wraps.
            ({"a": x, "b": ConstExpr(meta)}, False),
        ):
            with self.subTest(mapping=mapping):
                self.assertIs(differ(mapping), expected)

    def test_argument_device_is_fixed(self) -> None:
        is_fixed = kernel_module._argument_device_is_fixed
        x = torch.empty(64)
        meta = torch.empty(64, device=torch.device("meta"))
        cuda, cuda0 = torch.device("cuda"), torch.device("cuda", 0)
        for args, fixed in (
            ((x, [x, (torch.device("cpu"),)], {"a": x}), True),
            (([cuda0], {"a": (cuda0,)}), True),
            (([cuda],), False),
            ((x, [meta]), False),
            (({"a": x, "b": meta},), False),
            (([cuda0, cuda],), False),
            # ``_find_device`` skips what a ConstExpr wraps.
            ((x, [ConstExpr(meta)]), True),
        ):
            with self.subTest(args=args):
                self.assertIs(is_fixed(args), fixed)

    def test_dict_device_insertion_order_is_not_memoized(self) -> None:
        """The prefix sorts dict entries while ``_find_device`` follows their
        insertion order, so with tensors on two devices two dicts differ in
        their base signature, and in the prefix by the device of the call
        alone; neither may be memoized.  The same holds for the dict in a
        namedtuple's field, which the lookup walks."""

        @helion.kernel(static_shapes=False)
        def first(d: dict[str, torch.Tensor]) -> torch.Tensor:
            out = torch.empty_like(d["a"])
            for tile in hl.tile(out.size(0)):
                out[tile] = d["a"][tile]
            return out

        @helion.kernel(static_shapes=False)
        def first_of_pair(pair: _Pair) -> torch.Tensor:
            out = torch.empty_like(pair.first["a"])  # type: ignore[index]
            for tile in hl.tile(out.size(0)):
                out[tile] = pair.first["a"][tile]  # type: ignore[index]
            return out

        cpu, meta = torch.empty(64), torch.empty(64, device=torch.device("meta"))
        cpu_first = ({"a": cpu, "b": meta},)
        meta_first = ({"b": meta, "a": cpu},)
        self.assertNotEqual(
            first._base_specialization_key(cpu_first),
            first._base_specialization_key(meta_first),
        )
        pair_keys = [
            first_of_pair._fast_dispatch_key((_Pair(args[0], 1),))
            for args in (cpu_first, meta_first)
        ]
        self.assertEqual(
            [key[-1] for key in pair_keys],  # type: ignore[index]
            [("argument_device", cpu.device), ("argument_device", meta.device)],
        )
        self.assertEqual(pair_keys[0][:-1], pair_keys[1][:-1])  # type: ignore[index]
        _publish(first, cpu_first, [lambda values: "cpu first"])
        _publish(first, meta_first, [lambda values: "meta first"])
        for _ in range(2):
            keys = []
            for args in (cpu_first, meta_first):
                keys.append(first._fast_dispatch_key(args))
                self.assertEqual(keys[-1], _unmemoized_key(first, args))
            devices = [key[-2] for key in keys]  # type: ignore[index]
            self.assertEqual(
                devices,
                [("argument_device", cpu.device), ("argument_device", meta.device)],
            )
            self.assertEqual(keys[0][:-2], keys[1][:-2])  # type: ignore[index]
            self.assertNotEqual(keys[0][-1], keys[1][-1])  # type: ignore[index]
        self.assertFalse(first._fast_dispatch_schemas)  # type: ignore[attr-defined]
        # On one device, insertion order cannot change the signature.
        one_device = ({"b": torch.empty(64), "a": cpu},)
        for _ in range(2):
            self.assertEqual(
                first._fast_dispatch_key(one_device),
                _unmemoized_key(first, one_device),
            )
        self.assertEqual(len(first._fast_dispatch_schemas), 1)  # type: ignore[attr-defined]
        one_device_key = first_of_pair._fast_dispatch_key((_Pair(one_device[0], 1),))
        assert one_device_key is not None
        self.assertNotIn(("argument_device", cpu.device), one_device_key)

    def test_is_distributed_keys_distinct_memo_entries(self) -> None:
        kernel = _make_extras_kernel()
        args = (torch.empty(64), torch.empty(8, 8), 2)
        for is_distributed in (False, True):
            signature = kernel._base_specialization_key(
                args, is_distributed=is_distributed
            )
            kernel._specialize_extra[signature] = [  # type: ignore[attr-defined]
                PreparedMetadataSpecializationExtractor(
                    lambda values, is_distributed=is_distributed: is_distributed
                ),
                operator.itemgetter(2),
            ]
        kernel._has_specialization_extras = True  # type: ignore[attr-defined]
        for _ in range(2):
            keys = []
            for is_distributed in (False, True):
                keys.append(
                    kernel._fast_dispatch_key(args, is_distributed=is_distributed)
                )
                self.assertEqual(
                    keys[-1],
                    kernel._fast_dispatch_key(
                        args,
                        is_distributed=is_distributed,
                        signature=kernel._base_specialization_key(
                            args, is_distributed=is_distributed
                        ),
                    ),
                )
            self.assertEqual([key[-1] for key in keys], [(False, 2), (True, 2)])  # type: ignore[index]
        self.assertEqual(
            [prefix[len(args)] for prefix in kernel._fast_dispatch_schemas],  # type: ignore[attr-defined]
            [False, True],
        )

    def test_compiling_neither_reads_nor_writes_memo(self) -> None:
        """Dynamo would guard on the memo's contents and replay its writes."""
        kernel = _make_extras_kernel()
        args = (torch.empty(64), torch.empty(8, 8), 2)
        _publish(kernel, args, [operator.itemgetter(2)])
        with patch.object(torch.compiler, "is_compiling", return_value=True):
            compiling_key = kernel._fast_dispatch_key(args)
        self.assertFalse(kernel._fast_dispatch_schemas)  # type: ignore[attr-defined]
        self.assertEqual(compiling_key, _unmemoized_key(kernel, args))
        self.assertEqual(kernel._fast_dispatch_key(args), compiling_key)
        (schema,) = kernel._fast_dispatch_schemas.values()  # type: ignore[attr-defined]
        assert compiling_key is not None
        poisoned = (*compiling_key[:-1], ("poison",))
        schema.results = ("poison",)
        schema.full_key = poisoned
        self.assertEqual(kernel._fast_dispatch_key(args), poisoned)
        with patch.object(torch.compiler, "is_compiling", return_value=True):
            self.assertEqual(kernel._fast_dispatch_key(args), compiling_key)

    def test_constexpr_tensor_argument_is_not_memoized(self) -> None:
        @helion.kernel(static_shapes=False)
        def add(x: torch.Tensor, w: hl.constexpr) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile]
            return out

        x = torch.empty(64)
        first, second = torch.empty(4), torch.empty(4)
        size = _Counted(lambda values: values[1].size(0))  # type: ignore[union-attr]
        for w in (first, second):
            _publish(add, (x, w), [PreparedMetadataSpecializationExtractor(size)])
        for _ in range(2):
            for w in (first, second):
                self.assertEqual(
                    add._fast_dispatch_key((x, w)), _unmemoized_key(add, (x, w))
                )
        self.assertFalse(add._fast_dispatch_schemas)  # type: ignore[attr-defined]

    def _omitted_default_kernel(
        self,
        trailing_default: object,
        canonical: Sequence[Callable[[Sequence[object]], Hashable]] | None,
    ) -> helion.Kernel:
        """A kernel whose omitted-default signature aliases the canonical
        signature for ``(x, trailing_default)``, as ``Kernel._bind`` sets up."""

        @helion.kernel(static_shapes=False)
        def add(x: torch.Tensor, value: object = None) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile]
            return out

        x = torch.empty(64)
        canonical_signature = add._base_specialization_key((x, trailing_default))
        if canonical is not None:
            add._specialize_extra[canonical_signature] = list(canonical)  # type: ignore[attr-defined]
        alias_signature = add._base_specialization_key((x,))
        alias = _SpecializationAlias(
            add._specialize_extra,  # type: ignore[attr-defined]
            canonical_signature,
            (trailing_default,),
        )
        add._specialization_aliases[alias_signature] = alias  # type: ignore[attr-defined]
        add._specialize_extra[alias_signature] = [alias]  # type: ignore[attr-defined]
        add._has_specialization_extras = True  # type: ignore[attr-defined]
        return add

    def test_omitted_default_alias_looks_through_to_canonical_schema(self) -> None:
        size = _Counted(lambda values: values[0].size(0))  # type: ignore[union-attr]
        default = _Counted(operator.itemgetter(1))
        extract = _Counted(operator.itemgetter(0))
        add = self._omitted_default_kernel(
            1e-5,
            [
                PreparedMetadataSpecializationExtractor(size),
                _TensorDescriptorAlignmentExtractor(extract, False, LocalSource("x")),
                default,
            ],
        )
        storage = torch.empty(80)
        aligned, misaligned = torch.empty(64), storage[1:65]
        keys = set()
        for _ in range(3):
            for x in (aligned, misaligned):
                fast_key = add._fast_dispatch_key((x,))
                self.assertEqual(fast_key, _unmemoized_key(add, (x,)))
                keys.add(fast_key)
        self.assertEqual(len(keys), 2)
        # Six memoized keys and six reference keys: the canonical metadata
        # extractor ran for the reference keys and the one miss.
        self.assertEqual((size.calls, default.calls, extract.calls), (7, 12, 12))

    def test_omitted_mutable_default_alias_stays_per_call(self) -> None:
        size = _Counted(lambda values: values[0].size(0))  # type: ignore[union-attr]
        add = self._omitted_default_kernel(
            [1], [PreparedMetadataSpecializationExtractor(size)]
        )
        x = torch.empty(64)
        for _ in range(3):
            self.assertEqual(add._fast_dispatch_key((x,)), _unmemoized_key(add, (x,)))
        self.assertEqual(size.calls, 6)

    def test_alias_without_canonical_schema_fails_closed(self) -> None:
        add = self._omitted_default_kernel(1e-5, None)
        x = torch.empty(64)
        for _ in range(2):
            with self.assertRaises(KeyError):
                add._fast_dispatch_key((x,))
        self.assertFalse(add._fast_dispatch_schemas)  # type: ignore[attr-defined]
        with self.assertRaises(KeyError):
            _unmemoized_key(add, (x,))

    def test_prepared_guard_may_assume_a_specialization_the_call_checks(
        self,
    ) -> None:
        """A specialization's ``prepared_guard_given`` factory builds its
        guard, from the other specialization's expected result, where the
        call checks that one too and that one assumes none in turn; its
        standalone factory does elsewhere, where the given factory does not
        apply, and where the given guard rejects the arguments it was built
        from."""
        args = (torch.empty(4), torch.empty(4))
        sources = (LocalSource("x", is_input=True), LocalSource("y", is_input=True))
        built: list[object] = []

        def standalone(
            extractors: Sequence[Callable[[Sequence[object]], Hashable]],
            expected: Hashable,
        ) -> Callable[[Sequence[object]], bool]:
            built.append("standalone")
            return lambda _args: True

        def given(
            extractors: Sequence[Callable[[Sequence[object]], Hashable]],
            expected: Hashable,
            other_extractors: Sequence[Callable[[Sequence[object]], Hashable]],
            other_expected: Hashable,
        ) -> Callable[[Sequence[object]], bool]:
            built.append(("given", other_expected, len(other_extractors)))
            return lambda _args: other_expected == "m"

        def extractor(
            key: str, specialization: RuntimeInputSpecialization
        ) -> _RuntimeInputSpecializationExtractor:
            return _RuntimeInputSpecializationExtractor(
                (operator.itemgetter(0), operator.itemgetter(1)),
                specialization.classifier,
                frozenset(),
                key,
                specialization.prepared_guard_factory,
                specialization,
            )

        assumed = extractor(
            "assumed",
            RuntimeInputSpecialization(
                sources=sources,
                classifier_identity="assumed",
                classifier=lambda _values: "m",
                prepared_guard_factory=lambda _extractors, _expected: lambda _a: True,
            ),
        )
        assuming = extractor(
            "assuming",
            RuntimeInputSpecialization(
                sources=sources,
                classifier_identity="assuming",
                classifier=lambda _values: "r",
                prepared_guard_factory=standalone,
                prepared_guard_given=("assumed", given),
            ),
        )
        # One that assumes another in turn is not whole on its own, nor is a
        # factory that does not apply used.
        cyclic = extractor(
            "assumed",
            RuntimeInputSpecialization(
                sources=sources,
                classifier_identity="assumed",
                classifier=lambda _values: "m",
                prepared_guard_factory=lambda _extractors, _expected: lambda _a: True,
                prepared_guard_given=("assuming", given),
            ),
        )

        def inapplicable(
            *_args: object,
        ) -> Callable[[Sequence[object]], bool]:
            built.append("inapplicable")
            raise ValueError("does not apply")

        refusing = extractor(
            "assuming",
            RuntimeInputSpecialization(
                sources=sources,
                classifier_identity="assuming",
                classifier=lambda _values: "r",
                prepared_guard_factory=standalone,
                prepared_guard_given=("assumed", inapplicable),
            ),
        )
        for extras, expected_built in (
            (((assumed, "m"), (assuming, "r")), [("given", "m", 2)]),
            (((assuming, "r"),), ["standalone"]),
            # The given guard rejects its own arguments: the standalone one.
            (((assumed, "n"), (assuming, "r")), [("given", "n", 2), "standalone"]),
            (((cyclic, "m"), (assuming, "r")), ["standalone"]),
            (((assumed, "m"), (refusing, "r")), ["inapplicable", "standalone"]),
        ):
            built.clear()
            always_check, fact_guards = kernel_module._partition_prepared_extra_guards(
                args, extras
            )
            self.assertEqual(built, expected_built)
            self.assertEqual(always_check, ())
            self.assertEqual(len(fact_guards), len(extras))

    def test_prepared_guards_keep_facts_exact_metadata_does_not_imply(
        self,
    ) -> None:
        """The prepared argument guard pins sizes and strides, not storage
        offsets: a guard fact over a storage offset is checked every call."""
        params = ("x",)
        size = sympy.Symbol("x_size0", integer=True)
        size_fact = PreparedMetadataSpecializationExtractor(
            _GuardedInputFact(
                size,
                sympy.Integer(1),
                (
                    (
                        size,
                        TensorPropertySource(LocalSource("x"), TensorProperty.SIZE, 0),
                    ),
                ),
                False,
                True,
                params,
            )
        )
        offset_fact = _storage_offset_is_zero_fact("x", params)
        args = (torch.empty(64),)
        always_check, fact_guards = kernel_module._partition_prepared_extra_guards(
            args, ((size_fact, size_fact(args)), (offset_fact, offset_fact(args)))
        )
        self.assertEqual(always_check, ((offset_fact, True),))
        self.assertEqual(fact_guards, ())

    def test_prepared_guards_look_through_omitted_default_alias(self) -> None:
        x = torch.empty(64)
        size = PreparedMetadataSpecializationExtractor(
            _Counted(lambda values: values[0].size(0))  # type: ignore[union-attr]
        )
        default = operator.itemgetter(1)

        def partition(
            trailing_default: object,
            canonical: Sequence[Callable[[Sequence[object]], Hashable]] | None,
            expected: Hashable | None = None,
        ) -> tuple[_SpecializationAlias, tuple[object, ...]]:
            add = self._omitted_default_kernel(trailing_default, canonical)
            (alias,) = add._specialization_aliases.values()  # type: ignore[attr-defined]
            if expected is None:
                expected = alias((x,))
            always_check, fact_guards = kernel_module._partition_prepared_extra_guards(
                (x,), ((alias, expected),)
            )
            self.assertEqual(fact_guards, ())
            return alias, always_check

        # Exact metadata implies every canonical extractor.
        _alias, always_check = partition(1e-5, [size], (64,))
        self.assertEqual(always_check, ())
        # Only the default's value is re-read, on the normalized arguments;
        # the implied slot comes from the expected value, unevaluated.
        calls = size.extractor.calls  # type: ignore[attr-defined]
        _alias, always_check = partition(1e-5, [size, default], (64, 1e-5))
        ((dispatch, expected),) = always_check
        self.assertIsInstance(dispatch, kernel_module._SpecializationAliasDispatch)
        self.assertEqual(dispatch.per_call, ((1, default),))  # type: ignore[attr-defined]
        self.assertEqual(dispatch((x,)), expected)  # type: ignore[operator]
        self.assertEqual(size.extractor.calls, calls)  # type: ignore[attr-defined]
        # The whole alias stays for a mutable default, a missing canonical
        # schema, and (failing closed) an expected value that the re-read
        # slots do not reproduce or that does not have the canonical shape.
        for trailing_default, canonical, expected in (
            ([1], [size], None),
            (1e-5, None, (64,)),
            (1e-5, [size, default], (64, 2e-5)),
            (1e-5, [size, default], (64,)),
            (1e-5, [size], 64),
        ):
            alias, always_check = partition(trailing_default, canonical, expected)
            self.assertEqual(len(always_check), 1)
            self.assertIs(always_check[0][0], alias)  # type: ignore[index]

    def test_alias_per_call_split_follows_replaced_canonical_list(self) -> None:
        """The split of the canonical schema is cached per published list,
        which a schema extension replaces rather than mutates."""
        size = PreparedMetadataSpecializationExtractor(
            lambda values: values[0].size(0)  # type: ignore[union-attr]
        )
        default = operator.itemgetter(1)
        add = self._omitted_default_kernel(1e-5, [size])
        (alias,) = add._specialization_aliases.values()  # type: ignore[attr-defined]
        x = torch.empty(64)
        for _ in range(2):
            self.assertIsNone(kernel_module._prepared_alias_guard(alias, (64,), (x,)))
        add._specialize_extra[alias.canonical_signature] = [size, default]  # type: ignore[attr-defined]
        guard = kernel_module._prepared_alias_guard(alias, (64, 1e-5), (x,))
        self.assertIsInstance(guard, kernel_module._SpecializationAliasDispatch)
        self.assertEqual(guard.per_call, ((1, default),))  # type: ignore[union-attr]
        self.assertEqual(
            kernel_module._evaluate_specialization_alias(alias, (x,))[0], (64, 1e-5)
        )

    def _assert_guards_match_unmemoized(
        self,
        kernel: helion.Kernel,
        matrix: Sequence[tuple[object, ...]],
        *,
        memoized: bool = True,
    ) -> None:
        """On each prefix's miss and on every later hit, the extra guards
        collected with the key equal the unmemoized ones."""
        hits = set()
        for _ in range(3):
            for args in matrix:
                key, guards = _unmemoized_key_and_guards(kernel, args)
                assert key is not None
                hits.add(key[:-1] in kernel._fast_dispatch_schemas)  # type: ignore[attr-defined]
                entry = kernel._fast_dispatch_key_and_guards(args)  # type: ignore[attr-defined]
                assert entry is not None
                self.assertEqual(entry.key, key)
                # One guard per published extractor, holding the key's result.
                self.assertEqual(tuple(result for _fn, result in guards), key[-1])
                self.assertEqual(entry.extra_guards, guards)
        self.assertEqual(hits, {False, True} if memoized else {False})

    def test_extra_guards_match_unmemoized_guards(self) -> None:
        """A BoundKernel's direct prepared call guards on the extras its first
        call collected, always a memo miss; misses and hits alike must collect
        exactly the guards of the unmemoized key."""
        matrix = self._flat_matrix()
        for key in (None, lambda x, y, n: x.size(0) > 32):
            with self.subTest(keyed=key is not None):
                kernel = _make_extras_kernel(key)
                for args in matrix:
                    _publish(kernel, args, list(self._extractors().values()))
                self._assert_guards_match_unmemoized(kernel, matrix)
        with self.subTest("containers"):
            self._assert_guards_match_unmemoized(*self._container_kernel())
        storage = torch.empty(80)
        aligned, misaligned = torch.empty(64), storage[1:65]
        with self.subTest("omitted immutable default"):
            add = self._omitted_default_kernel(
                1e-5,
                [
                    PreparedMetadataSpecializationExtractor(
                        lambda values: values[0].size(0)  # type: ignore[union-attr]
                    ),
                    _TensorDescriptorAlignmentExtractor(
                        operator.itemgetter(0), False, LocalSource("x")
                    ),
                    operator.itemgetter(1),
                ],
            )
            self._assert_guards_match_unmemoized(add, ((aligned,), (misaligned,)))
        with self.subTest("omitted mutable default"):
            add = self._omitted_default_kernel(
                [1],
                [
                    PreparedMetadataSpecializationExtractor(
                        lambda values: values[0].size(0)  # type: ignore[union-attr]
                    )
                ],
            )
            self._assert_guards_match_unmemoized(add, ((aligned,),))
        with self.subTest("index-less device"):
            self._assert_guards_match_unmemoized(
                self._indexless_device_kernel(),
                ((torch.device("cuda"), aligned),),
                memoized=False,
            )


@helion.kernel(autotune_effort="none")
def _register_dispatch_fragment(x, fragment):
    factor = hl.register_tunable("factor", fragment)
    out = torch.empty_like(x)
    for tile in hl.tile(x.numel()):
        out[tile] = x[tile] * factor
    return out


@helion.kernel(autotune_effort="none")
def _register_annotated_dispatch_fragment(x, fragment: hl.constexpr):
    factor = hl.register_tunable("factor", fragment)
    out = torch.empty_like(x)
    for tile in hl.tile(x.numel()):
        out[tile] = x[tile] * factor
    return out


def _dispatch_fragment(kind):
    if kind == "threads":
        return NumThreadsFragment(128)
    if kind == "enum":
        return EnumFragment((2, 8))
    return IntegerFragment(2, 8, 2)


def _mutate_dispatch_fragment(fragment):
    if isinstance(fragment, EnumFragment):
        fragment.choices = (4, 16)
    else:
        fragment.high *= 2


@pytest.mark.parametrize("kind", ["threads", "enum", "integer"])
@pytest.mark.parametrize("annotation", [False, True])
def test_fragment_fast_key_refines_mutated_constexpr_domain(kind, annotation):
    kernel = (
        _register_annotated_dispatch_fragment
        if annotation
        else _register_dispatch_fragment
    )
    tensor = torch.empty(37)
    fragment = _dispatch_fragment(kind)

    def args(value):
        return tensor, value if annotation else hl.constexpr(value)

    with cpu_render_target():
        before = kernel._fast_dispatch_key(args(fragment))
        assert before is not None
        assert before == kernel._fast_dispatch_key(args(_dispatch_fragment(kind)))
        full_before = kernel._base_specialization_key(args(fragment))
        _mutate_dispatch_fragment(fragment)
        assert full_before != kernel._base_specialization_key(args(fragment))
        assert before != kernel._fast_dispatch_key(args(fragment))


@pytest.mark.parametrize("kind", ["threads", "enum"])
def test_nested_fragment_fast_key_and_prepared_guard_snapshot_domain(kind):
    fragment = _dispatch_fragment(kind)
    args = (torch.empty(37), [hl.constexpr(fragment)])
    before = _dynamic_add_scalar_list._fast_dispatch_key(args)
    assert before is not None
    guard = _make_prepared_arg_guard(_dynamic_add_scalar_list, args)
    assert guard(args)
    _mutate_dispatch_fragment(fragment)
    assert before != _dynamic_add_scalar_list._fast_dispatch_key(args)
    assert not guard(args)


@pytest.mark.parametrize("keyed", [False, True])
@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_fragment_mutation_routes_actual_cached_dispatch_to_new_bound(keyed):
    # Real bind/type propagation/cache publication, replacing only native
    # execution with a return of the selected BoundKernel identity.
    kernel = helion.kernel(
        _register_dispatch_fragment.fn,
        autotune_effort="none",
        key=(lambda *args: 0) if keyed else None,
    )
    fragment = NumThreadsFragment(128)
    args = (torch.empty(37), hl.constexpr(fragment))

    def observe_bound(bound, *unused_args):
        bound._run = lambda *run_args: bound
        return bound._run(*unused_args)

    with (
        cpu_render_target(),
        patch.object(kernel_module.BoundKernel, "__call__", observe_bound),
    ):
        first = kernel(*args)
        assert kernel._dispatch_cache
        if not keyed:
            assert kernel._prepared_call is not None
        with patch.object(kernel, "bind", side_effect=AssertionError("cache miss")):
            assert kernel(*args) is first
        fragment.high = 256
        changed = kernel(*args)
        assert changed is not first
        assert changed is kernel.bind(args)
        assert first.config_spec.user_defined_tunables["factor"].high == 128
        assert changed.config_spec.user_defined_tunables["factor"].high == 256


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_nan_fragment_mutation_invalidates_prepared_cached_dispatch():
    kernel = helion.kernel(_register_dispatch_fragment.fn, autotune_effort="none")
    first_bits, changed_bits = "7ff8000000000001", "fff8000000000002"
    fragment = EnumFragment((struct.unpack("!d", bytes.fromhex(first_bits))[0],))
    args = (torch.empty(37), hl.constexpr(fragment))

    def observe_bound(bound, *unused_args):
        bound._run = lambda *run_args: bound
        return bound._run(*unused_args)

    with (
        cpu_render_target(),
        patch.object(kernel_module.BoundKernel, "__call__", observe_bound),
    ):
        first = kernel(*args)
        assert kernel._prepared_call is not None
        with patch.object(kernel, "bind", side_effect=AssertionError("cache miss")):
            assert kernel(*args) is first
        fragment.choices = (struct.unpack("!d", bytes.fromhex(changed_bits))[0],)
        changed = kernel(*args)
        assert changed is not first
        assert changed is kernel.bind(args)
        for bound, expected in ((first, first_bits), (changed, changed_bits)):
            value = bound.config_spec.user_defined_tunables["factor"].default()
            assert struct.pack("!d", value).hex() == expected
        with patch.object(kernel, "bind", side_effect=AssertionError("cache miss")):
            assert kernel(*args) is changed


@onlyBackends(["triton", "cute"])
def test_fragment_without_immutable_key_declines_optional_preparation():
    kernel = helion.kernel(_register_dispatch_fragment.fn, autotune_effort="none")
    fragment = NumThreadsFragment(128)
    args = (torch.empty(37), hl.constexpr(fragment))
    with cpu_render_target():
        bound = kernel.bind(args)
        # An explicit unsupported-key sentinel after a valid bind exercises
        # the optional preparation boundary, not new domain/API support.
        with patch.object(fragment, "high", object()):
            with pytest.raises(TypeError, match="immutable constexpr key"):
                _make_prepared_arg_guard(kernel, args)
            assert (
                kernel_module._PreparedCall.build(
                    kernel,
                    bound,
                    args,
                    dist_initialized=False,
                    extra_guards=(),
                    is_distributed=False,
                )
                is None
            )


@helion.kernel(autotune_effort="none")
def _register_container_dispatch_fragment(x, fragments):
    factor = hl.register_tunable("factor", fragments[0][0])
    out = torch.empty_like(x)
    for tile in hl.tile(x.numel()):
        out[tile] = x[tile] * factor
    return out


@helion.kernel(autotune_effort="none")
def _register_annotated_container_dispatch_fragment(x, fragments: hl.constexpr):
    factor = hl.register_tunable("factor", fragments[0][0])
    out = torch.empty_like(x)
    for tile in hl.tile(x.numel()):
        out[tile] = x[tile] * factor
    return out


@pytest.mark.parametrize("annotation", [False, True])
@pytest.mark.parametrize("keyed", [False, True])
@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_constexpr_container_mutation_rebinds_cached_dispatch(annotation, keyed):
    original = (
        _register_annotated_container_dispatch_fragment
        if annotation
        else _register_container_dispatch_fragment
    )
    kernel = helion.kernel(
        original.fn,
        autotune_effort="none",
        key=(lambda *args: 0) if keyed else None,
    )
    fragment = NumThreadsFragment(128)
    container = ((fragment,),)
    args = (torch.empty(37), container if annotation else hl.constexpr(container))

    def observe_bound(bound, *unused_args):
        bound._run = lambda *run_args: bound
        return bound._run(*unused_args)

    with (
        cpu_render_target(),
        patch.object(kernel_module.BoundKernel, "__call__", observe_bound),
    ):
        first = kernel(*args)
        assert kernel(*args) is first
        before = kernel._base_specialization_key(args)
        fast_before = kernel._fast_dispatch_key(args)
        assert fast_before is not None
        guard = _make_prepared_arg_guard(kernel, args)
        assert guard(args)
        fragment.high = 256
        changed = kernel(*args)
        assert changed is not first
        assert changed is kernel.bind(args)
        assert before != kernel._base_specialization_key(args)
        assert fast_before != kernel._fast_dispatch_key(args)
        assert not guard(args)
        assert first.config_spec.user_defined_tunables["factor"].high == 128
        assert changed.config_spec.user_defined_tunables["factor"].high == 256


@helion.kernel(static_shapes=False, autotune_effort="none")
def _apply_function(x: torch.Tensor, fn) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = fn(x[tile])
    return out


@onlyBackends(["triton", "cute"])
def test_holder_default_key_reaches_the_autotune_cache(tmp_path, monkeypatch):
    """The autotune cache names a kernel's file by a hash of its key's repr
    (``stable_hash``), on every call that tunes. The node of a default that
    holds a function prints no holder through the holder's own repr, and a
    value keyed by its equality prints its type's name and its id where its
    own repr raises: a list subclass and an object whose repr raises, a
    dataclass in a deque with a field that was never assigned (its repr
    raises ``AttributeError``), and holders that share their items 60 levels
    deep (whose repr does not end) reach the cache and miss it.  An identity
    key prints a holder's type, and any other object as it prints."""
    monkeypatch.setenv("HELION_CACHE_DIR", str(tmp_path))
    x = torch.empty(37)
    helper, _ = _adding(2)
    shared: list[object] = [helper]
    for _ in range(60):
        shared = [shared, shared]
    defaults = {
        "an unset field in a deque": collections.deque([_UnsetField(helper)]),
        "a list whose repr raises": _RaisingList([helper, 2]),
        "an object whose repr raises": _RaisingRepr(),
        "an object whose repr raises, in a tuple": (helper, _RaisingRepr()),
        "holders shared 60 levels deep": shared,
    }
    for name, default in defaults.items():
        fn = _with_default(default)
        kernel = helion.kernel(_apply_function.fn, autotune_effort="none")
        with cpu_render_target():
            bound = kernel.bind((x, fn))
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
                cache = LocalAutotuneCache(BaseSearch(bound, (x, fn)))
            assert cache.get() is None, name
            assert cache.key.stable_hash() == cache.key.stable_hash(), name
    equality = _EqualityKey(_RaisingRepr())
    assert repr(equality) == repr(equality)
    assert f"_RaisingRepr at {id(equality.value):#x}" in repr(equality)
    assert repr(_EqualityKey((1, "a"))) == "(<class 'tuple'>, (1, 'a'))"
    held = [_UnsetField(helper)]
    assert repr(_IdentityKey(held)) == "_IdentityKey(list)"
    assert repr(_IdentityKey(held[0])) == "_IdentityKey(_UnsetField)"
    tensor = torch.zeros(2)
    assert repr(_IdentityKey(tensor)) == f"_IdentityKey({tensor!r})"
    raising = _RaisingRepr()
    assert repr(_IdentityKey(raising)) == (
        f"_IdentityKey(_RaisingRepr at {id(raising):#x})"
    )


class _Level(enum.IntEnum):
    LOW = 1


def _first_default_key(key: tuple[Hashable, ...]) -> Hashable:
    """In a specialization key, the key of the first default of the
    argument that is a function: a function's key is its code object, its
    cells, its defaults and its keyword defaults."""
    function = next(
        part
        for part in key
        if isinstance(part, tuple) and part and isinstance(part[0], types.CodeType)
    )
    return function[2][0]


def test_default_key_outlives_the_process_as_it_did() -> None:
    """Two caches look into a specialization key and outlive the process:
    the AOT cache hashes it through ``_serialize_value``
    (``ShapeKey.stable_hash``), and a warm start matches the text of
    ``str(key)`` that another process stored.  The AOT cache writes what it
    wrote: a default that keys by its equality as the pair of its type and
    its value, which its key was, and of a holder that pair alone, without
    the nodes beside it (a holder nested deeper than the read enters has
    its identity among them); the hash comes back from a round trip through
    ``to_dict``.  It refuses what it refused, with the same words: a
    default keyed by its identity, a holder among them.  An identity-keyed
    default prints as it did, a holder with no address in the text."""
    x = torch.empty(8)

    def key_of(default: object) -> tuple[Hashable, ...]:
        return _dynamic_add_scalar.specialization_key((x, _with_default(default)))

    def default_key(default: object) -> Hashable:
        return _first_default_key(key_of(default))

    shared = (b"x",)
    # Below ``_HELD_DEPTH`` a holder has its identity in the node.
    deep: tuple[object, ...] = shared
    for _ in range(_HELD_DEPTH + 5):
        deep = (deep,)
    defaults = {
        "bytes": b"x",
        "a complex number": 1j,
        "an IntEnum member": _Level.LOW,
        "a frozenset of strings": frozenset({"a", "b", "c"}),
        "a namedtuple": _Point(1, 2),
        "a torch.Size": torch.Size([2, 3]),
        "a tuple that holds a tuple twice": (shared, shared),
        "a frozenset whose items share a tuple": frozenset(
            {("a", shared), ("b", shared)}
        ),
        "tuples nested deeper than the read enters": deep,
    }
    for name, default in defaults.items():
        shape = ShapeKey("k", key_of(default), "hw")
        first = shape.stable_hash()
        assert ShapeKey.from_dict(shape.to_dict()).stable_hash() == first, name
        # The bytes that were written before this key had nodes.
        pair = (type(default), default)
        assert _serialize_value(default_key(default)) == _serialize_value(pair), name
    for name in ("a namedtuple", "a tuple that holds a tuple twice"):
        node = cast("tuple[Hashable, ...]", default_key(defaults[name]))
        assert isinstance(node, _DefaultNode), name
        assert type(node[0]) is _EqualityKey, name
    for value in (b"x", 1j, _Level.LOW, range(3)):
        pair = (type(value), value)
        if isinstance(value, range):
            with pytest.raises(TypeError, match="Cannot serialize"):
                _serialize_value(pair)
            with pytest.raises(TypeError, match="Cannot serialize"):
                _serialize_value(_EqualityKey(value))
        else:
            assert _serialize_value(_EqualityKey(value)) == _serialize_value(pair)
    # Keyed by identity: refused as before, a holder with its nodes too.
    helper, _ = _adding(2)
    for default in (torch.zeros(2), [helper, 2], {"a": helper}, (helper, [1])):
        with pytest.raises(TypeError, match="^Cannot serialize type: _IdentityKey$"):
            ShapeKey("k", key_of(default), "hw").stable_hash()
    # A hashable holder of a function: refused at the function, as before.
    with pytest.raises(TypeError, match="^Cannot serialize type: function$"):
        ShapeKey("k", key_of((helper, 2)), "hw").stable_hash()
    # The text that a warm start matches: the default as it prints, where
    # it is no holder; a holder's type and its items.
    tensor = torch.zeros(2)
    assert f"_IdentityKey({tensor!r})" in str(key_of(tensor))
    text = _normalize_spec_key_str(str(key_of([_Holder(1.5), "a"])))
    assert "_IdentityKey(list)" in text
    assert "_IdentityKey(_Holder)" in text
    assert "0x" not in text


@dataclasses.dataclass(frozen=True)
class _Unprinted:
    held: object = dataclasses.field(repr=False)
    more: object = dataclasses.field(default=None, repr=False)


@dataclasses.dataclass(frozen=True, eq=False)
class _Ring:
    items: list[object]


def _plus_one(t: torch.Tensor) -> torch.Tensor:
    return t + 1


def _plus_two(t: torch.Tensor) -> torch.Tensor:
    return t + 2


def test_a_sets_order_does_not_reach_what_outlives_the_process() -> None:
    """A set gives its items in an order that is one process's (strings
    hash anew in each), and the read of a default follows it: the nodes of
    the items stand in that order, and a holder that two items share has
    its node at the item read first. Neither reaches the AOT hash, which
    is of the default's own key alone, nor the text that names the autotune
    cache's file and that a warm start matches: a set's items print sorted
    and a shared holder prints the same at each of its places. Each
    default is read here in the two orders of its sets, in one process: the
    keys differ, the hash and the text do not. A hashable default's own
    key prints the default as before, so a set that the default's own repr
    shows stands there in the order the process gives, which this test
    does not turn; a field with ``repr=False`` and items that print alike
    show no order."""
    x = torch.empty(8)
    items_of = kernel_module._container_items

    def other_order(value: object) -> list[object]:
        items = items_of(value)
        return items[::-1] if isinstance(value, (set, frozenset)) else items

    def read(default: object, reverse: bool) -> tuple[Hashable, str, str]:
        fn = _with_default(default)
        with patch.object(
            kernel_module, "_container_items", other_order if reverse else items_of
        ):
            key = _dynamic_add_scalar.specialization_key((x, fn))
        try:
            hashed = ShapeKey("k", key, "hw").stable_hash()
        except TypeError as error:
            hashed = str(error)
        return key, hashed, _normalize_spec_key_str(str(key))

    def classes() -> tuple[type, type]:
        return type("Same", (), {}), type("Same", (), {})

    shared = (b"x",)
    member = ("a",)
    one, two = classes()
    tied = (one,)
    three, four = classes()
    twice = (three,)
    equal, again = tuple([b"y"]), tuple([b"y"])
    defaults = {
        "a holder that two items share": frozenset({("a", shared), ("b", shared)}),
        "the same in a list": [frozenset({("a", shared), ("b", shared)})],
        "an item that the default holds before the set": (
            member,
            frozenset({member, ("b",)}),
        ),
        "an item that the default holds behind the set": (
            frozenset({member, ("b",)}),
            member,
        ),
        "a holder met in the set and held behind it": [
            frozenset({("a", shared), ("b", (b"z",))}),
            shared,
        ],
        "two items that print alike, one held behind the set": (
            frozenset({tied, (two,)}),
            tied,
        ),
        "two items that print alike and share otherwise": [
            frozenset({(twice, twice), ((four,), (four,))})
        ],
        "two items, each with an equal tuple of its own twice": [
            frozenset({(equal, equal, "a"), (again, again, "b")})
        ],
        "a set in a set": frozenset({frozenset({"a", "z"}), frozenset({"b", "y"})}),
        "a set that the default's repr does not show": _Unprinted(
            frozenset({"a", "b", "c"})
        ),
        "a shared holder in a set that the repr does not show": _Unprinted(
            frozenset({("a", shared), ("b", shared)}), shared
        ),
    }
    for name, default in defaults.items():
        key, hashed, text = read(default, reverse=False)
        other_key, other_hashed, other_text = read(default, reverse=True)
        assert key != other_key, name
        assert hashed == other_hashed, name
        assert text == other_text, name
    # The text itself: the items sorted, the shared tuple by a digest of
    # its text at both places and once in full behind the nodes.
    key, hashed, text = read(defaults["a holder that two items share"], False)
    node = _first_default_key(cast("tuple[Hashable, ...]", key))
    held = "_SeenKey(<class 'tuple'> #306f8c61de0b)"
    assert repr(node).endswith(
        "_SetItemsKey(nodes=("
        f"(<class 'tuple'>, ((<class 'str'>, 'a'), {held})), "
        f"(<class 'tuple'>, ((<class 'str'>, 'b'), {held})))), "
        "(#306f8c61de0b=(<class 'tuple'>, ((<class 'bytes'>, b'x'),)),))"
    )
    pair = (frozenset, defaults["a holder that two items share"])
    assert _serialize_value(node) == _serialize_value(pair)
    # Left to the read's order, and so to the process where the default's
    # own repr does not show the set: two shared holders whose texts differ
    # by a code object alone (the second one met is numbered), holders that
    # hold each other through two items, and a holder that one item holds
    # where the read enters no more and another item holds above that.
    first, second = (_plus_one,), (_plus_two,)
    ring, other_ring = _Ring([None, "a"]), _Ring([None, "b"])
    ring.items[0], other_ring.items[0] = other_ring, ring
    deep: tuple[object, ...] = ((shared,), shared)
    for _ in range(_HELD_DEPTH - 4):
        deep = (deep,)
    left = {
        "two shared holders that differ by a function": [
            frozenset({(first, first, "a"), (second, second, "b")})
        ],
        "two items that hold each other": [frozenset({ring, other_ring})],
        "a holder past the depth of the read and above it": [
            frozenset({("a", deep), ("b", shared)})
        ],
    }
    for name, default in left.items():
        key, hashed, text = read(default, reverse=False)
        other_key, other_hashed, other_text = read(default, reverse=True)
        assert key != other_key, name
        assert hashed == other_hashed, name
        assert text != other_text, name


def test_text_of_a_default_that_shares_or_holds_itself() -> None:
    """The text of a default's key names the autotune cache's file, is what
    a warm start matches, and names a compiled module in the process
    (``_default_text``). A default that holds no set and nothing twice
    prints as the tuple that its node is. A holder that two places share
    prints a digest at both and its text once: two defaults that differ in
    which holder a place comes back to print apart where the holders'
    texts differ, also by a function alone, and holders that share their
    items 60 levels deep print 61 short texts. A holder that holds itself,
    two that hold each other and a function whose default comes back to
    the holder that has it print how far up the read was inside them."""
    x = torch.empty(8)

    def node_of(default: object) -> Hashable:
        return _first_default_key(
            _dynamic_add_scalar.specialization_key((x, _with_default(default)))
        )

    def text_of(default: object) -> str:
        return repr(node_of(default))

    helper, _ = _adding(2)
    other, _ = _adding(3)
    plain = node_of([helper, (b"x", 1.5), {"a": [other]}])
    assert type(plain) is _DefaultNode
    assert _DefaultNode.__repr__ is tuple.__repr__
    shared = (b"x",)
    assert type(node_of((shared, shared))) is _ReadOrderNode
    assert type(node_of([frozenset({"a"}), helper])) is _ReadOrderNode
    assert text_of((shared, shared)) == (
        "((<class 'tuple'>, ((b'x',), (b'x',))), "
        "(_SeenKey(<class 'tuple'> #306f8c61de0b), "
        "_SeenKey(<class 'tuple'> #306f8c61de0b)), "
        "(#306f8c61de0b=(<class 'tuple'>, ((<class 'bytes'>, b'x'),)),))"
    )
    for holder in (list, tuple, collections.deque):
        for a, b, apart in (
            ((b"a",), (b"b",), True),
            ((_plus_one,), (_plus_two,), True),
            (tuple([b"x"]), tuple([b"x"]), False),
        ):
            first = _normalize_spec_key_str(text_of(holder([a, b, a, b])))
            second = _normalize_spec_key_str(text_of(holder([a, b, b, a])))
            assert (first != second) is apart, (holder, a)
            assert text_of(holder([a, b, a])) != text_of(holder([a, b, b]))
    a, b = (_plus_one,), (_plus_two,)
    by_function = text_of([a, b, a, b])
    digest = by_function.split("#")[1].split(")")[0]
    assert f"#{digest}.1)" in by_function
    assert f"#{digest}.1=" in by_function
    levels: list[object] = [helper]
    for _ in range(60):
        levels = [levels, levels]
    assert text_of(levels).count("=(_IdentityKey(list), ") == 60
    assert len(text_of(levels)) < 10_000
    itself: list[object] = [helper]
    itself.append(itself)
    assert text_of(itself).endswith(", _SeenKey(1 up)))")
    one: list[object] = [helper]
    one.append([one])
    assert text_of(one).endswith(", (_IdentityKey(list), (_SeenKey(2 up),))))")

    def reaching(t: torch.Tensor, held: object = None) -> torch.Tensor:
        return t

    back: list[object] = [reaching]
    reaching.__defaults__ = (back,)
    assert text_of(back).endswith(", (), (_SeenKey(2 up),), ()),))")


def test_text_that_outlives_the_process_has_no_address_of_a_function() -> None:
    """What outlives the process (the autotune cache's file name and the
    text that its entry stores, a warm start) reads a key's text with each
    object that prints its address, but that another process has as well,
    printed by what the two share (``_persistent_key_text``): a code object
    by its contents, a function by its name and its code's contents, a
    built-in method of a type by its name. So the text of a function
    argument whose cells and defaults hold functions has no address, and
    copies of its functions at other addresses print alike. A value keyed
    by its identity keeps its address. A set prints two functions of one
    name in the order of their contents, not of their addresses."""
    x = torch.empty(8)
    lasting_text = kernel_module._persistent_key_text

    def lasting(fn: object) -> str:
        key = _dynamic_add_scalar.specialization_key((x, fn))
        return lasting_text(str(key), key)

    def copy(function: types.FunctionType) -> types.FunctionType:
        return types.FunctionType(
            function.__code__.replace(),
            function.__globals__,
            function.__name__,
            function.__defaults__,
            function.__closure__,
        )

    helper, _ = _adding(2)
    defaults: dict[str, Callable[[types.FunctionType], object]] = {
        "a function": lambda f: f,
        "a closure in a list": lambda f: [helper, f],
        "a tuple of functions": lambda f: (f, _plus_two),
        "a partial": lambda f: functools.partial(f, 2),
        "a built-in method of a type": lambda f: (torch.relu, f),
    }
    for name, default_of in defaults.items():
        fn = _with_default(default_of(_plus_one))
        text = lasting(fn)
        assert " at 0x" not in text, (name, text)
        assert lasting(copy(_with_default(default_of(copy(_plus_one))))) == text
        assert lasting(_with_default(default_of(_plus_two))) != text, name
    assert "<built-in method torch._VariableFunctionsClass.relu>" in lasting(
        _with_default(torch.relu)
    )
    # A built-in method of an object and an object that compares by its
    # identity: no other process has them.

    class Opaque:
        pass

    for default in ([].append, Opaque()):
        assert repr(default) in lasting(_with_default(default)), default
    # Two lambdas in a set, behind holders whose repr does not show them,
    # as copies at addresses in either order (made in either order until
    # each order is seen): one text.
    one, two = (lambda t: t + 1), (lambda t: t + 2)
    made: list[tuple[types.FunctionType, types.FunctionType]] = []
    orders: dict[bool, tuple[types.FunctionType, types.FunctionType]] = {}
    while len(orders) < 2 and len(made) < 100:
        if len(made) % 2:
            later, earlier = copy(two), copy(one)
            made.append((earlier, later))
        else:
            made.append((copy(one), copy(two)))
        first, second = made[-1]
        orders.setdefault(id(first.__code__) < id(second.__code__), made[-1])
    assert len(orders) == 2
    texts = {
        lasting(_with_default(frozenset({_Unprinted(first), _Unprinted(second)})))
        for first, second in orders.values()
    }
    assert len(texts) == 1, texts
    (text,) = texts
    first_code, second_code = sorted(
        kernel_module._code_text(f.__code__) for f in (one, two)
    )
    assert text.index(first_code) < text.index(second_code)


@pytest.mark.parametrize("kind", ["boolean", "threads", "boolean_threads_high"])
@onlyBackends(["triton", "cute"])
def test_constexpr_container_persistent_keys_are_structural(kind):
    def make_args():
        # NumThreadsFragment historically accepts True as its high value.
        # Fresh objects must still reuse both binding and persistent cache keys.
        fragment = (
            BooleanFragment()
            if kind == "boolean"
            else NumThreadsFragment(True if kind == "boolean_threads_high" else 128)
        )
        return tensor, hl.constexpr(((fragment,),))

    def persistent_key(bound, args):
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

    tensor = torch.empty(37)
    kernel = helion.kernel(
        _register_container_dispatch_fragment.fn, autotune_effort="none"
    )
    args = make_args()
    with cpu_render_target():
        first = kernel.bind(args)
        assert kernel.bind(make_args()) is first
        key = persistent_key(first, args)
        assert hex(id(args[1].value[0][0])) not in repr(key)
        fresh_kernel = helion.kernel(
            _register_container_dispatch_fragment.fn, autotune_effort="none"
        )
        fresh_args = make_args()
        fresh = fresh_kernel.bind(fresh_args)
        assert persistent_key(fresh, fresh_args).stable_hash() == key.stable_hash()
        if kind != "boolean":
            args[1].value[0][0].high = 256
            changed = kernel.bind(args)
            assert changed is not first
            assert persistent_key(changed, args).stable_hash() != key.stable_hash()


def test_constexpr_boolean_container_keys_are_typed():
    key = kernel_module._constexpr_key
    for wrap in (lambda value: ((value,),), lambda value: (frozenset((value,)),)):
        assert key(wrap(True)) != key(wrap(1))
        assert key(wrap(False)) != key(wrap(0))
        assert key(wrap(True)) == key(wrap(True))


def test_constexpr_fragment_set_keys_preserve_domain_multiplicity():
    def fragments(*highs):
        return frozenset(NumThreadsFragment(high) for high in highs)

    key = kernel_module._constexpr_key
    original = fragments(128, 128, 256)
    before = key((original,))
    assert before == key((fragments(256, 128, 128),))
    assert repr(before) == repr(key((fragments(128, 256, 128),)))
    assert before != key((fragments(128, 256, 256),))
    assert before != key((fragments(128, 256),))
    assert all(hex(id(fragment)) not in repr(before) for fragment in original)
    next(iter(original)).high = 512
    assert before != key((original,))


def test_constexpr_container_keys_preserve_other_equality_and_refusals():
    key = kernel_module._constexpr_key
    ordinary = ((1, "two"), frozenset((3, 4)))
    assert key(ordinary) is ordinary
    assert key(((1, 2.0), frozenset((3, 4)))) != key(((1.0, 2), frozenset((3.0, 4))))

    class IdentityTuple(tuple):
        __slots__ = ()

        __eq__ = object.__eq__
        __hash__ = object.__hash__

    custom = IdentityTuple((NumThreadsFragment(128),))
    assert key(custom) is custom
    assert key((custom,)) != key((IdentityTuple(custom),))
    cyclic = []
    cyclic.append(cyclic)
    for unsupported in ([1], {"x": 1}, (cyclic,)):
        assert key(unsupported) is unsupported
        with pytest.raises(TypeError, match="unhashable"):
            hash(key(unsupported))


@helion.kernel(autotune_effort="none")
def _read_fragment_offset(x, fragment):
    out = torch.empty_like(x)
    for tile in hl.tile(x.numel()):
        out[tile] = x[tile] + fragment.offset
    return out


@helion.kernel(autotune_effort="none")
def _read_annotated_fragment_offset(x, fragment: hl.constexpr):
    out = torch.empty_like(x)
    for tile in hl.tile(x.numel()):
        out[tile] = x[tile] + fragment.offset
    return out


@pytest.mark.parametrize("boolean", [False, True])
@pytest.mark.parametrize("annotation", [False, True])
@pytest.mark.parametrize("keyed", [False, True])
@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_fragment_extra_state_keeps_distinct_cached_bindings(
    boolean, annotation, keyed
):
    original = _read_annotated_fragment_offset if annotation else _read_fragment_offset
    kernel = helion.kernel(
        original.fn,
        autotune_effort="none",
        key=(lambda *args: 0) if keyed else None,
    )
    tensor = torch.empty(37)
    fragments = [
        BooleanFragment() if boolean else NumThreadsFragment(128) for _ in range(2)
    ]
    fragments[0].offset = 2
    fragments[1].offset = 17
    args = [
        (tensor, fragment if annotation else hl.constexpr(fragment))
        for fragment in fragments
    ]

    def observe_bound(bound, *unused_args):
        bound._run = lambda *run_args: bound
        return bound._run(*unused_args)

    with (
        cpu_render_target(),
        patch.object(kernel_module.BoundKernel, "__call__", observe_bound),
    ):
        first = kernel.bind(args[0])
        second = kernel.bind(args[1])
        assert first is not second
        assert first.to_code() != second.to_code()
        assert kernel(*args[0]) is first
        assert kernel(*args[1]) is second
        with patch.object(kernel, "bind", side_effect=AssertionError("cache miss")):
            assert kernel(*args[0]) is first
            assert kernel(*args[1]) is second
        assert kernel._fast_dispatch_key(args[0]) != kernel._fast_dispatch_key(args[1])
        with pytest.raises(TypeError, match="immutable constexpr key"):
            _make_prepared_arg_guard(kernel, args[0])


@pytest.mark.parametrize(
    ("value", "changed"),
    [(2, 17), ((1, 2, 3, 4), (1, 2, 3, 5)), (frozenset((2, 3)), frozenset((2, 4)))],
)
def test_ordinary_constexpr_prepared_guard_matches_key_semantics(value, changed):
    assert kernel_module._constexpr_key(value) is value
    tensor = torch.empty(37)
    args = (tensor, hl.constexpr(value))
    guard = _make_prepared_arg_guard(_dynamic_add_scalar, args)
    assert guard(args)
    assert not guard((tensor, hl.constexpr(changed)))
    if isinstance(value, (tuple, frozenset)):
        assert not guard((tensor, hl.constexpr(type(value)(float(v) for v in value))))
        assert "_constexpr_key" in guard.__code__.co_names
    else:
        assert not guard((tensor, hl.constexpr(float(value))))
        # Scalar constants retain their direct, type-checked comparison.
        assert "_constexpr_key" not in guard.__code__.co_names


@helion.kernel(autotune_effort="none")
def _compare_fragment_pair(x, pair: hl.constexpr):
    out = torch.empty_like(x)
    for tile in hl.tile(x.numel()):
        if pair[0] == pair[1]:
            out[tile] = x[tile] + 2.0
        else:
            out[tile] = x[tile] + 5.0
    return out


@pytest.mark.parametrize("fragment_type", [BooleanFragment, NumThreadsFragment])
@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("keyed", [False, True])
@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_fragment_equality_partition_routes_cached_binding(
    fragment_type, wrapped, keyed
):
    # Eight cases cover the two identity-equality fragments, explicit/annotated
    # constexpr values, and prepared-call/custom-key dispatch paths.
    kernel = helion.kernel(
        _compare_fragment_pair.fn,
        autotune_effort="none",
        key=(lambda *args: 0) if keyed else None,
    )
    tensor = torch.empty(37)

    def args(shared):
        left = (
            fragment_type() if fragment_type is BooleanFragment else fragment_type(128)
        )
        right = (
            left
            if shared
            else (
                fragment_type()
                if fragment_type is BooleanFragment
                else fragment_type(128)
            )
        )
        pair = (left, right)
        return tensor, hl.constexpr(pair) if wrapped else pair

    shared, distinct = args(True), args(False)

    def observe_bound(bound, *unused_args):
        bound._run = lambda *run_args: bound
        return bound._run(*unused_args)

    with (
        cpu_render_target(),
        patch.object(kernel_module.BoundKernel, "__call__", observe_bound),
    ):
        first = kernel(*shared)
        guard = _make_prepared_arg_guard(kernel, shared)
        assert guard(args(True))
        assert not guard(distinct)
        assert kernel._base_specialization_key(
            shared
        ) != kernel._base_specialization_key(distinct)
        assert kernel._fast_dispatch_key(shared) != kernel._fast_dispatch_key(distinct)
        second = kernel(*distinct)
        assert second is not first
        fresh = helion.kernel(_compare_fragment_pair.fn, autotune_effort="none")
        assert second.to_code() == fresh.bind(distinct).to_code()
        assert first.to_code() != second.to_code()
        with patch.object(kernel, "bind", side_effect=AssertionError("cache miss")):
            assert kernel(*args(False)) is second
            assert kernel(*args(True)) is first


def test_fragment_alias_partition_spans_arguments_and_unordered_membership():
    fragment = BooleanFragment()
    other = BooleanFragment()
    aliases = kernel_module._input_fragment_aliases
    shared = (hl.constexpr(fragment), [hl.constexpr((fragment,))])
    distinct = (hl.constexpr(fragment), [hl.constexpr((other,))])
    assert aliases(shared) != aliases(distinct)
    assert aliases((fragment, frozenset((fragment, other)))) != aliases(
        (BooleanFragment(), frozenset((fragment, other)))
    )
    fresh = BooleanFragment()
    assert aliases(shared) == aliases((hl.constexpr(fresh), [hl.constexpr((fresh,))]))


def test_fragment_alias_walk_enters_shared_holders_once():
    """Holders that share their items are walked per holder, not per path.
    Under ``level = [level, level]`` sixteen times over (65,536 paths), the
    walk reads the field of one dataclass a few dozen times before it keeps
    its memo, and once with the memo from the start. A list that holds
    itself beside the dataclass is no different: coming back to itself is
    the same cut by every path. A holder that holds a fragment, or whose
    walk came back to a holder above it, is walked by every path that
    reaches it: each is an occurrence of the fragment."""
    reads = []

    @dataclasses.dataclass
    class Counted:
        item: object = None

        def __getattribute__(self, name: str) -> object:
            if name == "item":
                reads.append(name)
            return object.__getattribute__(self, name)

    def shared(leaf: object, levels: int = 16) -> object:
        for _ in range(levels):
            leaf = [leaf, leaf]
        return leaf

    aliases = kernel_module._input_fragment_aliases
    fragment = BooleanFragment()
    other = BooleanFragment()
    knot: list[object] = [Counted()]
    knot.append(knot)
    for leaf in ([Counted()], knot):
        reads.clear()
        assert aliases((shared(leaf), fragment, fragment)) == (0, 0)
        assert len(reads) < 256

    # The memo from the first holder that the walk enters again.
    again = [1]
    with patch.object(kernel_module, "_PLAIN_WALK_HOLDERS", 0):
        for leaf in ([Counted()], knot):
            reads.clear()
            assert aliases((again, again, shared(leaf), fragment, fragment)) == (0, 0)
            assert len(reads) == 1
        # A fragment that two paths reach is two occurrences, beside holders
        # that are not walked again.
        holder = [fragment]
        quiet = shared([1.5], 3)
        assert aliases((again, again, [quiet, holder, quiet, holder, other])) == (
            0,
            0,
            1,
        )
        assert aliases((again, again, [quiet, [other], quiet, holder, other])) == (
            0,
            1,
            0,
        )
        # A holder whose walk came back to one above it found less than it
        # holds: met again outside that holder, it is walked. So is the
        # holder between the two.
        top: list[object] = []
        inner = [top]
        middle = [inner]
        top.extend([middle, fragment])
        assert aliases((again, again, top, middle, inner, middle)) == (0, 0, 0, 0)


def test_fragment_alias_walk_result_does_not_depend_on_where_the_memo_starts():
    """The walk enters ``_PLAIN_WALK_HOLDERS`` holders as it always did, then
    notes which holders it enters, and keeps its memo once it has entered
    holders again that many times. It goes on with the same stack and the
    same fragments: nothing is walked twice for the change, and nothing found
    before it is dropped. Around both counts, with a fragment under the
    holder that is entered again or without one, the partition has an entry
    for every path to a fragment."""
    aliases = kernel_module._input_fragment_aliases
    count = kernel_module._PLAIN_WALK_HOLDERS
    fragment = BooleanFragment()
    other = BooleanFragment()
    # A holder whose walk comes back to the one above it, entered at both.
    outer: list[object] = []
    child = [outer]
    outer.extend([child, other])
    for plain in (count - 1, count, count + 1):
        flat = [[index] for index in range(plain)]
        for again in (count - 1, count, count + 1, count + 2):
            values = (*flat, *[[1.5]] * (again + 1), outer, child)
            assert aliases(values) == (0, 0)
            values = (*flat, *[[fragment]] * (again + 1), outer, child)
            assert aliases(values) == (*[0] * (again + 1), 1, 1)


if __name__ == "__main__":
    unittest.main()
