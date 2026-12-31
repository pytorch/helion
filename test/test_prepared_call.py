"""Tests for the shared Triton/CuTe monomorphic prepared-call path."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import dataclasses
import importlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import types
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import cast
import unittest
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compat import supports_torch_compile_template_lowering
from helion._compiler._dynamo.variables import infer_output_spec
from helion._compiler._dynamo.variables import torch_compile_captures_kernel_hop
from helion._compiler.cute.backend import CuteBackend
from helion._compiler.pallas.backend import PallasBackend
from helion._compiler.triton.backend import TileIRBackend
from helion._compiler.triton.backend import TritonBackend
from helion._testing import DEVICE
from helion._testing import RefEagerTestDisabled
from helion._testing import TestCase
from helion._testing import _get_backend
from helion._testing import onlyBackends
from helion._testing import skipIfTileIR
from helion._utils import _compiled_guard_source
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from collections.abc import Sequence
    from typing import Any
    from typing import Hashable
    from typing_extensions import Self

kernel_module = importlib.import_module("helion.runtime.kernel")


@dataclasses.dataclass
class _TensorContainer:
    x: torch.Tensor


class _TensorSubclass(torch.Tensor):
    """A tensor the fast dispatch key does not take (it may answer for its
    own metadata), while the full key does."""


_RESET_SPECIALIZATION_USES_X = False


def _select_reset_specialization_tensor(
    x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    return x if _RESET_SPECIALIZATION_USES_X else y


def _make_add_one(*, distributed: bool = False) -> helion.Kernel:
    @helion.kernel(
        static_shapes=True,
        config=helion.Config(block_sizes=[64]),
        distributed=distributed,
    )
    def add_one(x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = x[tile] + 1
        return out

    return add_one


def _make_aot_scale(*, distributed: bool = False) -> helion.Kernel:
    @helion.aot_kernel(
        config=helion.Config(block_sizes=[64]),
        distributed=distributed,
    )
    def aot_scale(x: torch.Tensor, value: int) -> torch.Tensor:
        value = hl.specialize(value)
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = x[tile] * value
        return out

    return aot_scale


def _make_scale() -> helion.Kernel:
    @helion.kernel(
        static_shapes=True,
        config=helion.Config(block_sizes=[64]),
    )
    def scale(x: torch.Tensor, value: int) -> torch.Tensor:
        value = hl.specialize(value)
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = x[tile] * value
        return out

    return scale


def _double(t: torch.Tensor) -> torch.Tensor:
    return t * 2


def _triple(t: torch.Tensor) -> torch.Tensor:
    return t * 3


class _AddRow(NamedTuple):
    """A callable argument that pickles (a lambda does not): the kernel
    lifts ``fn``, whose closure the record's field fills."""

    row: torch.Tensor

    @property
    def fn(self) -> Callable[..., torch.Tensor]:
        row = self.row

        def add_row(t: torch.Tensor, tile: object) -> torch.Tensor:
            return t + row[tile]

        return add_row

    def __call__(self, t: torch.Tensor, tile: object) -> torch.Tensor:
        return self.fn(t, tile)

    @property
    def __closure__(self) -> tuple[object, ...] | None:
        return self.fn.__closure__


def _make_apply_indexed() -> helion.Kernel:
    @helion.kernel(
        static_shapes=True,
        config=helion.Config(block_sizes=[64]),
    )
    def apply_indexed(x: torch.Tensor, fn: Callable[..., torch.Tensor]) -> torch.Tensor:
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = fn(x[tile], tile)
        return out

    return apply_indexed


def _make_apply() -> helion.Kernel:
    @helion.kernel(
        static_shapes=True,
        config=helion.Config(block_sizes=[64]),
    )
    def apply(x: torch.Tensor, fn: Callable[..., torch.Tensor]) -> torch.Tensor:
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = fn(x[tile])
        return out

    return apply


def _tensor_size(values: Sequence[object]) -> int:
    value = values[0]
    assert isinstance(value, torch.Tensor)
    return value.size(0)


def _make_dynamic_add() -> helion.Kernel:
    @helion.kernel(
        static_shapes=False,
        config=helion.Config(block_sizes=[64]),
    )
    def dynamic_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = x[tile] + y[tile]
        return out

    return dynamic_add


def _make_dynamic_scale() -> helion.Kernel:
    @helion.kernel(
        static_shapes=False,
        config=helion.Config(block_sizes=[64]),
    )
    def dynamic_scale(
        x: torch.Tensor, factor: hl.constexpr, value: int
    ) -> torch.Tensor:
        value = hl.specialize(value)
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = x[tile] * factor * value
        return out

    return dynamic_scale


def _make_dynamic_axpy() -> helion.Kernel:
    @helion.kernel(
        static_shapes=False,
        config=helion.Config(block_sizes=[64]),
    )
    def dynamic_axpy(
        x: torch.Tensor, y: torch.Tensor, alpha: float, k: hl.constexpr
    ) -> torch.Tensor:
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = x[tile] + y[tile] * alpha * k
        return out

    return dynamic_axpy


# Strided nested tensors, as an argument and in a list argument, in calls
# that the front refuses in Python, of the element counts of a prepared call
# in the back, or of its hint None
# (``test_nested_tensor_behind_the_front_goes_to_its_dispatch``).
# From a file: a kernel is bound from its source.
_NESTED_TENSOR_BEHIND_THE_FRONT = """
import dataclasses
import importlib
from typing import NamedTuple

import torch

import helion
from helion._testing import DEVICE
import helion.language as hl

kernel_module = importlib.import_module("helion.runtime.kernel")
# A front of two, so that the back holds a prepared call after three.
kernel_module._PREPARED_CALL_FRONT_SIZE = 2


@helion.kernel(static_shapes=False, config=helion.Config(block_sizes=[64]))
def axpy(
    x: torch.Tensor, ys: list[torch.Tensor], alpha: float, k: hl.constexpr
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + ys[0][tile] * alpha * k
    return out


y = torch.randn(64, device=DEVICE)


def call(n, k):
    x = torch.randn(n, device=DEVICE)
    torch.testing.assert_close(axpy(x, [y[:n]], 2.0, k), x + y[:n] * 2.0 * k)
    return x


# Both bindings first: no later call binds (and drops the prepared calls).
for k in (3, 4):
    call(64, k)
x8 = call(8, 3)
for n in (16, 24):
    call(n, 4)
(of_x8,) = axpy._prepared_index[axpy._prepared_hint((x8, [y[:8]], 2.0, 3))]
assert of_x8 in axpy._prepared_back, axpy._prepared_calls
kept = axpy._prepared_calls


def nested():
    return torch.nested.nested_tensor(
        [torch.randn(3, device=DEVICE), torch.randn(5, device=DEVICE)]
    )


assert type(nested()) is torch.Tensor and nested().numel() == x8.numel()
# The front (k=4) refuses k=3 in Python; the prepared call of x8 in the back
# would pass its Python checks (the hint reads the element count of x only).
for args in ((nested(), [y[:8]], 2.0, 3), (torch.randn(8, device=DEVICE), [nested()], 2.0, 3)):
    try:
        axpy(*args)
    except RuntimeError as error:
        assert "NestedTensorImpl" in str(error), error
    else:
        raise AssertionError("a nested tensor was accepted")
assert axpy._prepared_calls == kept
# The argument guard of x8's call refuses another type of alpha and another
# constant before its C++ check reads a nested tensor's strides.
for args in (
    (nested(), [y[:8]], 1, 3),
    (nested(), [y[:8]], 2.0, 4),
    (x8, [nested()], 1, 3),
    (x8, [nested()], 2.0, 4),
):
    assert not of_x8._matches_args(args), args


# A namedtuple or a dataclass argument has prepared calls as well.  A
# nested tensor in a field of the record or beside it is a miss of such a
# call's guard, as of any other (its element count, or the error of its
# C++ check): tried in the front, in the back (whose walk reads no record)
# or by a direct call of the binding, the call goes to its dispatch.
class Row(NamedTuple):
    y: torch.Tensor


@dataclasses.dataclass
class Box:
    y: torch.Tensor


@helion.kernel(static_shapes=False, config=helion.Config(block_sizes=[64]))
def axpy_row(
    x: torch.Tensor, ys: Row, alpha: float, k: hl.constexpr
) -> torch.Tensor:
    y = ys.y
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + y[tile] * alpha * k
    return out


@helion.kernel(static_shapes=False, config=helion.Config(block_sizes=[64]))
def axpy_box(
    x: torch.Tensor, ys: Box, alpha: float, k: hl.constexpr
) -> torch.Tensor:
    y = ys.y
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + y[tile] * alpha * k
    return out


for kernel, record in ((axpy_row, Row), (axpy_box, Box)):

    def call_record(n, k):
        x = torch.randn(n, device=DEVICE)
        out = kernel(x, record(y[:n]), 2.0, k)
        torch.testing.assert_close(out, x + y[:n] * 2.0 * k)
        return x

    def refused():
        kept = kernel._prepared_calls
        for args in (
            (torch.randn(8, device=DEVICE), record(nested()), 2.0, 3),
            (nested(), record(y[:8]), 2.0, 3),
        ):
            # (what a direct call of the binding asks its prepared call)
            assert not of_x8.matches(kernel, args), args
            try:
                kernel(*args)
            except RuntimeError as error:
                assert "NestedTensorImpl" in str(error), error
            else:
                raise AssertionError("a nested tensor beside a record was accepted")
        assert kernel._prepared_calls == kept

    for k in (3, 4):
        call_record(64, k)
    x8 = call_record(8, 3)
    # The prepared call of x8 is the first of the front.
    of_x8 = kernel._prepared_call
    assert of_x8 is kernel._prepared_front[0], kernel._prepared_calls
    refused()
    for n in (16, 24):
        call_record(n, 4)
    # And now the one of its hint in the back.
    hint = kernel._prepared_hint((x8, record(y[:8]), 2.0, 3))
    assert kernel._prepared_index[hint] == (of_x8,), kernel._prepared_calls
    assert of_x8 in kernel._prepared_back, kernel._prepared_calls
    refused()
    # A call without one that the front refuses takes that prepared call.
    x = torch.randn(8, device=DEVICE)
    out = kernel(x, record(y[:8]), 2.0, 3)
    torch.testing.assert_close(out, x + y[:8] * 2.0 * 3)
    assert kernel._prepared_call is of_x8, kernel._prepared_calls


# The hint None (no tensor at a position where the first prepared call had
# one) is a bucket like any other: a call that holds a nested tensor and
# whose hint is None does not reach the prepared call of the back filed
# under it either.
@helion.kernel(static_shapes=False, config=helion.Config(block_sizes=[64]))
def axpb(
    x: torch.Tensor, b: torch.Tensor | None, ys: list[torch.Tensor], k: hl.constexpr
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        acc = x[tile] + ys[0][tile] * k
        if b is not None:
            acc = acc + b[tile]
        out[tile] = acc
    return out


def call_b(n, with_b, k):
    x = torch.randn(n, device=DEVICE)
    b = torch.randn(n, device=DEVICE) if with_b else None
    expected = x + y[:n] * k + (b if with_b else 0)
    torch.testing.assert_close(axpb(x, b, [y[:n]], k), expected)


# The first prepared call has b: the hint reads x and b.
call_b(64, True, 4)
call_b(8, False, 3)
for n in (16, 24):
    call_b(n, True, 4)
(without_b,) = axpb._prepared_index[None]
assert without_b in axpb._prepared_back, axpb._prepared_calls
kept = axpb._prepared_calls
for args in (
    (nested(), None, [y[:8]], 3),
    (torch.randn(8, device=DEVICE), None, [nested()], 3),
):
    try:
        axpb(*args)
    except RuntimeError as error:
        assert "NestedTensorImpl" in str(error), error
    else:
        raise AssertionError("a nested tensor was accepted")
assert axpb._prepared_calls == kept
# A call without one that the front refuses takes that prepared call.
x = torch.randn(8, device=DEVICE)
torch.testing.assert_close(axpb(x, None, [y[:8]], 3), x + y[:8] * 3)
assert axpb._prepared_call is without_b, axpb._prepared_calls


# Inside torch.vmap over a nested tensor the argument is a batched nested
# tensor: exactly torch.Tensor, not nested by is_nested, of the count 0, and
# its sizes throw in Dynamo. A call that holds one does not
# reach the prepared call of an empty tensor in the back.
@helion.kernel(static_shapes=False, config=helion.Config(block_sizes=[64]))
def scale(x: torch.Tensor, k: hl.constexpr) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] * k
    return out


def call_s(n, k):
    x = torch.randn(n, device=DEVICE)
    torch.testing.assert_close(scale(x, k), x * k)
    return x


for k in (3, 4):  # both bindings first
    call_s(64, k)
x0 = call_s(0, 3)
for n in (16, 24):
    call_s(n, 4)
(of_x0,) = scale._prepared_index[(0,)]
assert of_x0 in scale._prepared_back, scale._prepared_calls
kept = scale._prepared_calls
try:
    torch.vmap(lambda z: scale(z, 3))(nested())
except RuntimeError as error:
    assert "batched nested" in str(error), error
else:
    raise AssertionError("a batched nested tensor was accepted")
assert scale._prepared_calls == kept
# One kept after the transform returns does not reach it either.
saved = []
torch.vmap(lambda z: saved.append(z) or z)(nested())
try:
    scale(saved[0], 3)
except RuntimeError as error:
    assert "batched nested" in str(error), error
else:
    raise AssertionError("a kept batched nested tensor was accepted")
assert scale._prepared_calls == kept
# Outside the transform the empty tensor's call takes it.
torch.testing.assert_close(scale(x0, 3), x0 * 3)
assert scale._prepared_call is of_x0, scale._prepared_calls

# Exercise the front and a direct call too, without another argument
# that would reject the call before its tensor metadata is read.
def empty_nested():
    return torch.nested.nested_tensor([x0, x0])


assert empty_nested().numel() == x0.numel()
bound = scale.bind((x0, 3))
bound(x0, 3)
assert bound._direct_prepared_call is not None
for entry in (scale, bound):
    for value in (empty_nested(), saved[0]):
        try:
            entry(value, 3)
        except RuntimeError as error:
            assert "NestedTensorImpl" in str(error) or "batched nested" in str(error), error
        else:
            raise AssertionError("a nested tensor was accepted")
    try:
        torch.vmap(lambda z: entry(z, 3))(nested())
    except RuntimeError as error:
        assert "batched nested" in str(error), error
    else:
        raise AssertionError("a batched nested tensor was accepted")


class HideNested(torch.overrides.TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func == torch.Tensor.is_nested.__get__:
            return False
        if func == torch.Tensor.shape.__get__:
            return torch.Size([0])
        return func(*args, **(kwargs or {}))


value = empty_nested()
with HideNested():
    assert not value.is_nested and value.shape == (0,)
    assert not of_x0.matches(scale, (value, 3))
    assert not of_x0.matches(scale, (saved[0], 3))
    assert not value.is_nested and value.shape == (0,)

# A list member can also be the first tensor checked.
guard = kernel_module._make_prepared_arg_guard(scale, ([x0], 3))
try:
    assert not guard(([value], 3))
except RuntimeError as error:
    assert "NestedTensorImpl" in str(error), error
# Replacing the Python shape property cannot hide a failing native read.
from unittest.mock import patch
from helion._testing.binding_observation import tensor_that_dispatches_its_strides

with patch.object(torch.Tensor, "shape", property(lambda self: torch.Size([0]))):
    assert not of_x0.matches(scale, (value, 3))
# A passing size check alone cannot protect the native stride read.
custom = tensor_that_dispatches_its_strides(0)
assert custom.shape == (0,)
assert not of_x0.matches(scale, (custom, 3))
assert of_x0.matches(scale, (x0, 3))


class Reenter(torch.utils._python_dispatch.TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func == torch.ops.aten.sym_stride.default:
            assert not of_x0.matches(scale, (x0, 3))
            return (1,)
        return func(*args, **(kwargs or {}))


with Reenter():
    assert not of_x0.matches(scale, (custom, 3))
custom.__torch_dispatch__ = Reenter().__torch_dispatch__
assert not of_x0.matches(scale, (custom, 3))
assert of_x0.matches(scale, (x0, 3))
print("SURVIVED")
"""


# More sizes than main's eight kept prepared calls, all bound by one binding
# of the dynamic-shape kernels above.
_ROTATION_SIZES = tuple(1024 + 64 * index for index in range(12))


def _rotation_inputs() -> list[tuple[torch.Tensor, torch.Tensor]]:
    return [
        (torch.randn(n, device=DEVICE), torch.randn(n, device=DEVICE))
        for n in _ROTATION_SIZES
    ]


def _prepared_call_violations(kernel: object) -> list[str]:
    """What the kept prepared calls of ``kernel`` break of their invariants
    (read under its ``_bind_lock``, or with no other thread changing them):
    each is kept once, in the front or the back; the back holds any only
    behind a full front; the bounds hold; and the index files exactly the
    back, by hint, each bucket in the back's order."""
    state = cast("Any", kernel)
    front = state._prepared_front
    back = state._prepared_back
    kept = front + back
    violations = []
    if len({id(prepared) for prepared in kept}) != len(kept):
        violations.append("a prepared call is kept twice")
    if len(front) > kernel_module._PREPARED_CALL_FRONT_SIZE or (
        back and len(front) != kernel_module._PREPARED_CALL_FRONT_SIZE
    ):
        violations.append(f"a front of {len(front)} before a back of {len(back)}")
    if len(kept) > kernel_module._PREPARED_CALL_CACHE_SIZE:
        violations.append(f"{len(kept)} prepared calls kept")
    by_hint: dict[Hashable, tuple[object, ...]] = {}
    for prepared in kept:
        by_hint[prepared.hint] = (*by_hint.get(prepared.hint, ()), prepared)
    if any(
        len(of_hint) > kernel_module._PREPARED_CALL_BUCKET_SIZE
        for of_hint in by_hint.values()
    ):
        violations.append("too many prepared calls of one hint")
    filed: dict[Hashable, tuple[object, ...]] = {}
    for prepared in back:
        filed[prepared.hint] = (*filed.get(prepared.hint, ()), prepared)
    if state._prepared_index != filed:
        violations.append("the index does not file the back")
    return violations


class _MissingOnce(dict[object, object]):
    """A dispatch cache whose lookup of ``key`` misses once."""

    def __init__(self, entries: dict[object, object], key: object) -> None:
        super().__init__(entries)
        self.key = key
        self.missed = False

    def get(self, key: object, default: object = None, /) -> object:  # type: ignore[override]
        if not self.missed and key == self.key:
            self.missed = True
            return default
        return super().get(key, default)


@dataclasses.dataclass(eq=False)
class _StandInPreparedCall:
    """What ``Kernel._prepared_call``, ``_promote_prepared_call`` and
    ``_drop_prepared_calls_of`` read of a prepared call: its hint, its
    binding, and its identity, which is its equality, as for a prepared
    call (two of one hint and one binding are two prepared calls)."""

    hint: Hashable
    bound: object = None


class _FiledBetweenReads(dict[object, object]):
    """A ``Kernel._prepared_index`` whose first lookup finds no bucket and
    every later lookup ``bucket``: as if another thread filed a prepared
    call between two reads of the index."""

    def __init__(self, bucket: tuple[object, ...]) -> None:
        super().__init__()
        self.bucket = bucket
        self.reads = 0

    def get(self, key: object, default: object = None, /) -> object:  # type: ignore[override]
        self.reads += 1
        return default if self.reads == 1 else self.bucket


class _RecordingPreparedCall:
    """A prepared call of the back that records the calls that try it and
    refuses them."""

    def __init__(self) -> None:
        self.tried: list[object] = []

    def matches(self, kernel: object, args: object) -> bool:
        self.tried.append(args)
        return False


@onlyBackends(["triton", "cute"])
class TestPreparedCall(RefEagerTestDisabled, TestCase):
    def _assert_aot_repeat_uses_direct_dispatch_cache(
        self,
        kernel: helion.Kernel,
        args: tuple[object, ...],
        expected: torch.Tensor,
    ) -> None:
        self.assertIsNone(kernel._prepared_call)  # type: ignore[attr-defined]
        with (
            patch.object(
                kernel,
                "_key_fn",
                wraps=kernel._key_fn,  # type: ignore[attr-defined]
            ) as key_fn,
            patch.object(
                kernel,
                "_prepare_dispatch_entry",
                side_effect=AssertionError("AOT cache hit tried to prepare"),
            ),
            patch.object(
                kernel,
                "_fast_dispatch_key_and_guards",
                side_effect=AssertionError("AOT cache hit built guard metadata"),
            ),
            patch.object(
                kernel,
                "_bind",
                side_effect=AssertionError("AOT cache hit rebound the kernel"),
            ),
        ):
            torch.testing.assert_close(kernel(*args), expected)
        key_fn.assert_called_once_with(*args)

    def test_fresh_tensor_bypasses_dispatch_key(self) -> None:
        add_one = _make_add_one()
        x = torch.randn(64, device=DEVICE)
        first = add_one(x)
        self.assertIsNotNone(add_one._prepared_call)  # type: ignore[attr-defined]

        other = torch.randn_like(x)
        with (
            patch.object(
                add_one,
                "_fast_dispatch_key_and_guards",
                side_effect=AssertionError("prepared call rebuilt its dispatch key"),
            ),
            patch.object(
                add_one,
                "bind",
                side_effect=AssertionError("prepared call rebound the kernel"),
            ),
        ):
            second = add_one(x=other)

        self.assertNotEqual(first.data_ptr(), second.data_ptr())
        torch.testing.assert_close(first, x + 1)
        torch.testing.assert_close(second, other + 1)

    def test_call_under_another_default_dtype_is_another_program(self) -> None:
        @helion.kernel(autotune_effort="none")
        def thirds(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            ones = torch.ones([x.size(0)], device=x.device)
            out = torch.empty([x.size(0)], device=x.device)
            tenths = torch.empty([x.size(0)], dtype=torch.float64, device=x.device)
            for i in hl.tile(x.size(0)):
                out[i] = ones[i] / 3.0
                tenths[i] = (x[i] * 0.1).to(torch.float64)
            return out, tenths

        x = torch.arange(64, dtype=torch.int32, device=DEVICE)
        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        for dtype in (torch.float32, torch.float64, torch.float16, torch.float32):
            torch.set_default_dtype(dtype)
            out, tenths = thirds(x)
            self.assertIs(out.dtype, dtype)
            tolerances = {"rtol": 2 * torch.finfo(dtype).eps, "atol": 0}
            torch.testing.assert_close(out, torch.ones_like(out) / 3.0, **tolerances)
            torch.testing.assert_close(
                tenths, (x * 0.1).to(torch.float64), **tolerances
            )

    def test_callable_argument_uses_prepared_call(self) -> None:
        """Callable arguments (score-modifier style hooks) key by code object,
        so repeat calls skip ``bind()``; a different function re-dispatches."""
        apply = _make_apply()
        x = torch.randn(64, device=DEVICE)
        first = apply(x, _double)
        self.assertIsNotNone(apply._prepared_call)  # type: ignore[attr-defined]

        other = torch.randn_like(x)
        with (
            patch.object(
                apply,
                "_fast_dispatch_key_and_guards",
                side_effect=AssertionError("prepared call rebuilt its dispatch key"),
            ),
            patch.object(
                apply,
                "bind",
                side_effect=AssertionError("prepared call rebound the kernel"),
            ),
        ):
            second = apply(other, _double)
        torch.testing.assert_close(first, x * 2)
        torch.testing.assert_close(second, other * 2)

        with patch.object(
            apply,
            "_fast_dispatch_key_and_guards",
            wraps=apply._fast_dispatch_key_and_guards,  # type: ignore[attr-defined]
        ) as fast_key:
            third = apply(x, _triple)
        fast_key.assert_called()
        torch.testing.assert_close(third, x * 3)
        # Alternating functions dispatch through the cache without rebinding.
        with patch.object(
            apply,
            "bind",
            side_effect=AssertionError("cached specialization rebound the kernel"),
        ):
            torch.testing.assert_close(apply(x, _double), x * 2)
            torch.testing.assert_close(apply(x, _triple), x * 3)

    def test_bound_callable_argument_uses_direct_prepared_call(self) -> None:
        apply = _make_apply()
        x = torch.randn(64, device=DEVICE)
        args = (x, _double)
        bound = apply.bind(args)
        bound(*args)
        bound(*args)
        if bound.kernel._has_specialization_extras:  # type: ignore[attr-defined]
            # Backends without runtime specialization extras never rebind
            # from ``BoundKernel.__call__`` and need no monomorphic guard.
            self.assertIsNotNone(bound._direct_prepared_call)
        with patch.object(
            apply,
            "bind",
            side_effect=AssertionError("direct prepared call rebound the kernel"),
        ):
            torch.testing.assert_close(bound(*args), x * 2)
        if bound.kernel._has_specialization_extras:  # type: ignore[attr-defined]
            # A different callable leaves the monomorphic path and rebinds.
            with patch.object(apply, "bind", wraps=apply.bind) as bind:
                out = bound(x, _triple)
            bind.assert_called()
            torch.testing.assert_close(out, x * 3)

    def test_record_callable_argument_uses_prepared_calls(self) -> None:
        """A namedtuple argument (here a callable one) repeats through the
        prepared call of ``Kernel`` and of ``BoundKernel`` without binding,
        and a field of another dtype binds again."""
        apply = _make_apply_indexed()
        x = torch.randn(64, device=DEVICE)
        row = torch.randn(64, device=DEVICE)
        args = (x, _AddRow(row))
        torch.testing.assert_close(apply(*args), x + row)
        torch.testing.assert_close(apply(*args), x + row)
        self.assertIsNotNone(apply._prepared_call)  # type: ignore[attr-defined]
        bound = apply.bind(args)
        self.assertIs(apply._prepared_call.bound, bound)  # type: ignore[attr-defined]
        torch.testing.assert_close(bound(*args), x + row)
        if apply._has_specialization_extras:  # type: ignore[attr-defined]
            self.assertIsNotNone(bound._direct_prepared_call)
        other = torch.randn_like(x)
        other_row = torch.randn_like(row)
        with (
            patch.object(
                apply,
                "_fast_dispatch_key_and_guards",
                side_effect=AssertionError("prepared call rebuilt its dispatch key"),
            ),
            patch.object(
                apply,
                "bind",
                side_effect=AssertionError("prepared call rebound the kernel"),
            ),
        ):
            torch.testing.assert_close(
                apply(other, _AddRow(other_row)), other + other_row
            )
            torch.testing.assert_close(
                bound(other, _AddRow(other_row)), other + other_row
            )
        wide = torch.randn(64, device=DEVICE, dtype=torch.float64)
        with patch.object(apply, "bind", wraps=apply.bind) as bind:
            out = apply(x, _AddRow(wide))
        bind.assert_called()
        self.assertIsNot(apply.bind((x, _AddRow(wide))), bound)
        torch.testing.assert_close(out, (x + wide).to(x.dtype))
        torch.testing.assert_close(apply(*args), x + row)

    def test_bound_direct_call_guards_specialized_value_from_first_call(
        self,
    ) -> None:
        scale = _make_scale()
        x = torch.randn(64, device=DEVICE)
        bound = scale.bind((x, 2))
        # The direct prepared call is built from the first call's extra
        # guards, which a memo miss collects.
        self.assertFalse(scale._fast_dispatch_schemas)  # type: ignore[attr-defined]
        torch.testing.assert_close(bound(x, 2), x * 2)
        torch.testing.assert_close(bound(x, 2), x * 2)
        self.assertTrue(scale._has_specialization_extras)  # type: ignore[attr-defined]
        self.assertIsNotNone(bound._direct_prepared_call)
        # The int's value is not in the prepared argument guard, only in the
        # specialized-value extra guard.
        torch.testing.assert_close(bound(x, 3), x * 3)
        torch.testing.assert_close(bound(x, 2), x * 2)
        torch.testing.assert_close(bound(x, 3), x * 3)

    def test_tensor_metadata_changes_use_dispatch(self) -> None:
        add_one = _make_add_one()
        add_one(torch.randn(64, device=DEVICE))
        static_indices = torch.randn(64, device=DEVICE)
        static_indices._dynamo_static_indices = {0}  # type: ignore[attr-defined]
        changed_static_indices = torch.randn_like(static_indices)
        changed_static_indices._dynamo_static_indices = set()  # type: ignore[attr-defined]
        variants = (
            torch.randn(128, device=DEVICE)[::2],
            torch.randn(64, device=DEVICE, dtype=torch.float16),
            torch.randn(65, device=DEVICE),
            static_indices,
            changed_static_indices,
        )

        for value in variants:
            static_indices_value = getattr(value, "_dynamo_static_indices", None)
            with (
                self.subTest(
                    shape=tuple(value.shape),
                    stride=tuple(value.stride()),
                    dtype=str(value.dtype),
                    static_indices=(
                        tuple(sorted(static_indices_value))
                        if static_indices_value is not None
                        else None
                    ),
                ),
                patch.object(
                    add_one,
                    "_fast_dispatch_key_and_guards",
                    wraps=add_one._fast_dispatch_key_and_guards,  # type: ignore[attr-defined]
                ) as fast_key,
            ):
                out = add_one(value)
                fast_key.assert_called()
                torch.testing.assert_close(out, value + 1)

    def test_a_call_that_changes_an_argument_in_place_returns_its_result(
        self,
    ) -> None:
        """Host code that gives an argument another layout through a second
        name of the tensor: the kernel that ran is the one of the arguments
        as they were passed. Behind the launch they key another binding (by
        the base key under static shapes, by the specialized length alone
        under dynamic ones), and a kernel with specialization extras bound
        them again there to publish its fast paths: a binding that can fail
        (here the sum ahead of the ``set_`` does not broadcast at the new
        length) with the launch done. The call returns its result and
        publishes nothing."""
        for static_shapes in (True, False):

            @helion.kernel(
                static_shapes=static_shapes,
                config=helion.Config(block_sizes=[64]),
                ignore_warnings=[helion.exc.TensorOperationInWrapper],
            )
            def scale(
                x: torch.Tensor,
                scratch: torch.Tensor,
                fresh: torch.Tensor,
                y: torch.Tensor,
                value: int,
            ) -> torch.Tensor:
                value = hl.specialize(value)
                n = hl.specialize(x.size(0))
                shifted = x + y
                scratch.set_(fresh)
                out = torch.empty([n], dtype=x.dtype, device=x.device)
                for tile in hl.tile(n):
                    out[tile] = shifted[tile] * value
                return out

            with self.subTest(static_shapes=static_shapes):
                x = torch.randn(64, device=DEVICE)
                y = torch.randn(64, device=DEVICE)
                expected = (x + y) * 3
                out = scale(x, x, torch.randn(128, device=DEVICE), y, 3)
                self.assertEqual(x.size(0), 128)
                torch.testing.assert_close(out, expected)
                self.assertTrue(scale._has_specialization_extras)  # type: ignore[attr-defined]
                self.assertFalse(scale._dispatch_cache)  # type: ignore[attr-defined]
                self.assertIsNone(scale._prepared_call)  # type: ignore[attr-defined]
                # the arguments as they are now bind as in a first call
                with self.assertRaises(helion.exc.TorchOpTracingError):
                    scale.bind((x, x, torch.randn(128, device=DEVICE), y, 3))
                # calls that leave their arguments as they were publish
                # their fast path as before
                z = torch.randn(64, device=DEVICE)
                args = (z, torch.randn_like(z), torch.randn_like(z), y, 3)
                for _ in range(2):
                    torch.testing.assert_close(scale(*args), (z + y) * 3)
                self.assertTrue(scale._dispatch_cache)  # type: ignore[attr-defined]
                self.assertIsNotNone(scale._prepared_call)  # type: ignore[attr-defined]
                torch.testing.assert_close(scale(*args), (z + y) * 3)

    def test_a_key_function_that_rejects_changed_arguments_is_not_the_calls_error(
        self,
    ) -> None:
        """The same behind a launch for a kernel with a ``key=`` function:
        the dispatch key is read from the arguments as the launch left
        them, and the function need not take an argument that host code
        changed in place (here it asks for a dimension that is gone). The
        call returns its result; a key function that fails on the arguments
        as they are passed still fails the call."""

        @helion.kernel(
            static_shapes=True,
            config=helion.Config(block_sizes=[64]),
            key=lambda x, *rest: x.size(1),
        )
        def double(
            x: torch.Tensor, scratch: torch.Tensor, fresh: torch.Tensor
        ) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(1)):
                out[0, tile] = x[0, tile] * 2
            scratch.set_(fresh)
            return out

        x = torch.randn(1, 64, device=DEVICE)
        expected = x * 2
        out = double(x, x, torch.randn(64, device=DEVICE))
        self.assertEqual(x.dim(), 1)
        torch.testing.assert_close(out, expected)
        self.assertFalse(double._dispatch_cache)  # type: ignore[attr-defined]
        with self.assertRaises(IndexError):
            double(x, x, torch.randn(64, device=DEVICE))

    def test_runtime_scalars_reuse_preparation_but_specialized_values_do_not(
        self,
    ) -> None:
        @helion.kernel(
            static_shapes=True,
            config=helion.Config(block_sizes=[64]),
        )
        def scale(x: torch.Tensor, value: float) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] * value
            return out

        @helion.kernel(
            static_shapes=True,
            config=helion.Config(block_sizes=[64]),
        )
        def scale_constexpr(x: torch.Tensor, value: hl.constexpr) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] * value
            return out

        scale_specialized = _make_scale()

        x = torch.randn(64, device=DEVICE)
        torch.testing.assert_close(scale(x, 2.0), x * 2.0)
        with patch.object(
            scale,
            "_fast_dispatch_key_and_guards",
            side_effect=AssertionError("runtime scalar rebuilt its dispatch key"),
        ):
            torch.testing.assert_close(scale(x, 3.0), x * 3.0)
            self.assertTrue(torch.isnan(scale(x, float("nan"))).all())

        for kernel, first_value, second_value in (
            (scale_constexpr, 2.0, 3.0),
            (scale_specialized, 2, 3),
        ):
            torch.testing.assert_close(kernel(x, first_value), x * first_value)
            with patch.object(
                kernel,
                "_fast_dispatch_key_and_guards",
                wraps=kernel._fast_dispatch_key_and_guards,  # type: ignore[attr-defined]
            ) as fast_key:
                torch.testing.assert_close(kernel(x, second_value), x * second_value)
            fast_key.assert_called()

        constexpr_nan = float("nan")
        self.assertTrue(torch.isnan(scale_constexpr(x, constexpr_nan)).all())
        # The NaN cannot be prepared; the other values' prepared calls stay.
        self.assertFalse(
            any(
                prepared.matches(scale_constexpr, (x, constexpr_nan))
                for prepared in scale_constexpr._prepared_calls  # type: ignore[attr-defined]
            )
        )

    def test_nested_constexpr_values_do_not_reuse_preparation(self) -> None:
        @helion.kernel(
            static_shapes=True,
            config=helion.Config(block_sizes=[64]),
        )
        def add_constexpr(x: torch.Tensor, values: hl.constexpr) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] + values[0]
            return out

        x = torch.randn(64, device=DEVICE)
        torch.testing.assert_close(add_constexpr(x, (1.0, 2.0)), x + 1.0)
        torch.testing.assert_close(add_constexpr(x, (3.0, 4.0)), x + 3.0)
        self.assertEqual(len(add_constexpr._bound_kernels), 2)  # type: ignore[attr-defined]

    def test_constexpr_wrapped_scalars_use_prepared_call(self) -> None:
        @helion.kernel(
            static_shapes=True,
            config=helion.Config(block_sizes=[64]),
        )
        def scale(x: torch.Tensor, value: int) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] * value
            return out

        x = torch.randn(64, device=DEVICE)
        torch.testing.assert_close(scale(x, hl.constexpr(2)), x * 2)
        prepared = scale._prepared_call  # type: ignore[attr-defined]
        self.assertIsNotNone(prepared)
        torch.testing.assert_close(scale(x, hl.constexpr(2)), x * 2)
        self.assertIs(scale._prepared_call, prepared)  # type: ignore[attr-defined]
        torch.testing.assert_close(scale(x, hl.constexpr(3)), x * 3)

    def test_custom_key_is_evaluated_once_and_disables_preparation(self) -> None:
        state = {"key": 0}
        calls = 0

        def key(_x: torch.Tensor) -> int:
            nonlocal calls
            calls += 1
            return state["key"]

        @helion.kernel(
            static_shapes=True,
            config=helion.Config(block_sizes=[64]),
            key=key,
        )
        def add_one(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] + 1
            return out

        x = torch.randn(64, device=DEVICE)
        torch.testing.assert_close(add_one(x), x + 1)
        self.assertIsNone(add_one._prepared_call)  # type: ignore[attr-defined]
        bound = next(iter(add_one._dispatch_cache.values()))  # type: ignore[attr-defined]
        different_shape = torch.randn(65, device=DEVICE)
        calls = 0
        fast_entry = add_one._fast_dispatch_key_and_guards(  # type: ignore[attr-defined]
            (different_shape,)
        )
        self.assertIsNotNone(fast_entry)
        assert fast_entry is not None
        self.assertIsNone(  # type: ignore[attr-defined]
            add_one._prepare_dispatch_entry((different_shape,), bound, fast_entry)
        )
        self.assertEqual(calls, 1)

        calls = 0
        torch.testing.assert_close(add_one(x), x + 1)
        self.assertEqual(calls, 1)
        self.assertIsNone(add_one._prepared_call)  # type: ignore[attr-defined]

        state["key"] = 1
        torch.testing.assert_close(add_one(x), x + 1)
        self.assertIsNone(add_one._prepared_call)  # type: ignore[attr-defined]

    def test_default_aot_key_repeat_uses_direct_dispatch_cache(self) -> None:
        @helion.aot_kernel(
            config=helion.Config(block_sizes=[64]),
        )
        def aot_add_one(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] + 1
            return out

        x = torch.randn(64, device=DEVICE)
        torch.testing.assert_close(aot_add_one(x), x + 1)
        self._assert_aot_repeat_uses_direct_dispatch_cache(aot_add_one, (x,), x + 1)

    def test_omitted_default_aot_repeat_uses_direct_dispatch_cache(self) -> None:
        def key(x: torch.Tensor, _value: float = 1.0) -> int:
            return x.size(0)

        @helion.aot_kernel(
            config=helion.Config(block_sizes=[64]),
            key=key,
        )
        def aot_add_value(x: torch.Tensor, value: float = 1.0) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] + value
            return out

        x = torch.randn(64, device=DEVICE)
        torch.testing.assert_close(aot_add_value(x), x + 1)
        self._assert_aot_repeat_uses_direct_dispatch_cache(aot_add_value, (x,), x + 1)

    def test_omitted_specialized_default_uses_prepared_call(self) -> None:
        @helion.kernel(
            static_shapes=True,
            config=helion.Config(block_sizes=[64]),
        )
        def add_default(x: torch.Tensor, value: int = 2) -> torch.Tensor:
            value = hl.specialize(value)
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] + value
            return out

        x = torch.randn(64, device=DEVICE)
        torch.testing.assert_close(add_default(x), x + 2)
        self.assertIsNotNone(add_default._prepared_call)  # type: ignore[attr-defined]

        with patch.object(
            add_default,
            "_fast_dispatch_key_and_guards",
            side_effect=AssertionError("prepared call rebuilt its dispatch key"),
        ):
            torch.testing.assert_close(add_default(x), x + 2)

    def test_user_key_aot_repeat_uses_direct_dispatch_cache(self) -> None:
        calls = 0

        def key(x: torch.Tensor) -> int:
            nonlocal calls
            calls += 1
            return x.size(0)

        @helion.aot_kernel(
            config=helion.Config(block_sizes=[64]),
            key=key,
        )
        def user_key_aot_add_one(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] + 1
            return out

        x = torch.randn(64, device=DEVICE)
        torch.testing.assert_close(user_key_aot_add_one(x), x + 1)

        calls = 0
        self._assert_aot_repeat_uses_direct_dispatch_cache(
            user_key_aot_add_one, (x,), x + 1
        )
        self.assertEqual(calls, 1)

    def test_aot_late_specialization_repeat_uses_dispatch_generation(self) -> None:
        aot_scale = _make_aot_scale()

        class ForbiddenLock:
            def __enter__(self) -> None:
                raise AssertionError("stable AOT hit acquired the bind lock")

            def __exit__(self, *args: object) -> None:
                raise AssertionError("stable AOT hit exited the bind lock")

        x = torch.randn(64, device=DEVICE)
        torch.testing.assert_close(aot_scale(x, 2), x * 2)
        self.assertTrue(aot_scale._has_specialization_extras)  # type: ignore[attr-defined]

        bound = next(iter(aot_scale._dispatch_cache.values()))  # type: ignore[attr-defined]
        self.assertEqual(
            bound._dispatch_generation,
            aot_scale._specialization_generation,  # type: ignore[attr-defined]
        )
        calls = [0, 0]

        def tensor_size(values: Sequence[object]) -> int:
            calls[0] += 1
            return _tensor_size(values)

        def scalar_value(values: Sequence[object]) -> int:
            calls[1] += 1
            return cast("int", values[1])

        aot_scale._extend_bound_kernel_specializations(  # type: ignore[attr-defined]
            bound,
            bound._base_spec_key,
            [tensor_size, scalar_value],
            (x, 2),
        )
        torch.testing.assert_close(aot_scale(x, 2), x * 2)
        self.assertEqual(
            bound._dispatch_generation,
            aot_scale._specialization_generation,  # type: ignore[attr-defined]
        )
        calls[:] = [0, 0]
        with (
            patch.object(
                aot_scale,
                "_key_fn",
                wraps=aot_scale._key_fn,  # type: ignore[attr-defined]
            ) as key_fn,
            patch.object(
                aot_scale,
                "_prepare_dispatch_entry",
                side_effect=AssertionError("stable AOT hit re-prepared dispatch"),
            ),
            patch.object(
                aot_scale,
                "_bind",
                side_effect=AssertionError("stable AOT hit rebound the kernel"),
            ),
            patch.object(aot_scale, "_bind_lock", ForbiddenLock()),
        ):
            torch.testing.assert_close(aot_scale(x, 2), x * 2)

        key_fn.assert_called_once_with(x, 2)
        self.assertEqual(calls, [1, 1])

    def test_omitted_default_aot_specializations_follow_canonical_schema(
        self,
    ) -> None:
        @helion.aot_kernel(
            config=helion.Config(block_sizes=[64]),
        )
        def aot_add_default(x: torch.Tensor, value: int = 1) -> torch.Tensor:
            value = hl.specialize(value)
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] + value
            return out

        x = torch.randn(64, device=DEVICE)
        torch.testing.assert_close(aot_add_default(x, 1), x + 1)
        bound = next(iter(aot_add_default._dispatch_cache.values()))  # type: ignore[attr-defined]

        def default_value(values: Sequence[object]) -> int:
            return cast("int", values[1])

        # The raw omitted-default alias does not exist yet. Its first bind must
        # still include this extension and normalize values for every extractor.
        aot_add_default._extend_bound_kernel_specializations(  # type: ignore[attr-defined]
            bound,
            bound._base_spec_key,
            [default_value],
            (x, 1),
        )
        torch.testing.assert_close(aot_add_default(x), x + 1)

        with (
            patch.object(
                aot_add_default,
                "normalize_args",
                side_effect=AssertionError("stable AOT hit normalized defaults"),
            ),
            patch.object(
                aot_add_default,
                "_prepare_dispatch_entry",
                side_effect=AssertionError("stable AOT hit re-prepared dispatch"),
            ),
        ):
            torch.testing.assert_close(aot_add_default(x), x + 1)

        def first_value(values: Sequence[object]) -> float:
            return float(cast("torch.Tensor", values[0])[0].item())

        def last_value(values: Sequence[object]) -> float:
            return float(cast("torch.Tensor", values[0])[-1].item())

        # Consecutive extensions occur before the evicted raw alias is rebound.
        # The persistent proxy must pick up both additions.
        aot_add_default._extend_bound_kernel_specializations(  # type: ignore[attr-defined]
            bound,
            bound._base_spec_key,
            [first_value],
            (x, 1),
        )
        aot_add_default._extend_bound_kernel_specializations(  # type: ignore[attr-defined]
            bound,
            bound._base_spec_key,
            [last_value],
            (x, 1),
        )

        raw_bound = aot_add_default.bind((x,))
        x[0] = x[0] + 1
        first_changed_bound = aot_add_default.bind((x,))
        self.assertIsNot(first_changed_bound, raw_bound)
        x[-1] = x[-1] + 1
        self.assertIsNot(aot_add_default.bind((x,)), first_changed_bound)
        torch.testing.assert_close(aot_add_default(x), x + 1)
        with patch.object(
            aot_add_default,
            "_prepare_dispatch_entry",
            side_effect=AssertionError("extended omitted-default hit re-prepared"),
        ):
            torch.testing.assert_close(aot_add_default(x), x + 1)

    def test_compiler_binds_are_isolated_from_eager_caches(self) -> None:
        @helion.kernel(
            static_shapes=True,
            config=helion.Config(block_sizes=[64]),
        )
        def add_default(x: torch.Tensor, value: int = 1) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] + value
            return out

        x = torch.zeros(64, device=DEVICE)
        bound = add_default.bind((x, 1))
        shared_state = (
            tuple(add_default._bound_kernels.items()),  # type: ignore[attr-defined]
            tuple(add_default._specialization_aliases.items()),  # type: ignore[attr-defined]
            tuple(add_default._specialize_extra.items()),  # type: ignore[attr-defined]
        )
        with patch.object(torch.compiler, "is_compiling", return_value=True):
            isolated = add_default.bind((x,))
        self.assertIsNot(isolated, bound)
        self.assertFalse(isolated._cache_managed)
        output_spec = infer_output_spec(add_default, (x, 1))
        self.assertEqual(output_spec["leaf_specs"][0]["shape"], [64])
        self.assertEqual(
            (
                tuple(add_default._bound_kernels.items()),  # type: ignore[attr-defined]
                tuple(add_default._specialization_aliases.items()),  # type: ignore[attr-defined]
                tuple(add_default._specialize_extra.items()),  # type: ignore[attr-defined]
            ),
            shared_state,
        )

    def test_isolated_bind_cache_key_is_read_only(self) -> None:
        scale = _make_scale()
        x = torch.randn(64, device=DEVICE)

        bound = scale._bind_isolated((x, 2))  # type: ignore[attr-defined]
        self.assertFalse(bound._cache_managed)
        scale._create_bound_kernel_cache_key(  # type: ignore[attr-defined]
            bound,
            (x, 2),
            bound._base_spec_key,
        )
        torch.testing.assert_close(bound(x, 2), x * 2)

        self.assertFalse(scale._bound_kernels)  # type: ignore[attr-defined]
        self.assertFalse(scale._dispatch_cache)  # type: ignore[attr-defined]
        self.assertFalse(scale._specialize_extra)  # type: ignore[attr-defined]

    def test_reset_rediscovers_conditional_specialization_schema(self) -> None:
        global _RESET_SPECIALIZATION_USES_X

        @helion.kernel(
            static_shapes=False,
            config=helion.Config(block_sizes=[64]),
        )
        def conditional_scale(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            selected = _select_reset_specialization_tensor(x, y)
            value = hl.specialize(selected.size(0))
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] + value
            return out

        x32 = torch.randn(32, device=DEVICE)
        x48 = torch.randn(48, device=DEVICE)
        y64 = torch.randn(64, device=DEVICE)
        try:
            _RESET_SPECIALIZATION_USES_X = False
            old = conditional_scale.bind((x32, y64))
            signature = old._base_spec_key
            old_extractors = conditional_scale._specialize_extra[signature]  # type: ignore[attr-defined]
            old_results = tuple(fn((x32, y64)) for fn in old_extractors)
            self.assertEqual(old_results[0], 64)

            conditional_scale.reset()
            _RESET_SPECIALIZATION_USES_X = True
            first = conditional_scale.bind((x32, y64))
            new_extractors = conditional_scale._specialize_extra[signature]  # type: ignore[attr-defined]
            self.assertEqual(
                tuple(fn((x32, y64)) for fn in new_extractors),
                (32, *old_results[1:]),
            )

            second = conditional_scale.bind((x48, y64))
            self.assertEqual(first._base_spec_key, second._base_spec_key)
            self.assertIsNot(first, second)
            self.assertEqual(len(conditional_scale._bound_kernels), 2)  # type: ignore[attr-defined]
        finally:
            _RESET_SPECIALIZATION_USES_X = False
            conditional_scale.reset()

    def test_stale_bound_does_not_republish_schema_after_reset(self) -> None:
        scale = _make_scale()
        x = torch.randn(64, device=DEVICE)
        torch.testing.assert_close(scale(x, 2), x * 2)
        stale_bound = scale._prepared_call.bound  # type: ignore[attr-defined]
        signature = stale_bound._base_spec_key
        original_results = tuple(fn((x, 2)) for fn in stale_bound._specialize_extra())
        self.assertEqual(original_results[0], 2)

        scale.reset()
        cache_key = scale._create_bound_kernel_cache_key(  # type: ignore[attr-defined]
            stale_bound,
            (x, 2),
            signature,
        )

        self.assertEqual(cache_key.extra_results, original_results)
        self.assertFalse(scale._specialize_extra)  # type: ignore[attr-defined]
        self.assertFalse(scale._has_specialization_extras)  # type: ignore[attr-defined]

    def test_reset_preserves_inflight_omitted_default_alias(self) -> None:
        @helion.kernel(
            static_shapes=True,
            config=helion.Config(block_sizes=[64]),
        )
        def add_default(x: torch.Tensor, value: int = 2) -> torch.Tensor:
            value = hl.specialize(value)
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] + value
            return out

        x = torch.randn(64, device=DEVICE)
        add_default.bind((x, 2))
        add_default.bind((x,))
        signature = add_default._base_specialization_key((x,))  # type: ignore[attr-defined]
        alias = add_default._specialization_aliases[signature]  # type: ignore[attr-defined]
        alias_type = type(alias)
        original_call = alias_type.__call__
        alias_entered = threading.Event()
        release_alias = threading.Event()

        def blocking_call(current, values):
            alias_entered.set()
            self.assertTrue(release_alias.wait(5))
            return original_call(current, values)

        with (
            patch.object(alias_type, "__call__", new=blocking_call),
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            key = pool.submit(
                add_default._get_bound_kernel_cache_key,  # type: ignore[attr-defined]
                (x,),
                signature,
            )
            try:
                self.assertTrue(alias_entered.wait(5))
                add_default.reset()
            finally:
                release_alias.set()
            self.assertIsNone(key.result(timeout=5))

        self.assertFalse(add_default._specialize_extra)  # type: ignore[attr-defined]
        self.assertFalse(add_default._specialization_aliases)  # type: ignore[attr-defined]

    def test_isolated_bind_rejects_too_many_args_without_caching(self) -> None:
        add_one = _make_add_one()
        x = torch.empty(1, device=DEVICE)

        with self.assertRaisesRegex(
            TypeError,
            r"Too many arguments passed to the kernel, expected: 1 got: 2\.",
        ):
            add_one._bind_isolated((x, x))

        self.assertFalse(add_one._bound_kernels)

    @unittest.skipUnless(
        supports_torch_compile_template_lowering(),
        "requires Helion's Inductor template lowering",
    )
    def test_inductor_lowering_bind_does_not_wait_for_bind_lock(self) -> None:
        from helion._compiler._inductor.template_buffer import _bind_kernel_for_lowering

        add_one = _make_add_one()
        x = torch.randn(64, device=DEVICE)
        isolated_bound = add_one._bind_isolated((x,))
        self.assertFalse(isolated_bound._cache_managed)
        lock_held = threading.Event()
        release_lock = threading.Event()

        def hold_bind_lock() -> None:
            with add_one._bind_lock:
                lock_held.set()
                self.assertTrue(release_lock.wait(5))

        with (
            patch.object(
                add_one,
                "_bind_isolated",
                return_value=isolated_bound,
            ) as isolated_bind,
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            holder = pool.submit(hold_bind_lock)
            self.assertTrue(lock_held.wait(5))
            binding = pool.submit(_bind_kernel_for_lowering, add_one, (x,))
            try:
                self.assertIs(binding.result(timeout=2), isolated_bound)
            finally:
                release_lock.set()
            holder.result(timeout=5)
            isolated_bind.assert_called_once_with((x,))

        self.assertFalse(add_one._bound_kernels)

        managed_bound = _bind_kernel_for_lowering(add_one, (x,))
        self.assertTrue(managed_bound._cache_managed)
        self.assertIn(managed_bound, add_one._bound_kernels.values())

    def test_a_retained_selection_is_read_without_the_bind_lock(self) -> None:
        # A lowering of Inductor reads it with Dynamo's compile lock held, for which
        # an eager bind may wait that holds this one.
        add_one = _make_add_one()
        add_one.settings.force_autotune = False
        bound = add_one._bind_isolated((torch.randn(64, device=DEVICE),))
        bound.set_config(bound.config_spec.default_config())
        lock_held, release_lock = threading.Event(), threading.Event()

        def hold_bind_lock() -> None:
            with add_one._bind_lock:
                lock_held.set()
                self.assertTrue(release_lock.wait(5))

        with (
            patch.dict(os.environ, {"HELION_SKIP_CACHE": "0"}),
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            holder = pool.submit(hold_bind_lock)
            self.assertTrue(lock_held.wait(5))
            try:
                pool.submit(bound._remember_fresh_selection, "key").result(timeout=2)
                # It warns once that it cannot keep the selection.
                with patch.object(bound.env, "requires_fresh_binding", True):
                    pool.submit(bound._remember_fresh_selection, None).result(timeout=2)
                with patch.object(type(bound), "_fresh_selection_key", "key"):
                    selection = pool.submit(bound._retained_fresh_selection)
                    kept = selection.result(timeout=2)
                    self.assertEqual(kept, bound._config_in_place)
            finally:
                release_lock.set()
            holder.result(timeout=5)
        add_one.reset()
        self.assertFalse(add_one._fresh_selections)

    def test_cache_key_generation_preserves_late_specializations(self) -> None:
        scale = _make_scale()
        x = torch.randn(64, device=DEVICE)
        torch.testing.assert_close(scale(x, 2), x * 2)
        prepared = scale._prepared_call
        assert prepared is not None
        bound = prepared.bound
        original_results = tuple(fn((x, 2)) for fn in bound._specialize_extra())
        self.assertEqual(original_results[0], 2)
        signature = bound._base_spec_key
        scale._extend_bound_kernel_specializations(
            bound,
            signature,
            [_tensor_size],
            (x, 2),
        )
        schema = tuple(scale._specialize_extra[signature])
        self.assertLess(len(bound._specialize_extra()), len(schema))

        cache_key = scale._create_bound_kernel_cache_key(
            bound,
            (x, 2),
            signature,
        )

        self.assertEqual(tuple(scale._specialize_extra[signature]), schema)
        self.assertEqual(cache_key.extra_results, (*original_results, 64))

    def test_cache_key_generation_waits_for_specialization_extension(self) -> None:
        scale = _make_scale()
        x = torch.randn(64, device=DEVICE)
        torch.testing.assert_close(scale(x, 2), x * 2)
        prepared = scale._prepared_call
        assert prepared is not None
        bound = prepared.bound
        original_results = tuple(fn((x, 2)) for fn in bound._specialize_extra())
        self.assertEqual(original_results[0], 2)
        signature = bound._base_spec_key
        extension_entered = threading.Event()
        release_extension = threading.Event()
        key_lock_attempted = threading.Event()
        lock = threading.Lock()

        class TrackedLock:
            def __enter__(self) -> Self:
                if lock.locked():
                    key_lock_attempted.set()
                lock.acquire()
                return self

            def __exit__(
                self,
                exc_type: object,
                exc_value: object,
                traceback: object,
            ) -> None:
                lock.release()

        def blocking_size(values: Sequence[object]) -> int:
            extension_entered.set()
            self.assertTrue(release_extension.wait(5))
            return _tensor_size(values)

        with (
            patch.object(scale, "_specialize_extra_lock", TrackedLock()),
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            extension = pool.submit(
                scale._extend_bound_kernel_specializations,
                bound,
                signature,
                [blocking_size],
                (x, 2),
            )
            cache_key = None
            try:
                self.assertTrue(extension_entered.wait(5))
                cache_key = pool.submit(
                    scale._create_bound_kernel_cache_key,
                    bound,
                    (x, 2),
                    signature,
                )
                self.assertTrue(key_lock_attempted.wait(5))
                self.assertFalse(cache_key.done())
            finally:
                release_extension.set()

            self.assertTrue(extension.result(timeout=5))
            assert cache_key is not None
            result = cache_key.result(timeout=5)

        self.assertEqual(result.extra_results, (*original_results, 64))

    def test_cache_key_generation_retries_after_specialization_extension(self) -> None:
        scale = _make_scale()
        x = torch.randn(64, device=DEVICE)
        torch.testing.assert_close(scale(x, 2), x * 2)
        prepared = scale._prepared_call
        assert prepared is not None
        bound = prepared.bound
        original_results = tuple(fn((x, 2)) for fn in bound._specialize_extra())
        self.assertEqual(original_results[0], 2)
        signature = bound._base_spec_key
        key_entered = threading.Event()
        release_key = threading.Event()
        key_thread_id: int | None = None

        def blocking_value(values: Sequence[object]) -> int:
            nonlocal key_thread_id
            if key_thread_id is None:
                key_thread_id = threading.get_ident()
                key_entered.set()
            if threading.get_ident() == key_thread_id:
                self.assertTrue(release_key.wait(5))
            return cast("int", values[1])

        # Preserve the backend's cache-key-backed runtime facts.
        original_schema = scale._specialize_extra[signature]
        scale._specialize_extra[signature] = [blocking_value, *original_schema[1:]]
        with ThreadPoolExecutor(max_workers=2) as pool:
            cache_key = pool.submit(
                scale._create_bound_kernel_cache_key,
                bound,
                (x, 2),
                signature,
            )
            try:
                self.assertTrue(key_entered.wait(5))
                extension = pool.submit(
                    scale._extend_bound_kernel_specializations,
                    bound,
                    signature,
                    [_tensor_size],
                    (x, 2),
                )
                self.assertTrue(extension.result(timeout=5))
                self.assertFalse(cache_key.done())
            finally:
                release_key.set()

            result = cache_key.result(timeout=5)

        self.assertEqual(result.extra_results, (*original_results, 64))

    def test_specialization_key_retries_after_specialization_extension(self) -> None:
        scale = _make_scale()
        x = torch.randn(64, device=DEVICE)
        torch.testing.assert_close(scale(x, 2), x * 2)
        prepared = scale._prepared_call
        assert prepared is not None
        bound = prepared.bound
        original_results = tuple(fn((x, 2)) for fn in bound._specialize_extra())
        self.assertEqual(original_results[0], 2)
        signature = bound._base_spec_key
        key_entered = threading.Event()
        release_key = threading.Event()
        key_thread_id: int | None = None

        def blocking_value(values: Sequence[object]) -> int:
            nonlocal key_thread_id
            if key_thread_id is None:
                key_thread_id = threading.get_ident()
                key_entered.set()
            if threading.get_ident() == key_thread_id:
                self.assertTrue(release_key.wait(5))
            return cast("int", values[1])

        # Preserve the backend's cache-key-backed runtime facts.
        original_schema = scale._specialize_extra[signature]
        scale._specialize_extra[signature] = [blocking_value, *original_schema[1:]]
        with ThreadPoolExecutor(max_workers=2) as pool:
            specialization_key = pool.submit(scale.specialization_key, (x, 2))
            try:
                self.assertTrue(key_entered.wait(5))
                extension = pool.submit(
                    scale._extend_bound_kernel_specializations,
                    bound,
                    signature,
                    [_tensor_size],
                    (x, 2),
                )
                self.assertTrue(extension.result(timeout=5))
                self.assertFalse(specialization_key.done())
            finally:
                release_key.set()

            result = specialization_key.result(timeout=5)

        self.assertEqual(result[-len(original_results) - 1 :], (*original_results, 64))

    def test_cache_key_generation_does_not_wait_for_bind_lock(self) -> None:
        scale = _make_scale()
        x = torch.randn(64, device=DEVICE)
        torch.testing.assert_close(scale(x, 2), x * 2)
        prepared = scale._prepared_call
        assert prepared is not None
        bound = prepared.bound
        original_results = tuple(fn((x, 2)) for fn in bound._specialize_extra())
        self.assertEqual(original_results[0], 2)
        lock_held = threading.Event()
        release_lock = threading.Event()

        def hold_bind_lock() -> None:
            with scale._bind_lock:
                lock_held.set()
                self.assertTrue(release_lock.wait(5))

        with ThreadPoolExecutor(max_workers=2) as pool:
            holder = pool.submit(hold_bind_lock)
            self.assertTrue(lock_held.wait(5))
            cache_key = pool.submit(
                scale._create_bound_kernel_cache_key,
                bound,
                (x, 2),
                bound._base_spec_key,
            )
            try:
                result = cache_key.result(timeout=2)
            finally:
                release_lock.set()
            holder.result(timeout=5)

        self.assertEqual(result.extra_results, original_results)

    def test_stale_keyed_dispatch_generation_is_rebuilt(self) -> None:
        aot_scale = _make_aot_scale()
        x = torch.randn(64, device=DEVICE)
        torch.testing.assert_close(aot_scale(x, 2), x * 2)
        bound = next(iter(aot_scale._dispatch_cache.values()))  # type: ignore[attr-defined]
        stale_entry = aot_scale._fast_dispatch_key_and_guards((x, 2))  # type: ignore[attr-defined]
        assert stale_entry is not None
        with aot_scale._bind_lock:  # type: ignore[attr-defined]
            aot_scale._specialization_generation += 1  # type: ignore[attr-defined]
        self.assertIsNone(  # type: ignore[attr-defined]
            aot_scale._prepare_dispatch_entry((x, 2), bound, stale_entry)
        )

        with patch.object(
            aot_scale,
            "_prepare_dispatch_entry",
            wraps=aot_scale._prepare_dispatch_entry,  # type: ignore[attr-defined]
        ) as prepare:
            torch.testing.assert_close(aot_scale(x, 2), x * 2)

        prepare.assert_called_once()
        self.assertEqual(  # type: ignore[attr-defined]
            bound._dispatch_generation,
            aot_scale._specialization_generation,
        )

        with patch.object(
            aot_scale,
            "_prepare_dispatch_entry",
            side_effect=AssertionError("rebuilt generation was not reused"),
        ):
            torch.testing.assert_close(aot_scale(x, 2), x * 2)

        aot_scale.reset()
        self.assertNotEqual(
            bound._dispatch_generation,
            aot_scale._specialization_generation,  # type: ignore[attr-defined]
        )

    def test_warm_keyed_launch_skips_base_specialization_key(self) -> None:
        aot_scale = _make_aot_scale()
        x = torch.randn(64, device=DEVICE)
        torch.testing.assert_close(aot_scale(x, 2), x * 2)
        self.assertTrue(aot_scale._has_specialization_extras)  # type: ignore[attr-defined]
        torch.testing.assert_close(aot_scale(x, 2), x * 2)
        with patch.object(
            aot_scale,
            "_base_specialization_key",
            side_effect=AssertionError("warm keyed launch rebuilt the base key"),
        ):
            for value in (2, 2):
                torch.testing.assert_close(aot_scale(x, value), x * value)

    def test_keyed_dispatch_reevaluates_only_per_call_extractors(self) -> None:
        aot_scale = _make_aot_scale()
        x = torch.randn(64, device=DEVICE)
        torch.testing.assert_close(aot_scale(x, 2), x * 2)
        bound = next(iter(aot_scale._dispatch_cache.values()))  # type: ignore[attr-defined]
        self.assertTrue(aot_scale._fast_dispatch_schemas)  # type: ignore[attr-defined]
        calls = [0, 0]

        def tensor_size(values: Sequence[object]) -> int:
            calls[0] += 1
            return _tensor_size(values)

        def scalar_value(values: Sequence[object]) -> int:
            calls[1] += 1
            return cast("int", values[1])

        aot_scale._extend_bound_kernel_specializations(  # type: ignore[attr-defined]
            bound,
            bound._base_spec_key,
            [
                kernel_module.PreparedMetadataSpecializationExtractor(tensor_size),
                scalar_value,
            ],
            (x, 2),
        )
        # The extension retires every memoized schema.
        self.assertFalse(aot_scale._fast_dispatch_schemas)  # type: ignore[attr-defined]
        torch.testing.assert_close(aot_scale(x, 2), x * 2)
        torch.testing.assert_close(aot_scale(x, 2), x * 2)
        # (The AOT key holds the scalar, so only value 2 has this schema.)
        for value in (2, 2, 2):
            calls[:] = [0, 0]
            with patch.object(
                aot_scale,
                "_base_specialization_key",
                side_effect=AssertionError("keyed hit rebuilt the base key"),
            ):
                key = aot_scale._fast_dispatch_key((x, value))  # type: ignore[attr-defined]
            self.assertEqual(calls, [0, 1])
            assert key is not None
            self.assertEqual(
                key,
                aot_scale._fast_dispatch_key(  # type: ignore[attr-defined]
                    (x, value),
                    signature=aot_scale._base_specialization_key((x, value)),  # type: ignore[attr-defined]
                ),
            )
            torch.testing.assert_close(aot_scale(x, value), x * value)

    def test_keyed_specialized_scalars_dispatch_to_distinct_bounds(self) -> None:
        @helion.kernel(
            static_shapes=False,
            config=helion.Config(block_sizes=[64]),
            key=lambda x, value: x.size(0) > 32,
        )
        def keyed_scale(x: torch.Tensor, value: int) -> torch.Tensor:
            value = hl.specialize(value)
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] * value
            return out

        x = torch.randn(64, device=DEVICE)
        for _ in range(3):
            for value in (2, 3):
                torch.testing.assert_close(keyed_scale(x, value), x * value)
        keys = {
            value: keyed_scale._fast_dispatch_key((x, value))  # type: ignore[attr-defined]
            for value in (2, 3)
        }
        self.assertIsNot(
            keyed_scale._dispatch_cache[keys[2]],  # type: ignore[attr-defined]
            keyed_scale._dispatch_cache[keys[3]],  # type: ignore[attr-defined]
        )
        # Both values share one exact prefix, hence one memoized schema whose
        # specialized value is re-read on every call.
        self.assertEqual(keys[2][:-1], keys[3][:-1])
        self.assertEqual(len(keyed_scale._fast_dispatch_schemas), 1)  # type: ignore[attr-defined]

    def test_specialization_changes_retire_fast_dispatch_schemas(self) -> None:
        aot_scale = _make_aot_scale()
        x = torch.randn(64, device=DEVICE)
        torch.testing.assert_close(aot_scale(x, 2), x * 2)
        torch.testing.assert_close(aot_scale(x, 2), x * 2)
        self.assertTrue(aot_scale._fast_dispatch_schemas)  # type: ignore[attr-defined]
        bound = next(iter(aot_scale._dispatch_cache.values()))  # type: ignore[attr-defined]
        params = tuple(aot_scale.signature.parameters)
        size = kernel_module.sympy.Symbol("x_size0", integer=True)
        fact = kernel_module.PreparedMetadataSpecializationExtractor(
            kernel_module._GuardedInputFact(
                size,
                kernel_module.sympy.Integer(1),
                (
                    (
                        size,
                        kernel_module.TensorPropertySource(
                            kernel_module.LocalSource("x"),
                            kernel_module.TensorProperty.SIZE,
                            0,
                        ),
                    ),
                ),
                False,
                False,
                params,
            )
        )
        aot_scale._publish_guard_facts(bound, [fact])  # type: ignore[attr-defined]
        self.assertFalse(aot_scale._fast_dispatch_schemas)  # type: ignore[attr-defined]
        torch.testing.assert_close(aot_scale(x, 2), x * 2)
        torch.testing.assert_close(aot_scale(x, 2), x * 2)
        (schema,) = aot_scale._fast_dispatch_schemas.values()  # type: ignore[attr-defined]
        self.assertIn(fact, schema.extra_fns)
        aot_scale.reset()
        self.assertFalse(aot_scale._fast_dispatch_schemas)  # type: ignore[attr-defined]
        torch.testing.assert_close(aot_scale(x, 3), x * 3)

    def test_new_signature_keys_specialized_values_after_warm_signature(
        self,
    ) -> None:
        """A signature first seen once another has published extras looks up
        its schema before its own first bind publishes it; the memo must not
        keep that miss, or its ``hl.specialize``'d values share one kernel."""
        for static_shapes in (True, False):
            for keyed in (False, True):
                settings: dict[str, object] = {
                    "static_shapes": static_shapes,
                    "config": helion.Config(block_sizes=[64]),
                }
                if keyed:
                    settings["key"] = lambda x, value: 0

                @helion.kernel(**settings)
                def scale(x: torch.Tensor, value: int) -> torch.Tensor:
                    value = hl.specialize(value)
                    out = torch.empty_like(x)
                    for tile in hl.tile(x.size(0)):
                        out[tile] = x[tile] * value
                    return out

                with self.subTest(static_shapes=static_shapes, keyed=keyed):
                    a = torch.randn(64, device=DEVICE)
                    # A new signature under either shape setting.
                    b = torch.randn(128, device=DEVICE, dtype=torch.float16)
                    for _ in range(2):
                        torch.testing.assert_close(scale(a, 2), a * 2)
                    for value in (2, 3, 2, 3):
                        torch.testing.assert_close(scale(b, value), b * value)

    def test_omitted_default_alias_implied_by_metadata_leaves_prepared_hits(
        self,
    ) -> None:
        """An omitted-default call keys the canonical signature's broadcast
        guard facts through its alias.  They read only sizes, which the
        prepared argument guard pins, so a prepared hit re-checks none of
        them (only canonical extractors exact metadata does not imply, such
        as CuTe's pointer-alignment classifier), while the size-1 and full
        bias shapes keep separate kernels."""

        @helion.kernel(
            static_shapes=False,
            config=helion.Config(block_sizes=[1, 8, 16]),
        )
        def add_bias(
            x: torch.Tensor, bias: torch.Tensor, scale: float = 1.0
        ) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] + bias[tile] * scale
            return out

        x = torch.randn(4, 8, 16, device=DEVICE)
        for bias_shape in ((4, 8, 16), (1, 8, 16)) * 3:
            bias = torch.randn(bias_shape, device=DEVICE)
            torch.testing.assert_close(add_bias(x, bias), x + bias)
            prepared = add_bias._prepared_call  # type: ignore[attr-defined]
            assert prepared is not None
            for guard, _expected in prepared._extra_guards:
                self.assertIsInstance(guard, kernel_module._SpecializationAliasDispatch)
                for _index, extractor in guard.per_call:  # type: ignore[attr-defined]
                    self.assertFalse(
                        kernel_module._implied_by_exact_metadata(extractor)
                    )
            with patch.object(
                add_bias,
                "_fast_dispatch_key_and_guards",
                side_effect=AssertionError("prepared call missed"),
            ):
                torch.testing.assert_close(add_bias(x, bias), x + bias)
        (alias,) = add_bias._specialization_aliases.values()  # type: ignore[attr-defined]
        self.assertTrue(alias.schemas[alias.canonical_signature])
        self.assertIn([alias], add_bias._specialize_extra.values())  # type: ignore[attr-defined]

    def test_storage_offset_guard_fact_stays_on_prepared_hits(self) -> None:
        """Neither Dynamo's tensor checks nor the Python argument checks pin a
        storage offset, so a guard fact over one is re-checked on every
        prepared hit."""

        @helion.kernel(static_shapes=False, config=helion.Config(block_sizes=[64]))
        def add_one(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] + 1
            return out

        storage = torch.randn(144, device=DEVICE)
        zero, offset = storage[:128], storage[16:]
        torch.testing.assert_close(add_one(zero), zero + 1)
        offset_symbol = kernel_module.sympy.Symbol("x_offset", integer=True)
        fact = kernel_module.PreparedMetadataSpecializationExtractor(
            kernel_module._GuardedInputFact(
                offset_symbol,
                kernel_module.sympy.Integer(0),
                (
                    (
                        offset_symbol,
                        kernel_module.TensorPropertySource(
                            kernel_module.LocalSource("x"),
                            kernel_module.TensorProperty.STORAGE_OFFSET,
                        ),
                    ),
                ),
                False,
                True,
                tuple(add_one.signature.parameters),
            )
        )
        add_one._publish_guard_facts(add_one.bind((zero,)), [fact])  # type: ignore[attr-defined]
        for _ in range(2):
            torch.testing.assert_close(add_one(zero), zero + 1)
        prepared = add_one._prepared_call  # type: ignore[attr-defined]
        assert prepared is not None
        self.assertEqual(prepared._extra_guards, ((fact, True),))
        self.assertTrue(prepared.matches(add_one, (zero,)))
        self.assertFalse(prepared.matches(add_one, (offset,)))
        offset_bound = add_one.bind((offset,))
        self.assertIsNot(offset_bound, prepared.bound)
        torch.testing.assert_close(add_one(offset), offset + 1)
        offset_key = add_one._fast_dispatch_key((offset,))  # type: ignore[attr-defined]
        self.assertIs(add_one._dispatch_cache[offset_key], offset_bound)  # type: ignore[attr-defined]

    def test_distributed_aot_late_specialization_stays_locked(self) -> None:
        aot_scale = _make_aot_scale(distributed=True)
        x = torch.randn(64, device=DEVICE)
        torch.testing.assert_close(aot_scale(x, 2), x * 2)
        bound = next(iter(aot_scale._dispatch_cache.values()))  # type: ignore[attr-defined]
        self.assertIsNone(bound._dispatch_generation)

        with patch.object(
            aot_scale,
            "_prepare_dispatch_entry",
            wraps=aot_scale._prepare_dispatch_entry,  # type: ignore[attr-defined]
        ) as prepare:
            torch.testing.assert_close(aot_scale(x, 2), x * 2)

        prepare.assert_called_once()
        self.assertIsNone(bound._dispatch_generation)

    def test_process_group_aot_dispatch_stays_locked(self) -> None:
        @helion.aot_kernel(
            config=helion.Config(block_sizes=[64]),
            key=lambda _x, _group_name: 0,
        )
        def add_one(x: torch.Tensor, group_name: hl.ProcessGroupName) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] + 1
            return out

        x = torch.randn(64, device=DEVICE)
        torch.testing.assert_close(add_one(x, "unused"), x + 1)
        bound = next(iter(add_one._dispatch_cache.values()))  # type: ignore[attr-defined]
        self.assertIsNone(bound._dispatch_generation)
        with patch.object(
            add_one,
            "_prepare_dispatch_entry",
            wraps=add_one._prepare_dispatch_entry,  # type: ignore[attr-defined]
        ) as prepare:
            torch.testing.assert_close(add_one(x, "unused"), x + 1)

        prepare.assert_called_once()

    def test_compiler_capture_does_not_inspect_eager_dispatch_guards(self) -> None:
        scale = _make_scale()
        x = torch.randn(64, device=DEVICE)
        scale(x, 3)
        self.assertTrue(scale._dispatch_cache)  # type: ignore[attr-defined]
        self.assertTrue(scale._has_specialization_extras)  # type: ignore[attr-defined]

        with (
            patch.object(torch.compiler, "is_compiling", return_value=True),
            patch.object(
                kernel_module._PreparedCall,
                "matches",
                side_effect=AssertionError("capture inspected prepared state"),
            ),
            patch.object(
                scale,
                "_fast_dispatch_key",
                side_effect=AssertionError("capture inspected runtime specialization"),
            ),
        ):
            out = scale(x, 3)
        torch.testing.assert_close(out, x * 3)

    @onlyBackends(["triton"])
    @skipIfTileIR("legacy torch.compile rejects TileIR launch options")
    def test_fullgraph_capture_without_fusion_integration_reuses_warm_dispatch(
        self,
    ) -> None:
        for keyed in (False, True):
            with self.subTest(keyed=keyed):

                @helion.kernel(
                    static_shapes=True,
                    config=helion.Config(block_sizes=[64]),
                    key=(lambda _x: 0) if keyed else None,
                    torch_compile_fusion=False,
                )
                def add_one(x: torch.Tensor) -> torch.Tensor:
                    out = torch.empty_like(x)
                    for tile in hl.tile(x.size(0)):
                        out[tile] = x[tile] + 1
                    return out

                x = torch.randn(64, device=DEVICE)
                torch.testing.assert_close(add_one(x), x + 1)
                self.assertTrue(add_one._dispatch_cache)  # type: ignore[attr-defined]
                self.assertFalse(add_one._has_specialization_extras)  # type: ignore[attr-defined]

                def call(x: torch.Tensor) -> torch.Tensor:
                    return add_one(x)

                with patch(
                    "helion._compiler._dynamo.variables.supports_torch_compile_fusion",
                    return_value=False,
                ):
                    compiled = torch.compile(call, fullgraph=True)
                    torch.testing.assert_close(compiled(x), x + 1)
                    y = torch.randn_like(x)
                    torch.testing.assert_close(compiled(y), y + 1)

    @onlyBackends(["triton"])
    @skipIfTileIR("legacy torch.compile rejects TileIR launch options")
    def test_fullgraph_capture_without_fusion_integration_keeps_warm_keys(
        self,
    ) -> None:
        """Where ``torch.compile`` traces a kernel call inline (a build
        without the fusion entrypoints, a backend whose launch Dynamo
        traces), the dispatch cache is the capture's only warm path and a
        miss takes an isolated bind, which the trace cannot follow: the
        cache keeps every key there, so that a shape warmed in eager mode
        is still captured after more shapes than the bound."""

        @helion.kernel(
            static_shapes=True,
            config=helion.Config(block_sizes=[64]),
            torch_compile_fusion=False,
        )
        def add_one(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] + 1
            return out

        def call(x: torch.Tensor) -> torch.Tensor:
            return add_one(x)

        x = torch.randn(64, device=DEVICE)
        wider = torch.randn(96, device=DEVICE)
        with (
            patch.object(kernel_module, "_DISPATCH_CACHE_SIZE", 1),
            patch.object(
                kernel_module, "supports_torch_compile_fusion", return_value=False
            ),
            patch(
                "helion._compiler._dynamo.variables.supports_torch_compile_fusion",
                return_value=False,
            ),
        ):
            torch.testing.assert_close(add_one(x), x + 1)
            torch.testing.assert_close(add_one(wider), wider + 1)
            compiled = torch.compile(call, fullgraph=True)
            torch.testing.assert_close(compiled(x), x + 1)
            self.assertEqual(len(add_one._dispatch_cache), 2)  # type: ignore[attr-defined]

            # Nor does a hit move its key: between the two steps of a move
            # the key would be missing for a lock-free reader, such as a
            # capture on another thread.
            class _Unmoved(dict[object, object]):
                def pop(self, *args: object) -> object:
                    raise AssertionError("a key was moved")

            add_one._dispatch_cache = _Unmoved(add_one._dispatch_cache)  # type: ignore[attr-defined]
            with add_one._bind_lock:  # type: ignore[attr-defined]
                add_one._prepared_call = None  # type: ignore[attr-defined]
            torch.testing.assert_close(add_one(x), x + 1)
            add_one._dispatch_cache = dict(add_one._dispatch_cache)  # type: ignore[attr-defined]
        # With the fusion entrypoints the bound holds: a store drops the key
        # used longest ago.
        entry = add_one._fast_dispatch_key_and_guards((x,))  # type: ignore[attr-defined]
        assert entry is not None
        self.assertIn(entry.key, add_one._dispatch_cache)  # type: ignore[attr-defined]
        widest = torch.randn(128, device=DEVICE)
        with (
            patch.object(kernel_module, "_DISPATCH_CACHE_SIZE", 1),
            patch.object(
                kernel_module, "supports_torch_compile_fusion", return_value=True
            ),
        ):
            torch.testing.assert_close(add_one(widest), widest + 1)
        self.assertEqual(len(add_one._dispatch_cache), 2)  # type: ignore[attr-defined]
        self.assertNotIn(entry.key, add_one._dispatch_cache)  # type: ignore[attr-defined]

    @onlyBackends(["triton"])
    @skipIfTileIR("legacy torch.compile rejects TileIR launch options")
    def test_fullgraph_capture_without_fusion_integration_with_torch_ops_call(
        self,
    ) -> None:
        # A torch.ops host call makes the cache key read the torch modes
        # (_HostModesTrustedExtractor); capture still reuses the eager binding.
        @helion.kernel(
            static_shapes=True,
            config=helion.Config(block_sizes=[64]),
            torch_compile_fusion=False,
        )
        def add_one_cloned(x: torch.Tensor) -> torch.Tensor:
            x = torch.ops.aten.clone(x)
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] + 1
            return out

        x = torch.randn(64, device=DEVICE)
        torch.testing.assert_close(add_one_cloned(x), x + 1)
        self.assertTrue(add_one_cloned._has_specialization_extras)  # type: ignore[attr-defined]

        def call(x: torch.Tensor) -> torch.Tensor:
            return add_one_cloned(x)

        with patch(
            "helion._compiler._dynamo.variables.supports_torch_compile_fusion",
            return_value=False,
        ):
            compiled = torch.compile(call, fullgraph=True)
            torch.testing.assert_close(compiled(x), x + 1)
            # A torch.device context is trusted in eager and under capture.
            with torch.device(DEVICE):
                torch.testing.assert_close(compiled(x), x + 1)

    @onlyBackends(["triton"])
    @skipIfTileIR("legacy torch.compile rejects TileIR launch options")
    def test_fullgraph_capture_without_fusion_integration_keeps_metadata_guards(
        self,
    ) -> None:
        @helion.kernel(
            static_shapes=False,
            config=helion.Config(block_sizes=[64]),
            torch_compile_fusion=False,
        )
        def add_size(x: torch.Tensor, bias: float = 1.0) -> torch.Tensor:
            size = hl.specialize(x.size(0))
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] + size + bias
            return out

        inputs = [torch.randn(size, device=DEVICE) for size in (64, 96)]
        for x in inputs:
            torch.testing.assert_close(add_size(x), x + x.numel() + 1)
        self.assertTrue(add_size._has_specialization_extras)  # type: ignore[attr-defined]
        self.assertTrue(add_size._specialization_aliases)  # type: ignore[attr-defined]

        def call(x: torch.Tensor) -> torch.Tensor:
            return add_size(x)

        with patch(
            "helion._compiler._dynamo.variables.supports_torch_compile_fusion",
            return_value=False,
        ):
            compiled = torch.compile(call, fullgraph=True, dynamic=False)
            for x in inputs:
                torch.testing.assert_close(compiled(x), x + x.numel() + 1)

    @unittest.skipUnless(
        torch_compile_captures_kernel_hop(_get_backend()),
        "requires torch.compile to capture the kernel as the Helion HOP",
    )
    def test_fullgraph_capture_preserves_eager_caches(self) -> None:
        @helion.kernel(
            static_shapes=True,
            config=helion.Config(block_sizes=[64]),
        )
        def add_default(x: torch.Tensor, value: int = 1) -> torch.Tensor:
            value = hl.specialize(value)
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] + value
            return out

        def snapshot() -> tuple[object, ...]:
            return (
                tuple(add_default._bound_kernels.items()),  # type: ignore[attr-defined]
                tuple(add_default._dispatch_cache.items()),  # type: ignore[attr-defined]
                tuple(add_default._specialization_aliases.items()),  # type: ignore[attr-defined]
                tuple(  # type: ignore[attr-defined]
                    (key, tuple(extractors))
                    for key, extractors in add_default._specialize_extra.items()
                ),
            )

        cold_states: list[tuple[object, ...]] = []

        def cold_backend(
            graph: torch.fx.GraphModule,
            _example_inputs: list[torch.Tensor],
        ) -> Callable[..., object]:
            cold_states.append(snapshot())
            return graph.forward

        def cold_call(x: torch.Tensor) -> torch.Tensor:
            return add_default(x)

        x = torch.randn(64, device=DEVICE)
        compiled_cold = torch.compile(
            cold_call,
            backend=cold_backend,
            fullgraph=True,
        )
        torch.testing.assert_close(compiled_cold(x), x + 1)
        empty_state = ((), (), (), ())
        self.assertEqual(cold_states, [empty_state])

        eager_state = snapshot()
        self.assertNotEqual(eager_state, empty_state)
        warm_states: list[tuple[object, ...]] = []

        def warm_backend(
            graph: torch.fx.GraphModule,
            _example_inputs: list[torch.Tensor],
        ) -> Callable[..., object]:
            warm_states.append(snapshot())
            return graph.forward

        def warm_call(x: torch.Tensor) -> torch.Tensor:
            return add_default(x)

        compiled_warm = torch.compile(
            warm_call,
            backend=warm_backend,
            fullgraph=True,
        )
        torch.testing.assert_close(compiled_warm(x), x + 1)
        self.assertEqual(warm_states, [eager_state])
        self.assertEqual(snapshot(), eager_state)

    def test_unsupported_signature_does_not_rebind_after_run(self) -> None:
        @helion.kernel(
            static_shapes=True,
            config=helion.Config(block_sizes=[64]),
        )
        def add_container(xs: _TensorContainer, y: torch.Tensor) -> torch.Tensor:
            x = xs.x
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] + y[tile]
            return out

        x = torch.randn(64, device=DEVICE)
        y = torch.randn_like(x).as_subclass(_TensorSubclass)
        args = (_TensorContainer(x), y)
        self.assertIsNone(add_container._fast_dispatch_key_and_guards(args))
        run_completed = False
        run_count = 0
        bind_after_run: list[bool] = []
        original_bind = add_container._bind
        original_ensure = kernel_module.BoundKernel.ensure_config_exists

        def recorded_bind(values):
            bind_after_run.append(run_completed)
            return original_bind(values)

        def observed_ensure(bound, values):
            original_ensure(bound, values)
            if bound.kernel is not add_container:
                return
            original_run = bound._run
            assert original_run is not None

            def observed_run(*run_args):
                nonlocal run_completed, run_count
                result = original_run(*run_args)
                run_completed = True
                run_count += 1
                return result

            bound._run = observed_run

        with (
            patch.object(add_container, "_bind", side_effect=recorded_bind),
            patch.object(
                kernel_module.BoundKernel,
                "ensure_config_exists",
                new=observed_ensure,
            ),
        ):
            out = add_container(*args)
        self.assertEqual(run_count, 1)
        self.assertTrue(bind_after_run)
        # Direct-call preparation catches exceptions after execution, so check
        # the record here rather than asserting inside the patched binder.
        self.assertFalse(any(bind_after_run))
        torch.testing.assert_close(out.as_subclass(torch.Tensor), x + y)

    def test_distributed_state_change_rechecks_dispatch(self) -> None:
        add_one = _make_add_one()
        x = torch.randn(64, device=DEVICE)
        add_one(x)

        with (
            patch.object(kernel_module.dist, "is_initialized", return_value=True),
            patch.object(kernel_module, "kernel_uses_symm_mem", return_value=False),
            patch.object(
                add_one,
                "_fast_dispatch_key_and_guards",
                wraps=add_one._fast_dispatch_key_and_guards,  # type: ignore[attr-defined]
            ) as fast_key,
        ):
            out = add_one(x)
        fast_key.assert_called()
        torch.testing.assert_close(out, x + 1)

    def test_direct_keyed_hit_rechecks_distributed_transition(self) -> None:
        @helion.aot_kernel(
            config=helion.Config(block_sizes=[64]),
            key=lambda _x: 0,
        )
        def add_one(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] + 1
            return out

        x = torch.randn(64, device=DEVICE)
        torch.testing.assert_close(add_one(x), x + 1)

        with (
            patch.object(
                kernel_module.dist,
                "is_initialized",
                side_effect=(False, True, True, True),
            ),
            patch.object(kernel_module, "kernel_uses_symm_mem", return_value=False),
            patch.object(
                add_one,
                "_prepare_dispatch_entry",
                wraps=add_one._prepare_dispatch_entry,  # type: ignore[attr-defined]
            ) as prepare,
        ):
            out = add_one(x)

        prepare.assert_called_once()
        torch.testing.assert_close(out, x + 1)

    def test_publication_rejects_distributed_state_transition(self) -> None:
        add_one = _make_add_one(distributed=True)
        x = torch.randn(64, device=DEVICE)
        add_one(x)
        bound = add_one._prepared_call.bound  # type: ignore[attr-defined]
        fast_entry = add_one._fast_dispatch_key_and_guards((x,))  # type: ignore[attr-defined]
        assert fast_entry is not None

        with patch.object(
            kernel_module.dist,
            "is_initialized",
            side_effect=(False, True),
        ) as is_initialized:
            self.assertIsNone(  # type: ignore[attr-defined]
                add_one._prepare_dispatch_entry((x,), bound, fast_entry)
            )
        self.assertEqual(is_initialized.call_count, 2)

        with patch.object(kernel_module.dist, "is_initialized", return_value=True):
            self.assertIsNone(  # type: ignore[attr-defined]
                add_one._prepare_dispatch_entry((x,), bound, fast_entry)
            )

    def test_omitted_default_publication_rechecks_raw_args(self) -> None:
        @helion.kernel(
            static_shapes=True,
            config=helion.Config(block_sizes=[64]),
        )
        def add_default(x: torch.Tensor, value: int = 1) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] + value
            return out

        x = torch.randn(64, device=DEVICE)
        torch.testing.assert_close(add_default(x), x + 1)
        prepared = add_default._prepared_call
        assert prepared is not None
        fast_entry = add_default._fast_dispatch_key_and_guards((x,))
        assert fast_entry is not None
        calls: list[tuple[tuple[object, ...], bool | None]] = []

        def require_raw_args(
            args: Sequence[object], *, dist_initialized: bool | None = None
        ) -> bool:
            calls.append((tuple(args), dist_initialized))
            self.assertEqual(len(args), 1)
            self.assertIs(args[0], x)
            return False

        with patch.object(
            add_default,
            "_compute_is_distributed",
            side_effect=require_raw_args,
        ):
            entry = add_default._prepare_dispatch_entry(
                (x,), prepared.bound, fast_entry
            )

        self.assertIsNotNone(entry)
        assert entry is not None
        self.assertIsNotNone(entry[0])
        self.assertFalse(entry[1])
        self.assertEqual(len(calls), 1)

    def test_custom_key_hit_rejects_distributed_state_transition(self) -> None:
        calls = 0

        def key(_x: torch.Tensor) -> int:
            nonlocal calls
            calls += 1
            return 0

        @helion.kernel(
            static_shapes=True,
            config=helion.Config(block_sizes=[64]),
            distributed=True,
            key=key,
        )
        def add_one(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] + 1
            return out

        x = torch.randn(64, device=DEVICE)
        add_one(x)
        bound = next(iter(add_one._dispatch_cache.values()))  # type: ignore[attr-defined]
        calls = 0
        fast_entry = add_one._fast_dispatch_key_and_guards((x,))  # type: ignore[attr-defined]
        assert fast_entry is not None
        with patch.object(
            kernel_module.dist,
            "is_initialized",
            side_effect=(False, True),
        ):
            self.assertIsNone(  # type: ignore[attr-defined]
                add_one._prepare_dispatch_entry((x,), bound, fast_entry)
            )
        self.assertEqual(calls, 1)

    def test_custom_key_distributed_bound_rechecks_dispatch(self) -> None:
        @helion.kernel(
            static_shapes=True,
            config=helion.Config(block_sizes=[64]),
            key=lambda _x: 0,
        )
        def add_one(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] + 1
            return out

        x = torch.randn(64, device=DEVICE)
        with patch.object(kernel_module, "kernel_uses_symm_mem", return_value=True):
            torch.testing.assert_close(add_one(x), x + 1)
            bound = next(iter(add_one._dispatch_cache.values()))  # type: ignore[attr-defined]
            self.assertTrue(bound._env._is_distributed)
            self.assertIsNone(bound._dispatch_generation)
            with patch.object(
                add_one,
                "_prepare_dispatch_entry",
                wraps=add_one._prepare_dispatch_entry,  # type: ignore[attr-defined]
            ) as prepare:
                out = add_one(x)

        prepare.assert_called_once()
        torch.testing.assert_close(out, x + 1)

    def test_alternating_specializations_keep_their_prepared_calls(self) -> None:
        """A kernel called with two specializations in turn (a backward's two
        matmuls) builds each one's prepared call once, not on every call; the
        oldest leaves past ``_PREPARED_CALL_CACHE_SIZE``."""
        add_one = _make_add_one()
        x64 = torch.randn(64, device=DEVICE)
        x65 = torch.randn(65, device=DEVICE)
        with patch.object(
            kernel_module,
            "_make_prepared_arg_guard",
            wraps=kernel_module._make_prepared_arg_guard,
        ) as build:
            add_one(x64)
            add_one(x65)
            builds = build.call_count
            self.assertGreaterEqual(builds, 2)
            with patch.object(
                add_one,
                "_fast_dispatch_key_and_guards",
                side_effect=AssertionError(
                    "an alternating call missed its prepared call"
                ),
            ):
                for _ in range(3):
                    for x in (x64, x65):
                        other = torch.randn_like(x)
                        torch.testing.assert_close(add_one(other), other + 1)
            self.assertEqual(build.call_count, builds)
        prepared_64, prepared_65 = reversed(add_one._prepared_calls)  # type: ignore[attr-defined]

        with patch.object(kernel_module, "_PREPARED_CALL_CACHE_SIZE", 2):
            x66 = torch.randn(66, device=DEVICE)
            torch.testing.assert_close(add_one(x66), x66 + 1)
        prepared_66 = add_one._prepared_call  # type: ignore[attr-defined]
        self.assertEqual(
            add_one._prepared_calls,  # type: ignore[attr-defined]
            (prepared_66, prepared_65),
        )
        self.assertNotIn(prepared_64.bound, {prepared_66.bound, prepared_65.bound})
        # The dropped specialization dispatches again and is prepared again.
        torch.testing.assert_close(add_one(x64), x64 + 1)
        self.assertIs(add_one._prepared_call.bound, prepared_64.bound)  # type: ignore[attr-defined]

    def test_rotation_past_eight_shapes_keeps_every_prepared_call(self) -> None:
        """A kernel called with more shapes in turn than main kept prepared
        calls for (eight) finds each one's after the first round, through
        its size hint: no dispatch, no guard built again.  Each guard text
        is compiled once, and each guard runs its own copy of the code.  The
        calls of the first round, which find no prepared call of their hint,
        do not walk their arguments for nested tensors."""
        dynamic_add = _make_dynamic_add()
        inputs = _rotation_inputs()
        _compiled_guard_source.cache_clear()
        # A new shape finds no prepared call of its hint in the back, and
        # its prepared call is filed by its counts: neither walks the
        # arguments for nested tensors.
        with patch.object(
            kernel_module,
            "_holds_nested_tensor",
            side_effect=AssertionError("a new shape walked its arguments"),
        ):
            for x, y in inputs:
                torch.testing.assert_close(dynamic_add(x, y), x + y)
        prepared_calls = dynamic_add._prepared_calls  # type: ignore[attr-defined]
        self.assertEqual(len(prepared_calls), len(_ROTATION_SIZES))
        self.assertEqual(
            {prepared.hint for prepared in prepared_calls},
            {(x.numel(), y.numel()) for x, y in inputs},
        )
        codes = [prepared._matches_args.__code__ for prepared in prepared_calls]
        self.assertEqual(len(set(map(id, codes))), len(codes))
        self.assertEqual(len({code.co_code for code in codes}), 1)
        # One text per kind of guard, each compiled once for all the sizes:
        # every guard is built through the cache, and its texts are few.
        compiled = _compiled_guard_source.cache_info()
        self.assertGreaterEqual(compiled.hits + compiled.misses, len(_ROTATION_SIZES))
        self.assertGreater(compiled.misses, 0)
        self.assertLess(compiled.misses, len(_ROTATION_SIZES))
        # The front, the most recently used, is tried in turn without the
        # hint; the others are found by it.
        front = kernel_module._PREPARED_CALL_FRONT_SIZE
        self.assertLess(front, len(_ROTATION_SIZES))
        with patch.object(
            dynamic_add,
            "_prepared_hint",
            side_effect=AssertionError("a call of the front computed its hint"),
        ):
            for x, y in reversed(inputs[-front:]):
                torch.testing.assert_close(dynamic_add(x, y), x + y)
        with (
            patch.object(
                dynamic_add,
                "_fast_dispatch_key_and_guards",
                side_effect=AssertionError("a call of the rotation was dispatched"),
            ),
            patch.object(
                kernel_module,
                "_make_prepared_arg_guard",
                side_effect=AssertionError("a call of the rotation was prepared"),
            ),
        ):
            for _ in range(2):
                for x, y in inputs:
                    other = torch.randn_like(x)
                    torch.testing.assert_close(dynamic_add(other, y), other + y)
        self.assertEqual(
            set(dynamic_add._prepared_calls),  # type: ignore[attr-defined]
            set(prepared_calls),
        )
        self.assertEqual(_prepared_call_violations(dynamic_add), [])
        # After it, a rotation of the eight it used last is served by the
        # front alone, as when a Kernel kept eight.
        with patch.object(
            dynamic_add,
            "_prepared_hint",
            side_effect=AssertionError("a call of the front computed its hint"),
        ):
            for _ in range(2):
                for x, y in inputs[-front:]:
                    torch.testing.assert_close(dynamic_add(x, y), x + y)
        # A call that the back serves moves its prepared call to the head of
        # the front, and the front's last to the head of the back.
        x, y = inputs[0]
        (served,) = dynamic_add._prepared_index[(x.numel(), y.numel())]  # type: ignore[attr-defined]
        last = dynamic_add._prepared_front[-1]  # type: ignore[attr-defined]
        torch.testing.assert_close(dynamic_add(x, y), x + y)
        self.assertIs(dynamic_add._prepared_call, served)  # type: ignore[attr-defined]
        self.assertIs(dynamic_add._prepared_back[0], last)  # type: ignore[attr-defined]
        self.assertEqual(_prepared_call_violations(dynamic_add), [])

    def test_prepared_calls_found_by_hint_refuse_other_arguments(self) -> None:
        """The prepared call that a call's size hint finds still has to
        pass its whole guard: arguments of that shape with another stride,
        dtype, device, aliasing or (CuTe) pointer alignment are refused and
        dispatched, and so are another constexpr or specialized value."""
        dynamic_add = _make_dynamic_add()
        inputs = _rotation_inputs()
        for x, y in inputs:
            dynamic_add(x, y)
        n = _ROTATION_SIZES[3]
        y = torch.randn(n, device=DEVICE)
        aliased = torch.randn(n, device=DEVICE)
        unaligned = torch.randn(n + 1, device=DEVICE)[1:]
        variants = {
            "stride": (torch.randn(2 * n, device=DEVICE)[::2], y),
            "dtype": (
                torch.randn(n, device=DEVICE, dtype=torch.float16),
                torch.randn(n, device=DEVICE, dtype=torch.float16),
            ),
            "device": (torch.randn(n), torch.randn(n)),
            "alias": (aliased, aliased),
            "alignment": (unaligned, y),
        }
        # Every refusal is decided before any variant runs: a variant that
        # binds anew drops the prepared calls of the others.
        for name, args in variants.items():
            hint = dynamic_add._prepared_hint(args)  # type: ignore[attr-defined]
            bucket = dynamic_add._prepared_index[hint]  # type: ignore[attr-defined]
            self.assertEqual(len(bucket), 1, name)
            matched = bucket[0].matches(dynamic_add, args)
            if name == "alignment" and _get_backend() != "cute":
                # Triton's launcher keys the pointer's alignment itself.
                self.assertTrue(matched)
            else:
                self.assertFalse(matched, name)
        for name, args in variants.items():
            if name == "device":
                continue
            with self.subTest(name):
                torch.testing.assert_close(dynamic_add(*args), args[0] + args[1])

        dynamic_scale = _make_dynamic_scale()
        xs = [x for x, _y in inputs[:9]]
        for x in xs:
            torch.testing.assert_close(dynamic_scale(x, 2.0, 3), x * 6.0)
        # The one of the first size is in the back.
        x = xs[0]
        for factor, value in ((5.0, 3), (2.0, 7)):
            args = (x, factor, value)
            bucket = dynamic_scale._prepared_index[  # type: ignore[attr-defined]
                dynamic_scale._prepared_hint(args)  # type: ignore[attr-defined]
            ]
            self.assertEqual(len(bucket), 1)
            self.assertFalse(bucket[0].matches(dynamic_scale, args))
        for factor, value in ((5.0, 3), (2.0, 7), (2.0, 3)):
            with patch.object(
                dynamic_scale,
                "_fast_dispatch_key_and_guards",
                wraps=dynamic_scale._fast_dispatch_key_and_guards,  # type: ignore[attr-defined]
            ) as fast_key:
                torch.testing.assert_close(
                    dynamic_scale(x, factor, value), x * factor * value
                )
            if (factor, value) != (2.0, 3):
                fast_key.assert_called()

    def test_prepared_call_bounds_evict_the_least_recently_used(self) -> None:
        """The first ``_PREPARED_CALL_FRONT_SIZE`` prepared calls are the
        front, the rest the back, which the index files by hint.  A call
        that takes one in the front reorders the front; one that takes one
        in the back moves it to the head of the front, whose last goes to
        the head of the back.  At most ``_PREPARED_CALL_CACHE_SIZE`` stay,
        and at most ``_PREPARED_CALL_BUCKET_SIZE`` of one hint; the least
        recently used leave first.  None is lost, kept twice, or in both."""
        kernel = _make_dynamic_add()
        bound = object()
        a1, a2, a3, a4 = (_StandInPreparedCall("a") for _ in range(4))
        b1, c1, d1 = (_StandInPreparedCall(hint) for hint in "bcd")
        e1, e2, e3, e4 = (_StandInPreparedCall("e") for _ in range(4))
        # What a drop of ``bound`` takes.
        a3.bound = e3.bound = bound

        def check(
            front: tuple[object, ...],
            back: tuple[object, ...],
            index: dict[str, tuple[object, ...]],
        ) -> None:
            self.assertEqual(kernel._prepared_front, front)  # type: ignore[attr-defined]
            self.assertEqual(kernel._prepared_back, back)  # type: ignore[attr-defined]
            self.assertEqual(kernel._prepared_index, index)  # type: ignore[attr-defined]
            self.assertEqual(_prepared_call_violations(kernel), [])

        with (
            patch.object(kernel_module, "_PREPARED_CALL_CACHE_SIZE", 5),
            patch.object(kernel_module, "_PREPARED_CALL_BUCKET_SIZE", 2),
            patch.object(kernel_module, "_PREPARED_CALL_FRONT_SIZE", 2),
        ):
            for prepared in (a1, b1, a2):
                kernel._prepared_call = prepared  # type: ignore[attr-defined]
            check((a2, b1), (a1,), {"a": (a1,)})
            # The third of hint "a" takes the place of the oldest one.
            kernel._prepared_call = a3  # type: ignore[attr-defined]
            check((a3, a2), (b1,), {"b": (b1,)})
            kernel._promote_prepared_call(a2)  # type: ignore[attr-defined]
            check((a2, a3), (b1,), {"b": (b1,)})
            kernel._prepared_call = c1  # type: ignore[attr-defined]
            kernel._prepared_call = d1  # type: ignore[attr-defined]
            check((d1, c1), (a2, a3, b1), {"a": (a2, a3), "b": (b1,)})
            # From the back: a3 to the head of the front, c1 to the back's.
            kernel._promote_back_prepared_call(a3)  # type: ignore[attr-defined]
            check((a3, d1), (c1, a2, b1), {"a": (a2,), "b": (b1,), "c": (c1,)})
            # Nothing moves for one that is not where the call found it.
            kernel._promote_back_prepared_call(d1)  # type: ignore[attr-defined]
            kernel._promote_prepared_call(b1)  # type: ignore[attr-defined]
            check((a3, d1), (c1, a2, b1), {"a": (a2,), "b": (b1,), "c": (c1,)})
            # Past five, the back's last leaves.
            kernel._prepared_call = e1  # type: ignore[attr-defined]
            check((e1, a3), (d1, c1, a2), {"a": (a2,), "c": (c1,), "d": (d1,)})
            # Past two of a hint, its least recently used: in the back ...
            kernel._prepared_call = a4  # type: ignore[attr-defined]
            check((a4, e1), (a3, d1, c1), {"a": (a3,), "c": (c1,), "d": (d1,)})
            kernel._prepared_call = e2  # type: ignore[attr-defined]
            check((e2, a4), (e1, a3, d1), {"a": (a3,), "d": (d1,), "e": (e1,)})
            kernel._prepared_call = e3  # type: ignore[attr-defined]
            check((e3, e2), (a4, a3, d1), {"a": (a4, a3), "d": (d1,)})
            # ... or in the front, where the back has none of it.
            kernel._prepared_call = e4  # type: ignore[attr-defined]
            check((e4, e3), (a4, a3, d1), {"a": (a4, a3), "d": (d1,)})
            # A drop keeps the order; the back's first moves up to the front.
            kernel._drop_prepared_calls_of(bound)  # type: ignore[attr-defined]
            check((e4, a4), (d1,), {"d": (d1,)})
            kernel._promote_back_prepared_call(a3)  # type: ignore[attr-defined]
            check((e4, a4), (d1,), {"d": (d1,)})
            # One published again moves to the head; nothing leaves.
            kernel._prepared_call = a4  # type: ignore[attr-defined]
            check((a4, e4), (d1,), {"d": (d1,)})
            kernel._prepared_call = d1  # type: ignore[attr-defined]
            check((d1, a4), (e4,), {"e": (e4,)})
            kernel._prepared_call = None  # type: ignore[attr-defined]
            check((), (), {})

    def test_prepared_guard_keeps_the_rank_used_for_dispatch(self) -> None:
        class Scalar(torch.overrides.TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                if func in (torch.Tensor.shape.__get__, torch.Tensor.size):
                    return torch.Size([])
                if func is torch.Tensor.stride:
                    return ()
                return func(*args, **(kwargs or {}))

        kernel = _make_add_one()
        x = torch.empty(64, device=DEVICE)
        with Scalar():
            guard = kernel_module._make_prepared_arg_guard(kernel, (x,))
        self.assertFalse(guard((x,)))

    def test_prepared_guard_keeps_the_stride_used_for_dispatch(self) -> None:
        class HideStride(torch.overrides.TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                if func is torch.Tensor.stride:
                    return (1,) if len(args) == 1 else 1
                return func(*args, **(kwargs or {}))

        kernel = _make_add_one()
        kernel(torch.ones(64, device=DEVICE))
        with HideStride():
            # The contiguous binding must not be cached for stride two.
            kernel(torch.zeros(128, device=DEVICE)[::2])
        view = torch.arange(128.0, device=DEVICE)[::2]
        torch.testing.assert_close(kernel(view), view + 1)

    def test_prepared_guard_checks_tensors_after_the_other_arguments(self) -> None:
        """Dynamo checks metadata only after all structural checks pass."""
        x = torch.randn(64, device=DEVICE)
        y = torch.randn(64, device=DEVICE)
        guard = kernel_module._make_prepared_arg_guard(_make_dynamic_add(), (x, y))
        names = guard.__code__.co_names
        self.assertGreater(names.index("cxx_tensor_check"), names.index("type"))
        self.assertTrue(guard((torch.randn_like(x), torch.randn_like(y))))
        for args in (
            (torch.randn(65, device=DEVICE), y),
            (x, 1.0),
            (x, None),
            (x, [y]),
            (x, y.as_subclass(_TensorSubclass)),
            (x,),
            (x, y, y),
        ):
            self.assertFalse(guard(args))
        nested = kernel_module._make_prepared_arg_guard(_make_add_one(), ([x, y],))
        names = nested.__code__.co_names
        self.assertGreater(names.index("cxx_tensor_check"), names.index("type"))
        self.assertTrue(nested(([torch.randn_like(x), torch.randn_like(y)],)))
        self.assertFalse(nested(([x],)))
        self.assertFalse(nested(([x, 1.0],)))
        # Behind the checks of a float's type and of a constant's value too:
        # the last check of the text.
        with patch.object(
            kernel_module,
            "eval_guard_source",
            wraps=kernel_module.eval_guard_source,
        ) as build:
            axpy = kernel_module._make_prepared_arg_guard(
                _make_dynamic_axpy(), (x, y, 2.0, 3)
            )
        checks = build.call_args.args[0].removeprefix("lambda args: ").split(" and ")
        self.assertEqual(checks[-1], "cxx_tensor_check((args[0], args[1],))")
        self.assertEqual(
            [check for check in checks if "cxx_tensor_check" in check], checks[-1:]
        )
        self.assertTrue(axpy((torch.randn_like(x), torch.randn_like(y), 0.5, 3)))
        self.assertFalse(axpy((x, y, 1, 3)))
        self.assertFalse(axpy((x, y, 2.0, 4)))

    @pytest.mark.slow  # starts a fresh interpreter
    def test_nested_tensor_behind_the_front_goes_to_its_dispatch(self) -> None:
        """Exercise the prepared front, back and direct calls with nested
        tensors, including vmap wrappers retained after the transform and
        arguments in a list, a namedtuple or a dataclass. A regression can
        terminate the process, so run these cases in a fresh interpreter."""
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "nested_tensor_behind_the_front.py"
            script.write_text(_NESTED_TENSOR_BEHIND_THE_FRONT)
            done = subprocess.run(
                [sys.executable, str(script)],
                env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
                capture_output=True,
                text=True,
                timeout=600,
                check=False,
            )
        self.assertEqual(done.returncode, 0, done.stderr[-4000:])
        self.assertIn("SURVIVED", done.stdout)

    def test_nested_call_tries_only_the_bucket_it_walked_for(self) -> None:
        """A call that the front refuses reads the bucket of its hint once,
        and both the walk for nested tensors and the loop over the bucket
        use that read.  A call that holds a nested tensor and found the
        bucket empty, so did not walk, tries no prepared call that another
        thread files meanwhile: it goes to its dispatch, which refuses it in
        Python. The stand-in records any attempt to use the later entry."""
        dynamic_axpy = _make_dynamic_axpy()
        with patch.object(kernel_module, "_PREPARED_CALL_FRONT_SIZE", 2):
            for n in (8, 16, 24):
                x = torch.randn(n, device=DEVICE)
                y = torch.randn(n, device=DEVICE)
                torch.testing.assert_close(dynamic_axpy(x, y, 2.0, 4), x + y * 2.0 * 4)
            self.assertTrue(dynamic_axpy._prepared_back)  # type: ignore[attr-defined]
            filed = _RecordingPreparedCall()
            index = _FiledBetweenReads((filed,))
            dynamic_axpy._prepared_index = index  # type: ignore[attr-defined]
            nested = torch.nested.nested_tensor(
                [torch.randn(3, device=DEVICE), torch.randn(5, device=DEVICE)]
            )
            # The front (k=4) refuses k=3 in Python.
            with self.assertRaisesRegex(RuntimeError, "NestedTensorImpl"):
                dynamic_axpy(nested, torch.randn(8, device=DEVICE), 2.0, 3)
        self.assertGreater(index.reads, 0)
        self.assertEqual(filed.tried, [])

    def test_reset_and_invalidation_drop_the_back_with_the_front(self) -> None:
        """``reset()`` and an invalidation (which publishes None) drop the
        back and its index with the front.  The shapes called after them
        start from an empty front, whatever was kept before: a rotation of
        three after one of twelve prepares nothing after its first round,
        with no state from before that would keep it from the front."""
        dynamic_add = _make_dynamic_add()
        inputs = _rotation_inputs()

        def invalidate() -> None:
            with dynamic_add._bind_lock:  # type: ignore[attr-defined]
                dynamic_add._prepared_call = None  # type: ignore[attr-defined]

        for name, drop in (("invalidation", invalidate), ("reset", dynamic_add.reset)):
            with self.subTest(name):
                for x, y in inputs:
                    torch.testing.assert_close(dynamic_add(x, y), x + y)
                self.assertTrue(dynamic_add._prepared_back)  # type: ignore[attr-defined]
                drop()
                self.assertEqual(dynamic_add._prepared_front, ())  # type: ignore[attr-defined]
                self.assertEqual(dynamic_add._prepared_back, ())  # type: ignore[attr-defined]
                self.assertEqual(dynamic_add._prepared_index, {})  # type: ignore[attr-defined]
                for x, y in inputs[:3]:
                    torch.testing.assert_close(dynamic_add(x, y), x + y)
                with patch.object(
                    dynamic_add,
                    "_prepare_dispatch_entry",
                    side_effect=AssertionError("a kept shape was prepared again"),
                ):
                    for _ in range(3):
                        for x, y in inputs[:3]:
                            torch.testing.assert_close(dynamic_add(x, y), x + y)

    def test_prepared_calls_stay_consistent_under_threads(self) -> None:
        """Threads that call a kernel with more shapes in turn than its
        front holds, two of each hint, get their own results while another
        thread drops prepared calls now and then; whenever that thread takes
        ``_bind_lock``, the kept prepared calls hold their invariants."""
        dynamic_add = _make_dynamic_add()
        cases = []
        for index in range(8):
            n = 1024 + 64 * index
            y = torch.randn(n, device=DEVICE)
            # Two of one hint: the second of another stride.
            cases.extend(
                (
                    (torch.randn(n, device=DEVICE), y),
                    (torch.randn(2 * n, device=DEVICE)[::2], y),
                )
            )
        # Every binding is compiled before the threads start.
        for x, y in cases:
            torch.testing.assert_close(dynamic_add(x, y), x + y)
        expected = [x + y for x, y in cases]
        errors: list[str] = []
        checks = 0
        stop = threading.Event()

        def call(windows: tuple[int, ...]) -> None:
            try:
                for step in range(300):
                    window = windows[(step // 40) % len(windows)]
                    case = step % window
                    out = dynamic_add(*cases[case])
                    if not torch.equal(out, expected[case]):
                        errors.append(f"case {case}: wrong result")
            except Exception as error:
                errors.append(repr(error))

        def check() -> None:
            nonlocal checks
            try:
                while not stop.wait(0.002):
                    with dynamic_add._bind_lock:  # type: ignore[attr-defined]
                        errors.extend(_prepared_call_violations(dynamic_add))
                        checks += 1
                        if checks % 5 == 0:
                            dynamic_add._prepared_call = None  # type: ignore[attr-defined]
                        elif checks % 7 == 0 and (
                            latest := dynamic_add._prepared_call  # type: ignore[attr-defined]
                        ):
                            dynamic_add._drop_prepared_calls_of(latest.bound)  # type: ignore[attr-defined]
            except Exception as error:
                errors.append(f"checker: {error!r}")

        with (
            patch.object(kernel_module, "_PREPARED_CALL_CACHE_SIZE", 8),
            patch.object(kernel_module, "_PREPARED_CALL_FRONT_SIZE", 3),
            patch.object(kernel_module, "_PREPARED_CALL_BUCKET_SIZE", 2),
        ):
            # What the warm-up kept, under the bounds that it ran with.
            with dynamic_add._bind_lock:  # type: ignore[attr-defined]
                dynamic_add._prepared_call = None  # type: ignore[attr-defined]
            checker = threading.Thread(target=check)
            checker.start()
            callers = [
                threading.Thread(target=call, args=(windows,))
                for windows in ((2, 16), (3, 5), (16,), (7, 2, 11))
            ]
            for thread in callers:
                thread.start()
            for thread in callers:
                thread.join()
            stop.set()
            checker.join()
            self.assertEqual(errors, [])
            self.assertGreater(checks, 0)
            self.assertEqual(_prepared_call_violations(dynamic_add), [])

    @onlyBackends(["triton", "cute"])
    def test_threads_make_first_calls_at_the_same_time(self) -> None:
        """Each compiles a specialization of its own, and the last two share one."""
        dynamic_scale = _make_dynamic_scale()
        x = torch.randn(256, device=DEVICE)
        factors = (2, 3, 4, 5, 5)
        start = threading.Barrier(len(factors), timeout=60)

        def call(factor: int) -> torch.Tensor:
            start.wait()
            return dynamic_scale(x, factor, 3)

        with ThreadPoolExecutor(len(factors)) as threads:
            outputs = list(threads.map(call, factors))
        for factor, output in zip(factors, outputs, strict=True):
            torch.testing.assert_close(output, x * factor * 3)

    def test_evicted_and_reset_prepared_calls_are_prepared_again(self) -> None:
        """A shape whose prepared call left at the bound is dispatched and
        prepared again; a reset drops the index with the prepared calls, and
        one held from before it no longer matches."""
        dynamic_add = _make_dynamic_add()
        inputs = _rotation_inputs()[:6]
        with (
            patch.object(kernel_module, "_PREPARED_CALL_CACHE_SIZE", 4),
            patch.object(kernel_module, "_PREPARED_CALL_FRONT_SIZE", 2),
        ):
            for x, y in inputs:
                dynamic_add(x, y)
            kept = dynamic_add._prepared_calls  # type: ignore[attr-defined]
            self.assertEqual(
                [prepared.hint for prepared in kept],
                [(x.numel(), y.numel()) for x, y in reversed(inputs[2:])],
            )
            self.assertEqual(
                dynamic_add._prepared_index,  # type: ignore[attr-defined]
                {prepared.hint: (prepared,) for prepared in kept[2:]},
            )
            x, y = inputs[0]
            with patch.object(
                dynamic_add,
                "_fast_dispatch_key_and_guards",
                wraps=dynamic_add._fast_dispatch_key_and_guards,  # type: ignore[attr-defined]
            ) as fast_key:
                torch.testing.assert_close(dynamic_add(x, y), x + y)
            fast_key.assert_called()
            latest = dynamic_add._prepared_call  # type: ignore[attr-defined]
            self.assertEqual(latest.hint, (x.numel(), y.numel()))
            self.assertEqual(dynamic_add._prepared_calls, (latest, *kept[:3]))  # type: ignore[attr-defined]
            self.assertEqual(_prepared_call_violations(dynamic_add), [])

        held = dynamic_add._prepared_call  # type: ignore[attr-defined]
        dynamic_add.reset()
        self.assertEqual(dynamic_add._prepared_index, {})  # type: ignore[attr-defined]
        self.assertFalse(held.matches(dynamic_add, (x, y)))
        torch.testing.assert_close(dynamic_add(x, y), x + y)
        self.assertIsNot(dynamic_add._prepared_call, held)  # type: ignore[attr-defined]

    def test_dispatch_cache_keeps_the_latest_keys(self) -> None:
        """The dispatch cache keeps the ``_DISPATCH_CACHE_SIZE`` keys used
        last, and the fast-key schemas stay as few: a stream of shapes that
        never come back holds no more.  A shape whose key left binds again
        and finds its binding, without binding anew.  A hit, and a store of
        a key that is there, move the key to the end."""
        dynamic_add = _make_dynamic_add()
        inputs = _rotation_inputs()
        with (
            patch.object(kernel_module, "_DISPATCH_CACHE_SIZE", 4),
            patch.object(kernel_module, "_PREPARED_CALL_CACHE_SIZE", 2),
            # A build with the fusion entrypoints, where the cache is
            # bounded (``_dispatch_cache_is_bounded``).
            patch.object(
                kernel_module, "supports_torch_compile_fusion", return_value=True
            ),
        ):
            keys = []
            for x, y in inputs:
                torch.testing.assert_close(dynamic_add(x, y), x + y)
                entry = dynamic_add._fast_dispatch_key_and_guards((x, y))  # type: ignore[attr-defined]
                assert entry is not None
                keys.append(entry.key)
                self.assertLessEqual(len(dynamic_add._dispatch_cache), 4)  # type: ignore[attr-defined]
                self.assertLessEqual(len(dynamic_add._fast_dispatch_schemas), 4)  # type: ignore[attr-defined]
            self.assertEqual(list(dynamic_add._dispatch_cache), keys[-4:])  # type: ignore[attr-defined]
            (bound,) = set(dynamic_add._dispatch_cache.values())  # type: ignore[attr-defined]
            bindings = dict(dynamic_add._bound_kernels)  # type: ignore[attr-defined]
            x, y = inputs[0]
            self.assertNotIn(keys[0], dynamic_add._dispatch_cache)  # type: ignore[attr-defined]
            with (
                patch.object(
                    kernel_module.BoundKernel,
                    "__init__",
                    side_effect=AssertionError("an evicted shape was bound anew"),
                ),
                patch.object(dynamic_add, "bind", wraps=dynamic_add.bind) as bind,
            ):
                torch.testing.assert_close(dynamic_add(x, y), x + y)
            bind.assert_called()
            self.assertEqual(dynamic_add._bound_kernels, bindings)  # type: ignore[attr-defined]
            self.assertIs(dynamic_add._dispatch_cache[keys[0]], bound)  # type: ignore[attr-defined]
            self.assertEqual(list(dynamic_add._dispatch_cache)[-1], keys[0])  # type: ignore[attr-defined]
            self.assertEqual(len(dynamic_add._dispatch_cache), 4)  # type: ignore[attr-defined]
            # The hit on the key used longest ago keeps it past the store
            # of the next new one, which drops the key used after it.
            for index in (9, 1):
                x, y = inputs[index]
                torch.testing.assert_close(dynamic_add(x, y), x + y)
            self.assertEqual(
                list(dynamic_add._dispatch_cache),  # type: ignore[attr-defined]
                [keys[11], keys[0], keys[9], keys[1]],
            )
            # A key stored again, as when another thread stores it between
            # a call's lookup and its publication, moves to the end.
            missing = _MissingOnce(dynamic_add._dispatch_cache, keys[11])  # type: ignore[attr-defined]
            dynamic_add._dispatch_cache = missing  # type: ignore[attr-defined]
            x, y = inputs[11]
            torch.testing.assert_close(dynamic_add(x, y), x + y)
            self.assertTrue(missing.missed)
            self.assertEqual(list(missing), [keys[0], keys[9], keys[1], keys[11]])

    def test_dispatch_cache_eviction_that_does_not_end_empties_the_cache(
        self,
    ) -> None:
        """Deleting the key used longest ago hashes it again, which can fail
        to end at the depth of a later call (``RecursionError``, here from
        the cache itself).  The call, which has run, returns its result, and
        the cache is emptied, which hashes nothing, so that it stays bounded;
        a later call of that shape binds again."""

        class _RecursesWhenDeleted(dict[object, object]):
            def __delitem__(self, key: object) -> None:
                raise RecursionError("maximum recursion depth exceeded")

        dynamic_add = _make_dynamic_add()
        inputs = _rotation_inputs()[:5]
        with (
            patch.object(kernel_module, "_DISPATCH_CACHE_SIZE", 4),
            patch.object(kernel_module, "_PREPARED_CALL_CACHE_SIZE", 2),
            patch.object(
                kernel_module, "supports_torch_compile_fusion", return_value=True
            ),
        ):
            for x, y in inputs[:4]:
                torch.testing.assert_close(dynamic_add(x, y), x + y)
            self.assertEqual(len(dynamic_add._dispatch_cache), 4)  # type: ignore[attr-defined]
            cache = _RecursesWhenDeleted(dynamic_add._dispatch_cache)  # type: ignore[attr-defined]
            dynamic_add._dispatch_cache = cache  # type: ignore[attr-defined]
            x, y = inputs[4]
            torch.testing.assert_close(dynamic_add(x, y), x + y)
            self.assertEqual(dict(cache), {})
            x, y = inputs[0]
            torch.testing.assert_close(dynamic_add(x, y), x + y)
            self.assertEqual(len(cache), 1)

    def test_prepared_hint_reads_only_plain_tensors(self) -> None:
        kernel = _make_dynamic_add()
        self.assertIsNone(kernel._prepared_hint((torch.empty(3),)))  # type: ignore[attr-defined]
        kernel._prepared_hint_positions = (0, 2)  # type: ignore[attr-defined]
        x = torch.empty(3)
        parameter = torch.nn.Parameter(torch.empty(2, 4))

        class _Counted:
            shape = (2, 4)

            def numel(self) -> int:
                return 8

        self.assertEqual(
            kernel._prepared_hint((x, 1.0, parameter)),  # type: ignore[attr-defined]
            (3, 8),
        )
        for args in (
            (x, 1.0),
            (x, 1.0, [parameter]),
            (x, 1.0, _Counted()),
            (x, 1.0, parameter.detach().as_subclass(_TensorSubclass)),
        ):
            self.assertIsNone(kernel._prepared_hint(args))  # type: ignore[attr-defined]
        # A strided nested tensor is exactly ``torch.Tensor``, with a count,
        # which the hint reads.  ``_holds_nested_tensor``, which a call that
        # the front refused runs before it tries the back, finds one
        # wherever a prepared guard can read it: a Parameter of one too.
        nested = torch.nested.nested_tensor([torch.empty(3), torch.empty(5)])
        nested_parameter = torch.nn.Parameter(
            torch.nested.nested_tensor([torch.empty(3), torch.empty(5)]),
            requires_grad=False,
        )
        self.assertEqual(
            kernel._prepared_hint((nested, 1.0, nested_parameter)),  # type: ignore[attr-defined]
            (8, 8),
        )

        def holding(value: object) -> Callable[[], object]:
            return lambda: value

        def defaulting(value: object = nested) -> None:
            pass

        def keyword_defaulting(*, value: object = nested) -> None:
            pass

        cycle: list[object] = [x]
        cycle.append(cycle)
        for args in (
            (x, 1.0, nested),
            (nested, 1.0, parameter),
            (x, nested, parameter),
            (x, 1.0, nested_parameter),
            (x, 1.0, [parameter, (x, {"a": [nested]})]),
            (x, 1.0, [nested_parameter]),
            (x, holding(holding(nested)), parameter),
            (x, defaulting, parameter),
            (x, keyword_defaulting, parameter),
            (x, [cycle, nested], parameter),
            # A tuple or a dict as an argument; a holder between arguments
            # that hold none; a holder walked after a list met twice.
            (x, (nested,), parameter),
            (x, {"a": nested}, parameter),
            (x, [parameter], [nested], [parameter]),
            (x, [nested], cycle, cycle),
        ):
            self.assertTrue(kernel_module._holds_nested_tensor(args), args)
        held = (x, [cycle, holding(x)], parameter)
        self.assertFalse(kernel_module._holds_nested_tensor(held))
        self.assertEqual(kernel._prepared_hint(held), (3, 8))  # type: ignore[attr-defined]

        # Defaults held in a subclass of tuple or of dict, which a function
        # accepts, are not read (their methods are the caller's code): the
        # walk answers True, and the call goes to its dispatch.
        read: list[str] = []

        class _Defaults(tuple[object, ...]):
            __slots__ = ()

            def __bool__(self) -> bool:
                read.append("defaults")
                return True

            def __iter__(self) -> Iterator[object]:
                read.append("defaults")
                return super().__iter__()

        class _KeywordDefaults(dict[str, object]):
            def __bool__(self) -> bool:
                read.append("kwdefaults")
                return True

            def values(self) -> Any:
                read.append("kwdefaults")
                return super().values()

        def defaulting_x(value: object = x) -> None:
            pass

        def keyword_defaulting_x(*, value: object = x) -> None:
            pass

        class _Closure(tuple[object, ...]):
            __slots__ = ()

            def __bool__(self) -> bool:
                read.append("closure")
                return True

            def __iter__(self) -> Iterator[object]:
                read.append("closure")
                return super().__iter__()

        source = holding(x)
        self.assertFalse(kernel_module._holds_nested_tensor((x, source)))
        closing = types.FunctionType(
            source.__code__,
            source.__globals__,
            source.__name__,
            None,
            _Closure(source.__closure__ or ()),
        )
        self.assertIs(type(closing.__closure__), _Closure)
        self.assertFalse(kernel_module._holds_nested_tensor((x, defaulting_x)))
        self.assertFalse(kernel_module._holds_nested_tensor((x, keyword_defaulting_x)))
        defaulting_x.__defaults__ = _Defaults((x,))
        keyword_defaulting_x.__kwdefaults__ = _KeywordDefaults(value=x)
        for function in (closing, defaulting_x, keyword_defaulting_x):
            self.assertTrue(
                kernel_module._holds_nested_tensor((x, [holding(function)])), function
            )
        self.assertEqual(read, [])

        # A tensor that a functorch transform wraps, also one kept after the
        # transform returns: the batched nested tensor that torch.vmap over
        # a nested tensor passes is not nested by is_nested.
        batched: list[torch.Tensor] = []
        torch.vmap(lambda z: batched.append(z) or z)(nested)
        self.assertFalse(batched[0].is_nested)
        for args in ((x, 1.0, batched[0]), (x, [batched[0]], parameter)):
            self.assertTrue(kernel_module._holds_nested_tensor(args), args)
        # A count is read as torch.Tensor.numel reads it: an instance
        # attribute does not replace it.
        odd = torch.empty(3)
        odd.numel = None  # type: ignore[method-assign]
        self.assertEqual(kernel._prepared_hint((odd, 1.0, parameter)), (3, 8))  # type: ignore[attr-defined]

    def test_dispatch_hit_prepares_without_repeating_extractors(self) -> None:
        add_one = _make_add_one()
        x = torch.randn(64, device=DEVICE)
        add_one(x)
        bound = add_one._prepared_call.bound  # type: ignore[attr-defined]
        calls = 0

        def counting_extractor(_args: Sequence[object]) -> int:
            nonlocal calls
            calls += 1
            return 1

        add_one._extend_bound_kernel_specializations(  # type: ignore[attr-defined]
            bound,
            bound._base_spec_key,
            [counting_extractor],
            (x,),
        )
        torch.testing.assert_close(add_one(x), x + 1)
        add_one._prepared_call = None  # type: ignore[attr-defined]
        calls = 0

        torch.testing.assert_close(add_one(x), x + 1)
        self.assertEqual(calls, 1)
        self.assertIsNotNone(add_one._prepared_call)  # type: ignore[attr-defined]

    def test_specialization_extension_cannot_leave_stale_preparation(self) -> None:
        add_one = _make_add_one()
        x = torch.randn(64, device=DEVICE)
        add_one(x)
        bound = add_one._prepared_call.bound  # type: ignore[attr-defined]
        add_one._prepared_call = None  # type: ignore[attr-defined]

        build_entered = threading.Event()
        release_build = threading.Event()
        extension_started = threading.Event()
        extension_done = threading.Event()
        original_build = kernel_module._PreparedCall.build

        def blocking_build(*args: object, **kwargs: object) -> object:
            build_entered.set()
            self.assertTrue(release_build.wait(5))
            return original_build(*args, **kwargs)  # type: ignore[arg-type]

        def extend() -> None:
            extension_started.set()
            add_one._extend_bound_kernel_specializations(  # type: ignore[attr-defined]
                bound,
                bound._base_spec_key,
                [_tensor_size],
                (x,),
            )
            extension_done.set()

        with (
            patch.object(
                kernel_module._PreparedCall, "build", side_effect=blocking_build
            ),
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            call = pool.submit(add_one, x)
            self.assertTrue(build_entered.wait(5))
            extension = pool.submit(extend)
            self.assertTrue(extension_started.wait(5))
            self.assertFalse(extension_done.wait(0.05))
            release_build.set()
            torch.testing.assert_close(call.result(timeout=5), x + 1)
            extension.result(timeout=5)

        self.assertIsNone(add_one._prepared_call)  # type: ignore[attr-defined]
        self.assertFalse(add_one._dispatch_cache)  # type: ignore[attr-defined]

    def test_failing_specialization_extension_is_transactional(self) -> None:
        add_one = _make_add_one()
        x = torch.randn(64, device=DEVICE)
        add_one(x)
        prepared = add_one._prepared_call  # type: ignore[attr-defined]
        assert prepared is not None
        generation = add_one._specialization_generation  # type: ignore[attr-defined]
        signature = prepared.bound._base_spec_key
        original_extractors = tuple(  # type: ignore[attr-defined]
            add_one._specialize_extra[signature]
        )

        def fail(_args: Sequence[object]) -> int:
            raise RuntimeError("late specialization failed")

        with self.assertRaisesRegex(RuntimeError, "late specialization failed"):
            add_one._extend_bound_kernel_specializations(  # type: ignore[attr-defined]
                prepared.bound,
                signature,
                [fail],
                (x,),
            )

        def unhashable(_args: Sequence[object]) -> Hashable:
            return cast("Hashable", [])

        with self.assertRaisesRegex(TypeError, "unhashable"):
            add_one._extend_bound_kernel_specializations(  # type: ignore[attr-defined]
                prepared.bound,
                signature,
                [unhashable],
                (x,),
            )

        self.assertEqual(  # type: ignore[attr-defined]
            tuple(add_one._specialize_extra[signature]), original_extractors
        )
        self.assertEqual(add_one._specialization_generation, generation)  # type: ignore[attr-defined]
        self.assertIs(add_one._prepared_call, prepared)  # type: ignore[attr-defined]
        with patch.object(
            add_one,
            "_fast_dispatch_key_and_guards",
            side_effect=AssertionError("transaction invalidated prepared call"),
        ):
            torch.testing.assert_close(add_one(x), x + 1)

    def test_concurrent_reset_cannot_republish_old_bound(self) -> None:
        add_one = _make_add_one()
        x = torch.randn(64, device=DEVICE)
        add_one(x)
        bound = add_one._prepared_call.bound  # type: ignore[attr-defined]
        add_one._prepared_call = None  # type: ignore[attr-defined]
        add_one._dispatch_cache.clear()  # type: ignore[attr-defined]

        call_finished_kernel = threading.Event()
        release_call = threading.Event()
        bound_type = type(bound)
        original_call = bound_type.__call__

        def blocking_call(
            current: object,
            *args: object,
            **kwargs: object,
        ) -> object:
            result = original_call(current, *args, **kwargs)
            call_finished_kernel.set()
            self.assertTrue(release_call.wait(5))
            return result

        with (
            patch.object(bound_type, "__call__", new=blocking_call),
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            call = pool.submit(add_one, x)
            try:
                self.assertTrue(call_finished_kernel.wait(5))
                add_one.reset()
            finally:
                release_call.set()
            torch.testing.assert_close(call.result(timeout=5), x + 1)

        self.assertIsNone(add_one._prepared_call)  # type: ignore[attr-defined]
        self.assertFalse(add_one._dispatch_cache)  # type: ignore[attr-defined]
        self.assertFalse(add_one._bound_kernels)  # type: ignore[attr-defined]

    def test_reset_rejects_late_specialization_from_old_bound(self) -> None:
        add_one = _make_add_one()
        x = torch.randn(64, device=DEVICE)
        add_one(x)
        bound = add_one._prepared_call.bound  # type: ignore[attr-defined]

        add_one.reset()
        self.assertFalse(  # type: ignore[attr-defined]
            add_one._extend_bound_kernel_specializations(
                bound,
                bound._base_spec_key,
                [_tensor_size],
                (x,),
            )
        )
        self.assertFalse(add_one._bound_kernels)  # type: ignore[attr-defined]

    def test_backend_capability_is_explicit_and_inherited(self) -> None:
        self.assertTrue(TritonBackend().supports_eager_prepared_call)
        self.assertTrue(TileIRBackend().supports_eager_prepared_call)
        self.assertTrue(CuteBackend().supports_eager_prepared_call)
        self.assertFalse(PallasBackend().supports_eager_prepared_call)


if __name__ == "__main__":
    from torch._inductor.test_case import run_tests

    run_tests()
