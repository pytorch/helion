"""CPU tests: the CuTe backend refuses an atomic its toolchain has no
instruction for.

NVVM builds atomics for 32- and 64-bit integers (every operation), the
compare-and-swap of a 16-bit integer, and for 16-, 32- and 64-bit floats the
add and the compare-and-swap, plus the exchange at 32 and 64 bits; a float32
maximum and minimum are emulated.  The CuTe DSL does not check that: an
``hl.atomic_max`` on a uint8 tensor ended in its ``INTERNAL: The compiler
could not build valid IR``, and an ``hl.atomic_xchg`` on a float16 tensor
aborted the process inside libNVVM.  The lowering refuses those
combinations with ``BackendUnsupported`` now, as the Triton backend refuses
them at its compile.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion import exc
from helion._compiler.cute.atomic_ops import cute_atomic_refusal
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

if TYPE_CHECKING:
    from typing import Any

    from helion.runtime.kernel import Kernel

pytestmark = pytest.mark.cpu_only

_OPERATIONS = (
    "atomic_add",
    "atomic_exch",
    "atomic_and",
    "atomic_or",
    "atomic_xor",
    "atomic_max",
    "atomic_min",
    "atomic_cas",
)
_BITWISE = {"atomic_and", "atomic_or", "atomic_xor"}
# What compiles, by dtype (CuTe DSL 4.7.0 for sm_100a; a float32 maximum and
# minimum through the backend's helpers).  Every other combination ended in
# the DSL's internal error, or, for the exchange of a 16-bit float, aborted
# the process.
_EVERY = set(_OPERATIONS)
_ATOMIC = {
    **dict.fromkeys((torch.int32, torch.uint32, torch.int64, torch.uint64), _EVERY),
    torch.int16: {"atomic_cas"},
    torch.uint16: {"atomic_cas"},
    torch.float16: {"atomic_add", "atomic_cas"},
    torch.bfloat16: {"atomic_add", "atomic_cas"},
    torch.float32: _EVERY - _BITWISE,
    torch.float64: {"atomic_add", "atomic_exch", "atomic_cas"},
}
_NONE = (
    torch.int8,
    torch.uint8,
    torch.bool,
    torch.float8_e4m3fn,
    torch.float8_e5m2,
    torch.float8_e8m0fnu,
    torch.float4_e2m1fn_x2,
)


def test_the_refusal_is_the_table_the_toolchain_was_measured_to_fail() -> None:
    for dtype in (*_ATOMIC, *_NONE):
        accepted = {
            operation
            for operation in _OPERATIONS
            if cute_atomic_refusal(operation, dtype) is None
        }
        assert accepted == _ATOMIC.get(dtype, set()), dtype


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _maxima(cells: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        hl.atomic_max(cells, [tile], x[tile])
    return cells


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _sums(cells: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        hl.atomic_add(cells, [tile], x[tile])
    return cells


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _exchanges(cells: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        hl.atomic_xchg(cells, [tile], x[tile])
    return cells


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _conjunctions(cells: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        hl.atomic_and(cells, [tile], x[tile])
    return cells


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _swaps(cells: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        hl.atomic_cas(cells, [tile], x[tile], x[tile])
    return cells


def _code(kernel: Kernel[Any], dtype: torch.dtype) -> str:
    arguments = (torch.zeros(64, dtype=dtype), torch.zeros(64, dtype=dtype))
    with cpu_render_target():
        bound = cpu_bind(kernel, arguments)
        return bound.to_code(bound.config_spec.default_config())


@pytest.mark.parametrize(
    ("kernel", "dtype", "named"),
    [
        (_maxima, torch.uint8, "hl.atomic_max on a torch.uint8 tensor"),
        (_sums, torch.bool, "hl.atomic_add on a torch.bool tensor"),
        (_exchanges, torch.int8, "hl.atomic_xchg on a torch.int8 tensor"),
        (_sums, torch.int16, "hl.atomic_add on a torch.int16 tensor"),
        (_exchanges, torch.float16, "hl.atomic_xchg on a torch.float16 tensor"),
        (_conjunctions, torch.float32, "hl.atomic_and on a torch.float32 tensor"),
        (_sums, torch.float8_e4m3fn, "hl.atomic_add on a torch.float8_e4m3fn"),
        (_maxima, torch.float64, "hl.atomic_max on a torch.float64 tensor"),
    ],
)
def test_an_atomic_the_toolchain_lacks_is_refused_by_name(
    kernel: Kernel[Any], dtype: torch.dtype, named: str
) -> None:
    with pytest.raises(exc.BackendUnsupported, match=named):
        _code(kernel, dtype)


@pytest.mark.parametrize(
    ("kernel", "dtype", "call"),
    [
        (_maxima, torch.uint32, "cute.arch.atomic_max("),
        (_swaps, torch.int16, "cute.arch.atomic_cas("),
        (_exchanges, torch.float64, "cute.arch.atomic_exch("),
    ],
)
def test_an_atomic_the_toolchain_has_is_lowered(
    kernel: Kernel[Any], dtype: torch.dtype, call: str
) -> None:
    assert call in _code(kernel, dtype)
