"""Integer ``torch.clamp`` by a Python integer that the tensor's dtype cannot
hold.

Since PyTorch 2.15 eager compares the elements of an integer tensor with a
Python integer bound as it is: a lower bound below the dtype's range, or an
upper bound above it, changes no element.  The lowering converted the bound
to the dtype first, so ``torch.clamp(x_uint8, -5, 300)`` clamped from below
at 251 and from above at 44.

Only a bound that the clamp call writes as an integer is traced as eager
applies it, in a kernel whose clamps all write their bounds and that
registers no tunable.  Every other bound is still converted: a name, a
size, a number that tracing computed, a symbolic scalar, and with one of
them every written bound of its kernel (``KNOWN_GAPS.md``,
``clamp-bound-not-a-python-integer``); the last tests of the module hold
those results.

The Triton tests run the generated code in Triton's CPU interpreter or read
it; the CuTe tests read the generated source.  ``test_misc.py`` holds the GPU
check.
"""

from __future__ import annotations

import ast
import re
from typing import TYPE_CHECKING

import pytest
import torch
import torch.nn.functional as F

import helion
from helion._compiler import clamp_bounds
from helion._testing import cpu_render_target
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import kernel_body
from helion._testing.triton_codegen import cpu_codegen as cpu_codegen
from helion._testing.triton_codegen import interpret_triton_selection
from helion.autotuner import EnumFragment
from helion.autotuner import IntegerFragment
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    from typing import Any

    from helion.runtime.kernel import Kernel

pytestmark = [
    pytest.mark.cpu_only,
    skipIfRefEagerMark("reads or interprets generated source"),
]

# Older eager converts the bound, as the traced op then still does.
_unconverted_bounds = pytest.mark.skipif(
    not clamp_bounds.eager_compares_python_integers(),
    reason="this eager converts a clamp bound to the tensor's dtype",
)

_FAR = 2**40


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _far_bounds(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([8, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        out[0, tile] = torch.clamp(v, -(2**40), 2**40)
        out[1, tile] = torch.clamp(v, -(2**40), 7)
        out[2, tile] = torch.clamp(v, 3, 2**40)
        out[3, tile] = torch.clamp_min(v, -(2**40))
        out[4, tile] = torch.clamp_max(v, 2**40)
        out[5, tile] = v.clamp(max=2**40)
        out[6, tile] = torch.clip(v, -(2**40), 100)
        out[7, tile] = F.hardtanh(v, -(2**40), 100)
    return out


def _far_bounds_reference(v: torch.Tensor) -> torch.Tensor:
    return torch.stack(
        [
            torch.clamp(v, -_FAR, _FAR),
            torch.clamp(v, -_FAR, 7),
            torch.clamp(v, 3, _FAR),
            torch.clamp_min(v, -_FAR),
            torch.clamp_max(v, _FAR),
            v.clamp(max=_FAR),
            torch.clip(v, -_FAR, 100),
            F.hardtanh(v, -_FAR, 100),
        ]
    )


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _near_bounds(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([6, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        out[0, tile] = torch.clamp(-v, -5, 7)
        out[1, tile] = torch.clamp(v, -1, 255)
        out[2, tile] = torch.clamp(v, 0, 256)
        out[3, tile] = torch.clamp(v, 3, 300)
        out[4, tile] = torch.clamp_min(v, -129)
        out[5, tile] = torch.clamp_max(v, 128)
    return out


def _near_bounds_reference(v: torch.Tensor) -> torch.Tensor:
    return torch.stack(
        [
            torch.clamp(-v, -5, 7),
            torch.clamp(v, -1, 255),
            torch.clamp(v, 0, 256),
            torch.clamp(v, 3, 300),
            torch.clamp_min(v, -129),
            torch.clamp_max(v, 128),
        ]
    )


def _capped(v: torch.Tensor) -> torch.Tensor:
    return torch.clamp_max(v, 300)


# Python integers that the clamp call does not write: a name, a size under
# static shapes and arithmetic of them, a call, and a clamp inside a function
# that the kernel calls.  The table has 300 entries.
@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _bounds_the_call_does_not_write(
    x: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    out = torch.empty([5, x.size(0)], dtype=x.dtype, device=x.device)
    low = -5
    entries = table.size(0)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        out[0, tile] = torch.clamp_min(v, low)
        out[1, tile] = torch.clamp_max(v, entries)
        out[2, tile] = torch.clamp(v, 3 - entries, table.size(0) + 1)
        out[3, tile] = torch.clamp_max(v, abs(-300))
        out[4, tile] = _capped(v)
    return out


# One clamp whose bound its call does not write keeps the lowering of every
# clamp of its kernel.  The named ``low`` stands beside a written bound in
# one call; under one in a clamp of a clamp, with another op between the
# two; the third clamp reads what the first stored, and the last one has
# nothing to do with ``low``.
@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _a_named_bound_among_written_ones(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([4, x.size(0)], dtype=x.dtype, device=x.device)
    low = -5
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        out[0, tile] = torch.clamp(v, low, 2**40)
        out[1, tile] = torch.clamp_max(torch.clamp_min(v, low - 1) * 1, 301)
        out[2, tile] = torch.clamp_max(out[0, tile], 302)
        out[3, tile] = torch.clamp(v, -7, 303)
    return out


# The argument ``low`` is -5 where the kernel runs, so the two conversions
# together return 44 for every element, which is eager's result for an input
# of 44s; with the 300 dropped the lower bound's 251 would show.  The first
# two rows are the reviewers' kernel; in the others the value passes another
# op and a stored tensor on its way to the written bound.
@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _an_argument_beside_a_written_bound(x: torch.Tensor, low: int) -> torch.Tensor:
    out = torch.empty([4, x.size(0)], dtype=x.dtype, device=x.device)
    stored = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        out[0, tile] = torch.clamp(v, low, 300)
        out[1, tile] = torch.clamp_max(torch.clamp_min(v, low), 300)
        out[2, tile] = torch.clamp_max(torch.clamp_min(v, low) * 1, 300)
        stored[tile] = torch.clamp_min(v, low)
        out[3, tile] = torch.clamp_max(stored[tile], 300)
    return out


def _at_most(v: torch.Tensor, bound: int) -> torch.Tensor:
    return torch.clamp_max(v, bound)


def clamp_max(v: torch.Tensor, bound: int) -> torch.Tensor:
    """Named as torch's function: the name alone makes no call a clamp."""
    return torch.clamp_max(v, bound)


_upper = torch.clamp_max


# Every bound of the kernel is written, so all but the 3, which uint8 holds,
# are dropped: clamps of clamps in one statement and in two, a call of
# torch's function under another name, and the clamp of a function that the
# kernel defines, which is part of the source that is traced.
@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _written_bounds_in_clamps_of_clamps_and_calls(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([5, x.size(0)], dtype=x.dtype, device=x.device)

    def capped(v: torch.Tensor) -> torch.Tensor:
        return torch.clamp_max(v, 307)

    for tile in hl.tile(x.size(0)):
        v = x[tile]
        out[0, tile] = torch.clamp_max(torch.clamp_min(v, -5), 300)
        inner = torch.clamp_min(v, -6)
        out[1, tile] = torch.clamp_max(inner, 301)
        out[2, tile] = torch.clamp(torch.clamp(v, 3, 302), -9, 400)
        out[3, tile] = _upper(v, 306)
        out[4, tile] = capped(v)
    return out


# A float tensor's clamp does not count among the clamps of its kernel: its
# bounds, an argument and a float, convert to no integer dtype.
@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _a_float_clamp_beside_a_written_bound(x: torch.Tensor, low: float) -> torch.Tensor:
    out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        halves = torch.clamp(x[tile] * 0.5, low, 100.5)
        out[tile] = halves + torch.clamp_max(x[tile], 300)
    return out


# Calls that write an integer but are no clamps of torch: each function
# clamps by its parameter.  One is defined outside the kernel, one is named
# as torch's function, one is defined in the kernel.
@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _bounds_passed_to_functions(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([3, x.size(0)], dtype=x.dtype, device=x.device)

    def at_most(v: torch.Tensor, bound: int) -> torch.Tensor:
        return torch.clamp_max(v, bound)

    for tile in hl.tile(x.size(0)):
        v = x[tile]
        out[0, tile] = _at_most(v, 304)
        out[1, tile] = clamp_max(v, 305)
        out[2, tile] = at_most(v, 308)
    return out


# The call writes its 300 over the 300 of ``_capped``, a function from
# outside the kernel whose clamp no call of the kernel writes: the same
# number on the same side, traced while the call's argument is evaluated.
@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _a_written_bound_over_a_function_s(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.clamp_max(_capped(x[tile]), 300)
    return out


# The two clamps are in two graphs: the inner loop's takes ``first`` in from
# outside.  ``low`` is the argument in the first kernel and written in the
# second.
@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _an_argument_bound_in_the_outer_loop(x: torch.Tensor, low: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m in hl.tile(x.size(0)):
        first = torch.clamp_min(x[tile_m, 0], low)
        for tile_n in hl.tile(x.size(1)):
            capped = torch.clamp_max(first, 300)
            out[tile_m, tile_n] = x[tile_m, tile_n] + capped[:, None]
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _written_bounds_in_two_loops(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m in hl.tile(x.size(0)):
        first = torch.clamp_min(x[tile_m, 0], -5)
        for tile_n in hl.tile(x.size(1)):
            capped = torch.clamp_max(first, 300)
            out[tile_m, tile_n] = x[tile_m, tile_n] + capped[:, None]
    return out


# The graph of an inner loop or of a branch holds the clamped value as a node
# of the outer graph: an ``hl.grid`` loop reduces it, which asks that node
# for its lowering; an inner tile loop multiplies by it and reduces; a
# branch adds to it.
@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _a_dropped_bound_reduced_in_a_grid_loop(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0), 2], dtype=torch.int64, device=x.device)
    for tile in hl.tile(x.size(0)):
        rows = torch.clamp_min(x[tile, :], -256)
        for j in hl.grid(2):
            out[tile, j] = rows.sum(dim=1)
    return out


def _grid_loop_reference(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp_min(x, -256).sum(dim=1)[:, None].expand(-1, 2)


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _a_dropped_bound_reduced_in_a_tile_loop(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=torch.int64, device=x.device)
    for tile_m in hl.tile(x.size(0)):
        low = torch.clamp_min(x[tile_m, 0], -256)
        acc = hl.zeros([tile_m], dtype=torch.int64)
        for tile_n in hl.tile(x.size(1)):
            acc = acc + (x[tile_m, tile_n] * low[:, None]).to(torch.int64).sum(-1)
        out[tile_m] = acc
    return out


def _tile_loop_reference(x: torch.Tensor) -> torch.Tensor:
    return (x * torch.clamp_min(x[:, 0], -256)[:, None]).to(torch.int64).sum(-1)


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _a_dropped_bound_read_in_a_branch(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0), block_size=4):
        rows = torch.clamp_max(x[tile, :], 511)
        if tile.begin < 4:
            out[tile, :] = rows + 1
        else:
            out[tile, :] = rows
    return out


def _branch_reference(x: torch.Tensor) -> torch.Tensor:
    rows = torch.clamp_max(x, 511)
    return torch.cat([rows[:4] + 1, rows[4:]])


# A config can give ``scale`` its other choice, of another Python type than
# the one the kernel was traced with: int8 elements times 2 are int8, times
# 0.5 float32, for which -1000 is a bound like any other.
@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _scaled_by_an_int_or_a_float(x: torch.Tensor) -> torch.Tensor:
    scale = hl.register_tunable("scale", EnumFragment((2, 0.5)))
    out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.clamp(x[tile] * scale, -1000)
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _scaled_by_a_float_or_an_int(x: torch.Tensor) -> torch.Tensor:
    scale = hl.register_tunable("scale", EnumFragment((0.5, 2)))
    out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.clamp(x[tile] * scale, -1000)
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _in_place_lower_bounds(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        below = x[tile] + 0
        below.clamp_min_(-129)
        out[0, tile] = below
        inside = x[tile] + 0
        inside.clamp_min_(3)
        out[1, tile] = inside
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _maxima_around_a_dropped_bound(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        inner = torch.clamp(torch.maximum(-v, -(v * 2)), max=2**40)
        out[tile] = torch.maximum(inner, -(v + 1))
    return out


def _capped_maximum(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.clamp_max(torch.maximum(a, b), 300)


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _reduced_rows(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        reduced = hl.reduce(_capped_maximum, x[tile, :], dim=1)
        out[tile] = torch.clamp_min(reduced, -5)
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _scanned_rows(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        scanned = hl.associative_scan(_capped_maximum, x[tile, :], dim=1)
        out[tile, :] = torch.clamp_min(scanned, -5)
    return out


@helion.kernel(backend="triton", static_shapes=False, autotune_effort="none")
def _specialized_size_bound(x: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    entries = hl.specialize(table.size(0))
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.clamp_max(x[tile], entries)
    return out


# Kernels whose trace reads a symbolic value at its hint.  The block size has
# the hint 32, where the host statement's min() is 3: ``high`` is 256 there,
# 0 in eight bits and its value for a block size of 4, and ``low`` is 3, its
# value for a block size of 6 or more.
@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _bound_from_a_block_size_hint(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    block_size = hl.register_block_size(x.size(0))
    high = min(block_size - 3, 3) * 128 - 128
    for tile in hl.tile(x.size(0), block_size=block_size):
        out[tile] = torch.clamp_max(x[tile], high)
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _literal_beside_a_hint(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    block_size = hl.register_block_size(x.size(0))
    low = min(block_size - 3, 3)
    for tile in hl.tile(x.size(0), block_size=block_size):
        out[tile] = torch.clamp_max(x[tile], 300) + low
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _hardtanh_by_an_argument(x: torch.Tensor, low: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = F.hardtanh(x[tile], low, 300)
    return out


def _picked(n: int) -> int:
    return 300 if n > 2 else 7


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _bound_from_a_called_function(x: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.clamp_max(x[tile], _picked(n))
    return out


# The kernels of KNOWN_GAPS.md, clamp-bound-not-a-python-integer.
_LIMIT = 300


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _module_constant_bound(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.clamp_max(x[tile], _LIMIT)
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _host_computed_bound(x: torch.Tensor, high: int) -> torch.Tensor:
    out = torch.empty_like(x)
    doubled = high * 2
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.clamp_max(x[tile], doubled)
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _tunable_bound(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    limit = hl.register_tunable("limit", IntegerFragment(1, 64, 4))
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.clamp_min(x[tile], limit - 9)
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _argument_bound(x: torch.Tensor, high: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.clamp_max(x[tile], high)
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _loop_value_bound(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0), block_size=4):
        out[tile] = torch.clamp_min(x[tile], tile.begin - 5)
    return out


def _values(dtype: torch.dtype) -> torch.Tensor:
    """The ends of ``dtype``'s range, the values next to every bound of this
    module that lies in it, and a ramp in between."""
    info = torch.iinfo(dtype)
    marks = [0, 3, 7, 100, 127, 128, 255, 256, 300, 32767, 65535, 70000]
    marks += [2**31 - 1, 2**62, 2**63, 2**63 + 6]
    near = [mark + step for mark in marks for step in (-1, 0, 1)]
    near += [-value for value in near] + [info.min, info.max]
    ramp = range(info.min, info.max, max(1, (info.max - info.min) // 41))
    values = sorted({v for v in (*near, *ramp) if info.min <= v <= info.max})
    return torch.tensor(values, dtype=dtype)


# The code of each kernel of the module for one set of arguments, rendered
# once: (the kernel's name, its tensors' dtypes and shapes, its numbers).
_CODE: dict[tuple[object, ...], str] = {}


def _triton_code(kernel: Kernel[Any], args: tuple[object, ...]) -> str:
    """``kernel``'s Triton code for ``args`` at its default config."""
    key = (
        kernel.name,
        *(
            (arg.dtype, tuple(arg.shape)) if isinstance(arg, torch.Tensor) else arg
            for arg in args
        ),
    )
    if key not in _CODE:
        bound = kernel._bind_isolated(args)
        _CODE[key] = bound.to_code(bound.config_spec.default_config())
    return _CODE[key]


def _interpret(
    kernel: Kernel[Any],
    args: tuple[object, ...],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> torch.Tensor:
    """``kernel``'s Triton code for ``args`` at its default config, run on
    them in Triton's CPU interpreter."""
    code = _triton_code(kernel, args)
    result = interpret_triton_selection(code, args, tmp_path / "clamp.py", monkeypatch)
    assert isinstance(result, torch.Tensor)
    return result


def _cute_body(kernel: Kernel[Any], args: tuple[object, ...]) -> str:
    """The device function the CuTe backend generates for ``kernel``'s
    source."""
    with cpu_render_target():
        bound = cpu_bind(
            helion.kernel(
                kernel.fn,
                backend="cute",
                static_shapes=kernel.settings.static_shapes,
                autotune_effort="none",
            ),
            args,
        )
        return kernel_body(bound.to_code(bound.config_spec.default_config()))


# Seven dtypes: 2**40 lies outside six of them, signed and unsigned at each
# width up to 32 bits, and inside int64, where the bounds clamp.
@_unconverted_bounds
@skipUnlessBackends(["triton"])
@pytest.mark.parametrize(
    "dtype",
    [
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.uint16,
        torch.int32,
        torch.uint32,
        torch.int64,
    ],
    ids=str,
)
def test_literal_bounds_far_outside_the_dtype_equal_eager(
    cpu_codegen: None,
    dtype: torch.dtype,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x = _values(dtype)
    result = _interpret(_far_bounds, (x,), tmp_path, monkeypatch)
    assert torch.equal(result, _far_bounds_reference(x))


@_unconverted_bounds
@skipUnlessBackends(["triton"])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.int8], ids=str)
def test_literal_bounds_next_to_the_dtype_equal_eager(
    cpu_codegen: None,
    dtype: torch.dtype,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each bound of the kernel is one past an end of uint8's range or of
    int8's, or (-5, 7 and 3) inside both."""
    x = _values(dtype)
    result = _interpret(_near_bounds, (x,), tmp_path, monkeypatch)
    assert torch.equal(result, _near_bounds_reference(x))


@_unconverted_bounds
@skipUnlessBackends(["triton"])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.int8], ids=str)
def test_an_in_place_lower_bound_equals_eager(
    cpu_codegen: None,
    dtype: torch.dtype,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``clamp_min_`` decomposes into the op that is traced without the
    bound."""
    x = _values(dtype)
    result = _interpret(_in_place_lower_bounds, (x,), tmp_path, monkeypatch)
    reference = torch.stack([x.clone().clamp_min_(-129), x.clone().clamp_min_(3)])
    assert torch.equal(result, reference)


def _constants(code: str) -> list[str]:
    """The constants of ``code``, each bound of a clamp that was not dropped
    among them, in the order of the kernel's statements."""
    return re.findall(r"tl\.full\(\[\], (-?[\d.]+), tl\.", code)


# The ten bounds of the six clamps of ``_near_bounds``.
_NEAR_BOUNDS = ["-5", "7", "-1", "255", "0", "256", "3", "300", "-129", "128"]


@_unconverted_bounds
@skipUnlessBackends(["triton"])
def test_only_a_bound_outside_the_dtype_is_dropped(cpu_codegen: None) -> None:
    """Of the ten bounds, -5, -1, 256, 300 and -129 are outside uint8 and
    change nothing; every one is inside int16.  A float tensor's clamp is
    not looked at."""
    for x, constants in (
        # The code that the interpreter test above runs.
        (_values(torch.uint8), ["7", "255", "0", "3", "128"]),
        (torch.empty(64, dtype=torch.int16), _NEAR_BOUNDS),
        (torch.empty(64), [bound + ".0" for bound in _NEAR_BOUNDS]),
    ):
        assert _constants(_triton_code(_near_bounds, (x,))) == constants


@skipUnlessBackends(["triton"])
def test_where_eager_converts_the_bound_no_bound_is_dropped(
    cpu_codegen: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Eager before PyTorch 2.15 converts the bound, which is what the stock
    lowering computes: the ten bounds stay."""
    monkeypatch.setattr(clamp_bounds, "eager_compares_python_integers", lambda: False)
    # Traced here, under the patch, and kept out of the module's rendered
    # code.
    bound = _near_bounds._bind_isolated((torch.empty(64, dtype=torch.uint8),))
    code = bound.to_code(bound.config_spec.default_config())
    assert _constants(code) == _NEAR_BOUNDS


@skipUnlessBackends(["triton"])
def test_a_bound_that_the_call_does_not_write_keeps_its_lowering(
    cpu_codegen: None,
) -> None:
    """A name bound to a literal, a size under static shapes, arithmetic of
    them, the result of a call and a clamp inside a function that the kernel
    calls are Python integers where the clamp is traced, but the call does
    not write them: each keeps its constant.  So does a size that
    ``hl.specialize`` fixes."""
    x = torch.empty(64, dtype=torch.uint8)
    table = torch.empty(300)
    code = _triton_code(_bounds_the_call_does_not_write, (x, table))
    assert _constants(code) == ["-5", "300", "-297", "301", "300", "300"]
    code = _triton_code(_specialized_size_bound, (x, table))
    assert _constants(code) == ["300"]


@_unconverted_bounds
@skipUnlessBackends(["triton"])
def test_a_bound_that_is_not_written_keeps_every_bound_of_its_kernel(
    cpu_codegen: None,
) -> None:
    """A written bound in a kernel with a bound that is not written is
    converted as before: the two conversions together can be right where
    one of them alone is not, and the pass does not follow a value from one
    clamp to another.  (The GPU check of test_misc.py runs the second
    kernel on an input of 44s; Triton's interpreter has no 300 of uint8.)"""
    x = torch.empty(64, dtype=torch.uint8)
    code = _triton_code(_a_named_bound_among_written_ones, (x,))
    kept = ["-5", "1099511627776", "-6", "1", "301", "302", "-7", "303"]
    assert _constants(code) == kept
    # The argument is a symbolic bound: no constant.  Every 300 stays.
    code = _triton_code(_an_argument_beside_a_written_bound, (x, -5))
    assert [bound for bound in _constants(code) if bound != "1"] == ["300"] * 4
    assert code.count("tl.maximum(") == code.count("tl.minimum(") == 4
    # Only the outer 300 is the call's.
    code = _triton_code(_a_written_bound_over_a_function_s, (x,))
    assert _constants(code) == ["300", "300"]


@_unconverted_bounds
@skipUnlessBackends(["triton"])
def test_a_kernel_whose_bounds_are_all_written_drops_each_one_outside_the_dtype(
    cpu_codegen: None,
) -> None:
    x = torch.empty(64, dtype=torch.uint8)
    code = _triton_code(_written_bounds_in_clamps_of_clamps_and_calls, (x,))
    assert _constants(code) == ["3"]
    code = _triton_code(_bounds_passed_to_functions, (x,))
    assert _constants(code) == ["304", "305", "308"]
    # The factor and the float tensor's upper bound, and no 300.
    code = _triton_code(_a_float_clamp_beside_a_written_bound, (x, 1.5))
    assert _constants(code) == ["0.5", "100.5"]
    assert code.count("tl.maximum(") == code.count("tl.minimum(") == 1


@_unconverted_bounds
@skipUnlessBackends(["triton"])
def test_the_clamps_of_every_loop_of_a_kernel_are_looked_at_together(
    cpu_codegen: None,
) -> None:
    """A bound that is not written in the outer loop keeps the written one
    of the inner loop, whose graph is another one."""
    x = torch.empty(8, 8, dtype=torch.uint8)
    code = _triton_code(_an_argument_bound_in_the_outer_loop, (x, -5))
    assert _constants(code) == ["300"]
    assert code.count("tl.maximum(") == code.count("tl.minimum(") == 1
    code = _triton_code(_written_bounds_in_two_loops, (x,))
    assert _constants(code) == []
    assert code.count("tl.maximum(") == code.count("tl.minimum(") == 0


@_unconverted_bounds
@skipUnlessBackends(["triton"])
@pytest.mark.parametrize(
    ("kernel", "reference", "constants"),
    [
        (_a_dropped_bound_reduced_in_a_grid_loop, _grid_loop_reference, []),
        (_a_dropped_bound_reduced_in_a_tile_loop, _tile_loop_reference, []),
        (_a_dropped_bound_read_in_a_branch, _branch_reference, ["1"]),
    ],
    ids=["grid-loop", "tile-loop", "branch"],
)
def test_a_dropped_bound_whose_value_a_nested_graph_takes_in_equals_eager(
    cpu_codegen: None,
    kernel: Kernel[Any],
    reference: Callable[[torch.Tensor], torch.Tensor],
    constants: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The copy stands where the clamp stood, as the same node: the nested
    graph holds the node itself beside its placeholder for it."""
    x = (torch.arange(56) * 37 % 256).to(torch.uint8).reshape(8, 7)
    assert _constants(_triton_code(kernel, (x,))) == constants
    result = _interpret(kernel, (x,), tmp_path, monkeypatch)
    assert torch.equal(result, reference(x))


# Both orders of the choices, each rendered for both choices: the code of
# the clamp is the stock one whichever type the kernel was traced with.
@_unconverted_bounds
@skipUnlessBackends(["triton"])
@pytest.mark.parametrize(
    "kernel",
    [_scaled_by_an_int_or_a_float, _scaled_by_a_float_or_an_int],
    ids=["traced-with-the-int", "traced-with-the-float"],
)
def test_no_bound_is_dropped_in_a_kernel_with_a_tunable(
    cpu_codegen: None,
    kernel: Kernel[Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A config that gives the tunable its float choice types the clamped
    tensor float32, where -1000 clamps.  With the bound dropped at the
    traced int8, that config was refused (the copy is no operation that
    ``selected_tunable_types`` types again)."""
    x = torch.arange(-128, 128, 4, dtype=torch.int8)
    bound = kernel._bind_isolated((x,))
    as_int8 = bound.to_code(helion.Config(block_sizes=[32], scale=2))
    assert _constants(as_int8) == ["-1000"]
    as_float32 = bound.to_code(helion.Config(block_sizes=[32], scale=0.5))
    assert _constants(as_float32) == ["-1000.0"]
    path = tmp_path / "scaled.py"
    result = interpret_triton_selection(as_float32, (x,), path, monkeypatch)
    assert isinstance(result, torch.Tensor)
    assert torch.equal(result, torch.clamp(x * 0.5, -1000))


def test_a_node_is_marked_by_the_side_and_the_value_of_its_bound() -> None:
    """No kernel shows the side: eager rejects a lower bound above the
    dtype's range and an upper one below it, so a written bound that changes
    nothing on one side has no place on the other."""
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    lower = graph.call_function(torch.ops.aten.clamp_min.default, (x, 300))
    upper = graph.call_function(torch.ops.aten.clamp_max.default, (lower, 300))
    other = graph.call_function(torch.ops.aten.clamp_max.default, (upper, 301))
    nodes = [lower, upper, other]
    # A call that writes 300 as its lower bound only, then one that writes
    # 301 as its upper bound.
    clamp_bounds.mark_written_bounds((300, None), nodes)
    assert ["clamp_bound_written" in node.meta for node in nodes] == [
        True,
        False,
        False,
    ]
    clamp_bounds.mark_written_bounds((None, 301), nodes)
    assert ["clamp_bound_written" in node.meta for node in nodes] == [True, False, True]


def test_a_written_bound_changes_nothing_on_one_side_of_the_dtype() -> None:
    """A lower bound below the range and an upper bound above it; not the
    ends of the range, and not the other side, which eager rejects before
    a kernel is traced."""
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty(4, dtype=torch.uint8)
    lower = torch.ops.aten.clamp_min.default
    upper = torch.ops.aten.clamp_max.default
    for target, bound, changes_nothing in (
        (lower, -1, True),
        (lower, 0, False),
        (lower, 256, False),
        (upper, 256, True),
        (upper, 255, False),
        (upper, -1, False),
    ):
        node = graph.call_function(target, (x, bound))
        assert clamp_bounds._changes_nothing(node) is changes_nothing
    x.meta["val"] = torch.empty(4)
    node = graph.call_function(upper, (x, 2**200))
    assert not clamp_bounds._changes_nothing(node)


# The forms are a closed list: one case for each operator that is taken,
# and one for each kind of expression that is not.  Nothing is compiled.
@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("300", 300),
        ("-5", -5),
        ("+7", 7),
        ("2**40 - 1", 2**40 - 1),
        ("-(2**40)", -(2**40)),
        ("1 << 40", 1 << 40),
        ("3 * 100 + 5", 305),
        ("low", None),
        ("-low", None),
        ("300 + low", None),
        ("limits.high", None),
        ("limits[0]", None),
        ("int(300)", None),
        ("x.size(0)", None),
        ("300.0", None),
        ("True", None),
        ("2**1000", None),
        ("2**-1", None),
        ("7 // 2", None),
    ],
)
def test_what_counts_as_a_written_integer(text: str, value: int | None) -> None:
    """A literal and ``-``, ``+``, ``*``, ``**`` and ``<<`` of literals; no
    name, call, float, bool, or other operator."""
    node = ast.parse(text, mode="eval").body
    assert clamp_bounds._written_integer(node) == value


# One case for each clamp callable and each way of passing a bound (by
# position, by keyword, to a method, in place, beside spread arguments,
# under another name), and calls that are no clamps of torch: two other
# functions, a function that clamps by its parameter, and one that is only
# named as torch's.  Nothing is compiled.
@pytest.mark.parametrize(
    ("func", "call", "bounds"),
    [
        (torch.clamp, "torch.clamp(v, -5, 300)", (-5, 300)),
        (torch.clamp, "torch.clamp(v, max=300)", (None, 300)),
        (torch.clamp, "torch.clamp(v, low, max=2**40)", (None, 2**40)),
        (torch.clip, "torch.clip(v, min=-5)", (-5, None)),
        (torch.clamp_min, "torch.clamp_min(v, -5)", (-5, None)),
        (torch.clamp_max, "torch.clamp_max(v, 300)", (None, 300)),
        (torch.ones(1).clamp, "v.clamp(-5, 300)", (-5, 300)),
        (torch.ones(1).clamp_min_, "v.clamp_min_(-5)", (-5, None)),
        (F.hardtanh, "F.hardtanh(v, -5, 300)", (-5, 300)),
        (F.hardtanh, "F.hardtanh(v, max_val=300)", (None, 300)),
        (torch.Tensor.clamp, "torch.Tensor.clamp(v, -5, 300)", (-5, 300)),
        (torch.clamp, "torch.clamp(v, *bounds, 300)", (None, None)),
        (torch.clamp, "torch.clamp(v, max=300, **bounds)", (None, None)),
        (_upper, "_upper(v, 306)", (None, 306)),
        (torch.maximum, "torch.maximum(v, 300)", (None, None)),
        (max, "max(v, 300)", (None, None)),
        (_at_most, "_at_most(v, 304)", (None, None)),
        (clamp_max, "clamp_max(v, 305)", (None, None)),
    ],
)
def test_which_bounds_a_clamp_call_writes(
    func: object, call: str, bounds: tuple[int | None, int | None]
) -> None:
    """The lower and the upper bound, by keyword or by position behind the
    tensor (a method has no tensor argument), for torch's clamps only."""
    node = ast.parse(call, mode="eval").body
    assert isinstance(node, ast.Call)
    assert clamp_bounds.written_clamp_bounds(func, node) == bounds


# A Python integer that tracing took from a hint reaches the call through a
# call or a name, so it is not written: the stock lowering wraps it, which
# is the bound's value in the first kernel (the GPU check of test_misc.py
# runs it).  The written 300 of the second kernel is the bound of its
# kernel's one clamp and is dropped; the one of the third stands beside the
# limit that ``F.hardtanh`` converted at the hint and stays with it; so does
# the 300 that a function outside the kernel picked.
@_unconverted_bounds
@skipUnlessBackends(["triton"])
@pytest.mark.parametrize(
    ("kernel", "scalars", "constants"),
    [
        (_bound_from_a_block_size_hint, (), ["256"]),
        (_literal_beside_a_hint, (), ["3"]),
        (_hardtanh_by_an_argument, (-5,), ["-5", "300"]),
        (_bound_from_a_called_function, (4,), ["300"]),
    ],
    ids=[
        "block-size",
        "literal-beside",
        "hardtanh-argument",
        "called-function",
    ],
)
def test_a_number_that_tracing_took_at_a_hint_keeps_its_lowering(
    cpu_codegen: None,
    kernel: Kernel[Any],
    scalars: tuple[int, ...],
    constants: list[str],
) -> None:
    code = _triton_code(kernel, (torch.empty(32, dtype=torch.uint8), *scalars))
    assert _constants(code) == constants


@_unconverted_bounds
@skipUnlessBackends(["cute"])
def test_cute_drops_a_literal_bound_that_changes_nothing() -> None:
    body = _cute_body(_near_bounds, (torch.empty(64, dtype=torch.uint8),))
    # Of the ten bounds of the six clamps, -5, -1, 256, 300 and -129 are
    # outside uint8 and change nothing: no extremum is emitted for them
    # (-5 was 251, 256 was 0, 300 was 44).
    assert re.findall(r"= cutlass\.Uint8\((-?\d+)\)$", body, flags=re.MULTILINE) == [
        "7",
        "255",
        "0",
        "3",
        "128",
    ]
    assert body.count("cute.math.max(") == 2
    assert body.count("cute.math.min(") == 3


@_unconverted_bounds
@skipUnlessBackends(["cute"])
def test_cute_keys_the_maxima_around_a_dropped_bound() -> None:
    """ptxas fuses two int32 maxima into one instruction that loses a
    negation, so a chain of them compares unsigned keys.  A clamp between
    the two whose bound changes nothing is a copy, which the chain rule
    looks through: as the minimum against the end of the range that the
    optimizer removes, it would have hidden the chain."""
    args = (torch.empty(64, dtype=torch.int32),)
    body = _cute_body(_maxima_around_a_dropped_bound, args)
    assert body.count("cute.math.min(") == 0
    keyed = re.findall(r"= cutlass\.Int32\(cute\.math\.max\(cutlass\.Uint32\(", body)
    assert len(keyed) == body.count("cute.math.max(") == 2


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize(
    "kernel", [_reduced_rows, _scanned_rows], ids=["reduce", "associative_scan"]
)
def test_a_clamp_in_a_combine_function_keeps_its_lowering(
    cpu_codegen: None, kernel: Kernel[Any]
) -> None:
    """The combine functions of ``hl.reduce`` and ``hl.associative_scan`` are
    traced as Python functions, not from the kernel's source: the 300 that
    one of them writes keeps its constant, and with it the -5 that the
    kernel's own clamp writes."""
    code = _triton_code(kernel, (torch.empty(8, 64, dtype=torch.uint8),))
    assert "tl.full([], 300" in code
    assert "tl.full([], -5" in code


def _unsigned_below(x: torch.Tensor, bits: int) -> torch.Tensor:
    """Where ``x``, read as an unsigned number, is above the unsigned number
    with int64 ``bits``: its negative elements above ``bits``."""
    return (x < 0) & (x > bits)


def _by_tile(
    x: torch.Tensor, clamp: Callable[[torch.Tensor, int], torch.Tensor]
) -> torch.Tensor:
    """``clamp`` of every tile of four elements of ``x`` and the tile's
    begin."""
    tiles = [clamp(x[begin : begin + 4], begin) for begin in range(0, x.numel(), 4)]
    return torch.cat(tiles)


# KNOWN_GAPS.md, clamp-bound-not-a-python-integer: five bounds that are no
# Python integers where the clamp is traced.  Each case holds what the
# kernel returns today, which is not what eager returns: the bound converted
# to the tensor's dtype (every case but the fourth), and an int64 tensor
# compared as unsigned numbers with a kernel argument of 2**63 or more.
# ``wrong`` counts the elements that differ from eager's.
@skipUnlessBackends(["triton"])
@pytest.mark.parametrize(
    ("kernel", "dtype", "scalars", "converted", "eager", "wrong"),
    [
        (
            _module_constant_bound,
            torch.uint8,
            (),
            lambda x: torch.clamp_max(x, 300 - 256),
            lambda x: x,
            43,
        ),
        (
            _host_computed_bound,
            torch.uint8,
            (150,),
            lambda x: torch.clamp_max(x, 300 - 256),
            lambda x: x,
            43,
        ),
        (
            _tunable_bound,
            torch.uint8,
            (),
            lambda x: torch.clamp_min(x, 256 - 5),
            lambda x: x,
            54,
        ),
        (
            _argument_bound,
            torch.int64,
            (2**63 + 5,),
            lambda x: torch.where(_unsigned_below(x, 5 - 2**63), 5 - 2**63, x),
            lambda x: x,
            56,
        ),
        (
            _loop_value_bound,
            torch.uint32,
            (),
            lambda x: _by_tile(
                x, lambda tile, begin: torch.clamp_min(tile, (begin - 5) % 2**32)
            ),
            lambda x: _by_tile(
                x, lambda tile, begin: torch.clamp_min(tile, max(begin - 5, 0))
            ),
            8,
        ),
    ],
    ids=[
        "module-constant",
        "host-computed",
        "tunable",
        "argument-above-int64",
        "loop-value",
    ],
)
def test_a_bound_that_is_no_python_integer_is_converted(
    cpu_codegen: None,
    kernel: Kernel[Any],
    dtype: torch.dtype,
    scalars: tuple[int, ...],
    converted: Callable[[torch.Tensor], torch.Tensor],
    eager: Callable[[torch.Tensor], torch.Tensor],
    wrong: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x = _values(dtype)
    result = _interpret(kernel, (x, *scalars), tmp_path, monkeypatch)
    # Compared as int64, which holds the values of every case: PyTorch 2.14
    # has no clamp and no comparison of uint32 tensors.
    result = result.to(torch.int64)
    wide = x.to(torch.int64)
    assert torch.equal(result, converted(wide))
    assert int((result != eager(wide)).sum()) == wrong
