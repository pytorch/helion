"""Powers with a scalar operand, lowered by eager's table of kernels.

Eager has no one function for ``x ** exponent`` with a scalar exponent
(``aten/src/ATen/native/Pow.cpp``, ``cuda/PowKernel.cu``).  It picks a
kernel by the exponent: 0 fills with ones and 1 copies, 0.5, -0.5 and -1 run
the sqrt, rsqrt and reciprocal kernels, and then, on the exponent converted
to the tensor's dtype, 2 is ``x * x``, 3 is ``x * x * x``, -2 is
``1 / (x * x)`` and the rest is ``pow``.  An integer tensor takes no
negative integer exponent.  Inductor's lowering has another table, in which
-0.5 is a ``pow`` (+inf for -0.0, where rsqrt gives -inf) and -2 the square
of the reciprocal.

The tests read generated code, bound on the CPU; ``test_misc.py`` holds the
GPU checks against eager.
"""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion import _compat
from helion import exc
from helion._compiler.inductor_lowering import computes_in_fp32
from helion._compiler.triton.backend import TritonBackend
from helion._testing import cpu_render_target
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import aten_operations
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_codegen import cuda_metadata_trace
from helion._testing.cute_codegen import kernel_body
from helion._testing.cute_codegen import power_expression
from helion._testing.triton_codegen import cpu_codegen as cpu_codegen
from helion.autotuner.config_fragment import EnumFragment
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = [
    pytest.mark.cpu_only,
    skipIfRefEagerMark("reads generated source"),
]


def _own_kernels(x: torch.Tensor) -> torch.Tensor:
    """The exponents that eager computes with another op's kernel."""
    out = torch.empty([4, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        out[0, tile] = v**-0.5
        out[1, tile] = torch.pow(v, -2.0)
        out[2, tile] = v**-1
        out[3, tile] = v**0.5
    return out


def _multiplied(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([4, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        out[0, tile] = v**2
        out[1, tile] = v**3.0
        out[2, tile] = v**4
        out[3, tile] = v**-3
    return out


def _steps_in_the_dtype(x: torch.Tensor) -> torch.Tensor:
    """Powers of several steps: the first three are eager's kernels in the
    tensor's dtype (a 16-bit dtype holds -2.0001 as -2), the last is its
    ``pow``."""
    out = torch.empty([4, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        out[0, tile] = v**3
        out[1, tile] = v**-2
        out[2, tile] = v**-2.0001
        out[3, tile] = v**5
    return out


def _powers_of_two(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        out[tile] = 2.0**v
    return out


def _reciprocal_power(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        out[tile] = v**-1
    return out


def _host_exponent(x: torch.Tensor, p: float) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        out[tile] = v**p
    return out


def _unrepresentable_literals(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        out[0, tile] = v**0.1
        out[1, tile] = 1.7**v
    return out


def _scalar_exponent(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        out[tile] = v**1.5
    return out


def _scalar_base(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        out[tile] = 1.5**v
    return out


def _host_base(x: torch.Tensor, p: float) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        out[tile] = p**v
    return out


def _host_integer_exponent(x: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        out[tile] = v**n
    return out


def _loop_scalar_exponent(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        out[tile] = v**tile.begin
    return out


def _ldexp(x: torch.Tensor, n: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        w = n[tile]
        out[tile] = torch.ldexp(v, w)
    return out


def _ldexp_by_one(x: torch.Tensor, n: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    # ``n`` has no dimensions.
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.ldexp(x[tile], n)
    return out


def _ldexp_by_element(
    x: torch.Tensor, n: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.ldexp(x[tile], n[0])
    return out


def _tensor_exponent(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        w = y[tile]
        out[tile] = torch.pow(v, w)
    return out


def _combine(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.maximum(a**-0.5, b**-2)


def _reduced(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[tile] = hl.reduce(_combine, x[tile, :], dim=1, other=1.0)
    return out


def _rounded_halves(x: torch.Tensor) -> torch.Tensor:
    """Literals that bf16 rounds to 0.5 and -0.5."""
    out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        out[0, tile] = v**0.501
        out[1, tile] = v**-0.4999
    return out


def _rounded_reciprocal(x: torch.Tensor) -> torch.Tensor:
    """A literal that the 16-bit dtypes round to -1."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        out[tile] = (v**-1.00004) * v
    return out


def _rounded_integer(x: torch.Tensor) -> torch.Tensor:
    """A literal that fp16 rounds to 4, and the integer itself."""
    out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        out[0, tile] = v**4.001
        out[1, tile] = v**4.0
    return out


def _rounded_to_three(x: torch.Tensor) -> torch.Tensor:
    """A literal that fp16 rounds to 3."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] ** 3.0005
    return out


def _rounded_to_zero(x: torch.Tensor) -> torch.Tensor:
    """A literal that fp32 and the 16-bit dtypes round to zero."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] ** 1e-50
    return out


def _copied_exponent(x: torch.Tensor, p: float) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        q = p
        r = q
        out[tile] = x[tile] ** r
    return out


def _exponent_copied_into_a_nested_loop(x: torch.Tensor, p: float) -> torch.Tensor:
    out = torch.empty_like(x)
    for rows in hl.tile(x.size(0)):
        q = p
        for columns in hl.tile(x.size(1)):
            out[rows, columns] = x[rows, columns] ** q
    return out


def _copy_assigned_again(x: torch.Tensor, p: float) -> torch.Tensor:
    out = torch.empty_like(x)
    for rows in hl.tile(x.size(0)):
        q = p
        for columns in hl.tile(x.size(1)):
            out[rows, columns] = x[rows, columns] ** q
            q = q * 2.0
    return out


def _exponent_of_the_device_loop(x: torch.Tensor, p: float) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        q = p * (tile.begin + 1)
        out[tile] = x[tile] ** q
    return out


def _host_exponent_twice(x: torch.Tensor, p: float) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        out[tile] = v**p + (v * 2) ** p
    return out


def _tunable_exponent(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    p = hl.register_tunable("p", EnumFragment(choices=(1.5, 0.5, -2.0)))
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        out[tile] = v**p
    return out


def _tunable_of_the_device_loop(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        p = hl.register_tunable("p", EnumFragment(choices=(0.5, 0.5000000001, 1.5)))
        v = x[tile]
        out[tile] = v**p
    return out


def _copied_tunable_of_the_device_loop(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        p = hl.register_tunable("p", EnumFragment(choices=(0.5, 0.5000000001, 1.5)))
        q = p
        v = x[tile]
        out[tile] = v**q
    return out


def _computed_from_a_tunable_of_the_device_loop(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        h = hl.register_tunable("h", EnumFragment(choices=(0.25, 0.75)))
        v = x[tile]
        out[tile] = v ** (h * 2)
    return out


def _sums_of_a_tunable_of_the_device_loop(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([4, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        h = hl.register_tunable("h", EnumFragment(choices=(0.1, -0.7, -0.3)))
        q = h
        v = x[tile]
        out[0, tile] = v ** (h + 0.4)
        out[1, tile] = v ** (h + 0.2)
        out[2, tile] = v ** ((h + 0.1) + 2.2)
        out[3, tile] = v ** (q + 0.4)
    return out


def _other_operations_of_a_tunable_of_the_device_loop(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([5, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        h = hl.register_tunable("h", EnumFragment(choices=(-0.5, 2.1)))
        v = x[tile]
        out[0, tile] = v ** (abs(h) + 0.4)
        out[1, tile] = v ** ((h % 1.0) + 0.4)
        out[2, tile] = v ** (h**2 + 0.25)
        out[3, tile] = v ** (math.floor(h) + 0.5)
        out[4, tile] = v ** (round(h) + 0.5)
    return out


def _exponent_that_a_loop_rebinds(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        h = hl.register_tunable("h", EnumFragment(choices=(0.5, 0.25)))
        e = h
        for inner in hl.tile(x.size(1)):
            out[tile, inner] = x[tile, inner] ** e
            e = e + 0.5
    return out


_HALF_OR_MORE = EnumFragment(choices=(0.5, 1.5))


def _copy_saved_ahead_of_the_loop(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        h = hl.register_tunable("h", _HALF_OR_MORE)
        e = h
        saved = e
        for inner in hl.tile(x.size(1)):
            out[tile, inner] = x[tile, inner] ** saved
            e = e + 0.5
    return out


def _copy_saved_ahead_of_the_branch(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        h = hl.register_tunable("h", _HALF_OR_MORE)
        e = h
        q = e
        if tile.begin < 4:
            e = e * 2.0
        out[tile, :] = x[tile, :] ** q
    return out


def _loop_that_reads_ahead_of_the_branch(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        h = hl.register_tunable("h", _HALF_OR_MORE)
        e = h
        for inner in hl.tile(x.size(1)):
            out[tile, inner] = x[tile, inner] ** e
        if tile.begin < 4:
            e = e * 2.0
    return out


def _read_in_the_arm_ahead_of_its_assignment(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        h = hl.register_tunable("h", _HALF_OR_MORE)
        e = h
        if tile.begin < 4:
            out[tile, :] = x[tile, :] ** e
            e = e + 0.5
    return out


def _loop_that_reads_in_the_arm_that_rebinds(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        h = hl.register_tunable("h", _HALF_OR_MORE)
        e = h
        if tile.begin < 4:
            for inner in hl.tile(x.size(1)):
                out[tile, inner] = x[tile, inner] ** e
            e = e + 0.5
    return out


def _exponent_that_a_while_loop_rebinds(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        h = hl.register_tunable("h", _HALF_OR_MORE)
        e = h
        count = hl.full([], 0, dtype=torch.int32)
        while count < 2:
            out[tile, :] = x[tile, :] ** e
            e = e + 0.5
            count = count + 1
    return out


def _branch_that_reads_in_the_loop_that_rebinds(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        h = hl.register_tunable("h", _HALF_OR_MORE)
        e = h
        for inner in hl.tile(x.size(1)):
            if tile.begin < 4:
                out[tile, inner] = x[tile, inner] ** e
            e = e + 0.5
    return out


def _exponent_behind_the_branch_that_rebinds(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        h = hl.register_tunable("h", _HALF_OR_MORE)
        e = h
        if tile.begin < 4:
            e = e + 0.5
        out[tile, :] = x[tile, :] ** e
    return out


def _exponent_that_both_arms_assign(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        h = hl.register_tunable("h", _HALF_OR_MORE)
        e = h
        if tile.begin < 4:
            e = e + 0.5
        else:
            e = e + 1.0
        for inner in hl.tile(x.size(1)):
            out[tile, inner] = x[tile, inner] ** (e + 0.25)
    return out


def _product_by_a_float_that_both_arms_assign(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        h = hl.register_tunable("h", _HALF_OR_MORE)
        e = h
        if tile.begin < 4:
            e = e + 0.5
        else:
            e = e + 1.0
        out[tile, :] = x[tile, :] * e
    return out


def _number_ahead_of_the_loop_that_rebinds(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        h = hl.register_tunable("h", EnumFragment(choices=(0.25, -0.75)))
        e = h + 0.25
        for inner in hl.tile(x.size(1)):
            out[tile, inner] = x[tile, inner] * e
            e = e + 0.5
    return out


def _number_of_a_copy_ahead_of_the_loop_that_rebinds(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        h = hl.register_tunable("h", EnumFragment(choices=(0.25, -0.75)))
        q = h
        e = q + 0.25
        for inner in hl.tile(x.size(1)):
            out[tile, inner] = x[tile, inner] * e
            e = e + 0.5
    return out


def _too_large(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        out[tile] = v**100000
    return out


def _beyond_fp32(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        out[tile] = v**1e39
    return out


def _too_large_for_int64(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] ** 9223372036854775808
    return out


def _literal_modulus(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        out[tile] = torch.fmod(v, 0.7)
    return out


def _inverted_bool_power(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = ~(x[tile] ** True)
    return out


def _kernel(fn: Callable[..., torch.Tensor], backend: str) -> helion.Kernel:
    return helion.kernel(
        fn, backend=backend, static_shapes=True, autotune_effort="none"
    )


def _statements(code: str) -> list[str]:
    """The statements of a device function that compute a value."""
    return re.findall(r"^\s+v_\d+ = (.*)$", code, flags=re.MULTILINE)


def _triton_code(fn: Callable[..., torch.Tensor], *args: object) -> str:
    """``fn``'s Triton code; call it under the ``cpu_codegen`` fixture."""
    bound = _kernel(fn, "triton")._bind_isolated(args)
    return bound.to_code(bound.config_spec.default_config())


def _triton(fn: Callable[..., torch.Tensor], *args: object) -> list[str]:
    """``fn``'s Triton statements; call it under the ``cpu_codegen`` fixture."""
    return _statements(_triton_code(fn, *args))


def _triton_cuda(fn: Callable[..., torch.Tensor], *args: object) -> list[str]:
    """``fn``'s Triton statements when it is traced for a CUDA device, where
    the constants of a 16-bit dtype are fp32 (on the CPU they have the
    dtype)."""
    with cpu_target(), cuda_metadata_trace():
        bound = cpu_bind(_kernel(fn, "triton"), args)
        return _statements(bound.to_code(bound.config_spec.default_config()))


def _libdevice_pow(a: str, b: str, wide: str = "tl.float32") -> str:
    """The Triton backend's ``ops.pow`` of two names."""
    return f"libdevice.pow(tl.cast({a}, {wide}), tl.cast({b}, {wide}))"


def _rsqrt(name: str) -> str:
    """The Triton backend's ``ops.rsqrt`` of a name, as its printer spells
    it for the installed PyTorch: Inductor writes ``libdevice.rsqrt`` for a
    CUDA build and ``tl.rsqrt`` for a ROCm build.  ``cpu_codegen`` models an
    sm90 target but not the build; ``cpu_target`` models a CUDA build."""
    return TritonBackend().inductor_op_overrides().rsqrt(name)


def _cute_code(fn: Callable[..., torch.Tensor], *args: object) -> str:
    with cpu_render_target():
        bound = cpu_bind(_kernel(fn, "cute"), args)
        return bound.to_code(bound.config_spec.default_config())


def _cute(fn: Callable[..., torch.Tensor], *args: object) -> list[str]:
    return _statements(kernel_body(_cute_code(fn, *args)))


def _for_cuda(fn: Callable[..., torch.Tensor], backend: str, *args: object) -> str:
    """``fn``'s code for ``backend``, bound on the CPU for a CUDA device,
    where eager's table is its CUDA kernel's.  A kernel traced on the CPU
    has the CPU kernel's, which has no table for fp16."""
    with cpu_target(), cuda_metadata_trace():
        bound = cpu_bind(_kernel(fn, backend), args)
        return bound.to_code(bound.config_spec.default_config())


def _launched_with(code: str) -> list[str]:
    """The arguments the host function passes to the kernel, after the grid."""
    call = re.search(r"_launcher\(\w+, \([^)]*\), (.*?), \w+=", code)
    assert call is not None
    return call.group(1).split(", ")


@skipUnlessBackends(["triton"])
def test_triton_exponents_with_a_kernel_of_their_own(cpu_codegen: None) -> None:
    assert _triton(_own_kernels, torch.empty(64)) == [
        _rsqrt("v"),
        "v * v",
        "tl.full([], 1.0, tl.float32)",
        "v_2 / v_1",
        "tl.full([], 1.0, tl.float32)",
        "v_4 / v",
        "tl.sqrt_rn(v)",
    ]


@skipUnlessBackends(["triton"])
def test_triton_base_two_keeps_inductors_exp2(cpu_codegen: None) -> None:
    """Inductor lowers ``2.0 ** x`` as ``exp2``, where eager computes
    ``pow(2.0, x)``: its row, kept, which never reached ``ops.pow``."""
    assert _triton(_powers_of_two, torch.empty(64)) == ["libdevice.exp2(v)"]


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize(
    ("dtype", "narrow"),
    [(torch.float16, "tl.float16"), (torch.bfloat16, "tl.bfloat16")],
    ids=["float16", "bfloat16"],
)
def test_triton_16_bit_kernels_compute_in_fp32_and_round(
    cpu_codegen: None, dtype: torch.dtype, narrow: str
) -> None:
    """Each kernel is the op's: its operand converted to fp32 and its result
    rounded, as ``torch.rsqrt``, ``torch.reciprocal`` and ``torch.sqrt`` of
    a 16-bit tensor are.  The square of ``1 / (x * x)`` is a 16-bit product,
    which overflows where eager's does.  For a CUDA device: eager's CPU
    kernel has no table for fp16."""
    x = torch.empty(64, dtype=dtype)
    assert _statements(_for_cuda(_own_kernels, "triton", x)) == [
        "tl.cast(v, tl.float32)",
        "libdevice.rsqrt(v_0)",
        f"tl.cast(v_1, {narrow})",
        f"tl.cast(v * v, {narrow})",
        "tl.cast(v_3, tl.float32)",
        "tl.full([], 1.0, tl.float32)",
        "v_5 / v_4",
        f"tl.cast(v_6, {narrow})",
        "tl.cast(v, tl.float32)",
        "tl.full([], 1.0, tl.float32)",
        "v_9 / v_8",
        f"tl.cast(v_10, {narrow})",
        "tl.cast(v, tl.float32)",
        "tl.sqrt_rn(v_12)",
        f"tl.cast(v_13, {narrow})",
    ]
    assert _triton(_powers_of_two, torch.empty(64, dtype=dtype)) == [
        "tl.cast(v, tl.float32)",
        "libdevice.exp2(v_0)",
        f"tl.cast(v_1, {narrow})",
    ]


@skipUnlessBackends(["triton"])
def test_triton_integer_exponents_multiply_where_eager_does(cpu_codegen: None) -> None:
    """2 and 3 multiply in eager too.  The other integers below 32 in
    magnitude, which Inductor would multiply out (``x ** 4`` by two
    squares, ``x ** -3`` of the reciprocal), are eager's ``pow``."""
    assert _triton(_multiplied, torch.empty(64)) == [
        "v * v",
        "v * v",
        "v_1 * v",
        "tl.full([], 4.0, tl.float32)",
        _libdevice_pow("v", "v_3"),
        "tl.full([], -3.0, tl.float32)",
        _libdevice_pow("v", "v_5"),
    ]


@skipUnlessBackends(["triton"])
def test_triton_combine_function_powers_follow_the_table(cpu_codegen: None) -> None:
    """The combine function of ``hl.reduce`` is traced on its own, and
    lowered through the same table."""
    assert _triton(_reduced, torch.empty(8, 16))[:4] == [
        _rsqrt("param_0"),
        "param_1 * param_1",
        "tl.full([], 1.0, tl.float32)",
        "v_2 / v_1",
    ]


def _in_fp32(
    fn: Callable[..., torch.Tensor], backend: str, *args: object
) -> list[bool]:
    """For each power of ``fn``, bound for a CUDA device, whether the rule
    for compound operations of 16-bit floats computes it in fp32."""
    with cpu_target(), cuda_metadata_trace():
        bound = cpu_bind(_kernel(fn, backend), args)
        bound.to_code(bound.config_spec.default_config())
    return [
        computes_in_fp32(node)
        for node in aten_operations(bound)
        if node.target is torch.ops.aten.pow.Tensor_Scalar
    ]


@skipUnlessBackends(["triton", "cute"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=str)
def test_16_bit_kernels_of_several_steps_stay_in_the_dtype(dtype: torch.dtype) -> None:
    """A compound operation of 16-bit floats is computed in fp32 and rounded
    once on a CUDA device.  Eager's kernels for an exponent of 3 and of -2
    (by the exponent converted to the dtype) are not: they take their two
    steps in the dtype.  Any other integer power is eager's ``pow``, one
    step, which the power's own lowering computes in fp32: no compound
    operation either."""
    backend = helion.Settings().backend
    x = torch.empty(64, dtype=dtype)
    assert _in_fp32(_steps_in_the_dtype, backend, x) == [False] * 4


@skipUnlessBackends(["cute"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=str)
def test_cute_host_exponent_kernels_stay_in_the_dtype(dtype: torch.dtype) -> None:
    """The kernels that a host exponent selects among are eager's, each as
    eager computes it: the select is not lowered again on fp32 operands."""
    x = torch.empty(64, dtype=dtype)
    assert _in_fp32(_host_exponent, "cute", x, 1.5) == [False]


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=str)
def test_triton_float_power_is_libdevice_pow(
    cpu_codegen: None, dtype: torch.dtype
) -> None:
    """Inductor's ``TritonOverrides.pow`` chooses the function and the casts
    of its operands by the dtypes of their CSE variables.  Helion's handler
    gives it plain names, which its dtype rule refuses, so nothing that
    reached ``ops.pow`` lowered for any dtype: a scalar exponent without a
    kernel of its own, a tensor exponent, a scalar base.  The Triton handler
    renders ``libdevice.pow`` itself, on operands converted to the node's
    float dtype."""
    wide = "tl.float64" if dtype == torch.float64 else "tl.float32"
    x = torch.empty(64, dtype=dtype)
    assert _triton(_scalar_exponent, x) == [
        f"tl.full([], 1.5, {wide})",
        _libdevice_pow("v", "v_0", wide),
    ]
    assert _triton(_tensor_exponent, x, x) == [_libdevice_pow("v", "w", wide)]
    assert _triton(_scalar_base, x) == [
        f"tl.full([], 1.5, {wide})",
        _libdevice_pow("v_0", "v", wide),
    ]


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize(
    ("dtype", "narrow", "exponent", "base"),
    [
        (torch.float16, "tl.float16", "0.0999755859375", "1.7001953125"),
        (torch.bfloat16, "tl.bfloat16", "0.10009765625", "1.703125"),
    ],
    ids=["float16", "bfloat16"],
)
def test_triton_16_bit_power_is_computed_in_fp32_and_rounded(
    dtype: torch.dtype, narrow: str, exponent: str, base: str
) -> None:
    """``libdevice.pow`` takes fp32 and fp64: eager computes a 16-bit power
    in fp32 and rounds it once.  Its kernels read a scalar operand converted
    to the 16-bit dtype, which a GPU kernel's fp32 constant does not do by
    itself.  The lowering converts the operands and rounds the result; the
    handler's conversions repeat those of the operands."""
    x = torch.empty(64, dtype=dtype)
    assert _triton_cuda(_tensor_exponent, x, x) == [
        "tl.cast(v, tl.float32)",
        "tl.cast(w, tl.float32)",
        _libdevice_pow("v_0", "v_1"),
        f"tl.cast(v_2, {narrow})",
    ]
    assert _triton_cuda(_unrepresentable_literals, x) == [
        "tl.cast(v, tl.float32)",
        f"tl.full([], {exponent}, tl.float32)",
        _libdevice_pow("v_0", "v_1"),
        f"tl.cast(v_2, {narrow})",
        f"tl.full([], {base}, tl.float32)",
        "tl.cast(v, tl.float32)",
        _libdevice_pow("v_4", "v_5"),
        f"tl.cast(v_6, {narrow})",
    ]


@skipUnlessBackends(["triton"])
def test_triton_integer_base_is_converted_first(cpu_codegen: None) -> None:
    """``x ** 1.5`` of an integer is an fp32 power of the converted base, as
    in eager."""
    assert _triton(_scalar_exponent, torch.empty(64, dtype=torch.int32)) == [
        "tl.cast(v, tl.float32)",
        "tl.full([], 1.5, tl.float32)",
        _libdevice_pow("v_0", "v_1"),
        "tl.cast(v_2, tl.int32)",
    ]


# Before PyTorch 2.12 the Triton backend reached Inductor's power, which
# compiled these forms: nothing is refused there
# (``test_triton_keeps_what_an_older_inductor_compiled``).
_refuses_what_reaches_pow = pytest.mark.skipif(
    not _compat.requires_torch_version("2.12"),
    reason="the Triton backend refuses these powers with PyTorch 2.12 and later",
)


@skipUnlessBackends(["triton"])
@_refuses_what_reaches_pow
def test_triton_refuses_an_ldexp_that_reaches_pow(cpu_codegen: None) -> None:
    """Inductor lowers ``torch.ldexp(x, n)`` of a float ``n`` as
    ``x * 2.0 ** n`` with the power in the dtype of ``x`` and unrounded,
    where eager computes it in the dtype of ``n`` (fp16 ``2.0 ** 16.0`` is
    inf).  It did not compile on Triton, which had no ``pow``, and stays
    refused; so does an integer ``x``, which takes the same lowering.  A
    float ``x`` with an integer ``n`` keeps its ``ldexp``.

    The refusal names a product where that product is eager's ldexp
    (``ldexp_product``): the power of two tensors, for an ``n`` with
    dimensions that is a float, or an integer or bool one under an integer
    ``x``."""
    half, single = torch.empty(64, dtype=torch.float16), torch.empty(64)
    double = torch.empty(64, dtype=torch.float64)
    counts = torch.empty(64, dtype=torch.int32)
    flags = torch.empty(64, dtype=torch.bool)
    refused = "torch.ldexp(x, n) unless `x` is a float tensor and `n` an integer one"
    by_a_float = (
        ". Write the product with the power of a tensor, "
        "`x * torch.full_like(n, 2.0) ** n`, which is what PyTorch computes "
        "for these operands"
    )
    by_an_integer = (
        ". Write the product with the power of a tensor, "
        "`x * torch.full_like(w, 2.0) ** w` with `w = n.float()`, which is "
        "what PyTorch computes for these operands"
    )
    one = torch.empty([])
    for fn, x, n, out, product in (
        (_ldexp, half, half, half, by_a_float),
        (_ldexp, half, single, single, by_a_float),
        (_ldexp, single, half, single, by_a_float),
        (_ldexp, double, single, double, by_a_float),
        (_ldexp, counts, single, single, by_a_float),
        (_ldexp, counts, counts, single, by_an_integer),
        (_ldexp, counts, flags, single, by_an_integer),
        # No product is eager's: a float x scaled by a bool, and an n without
        # dimensions.
        (_ldexp, single, flags, single, ""),
        (_ldexp_by_one, single, one, single, ""),
        (_ldexp_by_one, counts, one, single, ""),
        (_ldexp_by_one, counts, torch.empty([], dtype=torch.int32), single, ""),
    ):
        with pytest.raises(exc.BackendUnsupported) as info:
            _triton(fn, x, n, out)
        assert str(info.value).splitlines()[0].endswith(refused + product)
    # The float x is scaled in float64, which libdevice's ldexp scales for
    # every operand (``HelionTritonOverrides.ldexp``).
    assert _triton(_ldexp, single, counts, single) == [
        "tl.cast(libdevice.ldexp(tl.cast(v, tl.float64), w.to(tl.int32)), tl.float32)"
    ]


@skipUnlessBackends(["triton"])
@_refuses_what_reaches_pow
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float64, torch.float16, torch.int32], ids=str
)
def test_triton_refuses_a_float_power_by_a_scalar_value(
    cpu_codegen: None, dtype: torch.dtype
) -> None:
    """A float power whose base or exponent is an argument of the kernel, or
    a scalar computed in the device loop, did not compile on Triton, which
    had no ``pow``.  It stays refused: an fp64 one would read a float
    argument rounded to fp32, and a scalar computed in the loop has none of
    eager's checks.  The error says what to write."""
    x = torch.empty(64, dtype=dtype)
    refused = pytest.raises(
        exc.BackendUnsupported, match="scalar value of the kernel.*Write the scalar"
    )
    with refused:
        _triton(_host_exponent, x, 1.5)
    with refused:
        _triton(_host_base, x, 1.5)
    if dtype.is_floating_point:
        with refused:
            _triton(_host_integer_exponent, x, 3)
        with refused:
            _triton(_loop_scalar_exponent, x)


@skipUnlessBackends(["triton"])
def test_triton_keeps_what_an_older_inductor_compiled(cpu_codegen: None) -> None:
    """Before PyTorch 2.12 Inductor's power took the handler's names, and a
    power by an argument of the kernel or an ``ldexp`` with a float ``n``
    compiled on Triton: with such a PyTorch they are not refused."""
    newer = _compat.requires_torch_version

    def older(minimum: str) -> bool:
        return minimum != "2.12" and newer(minimum)

    x = torch.empty(64)
    with patch.object(_compat, "requires_torch_version", older):
        assert _libdevice_pow("v", "p") in _triton(_host_exponent, x, 1.5)
        assert _triton(_ldexp, x, x, x) == [
            _libdevice_pow("full", "w"),
            "v * v_0",
        ]
        half = torch.empty_like(x, dtype=torch.float16)
        assert _triton(_ldexp, x, half, x) == [
            "tl.cast(full, tl.float32)",
            "tl.cast(w, tl.float32)",
            _libdevice_pow("v_0", "v_1"),
            "tl.cast(v_2, tl.float16)",
            "tl.cast(v_3, tl.float32)",
            "v * v_4",
        ]
        # A dimensioned exponent keeps its own precision even for a
        # double product. An element promotes with the double base first.
        double = torch.empty_like(x, dtype=torch.float64)
        assert _triton(_ldexp, double, x, double) == [
            _libdevice_pow("full", "w"),
            "tl.cast(v_0, tl.float64)",
            "v * v_1",
        ]
        element = _triton_code(_ldexp_by_element, double, x, double)
        assert "libdevice.pow(tl.cast(full, tl.float64)" in element


@skipUnlessBackends(["metal"])
def test_metal_ldexp_rounds_a_half_power_before_an_fp32_product() -> None:
    x = torch.empty(64)
    n = torch.empty_like(x, dtype=torch.float16)
    bound = cpu_bind(_kernel(_ldexp, "metal"), (x, n, torch.empty_like(x)))
    code = bound.to_code(bound.config_spec.default_config())
    assert re.search(
        r"(\w+) = metal\.pow\(.*\)\n"
        r"\s+(\w+) = static_cast\(half, \1\)\n"
        r"\s+(\w+) = static_cast\(float, \2\)\n"
        r"\s+\w+ = v \* \3\n",
        code,
    ), code


@skipUnlessBackends(["triton"])
def test_triton_literals_that_the_dtype_rounds_to_an_integer_are_pows(
    cpu_codegen: None,
) -> None:
    """fp16 ``x ** -1.00004`` and ``x ** 4.001`` are ``pow(x, -1.0)`` and
    ``pow(x, 4.0)`` in eager, computed in fp32 and rounded once: no
    reciprocal and no chain of products whose results the next op reads
    unrounded.  ``x ** 4.0`` is the same ``pow``."""
    x = torch.empty(64, dtype=torch.float16)
    assert _triton(_rounded_reciprocal, x) == [
        "tl.cast(v, tl.float32)",
        "tl.full([], -1.0, tl.float32)",
        _libdevice_pow("v_0", "v_1"),
        "tl.cast(v_2, tl.float16)",
        "v_3 * v",
    ]
    assert _triton(_rounded_integer, x) == [
        "tl.cast(v, tl.float32)",
        "tl.full([], 4.0, tl.float32)",
        _libdevice_pow("v_0", "v_1"),
        "tl.cast(v_2, tl.float16)",
        "tl.cast(v, tl.float32)",
        "tl.full([], 4.0, tl.float32)",
        _libdevice_pow("v_4", "v_5"),
        "tl.cast(v_6, tl.float16)",
    ]


@skipUnlessBackends(["triton"])
def test_triton_literal_that_the_dtype_rounds_to_zero_is_a_pow(
    cpu_codegen: None,
) -> None:
    """``x ** 1e-50`` is ``pow(x, 0.0)`` in eager, which is one for every
    ``x``: a ``pow`` of the tile, where Inductor's power by 0 is a fill with
    ones that reads no tensor (a Pallas kernel with one fails when it
    runs)."""
    assert _triton(_rounded_to_zero, torch.empty(64)) == [
        "tl.full([], 1e-50, tl.float32)",
        _libdevice_pow("load", "v_0"),
    ]
    assert _triton(_rounded_to_zero, torch.empty(64, dtype=torch.bfloat16)) == [
        "tl.cast(load, tl.float32)",
        "tl.full([], 0.0, tl.float32)",
        _libdevice_pow("v_0", "v_1"),
        "tl.cast(v_2, tl.bfloat16)",
    ]


@skipUnlessBackends(["cute"])
def test_cute_literal_that_the_dtype_rounds_to_zero_is_a_pow() -> None:
    assert _cute(_rounded_to_zero, torch.empty(64)) == [
        "1e-50",
        power_expression("load", "v_0"),
    ]
    assert _cute(_rounded_to_zero, torch.empty(64, dtype=torch.bfloat16)) == [
        "cutlass.Float32(load)",
        "0.0",
        power_expression("v_0", "v_1"),
        "cutlass.BFloat16(v_2)",
    ]


@skipUnlessBackends(["triton"])
def test_a_16_bit_literal_binds_under_the_cuda_trace() -> None:
    """A literal operand of a 16-bit op is rounded to the dtype with a
    tensor.  Inside the compile's fake tensor mode that tensor is a fake
    one, whose value is a symbol where the mode kept no constant, as for
    the traced CUDA device of this bind."""
    with cpu_target(), cuda_metadata_trace():
        bound = cpu_bind(
            _kernel(_literal_modulus, "triton"),
            (torch.empty(64, dtype=torch.float16),),
        )
        code = bound.to_code(bound.config_spec.default_config())
    assert "tl.full([], 0.7001953125, tl.float32)" in _statements(code)


@skipUnlessBackends(["cute"])
def test_cute_exponents_with_a_kernel_of_their_own() -> None:
    assert _cute(_own_kernels, torch.empty(64)) == [
        "cute.math.rsqrt(v)",
        "v * v",
        "1.0",
        "v_2 / v_1",
        "1.0",
        "v_4 / v",
        "cute.math.sqrt(v)",
    ]
    narrow = torch.empty(64, dtype=torch.float16)
    assert _statements(kernel_body(_for_cuda(_own_kernels, "cute", narrow))) == [
        "cutlass.Float32(v)",
        "cute.math.rsqrt(v_0)",
        "cutlass.Float16(v_1)",
        "v * v",
        "cutlass.Float32(v_3)",
        "1.0",
        "v_5 / v_4",
        "cutlass.Float16(v_6)",
        "cutlass.Float32(v)",
        "1.0",
        "v_9 / v_8",
        "cutlass.Float16(v_10)",
        "cutlass.Float32(v)",
        "cute.math.sqrt(v_12)",
        "cutlass.Float16(v_13)",
    ]


@skipUnlessBackends(["triton"])
def test_triton_fp16_power_traced_on_the_cpu_has_no_table(cpu_codegen: None) -> None:
    """Eager's CPU kernel has the table for fp32, fp64 and bf16, and
    ``std::pow`` alone for fp16: ``x ** 0.5`` is +0.0 at -0.0 and +inf at
    -inf there, where the root gives -0.0 and NaN.  A kernel traced on a
    device other than CUDA follows it.  -0.5 and 0.5 are ``pow``; -2 and -1
    are Inductor's products of the reciprocal, as they were."""
    assert _triton(_own_kernels, torch.empty(64, dtype=torch.float16)) == [
        "tl.cast(v, tl.float32)",
        "tl.full([], -0.5, tl.float32)",
        "libdevice.pow(tl.cast(v_0, tl.float32), tl.cast(v_1, tl.float32))",
        "tl.cast(v_2, tl.float16)",
        "tl.full([], 1.0, tl.float32)",
        "v_4 / v",
        "tl.cast(v_5 * v_5, tl.float16)",
        "tl.full([], 1.0, tl.float32)",
        "v_7 / v",
        "tl.cast(v, tl.float32)",
        "tl.full([], 0.5, tl.float32)",
        "libdevice.pow(tl.cast(v_9, tl.float32), tl.cast(v_10, tl.float32))",
        "tl.cast(v_11, tl.float16)",
    ]


@skipUnlessBackends(["triton"])
def test_triton_fp16_literal_that_rounds_to_three_follows_the_device(
    cpu_codegen: None,
) -> None:
    """fp16 ``x ** 3.0005`` is ``pow(x, 3.0)``, rounded once, in eager's CPU
    kernel, which has no table for fp16, and ``x * x * x`` in its CUDA
    kernel, which reads the exponent converted to the dtype."""
    x = torch.empty(64, dtype=torch.float16)
    assert _triton(_rounded_to_three, x) == [
        "tl.cast(load, tl.float32)",
        "tl.full([], 3.0, tl.float32)",
        _libdevice_pow("v_0", "v_1"),
        "tl.cast(v_2, tl.float16)",
    ]
    assert _triton_cuda(_rounded_to_three, x) == [
        "tl.cast(load * load, tl.float16)",
        "tl.cast(v_0 * load, tl.float16)",
    ]


@skipUnlessBackends(["cute"])
def test_cute_fp16_literal_that_rounds_to_three_follows_the_device() -> None:
    x = torch.empty(64, dtype=torch.float16)
    assert _cute(_rounded_to_three, x) == [
        "cutlass.Float32(load)",
        "3.0",
        power_expression("v_0", "v_1"),
        "cutlass.Float16(v_2)",
    ]
    on_cuda = _statements(kernel_body(_for_cuda(_rounded_to_three, "cute", x)))
    assert on_cuda == ["load * load", "v_0 * load"]


@skipUnlessBackends(["cute"])
def test_cute_fp16_power_traced_on_the_cpu_has_no_table() -> None:
    """As the Triton test: eager's CPU kernel of an fp16 power is ``pow``
    alone.  A host exponent selects among no kernels there."""
    x = torch.empty(64, dtype=torch.float16)
    assert _cute(_own_kernels, x) == [
        "cutlass.Float32(v)",
        "-0.5",
        power_expression("v_0", "v_1"),
        "cutlass.Float16(v_2)",
        "1.0",
        "v_4 / v",
        "v_5 * v_5",
        "1.0",
        "v_7 / v",
        "cutlass.Float32(v)",
        "0.5",
        power_expression("v_9", "v_10"),
        "cutlass.Float16(v_11)",
    ]
    selected = _cute(_host_exponent, x, 1.5)
    assert len(selected) == 5
    assert selected[:3] == [
        "cutlass.Float32(v)",
        "cutlass.Float16(p)",
        "cutlass.Float32(v_1)",
    ]
    assert " ** " in selected[3]
    assert selected[4] == "cutlass.Float16(v_3)"
    # bf16 has the table on the CPU too.
    wide = _cute(_host_exponent, torch.empty(64, dtype=torch.bfloat16), 1.5)
    assert len(wide) > 40


@skipUnlessBackends(["cute"])
def test_cute_fp32_exponent_beyond_fp32_is_refused_for_a_cuda_device() -> None:
    """Eager's CUDA kernel converts the exponent to the tensor's dtype and
    raises for one that an fp32 tensor cannot hold.  On the CPU eager reads
    an fp32 power's exponent as a double and computes ``pow``, to which it
    is an infinity: a kernel traced there computes that, as it did."""
    x = torch.empty(64)
    with pytest.raises(exc.InductorLoweringError, match="type float without"):
        _for_cuda(_beyond_fp32, "cute", x)
    statements = _cute(_beyond_fp32, x)
    assert len(statements) == 2
    assert statements[0] == "1e+39"
    assert " ** " in statements[1]


@skipUnlessBackends(["cute"])
def test_cute_integer_literal_beyond_int64_is_passed_as_a_float() -> None:
    """A backend may hold an integer constant in 64 bits, where 2**63 is
    -2**63: an fp32 ``x ** 2**63`` was 0.0 where eager gives inf.  Eager
    converts the exponent to the tensor's dtype, and the kernel is given
    the float it converts to."""
    statements = _cute(_too_large_for_int64, torch.empty(64))
    assert statements[0] == "9.223372036854776e+18"
    assert " ** " in statements[1]


@skipUnlessBackends(["cute"])
def test_cute_integer_exponents_multiply_where_eager_does() -> None:
    """2 and 3 multiply in eager too; 4 and -3 are eager's ``pow``."""
    assert _cute(_multiplied, torch.empty(64)) == [
        "v * v",
        "v * v",
        "v_1 * v",
        "4",
        power_expression("v", "v_3"),
        "-3",
        power_expression("v", "v_5"),
    ]


@skipUnlessBackends(["cute"])
def test_cute_host_exponent_selects_the_kernel() -> None:
    """A float argument of the kernel has its value when the kernel runs, and
    eager picks the kernel by it: the device code computes eager's kernels
    beside ``pow`` and selects, in eager's order.  (0 needs no row:
    ``pow(x, 0)`` is one for every ``x``.)

    The argument reaches the device rounded to fp32, where 0.5000000001 is a
    0.5, and eager compares the double: the host passes the argument's
    difference from 1, 0.5, -0.5 and -1, which is zero only when they are
    equal.  2, 3 and -2 are compared with the exponent as the dtype holds
    it, which the device has."""
    code = _cute_code(_host_exponent, torch.empty(64), 1.5)
    assert _launched_with(code) == [
        "x",
        "out",
        "p",
        "p - 1.0",
        "p - 0.5",
        "p - -0.5",
        "p - -1.0",
    ]
    statements = _statements(kernel_body(code))
    assert statements[:28] == [
        "cutlass.Float32(host_float)",
        "0",
        "operator.eq(v_0, v_1)",
        "cutlass.Float32(host_float_1)",
        "0",
        "operator.eq(v_3, v_4)",
        "cute.math.sqrt(v)",
        "cutlass.Float32(host_float_2)",
        "0",
        "operator.eq(v_7, v_8)",
        "cute.math.rsqrt(v)",
        "cutlass.Float32(host_float_3)",
        "0",
        "operator.eq(v_11, v_12)",
        "1.0",
        "v_14 / v",
        "2",
        "operator.eq(p, v_16)",
        "v * v",
        "3",
        "operator.eq(p, v_19)",
        "v * v",
        "v_21 * v",
        "-2",
        "operator.eq(p, v_23)",
        "v * v",
        "1.0",
        "v_26 / v_25",
    ]
    assert statements[28] == power_expression("v", "p")
    assert statements[29:] == [
        "v_27 if v_24 else v_28",
        "v_22 if v_20 else v_29",
        "v_18 if v_17 else v_30",
        "v_15 if v_13 else v_31",
        "v_10 if v_9 else v_32",
        "v_6 if v_5 else v_33",
        "v if v_2 else v_34",
    ]


@skipUnlessBackends(["cute"])
def test_cute_host_exponent_is_compared_as_eager_reads_it() -> None:
    """Eager tests 2, 3 and -2 on the exponent converted to the tensor's
    dtype: the double for an fp64 tensor, which the host compares as well,
    and the 16-bit value for a 16-bit one."""
    wide = _cute_code(_host_exponent, torch.empty(64, dtype=torch.float64), 1.5)
    assert _launched_with(wide)[3:] == [
        "p - 1.0",
        "p - 0.5",
        "p - -0.5",
        "p - -1.0",
        "p - 2.0",
        "p - 3.0",
        "p - -2.0",
    ]
    narrow = _cute_code(_host_exponent, torch.empty(64, dtype=torch.bfloat16), 1.5)
    assert len(_launched_with(narrow)) == 7
    statements = _statements(kernel_body(narrow))
    # The converted exponent of 2, 3, -2 and of the power itself, widened
    # for the comparison and for the fp32 power.
    converted = [
        statements[i + 1]
        for i, statement in enumerate(statements)
        if statement == "cutlass.BFloat16(p)"
    ]
    assert converted == [
        "cutlass.Float32(v_22)",
        "cutlass.Float32(v_27)",
        "cutlass.Float32(v_33)",
        "cutlass.Float32(v_43)",
    ]
    assert [s for s in statements if s.startswith("operator.eq(")][4:] == [
        "operator.eq(v_23, v_24)",
        "operator.eq(v_28, v_29)",
        "operator.eq(v_34, v_35)",
    ]


@skipUnlessBackends(["cute"])
def test_cute_copy_of_a_host_exponent_is_compared_on_the_host() -> None:
    """``q = p`` in the device loop gives the copy a symbol of its own, also
    where a nested loop reads it.  It is the argument, whose double the host
    compares: the fp32 value that the device has would take 0.5000000001
    for 0.5."""
    differences = ["p - 1.0", "p - 0.5", "p - -0.5", "p - -1.0"]
    code = _cute_code(_copied_exponent, torch.empty(64), 1.5)
    assert _launched_with(code)[2:] == ["p", *differences]
    code = _cute_code(_exponent_copied_into_a_nested_loop, torch.empty(8, 8), 1.5)
    assert _launched_with(code)[2:] == ["p", *differences]
    # The copy is the argument wherever it is read: its name cannot be
    # assigned again in a device loop.
    with pytest.raises(exc.CannotModifyHostVariableOnDevice):
        _cute_code(_copy_assigned_again, torch.empty(8, 8), 1.5)


@skipUnlessBackends(["cute"])
def test_cute_exponent_of_the_device_loop_selects_no_root() -> None:
    """A scalar that the device loop computes has no double on the host,
    and the device has it in fp32, where a double beside 0.5 is 0.5.  A
    root differs from ``pow`` at -0.0 and at -inf: the kernel selects none
    by the device's value and computes ``pow``, as it did.  The other rows
    agree with ``pow`` at every special value and stay."""
    code = _cute_code(_exponent_of_the_device_loop, torch.empty(64), 1.5)
    assert _launched_with(code) == ["x", "out", "p"]
    statements = _statements(kernel_body(code))
    assert not [s for s in statements if "sqrt" in s]
    assert len([s for s in statements if s.startswith("operator.eq(")]) == 5
    # ... where the host exponent has both roots.
    statements = _statements(
        kernel_body(_cute_code(_host_exponent, torch.empty(64), 1.5))
    )
    assert [s for s in statements if "sqrt" in s] == [
        "cute.math.sqrt(v)",
        "cute.math.rsqrt(v)",
    ]


@skipUnlessBackends(["cute"])
def test_cute_exponent_of_the_config_selects_the_roots_by_its_double() -> None:
    """A tunable that the device loop declares has no variable of the host
    function, and the kernel's code for a config holds its number.  So does
    its copy, and a number that the loop computes from it.  The kernel
    selects eager's kernel by that number's double: the difference from
    each of 1, 0.5, -0.5 and -1, and of its fp32 from each of 2, 3 and -2,
    is a number of the code, computed when the code is generated, and the
    launch passes none."""
    beside = 0.5000000001
    for fn in (_tunable_of_the_device_loop, _copied_tunable_of_the_device_loop):
        assert _config_differences(fn, p=0.5) == [_differences(0.5)]
        # A double beside 0.5 is 0.5 in fp32, and no 0.5 to eager.
        assert _config_differences(fn, p=beside) == [_differences(beside)]
    computed = _computed_from_a_tunable_of_the_device_loop
    assert _config_differences(computed, h=0.25) == [_differences(0.5)]
    assert _config_differences(computed, h=0.75) == [_differences(1.5)]


def _differences(p: float) -> list[str]:
    """The numbers that a kernel compares with zero to select eager's kernel
    for the exponent ``p``, a value of the config, under an fp32 tensor:
    the double less each of 1, 0.5, -0.5 and -1, then the double converted
    to fp32 less each of 2, 3 and -2."""
    converted = torch.tensor(p, dtype=torch.float32).item()
    numbers = [p - c for c in (1.0, 0.5, -0.5, -1.0)]
    numbers += [converted - c for c in (2.0, 3.0, -2.0)]
    return [repr(number) for number in numbers]


def _config_differences(
    fn: Callable[..., torch.Tensor], **tunables: float
) -> list[list[str]]:
    """Per power of ``fn``'s CuTe code for the config ``tunables``: the
    numbers that the code converts and compares with zero.  Each power has
    both roots, and the launch passes no scalar."""
    with cpu_render_target():
        bound = cpu_bind(_kernel(fn, "cute"), (torch.empty(64),))
        config = dict(bound.config_spec.default_config())
        code = bound.to_code(helion.Config(**{**config, **tunables}))
    assert _launched_with(code) == ["x", "out"]
    statements = _statements(kernel_body(code))
    numbers = [
        statements[i - 1]
        for i, statement in enumerate(statements)
        if re.fullmatch(r"cutlass\.Float32\(v_\d+\)", statement)
        and statements[i + 2].startswith("operator.eq(")
    ]
    powers = [numbers[i : i + 7] for i in range(0, len(numbers), 7)]
    assert [s for s in statements if "sqrt" in s] == [
        "cute.math.sqrt(v)",
        "cute.math.rsqrt(v)",
    ] * len(powers)
    return powers


@skipUnlessBackends(["cute"])
def test_cute_exponent_computed_from_the_config_is_the_statements_number() -> None:
    """A number that the device loop computes from a tunable it declares is,
    in the kernel's code for a config, the double that the statements
    compute, by Python's arithmetic in their order, and the differences that
    select eager's kernel are made from that double.  The number's
    expression has another order: sympy combines the constants of a sum."""
    sums = _sums_of_a_tunable_of_the_device_loop
    # h + 0.4 is 0.5 for h = 0.1, the root.  The expression less 0.5 was
    # h - 0.09999999999999998, 2.8e-17 there: a pow.
    assert 0.1 + 0.4 == 0.5
    assert 0.1 - 0.09999999999999998 != 0
    by_a_tenth = _config_differences(sums, h=0.1)
    assert by_a_tenth[0] == _differences(0.5)
    # So is the sum of a copy.
    assert by_a_tenth[3] == _differences(0.5)
    # h + 0.2 is the double above -0.5 for h = -0.7, a pow.  The expression
    # plus 0.5 was h + 0.7, zero there: the reciprocal of the root.
    assert -0.7 + 0.2 == -0.49999999999999994
    assert -0.7 + 0.7 == 0
    assert _config_differences(sums, h=-0.7)[1] == _differences(-0.7 + 0.2)
    # (h + 0.1) + 2.2 is 2.0 for h = -0.3, the square.  The expression is
    # h + 2.3000000000000003, the double above 2.0 there.
    assert (-0.3 + 0.1) + 2.2 == 2.0
    assert -0.3 + 2.3000000000000003 != 2.0
    assert _config_differences(sums, h=-0.3)[2] == _differences(2.0)
    # The other operations that a float of a tunable compiles with are
    # Python's too: (-0.5) ** 2 + 0.25 is the root, 2.1 % 1.0 + 0.4 the
    # double above it.
    others = _other_operations_of_a_tunable_of_the_device_loop
    for h in (-0.5, 2.1):
        exponents = (
            abs(h) + 0.4,
            (h % 1.0) + 0.4,
            h**2 + 0.25,
            math.floor(h) + 0.5,
            round(h) + 0.5,
        )
        assert _config_differences(others, h=h) == [
            _differences(exponent) for exponent in exponents
        ]
    assert (-0.5) ** 2 + 0.25 == 0.5
    assert (2.1 % 1.0) + 0.4 == 0.5000000000000001


@skipUnlessBackends(["cute"])
def test_cute_exponent_that_a_loop_rebinds_selects_no_root() -> None:
    """``e = h`` copies a tunable of the device loop; a nested loop that
    reads ``e`` and assigns it again carries another value in each
    iteration.  The power in that loop is by the loop's variable: no row is
    selected by the tunable's number, and no root."""
    with cpu_render_target():
        bound = cpu_bind(
            _kernel(_exponent_that_a_loop_rebinds, "cute"), (torch.empty(8, 8),)
        )
        code = bound.to_code(bound.config_spec.default_config())
    body = kernel_body(code)
    assert "sqrt" not in body
    statements = _statements(body)
    (power,) = [s for s in statements if "**" in s]
    (exponent,) = re.findall(r"\*\* \(cutlass\.Float32\((\w+)\)", power)
    # The rows of 1, -1, 2, 3 and -2 read the same variable.
    compared = [s for s in statements if s.startswith("operator.eq(")]
    assert len(compared) == 5
    assert all(s.startswith(f"operator.eq({exponent}, ") for s in compared)
    # The name is bound before the loop and again at the end of its body.
    assert len(re.findall(rf"^\s+{exponent} = ", body, re.MULTILINE)) == 2


def _cute_body(fn: Callable[..., torch.Tensor], **tunables: float) -> str:
    """The body of ``fn``'s CuTe kernel for an 8 x 8 tensor and the config
    ``tunables`` (blocks of four)."""
    with cpu_render_target():
        bound = cpu_bind(_kernel(fn, "cute"), (torch.empty(8, 8),))
        config = dict(bound.config_spec.default_config())
        config["block_sizes"] = [4] * len(config["block_sizes"])
        return kernel_body(bound.to_code(helion.Config(**{**config, **tunables})))


# One kernel a place where a power reads a copy of the tunable, around the
# statement that assigns the copied name again: each place is another chain
# of graphs between the read and the name (round 3 marked the name for the
# whole kernel).
@skipUnlessBackends(["cute"])
@pytest.mark.parametrize(
    "fn",
    [
        _copy_saved_ahead_of_the_loop,
        _copy_saved_ahead_of_the_branch,
        _loop_that_reads_ahead_of_the_branch,
        _read_in_the_arm_ahead_of_its_assignment,
        _loop_that_reads_in_the_arm_that_rebinds,
    ],
    ids=lambda fn: fn.__name__.strip("_"),
)
def test_cute_copy_that_no_loop_carries_selects_the_roots(
    fn: Callable[..., torch.Tensor],
) -> None:
    """A loop or a branch of the device loop assigns ``e`` again.  A copy
    that is made anywhere but inside the loop that does so is the tunable's
    number: one saved ahead of the statement, one that a loop makes which
    only reads the name (also ahead of a branch that assigns it, and inside
    the arm that assigns it further down), and a branch's own, ahead of its
    assignment.  The power by it selects eager's kernels by that number,
    the roots among them."""
    body = _cute_body(fn, h=0.5)
    statements = _statements(body)
    assert [s for s in statements if "sqrt" in s] == [
        "cute.math.sqrt(load)",
        "cute.math.rsqrt(load)",
    ]
    # The seven rows are selected by numbers of the kernel's code.
    numbers = [
        statements[i - 1]
        for i, statement in enumerate(statements)
        if re.fullmatch(r"cutlass\.Float32\(v_\d+\)", statement)
        and statements[i + 2].startswith("operator.eq(")
    ]
    assert numbers == _differences(0.5)


@skipUnlessBackends(["cute"])
@pytest.mark.parametrize(
    "fn",
    [
        _exponent_that_a_while_loop_rebinds,
        _branch_that_reads_in_the_loop_that_rebinds,
        _exponent_behind_the_branch_that_rebinds,
    ],
    ids=lambda fn: fn.__name__.strip("_"),
)
def test_cute_exponent_that_its_loop_carries_or_a_branch_assigned_selects_no_root(
    fn: Callable[..., torch.Tensor],
) -> None:
    """Inside the loop that assigns the name again the copy is the value
    that the loop carries, a ``while`` loop's too, and through a branch
    nested in that loop; behind a branch that assigned the name it is one
    of two values.  The power is by the kernel's variable, with no root
    (KNOWN_GAPS.md, float-power-by-a-half-of-the-device-loop)."""
    body = _cute_body(fn, h=0.5)
    assert "sqrt" not in body
    statements = _statements(body)
    (power,) = [s for s in statements if "**" in s]
    (exponent,) = re.findall(r"\*\* \(cutlass\.Float32\((\w+)\)", power)
    compared = [s for s in statements if s.startswith("operator.eq(")]
    assert len(compared) == 5
    assert all(s.startswith(f"operator.eq({exponent}, ") for s in compared)


@skipUnlessBackends(["cute"])
def test_cute_power_by_a_float_that_both_arms_assign_is_refused() -> None:
    """Behind a branch whose two arms assign the name, the exponent is one
    of two numbers, by the arm taken when the kernel runs: a power by it is
    refused, where its ``pow`` would stand for the root of 0.5 or -0.5.
    Another operation reads the variable."""
    with (
        cpu_render_target(),
        pytest.raises(exc.BackendUnsupported, match="both arms of a branch"),
    ):
        cpu_bind(_kernel(_exponent_that_both_arms_assign, "cute"), (torch.empty(8, 8),))
    body = _cute_body(_product_by_a_float_that_both_arms_assign, h=0.5)
    # Each arm binds its number to a variable, which the branch assigns to
    # the name that the product reads.
    (first,) = re.findall(r"^\s+(\w+) = 1\.0$", body, re.MULTILINE)
    (second,) = re.findall(r"^\s+(\w+) = 1\.5$", body, re.MULTILINE)
    (product,) = re.findall(r"^\s+v_\d+ = load \* (\w+)$", body, re.MULTILINE)
    assigned = re.findall(
        rf"^\s+{product} = _cute_join_cast\((\w+), ", body, re.MULTILINE
    )
    assert assigned == [first, second]


@skipUnlessBackends(["metal"])
def test_metal_power_by_a_float_that_both_arms_assign_compiles() -> None:
    """The refusal of a float power by a name that both arms of a branch
    assign is the CuTe backend's, which compiled no read of such a name.
    Metal compiled the form and keeps it: a power by a scalar of the device
    loop, its ``pow`` of the variable that the branch assigns."""
    bound = cpu_bind(
        _kernel(_exponent_that_both_arms_assign, "metal"), (torch.empty(8, 8),)
    )
    config = dict(bound.config_spec.default_config())
    config["block_sizes"] = [4] * len(config["block_sizes"])
    code = bound.to_code(helion.Config(**{**config, "h": 0.5}))
    assert code.count("metal.pow(") == 1


@skipUnlessBackends(["cute"])
def test_cute_number_of_the_config_ahead_of_a_loop_that_rebinds_it() -> None:
    """A loop or a branch reads the value ahead of it by the name of its
    variable.  A number that the device loop computes from a copy of a
    tunable is bound to one there; one computed from the tunable itself
    that is zero or more has none, and is refused by name (a negative one
    is an expression, which has its variable)."""
    copied = _number_of_a_copy_ahead_of_the_loop_that_rebinds
    body = _cute_body(copied, h=0.25)
    (name,) = re.findall(r"^\s+(\w+) = 0\.5$", body, re.MULTILINE)
    # The loop's sum is assigned to the same name.
    assert len(re.findall(rf"^\s+{name} = ", body, re.MULTILINE)) == 2
    direct = _number_ahead_of_the_loop_that_rebinds
    with pytest.raises(exc.BackendUnsupported, match="computes from tunables"):
        _cute_body(direct, h=0.25)
    negative = _cute_body(direct, h=-0.75)
    assert len(re.findall(r"^\s+\w+ = -0\.5$", negative, re.MULTILINE)) == 1


@skipUnlessBackends(["cute"])
def test_cute_host_differences_are_shared_and_tunable() -> None:
    """Two powers by one argument read one set of differences, and the
    differences of a tunable exponent are constants of the config, as the
    exponent is, so that the selects fold."""
    twice = _cute_code(_host_exponent_twice, torch.empty(64), 1.5)
    assert _launched_with(twice)[2:] == [
        "p",
        "p - 1.0",
        "p - 0.5",
        "p - -0.5",
        "p - -1.0",
    ]
    tunable = _cute_code(_tunable_exponent, torch.empty(64))
    signature = re.search(
        r"^def _helion__tunable_exponent\((.*)\):$", tunable, re.MULTILINE
    )
    assert signature is not None
    assert signature.group(1).split(", ")[2:] == [
        "p: cutlass.Constexpr",
        "host_float: cutlass.Constexpr",
        "host_float_1: cutlass.Constexpr",
        "host_float_2: cutlass.Constexpr",
        "host_float_3: cutlass.Constexpr",
    ]


@skipUnlessBackends(["cute"])
def test_cute_literal_that_only_the_dtype_makes_an_integer_is_a_pow() -> None:
    """fp16 ``x ** 4.001`` is ``pow(x, 4.0)`` in eager, computed in fp32 and
    rounded once: no chain of 16-bit products.  ``x ** 4.0`` is the same
    ``pow``."""
    statements = _cute(_rounded_integer, torch.empty(64, dtype=torch.float16))
    assert statements == [
        "cutlass.Float32(v)",
        "4.0",
        power_expression("v_0", "v_1"),
        "cutlass.Float16(v_2)",
        "cutlass.Float32(v)",
        "4.0",
        power_expression("v_4", "v_5"),
        "cutlass.Float16(v_6)",
    ]


@skipUnlessBackends(["triton"])
def test_triton_complex_power_keeps_inductors_lowering(cpu_codegen: None) -> None:
    """A complex tensor is no integer one: its powers are not checked as
    integer powers (``x ** -1`` raised eager's error for those).  The bind
    gets past the checks; what Inductor's lowering renders for a complex
    tensor is not this test's to hold."""
    _triton(_reciprocal_power, torch.empty(64, dtype=torch.complex64))


@skipUnlessBackends(["triton"])
def test_triton_bool_power_by_a_bool_stays_a_bool(cpu_codegen: None) -> None:
    """``x ** True`` of a bool tensor is a bool, in eager and in the trace
    (``create_fake_tensor_mode``), and ``~`` inverts it as a bool.
    PyTorch's reference types the power int64, whose ``~`` is never zero."""
    operand = torch.empty(64, dtype=torch.bool)
    statements = _triton(_inverted_bool_power, operand)
    assert statements == ["load == 0"]


@skipUnlessBackends(["cute"])
def test_cute_bool_power_by_a_bool_stays_a_bool() -> None:
    """The same power with the CuTe backend's statements."""
    operand = torch.empty(64, dtype=torch.bool)
    statements = _cute(_inverted_bool_power, operand)
    assert statements == ["load == 0"]


@skipUnlessBackends(["triton"])
def test_triton_16_bit_literal_that_rounds_to_a_half_is_a_pow(
    cpu_codegen: None,
) -> None:
    """bf16 ``x ** 0.501`` is ``pow(x, 0.5)`` in eager, whose scalar is no
    0.5: no root, which is -0.0 and NaN at -0.0 and -inf, where the pow is
    +0.0 and +inf."""
    assert _triton(_rounded_halves, torch.empty(64, dtype=torch.bfloat16)) == [
        "tl.cast(v, tl.float32)",
        "tl.full([], 0.5, tl.float32)",
        "libdevice.pow(tl.cast(v_0, tl.float32), tl.cast(v_1, tl.float32))",
        "tl.cast(v_2, tl.bfloat16)",
        "tl.cast(v, tl.float32)",
        "tl.full([], -0.5, tl.float32)",
        "libdevice.pow(tl.cast(v_4, tl.float32), tl.cast(v_5, tl.float32))",
        "tl.cast(v_6, tl.bfloat16)",
    ]


@skipUnlessBackends(["cute"])
def test_cute_16_bit_literal_that_rounds_to_a_half_is_a_pow() -> None:
    assert _cute(_rounded_halves, torch.empty(64, dtype=torch.bfloat16)) == [
        "cutlass.Float32(v)",
        "0.5",
        power_expression("v_0", "v_1"),
        "cutlass.BFloat16(v_2)",
        "cutlass.Float32(v)",
        "-0.5",
        power_expression("v_4", "v_5"),
        "cutlass.BFloat16(v_6)",
    ]


@skipUnlessBackends(["cute"])
def test_cute_16_bit_literal_that_rounds_to_minus_one_is_a_rounded_pow() -> None:
    """fp16 ``x ** -1.00004`` is ``pow(x, -1.0)`` in eager, computed in fp32
    and rounded before the product: no reciprocal whose quotient the product
    reads unrounded."""
    statements = _cute(_rounded_reciprocal, torch.empty(64, dtype=torch.float16))
    assert statements == [
        "cutlass.Float32(v)",
        "-1.0",
        power_expression("v_0", "v_1"),
        "cutlass.Float16(v_2)",
        "v_3 * v",
    ]


@skipUnlessBackends(["cute"])
@pytest.mark.parametrize(
    ("dtype", "exponent", "base"),
    [
        (torch.float32, "0.1", "1.7"),
        (torch.float16, "0.0999755859375", "1.7001953125"),
        (torch.bfloat16, "0.10009765625", "1.703125"),
    ],
    ids=["float32", "float16", "bfloat16"],
)
def test_cute_literal_of_a_16_bit_power_is_rounded_to_the_dtype(
    dtype: torch.dtype, exponent: str, base: str
) -> None:
    """Eager's kernels read a scalar operand converted to the tensor's
    dtype.  A 16-bit power is computed in fp32, from operands in the dtype,
    and rounded once."""
    statements = _cute(_unrepresentable_literals, torch.empty(64, dtype=dtype))
    literals = [s for s in statements if re.fullmatch(r"-?[\d.]+", s)]
    assert literals == [exponent, base]
    if dtype != torch.float32:
        narrow = "Float16" if dtype == torch.float16 else "BFloat16"
        assert statements.count("cutlass.Float32(v)") == 2
        assert statements.count(f"cutlass.{narrow}(v_2)") == 1
        assert statements.count(f"cutlass.{narrow}(v_6)") == 1


@skipUnlessBackends(["cute"])
def test_cute_refuses_ldexp() -> None:
    """Inductor lowers ``torch.ldexp(x, n)`` of a float ``n`` as
    ``x * 2.0 ** n`` with the power in the dtype of ``x`` and unrounded,
    where eager computes it in the dtype of ``n``.  It did not compile on
    CuTe, whose DSL has no ``**`` for the number base, and stays refused; so
    does an integer ``x``, which takes the same lowering.  The backend has
    no ``ldexp`` for a float ``x`` with an integer ``n`` either: that raised
    an internal error, and is refused too.

    The refusal names a product where that product is eager's ldexp
    (``ldexp_product``).  Eager scales a float ``x`` by an integer ``n``
    exactly, and computes the power of a 0-dim ``n`` in a dtype that depends
    on ``x``: for those it names none."""
    half, single = torch.empty(64, dtype=torch.float16), torch.empty(64)
    double = torch.empty(64, dtype=torch.float64)
    counts = torch.empty(64, dtype=torch.int32)
    flags = torch.empty(64, dtype=torch.bool)
    by_a_float = (
        ". Write the product with the power of a tensor, "
        "`x * torch.full_like(n, 2.0) ** n`, which is what PyTorch computes "
        "for these operands"
    )
    by_an_integer = (
        ". Write the product with the power of a tensor, "
        "`x * torch.full_like(w, 2.0) ** w` with `w = n.float()`, which is "
        "what PyTorch computes for these operands"
    )
    one = torch.empty([], dtype=torch.float16)
    for fn, x, n, out, product in (
        (_ldexp, half, half, half, by_a_float),
        (_ldexp, half, single, single, by_a_float),
        (_ldexp, single, half, single, by_a_float),
        (_ldexp, double, single, double, by_a_float),
        (_ldexp, counts, single, single, by_a_float),
        (_ldexp, counts, counts, single, by_an_integer),
        (_ldexp, counts, flags, single, by_an_integer),
        (_ldexp, single, counts, single, ""),
        (_ldexp, half, counts, half, ""),
        (_ldexp, single, flags, single, ""),
        (_ldexp_by_one, double, one, double, ""),
        (_ldexp_by_one, counts, one, half, ""),
    ):
        with pytest.raises(exc.BackendUnsupported) as info:
            _cute(fn, x, n, out)
        assert str(info.value).splitlines()[0].endswith("torch.ldexp" + product)


@skipUnlessBackends(["cute"])
def test_cute_16_bit_tensor_power_is_computed_in_fp32_and_rounded() -> None:
    """Eager computes a 16-bit power in fp32 and rounds it once; the
    backend's own 16-bit power is not rounded before the next op."""
    operands = (torch.empty(64, dtype=torch.float16),) * 2
    statements = _cute(_tensor_exponent, *operands)
    assert statements == [
        "cutlass.Float32(v)",
        "cutlass.Float32(w)",
        power_expression("v_0", "v_1"),
        "cutlass.Float16(v_2)",
    ]


_OVERFLOW = "value cannot be converted to type .* without overflow"


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.int8], ids=str)
def test_triton_exponent_that_the_dtype_cannot_hold_raises(
    cpu_codegen: None, dtype: torch.dtype
) -> None:
    """Eager converts the exponent to the tensor's dtype and raises when it
    does not fit; the kernel computed ``pow(x, inf)``."""
    with pytest.raises(exc.InductorLoweringError, match=_OVERFLOW):
        _triton(_too_large, torch.empty(64, dtype=dtype))
    if dtype == torch.int8:
        # Eager converts the exponent to int64 first, and names that type.
        for wide in (torch.int8, torch.int64, torch.uint16):
            with pytest.raises(exc.InductorLoweringError, match="type int64_t without"):
                _triton(_too_large_for_int64, torch.empty(64, dtype=wide))
        # Eager has no power for uint16, uint32 and uint64, and converts the
        # exponent of one no further.  A literal power of such a tensor
        # compiles as it did, to the product wrapped in the dtype.
        assert _triton(_too_large, torch.empty(64, dtype=torch.uint16))


@skipUnlessBackends(["cute"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.int8], ids=str)
def test_cute_exponent_that_the_dtype_cannot_hold_raises(dtype: torch.dtype) -> None:
    with pytest.raises(exc.InductorLoweringError, match=_OVERFLOW):
        _cute(_too_large, torch.empty(64, dtype=dtype))


_INTEGER_DTYPES = [torch.int32, torch.uint8, torch.bool]
_REJECTED = "Integers to negative integer powers are not allowed"


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize("dtype", _INTEGER_DTYPES, ids=str)
def test_triton_integer_tensor_takes_no_negative_integer_exponent(
    cpu_codegen: None, dtype: torch.dtype
) -> None:
    """Eager raises for it.  The traced op does not, since it runs on fake
    tensors: the kernel compiled, and computed a float reciprocal."""
    with pytest.raises(exc.InductorLoweringError, match=_REJECTED):
        _triton(_reciprocal_power, torch.empty(64, dtype=dtype))


@skipUnlessBackends(["cute"])
@pytest.mark.parametrize("dtype", _INTEGER_DTYPES, ids=str)
def test_cute_integer_tensor_takes_no_negative_integer_exponent(
    dtype: torch.dtype,
) -> None:
    with pytest.raises(exc.InductorLoweringError, match=_REJECTED):
        _cute(_reciprocal_power, torch.empty(64, dtype=dtype))


def _selected_minus_one(x: torch.Tensor) -> torch.Tensor:
    selected = hl.register_tunable("selected", EnumFragment(choices=(2, 0.5)))
    out = torch.empty_like(x)
    for tile in hl.tile(x.numel()):
        out[tile] = x[tile] * selected + (selected - 1)
    return out


def _selected_negated(x: torch.Tensor) -> torch.Tensor:
    selected = hl.register_tunable("selected", EnumFragment(choices=(2, 0.5)))
    out = torch.empty_like(x)
    for tile in hl.tile(x.numel()):
        out[tile] = x[tile] * selected + (-selected)
    return out


def _selected_quotient(x: torch.Tensor) -> torch.Tensor:
    selected = hl.register_tunable("selected", EnumFragment(choices=(2, 0.5)))
    out = torch.empty_like(x)
    for tile in hl.tile(x.numel()):
        out[tile] = x[tile] * selected + selected / 4
    return out


@skipUnlessBackends(["triton", "cute"])
@pytest.mark.parametrize(
    "fn",
    [_selected_minus_one, _selected_negated, _selected_quotient],
    ids=lambda fn: fn.__name__,
)
def test_a_scalar_retyped_for_a_config_keeps_its_lowering(
    fn: Callable[..., torch.Tensor],
) -> None:
    """A tunable that is an int at one config and a float at another: the
    scalar arithmetic over it is retyped for the config that is rendered
    (``specialize_selected_tunable_types``) and the lowering of the retyped
    node is prepared again, on that config's copy of the graphs, when no
    device IR is being built.  Whether a float is one of the config
    (``settled_by_the_config``) is asked of the device IR that is being
    built: the retyped node keeps the lowering it had.  The float config's
    render raised an IndexError for these three kernels."""
    x = torch.tensor([-3.5, 5.5])
    with cpu_render_target():
        bound = cpu_bind(helion.kernel(fn, autotune_effort="none"), (x,))
        sources = [
            bound.to_code(helion.Config(block_sizes=[16], selected=selected))
            for selected in (2, 0.5, 2)
        ]
    # The int config's code is what it was once the float one was rendered.
    assert sources[0] == sources[2]
    assert sources[1] != sources[0]
