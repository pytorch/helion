"""A compound operation of 16-bit floats is computed in fp32 and rounded once.

Eager computes an fp16 or bf16 operation in fp32, from operands it widens
first, and rounds the result to the dtype.  One step of arithmetic in the
16-bit dtype gives that value, so Helion's kernels compute a sum or a
product of two 16-bit tensors in the dtype.  An operation whose Inductor
lowering takes several steps does not: ``torch.addcmul(x, y, z, value=0.5)``
is ``fma(0.5, y * z, x)``, and a product rounded to fp16 is inf at
``y = z = 300``, where eager returns 44992.  Such a node is lowered on
operands widened to fp32, and its fp32 result is rounded to the dtype
(``compound_sixteen_bit_dtype``).  ``torch.lerp``, which a decomposition
makes several nodes of, converts its operands itself.  These tests read the
lowering's decision and the generated statements; the device results are
checked in ``test_cute_division_cuda.py``.
"""

from __future__ import annotations

from contextlib import ExitStack
import functools
import math
import re
from typing import TYPE_CHECKING
from typing import Any
from unittest.mock import Mock

from packaging.version import Version
import pytest
import sympy
import torch
from torch.utils._sympy.functions import FloorToInt

import helion
from helion import _compat
from helion import exc
from helion._compiler import backend_registry
from helion._compiler.inductor_lowering import PointwiseLowering
from helion._compiler.inductor_lowering import computes_in_fp32
from helion._testing import skipIfRefEagerMark
from helion._testing import skipIfTileIR
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_codegen import cuda_metadata_trace
from helion._testing.triton_codegen import compile_ttgir
from helion._testing.triton_codegen import compiles_for_nvidia
from helion._testing.triton_codegen import interpret_triton_selection
from helion._testing.tunable_fragments import load_host_function
from helion.autotuner import EnumFragment
import helion.language as hl

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [
    pytest.mark.cpu_only,
    skipUnlessBackends(["cute", "triton"]),
    skipIfRefEagerMark("checks the generated code, which ref mode does not build"),
]


def _scaled_product(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.addcmul(x[tile], y[tile], z[tile], value=0.5)
    return out


def _symbolic_scales(x: torch.Tensor, y: torch.Tensor, scale: float) -> torch.Tensor:
    e = hl.register_tunable("e", EnumFragment((0.7, 1.0)))
    h = e / 2
    out = torch.empty([5, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        a = x[tile]
        b = y[tile]
        out[0, tile] = torch.add(a, b, alpha=scale)
        out[1, tile] = torch.addcmul(a, b, b, value=e)
        out[2, tile] = torch.addcdiv(a, a, b, value=h)
        out[3, tile] = torch.add(a, b, alpha=tile.block_size)
        out[4, tile] = torch.addcmul(a, a, b, value=scale)
    return out


def _scaled_difference_in_place(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        x[tile] = x[tile].sub_(y[tile], alpha=0.3)
    return x


def _quotient_sum(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.addcdiv(x[tile], y[tile], z[tile])
    return out


def _scaled_quotient(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.addcdiv(x[tile], y[tile], z[tile], value=0.3)
    return out


def _scaled_difference(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.sub(x[tile], y[tile], alpha=0.3)
    return out


def _difference_scaled_by_an_int(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.sub(x[tile], y[tile], alpha=4611686293305294849)
    return out


def _difference_scaled_by_a_small_int(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.sub(x[tile], y[tile], alpha=3)
    return out


def _difference_scaled_past_two_to_the_63(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.sub(x[tile], y[tile], alpha=9223372586610589697)
    return out


def _sum_scaled_by_an_int(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.add(x[tile], y[tile], alpha=4611686293305294849)
    return out


def _sum_scaled_in_place_beside_a_double(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        x[tile] = x[tile].add_(y[tile], alpha=4611686293305294849)
    return x


def _quotient_scaled_by_an_int(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.addcdiv(x[tile], y[tile], z[tile], value=4611686293305294849)
    return out


def _product_scaled_by_an_int(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.addcmul(x[tile], y[tile], z[tile], value=4611686293305294849)
    return out


def _power_of_an_int(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = 1077936129 ** x[tile]
    return out


def _remainder_of_an_int(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = 1077936129 % x[tile]
    return out


def _remainder_by_an_int(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] % 1086324735
    return out


def _truncated_remainder_by_an_int(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.fmod(x[tile], 1086324735)
    return out


def _reversed_scaled_difference(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.rsub(x[tile], y[tile], alpha=0.3)
    return out


def _cube(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] ** 3
    return out


def _fourth_power(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] ** 4
    return out


def _inverse_square(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] ** -2
    return out


def _host_scaled_difference(
    x: torch.Tensor, y: torch.Tensor, scale: float
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.sub(x[tile], y[tile], alpha=scale)
    return out


def _integer_scaled_difference(
    x: torch.Tensor, y: torch.Tensor, count: int
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.sub(x[tile], y[tile], alpha=count)
    return out


def _host_scaled_number(x: torch.Tensor, y: torch.Tensor, scale: float) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.sub(x[tile], 2.5, alpha=scale)
    return out


def _interpolated(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.lerp(x[tile], y[tile], 0.3)
    return out


def _interpolated_far(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.lerp(x[tile], y[tile], 0.7)
    return out


def _interpolated_by_a_tensor(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.lerp(x[tile], y[tile], z[tile])
    return out


def _interpolated_by_a_host_scalar(
    x: torch.Tensor, y: torch.Tensor, scale: float
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.lerp(x[tile], y[tile], scale)
    return out


def _interpolated_almost_to_the_end(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.lerp(x[tile], y[tile], 0.99999999)
    return out


def _interpolated_by_ints(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.empty([3, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[0, tile] = torch.lerp(x[tile], y[tile], 4611686293305294849)
        out[1, tile] = torch.lerp(x[tile], y[tile], -4611686293305294849)
        out[2, tile] = torch.lerp(x[tile], y[tile], 9223372586610589697)
    return out


def _interpolation_ends(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.empty([5, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[0, tile] = torch.lerp(x[tile], y[tile], 0.0)
        out[1, tile] = torch.lerp(x[tile], y[tile], 1.0)
        out[2, tile] = torch.lerp(x[tile], y[tile], 0.5)
        out[3, tile] = torch.lerp(x[tile], y[tile], 0.4999999701976776)
        out[4, tile] = torch.lerp(x[tile], y[tile], 0.5000000596046448)
    return out


def _interpolated_by_a_zero_dim_weight(
    x: torch.Tensor, y: torch.Tensor, w: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.lerp(x[tile], y[tile], w[()])
    return out


def _broadcast_interpolations(
    x: torch.Tensor, y: torch.Tensor, scale: float
) -> torch.Tensor:
    out = torch.empty([3, *y.size()], dtype=y.dtype, device=y.device)
    for rows, columns in hl.tile(y.size()):
        column = x[rows, 0:1]
        out[0, rows, columns] = torch.lerp(column, y[rows, columns], scale)
        out[1, rows, columns] = torch.lerp(y[rows, columns], column, scale)
        out[2, rows, columns] = torch.lerp(x[rows, columns], y[rows, columns], column)
    return out


def _scaled_product_of_an_integer(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.addcmul(x[tile], y[tile], z[tile], value=0.5)
    return out


def _product(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] * y[tile]
    return out


def _scaled(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] * 0.3
    return out


def _square(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] ** 2
    return out


def _quotient(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] / y[tile]
    return out


def _truncated_quotient(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.div(x[tile], y[tile], rounding_mode="trunc")
    return out


def _floor_quotient(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] // y[tile]
    return out


def _fused_product(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.addcmul(x[tile], y[tile], z[tile])
    return out


def _scaled_sum(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.add(x[tile], y[tile], alpha=0.3)
    return out


# The operations whose lowering takes more than one rounding step.
COMPOUND = (
    _scaled_product,
    _quotient_sum,
    _scaled_quotient,
    _scaled_sum,
    _scaled_difference,
    _scaled_difference_in_place,
    _reversed_scaled_difference,
)
# One rounding step: a product, a product with a Python number, a square, a
# quotient, a truncated quotient (truncating rounds nothing), and the fma of
# ``addcmul`` (one 16-bit fma, ``test_cute_fma_lowering.py``; the fma of a
# sum scaled by a number, an fp32 value, is compound).  And the cube and the
# inverse square, whose two steps eager's kernel takes in the dtype as well
# (``base * base * base`` and ``1 / (base * base)``), and the fourth power,
# which is eager's ``pow``: the power's lowering computes it in fp32 itself
# (``test_scalar_power.py``), where Inductor's two squares were compound.
SINGLE = (
    _product,
    _scaled,
    _square,
    _quotient,
    _truncated_quotient,
    _fused_product,
    _cube,
    _inverse_square,
    _fourth_power,
)
# torch.lerp, which a decomposition makes several nodes of.
INTERPOLATIONS = (
    _interpolated,
    _interpolated_far,
    _interpolated_by_a_tensor,
    _interpolated_by_a_host_scalar,
)
HOST_SCALAR = (
    _symbolic_scales,
    _host_scaled_difference,
    _host_scaled_number,
    _interpolated_by_a_host_scalar,
)
NAMES = {torch.float16: "float16", torch.bfloat16: "bfloat16"}
NAME = r"\w+"
CUTE_TYPES = {
    "float16": "Float16",
    "bfloat16": "BFloat16",
    "float32": "Float32",
    "float64": "Float64",
}


def _backend() -> str:
    # The name of the lowering the backend prints: TileIR prints Triton's.
    return backend_registry.get_backend(helion.Settings().backend).codegen_name


def _type_name(dtype: str) -> str:
    """The lane backend's name of ``dtype``."""
    if _backend() == "cute":
        return f"cutlass.{CUTE_TYPES[dtype]}"
    return f"tl.{dtype}"


def _conversion(value: str, dtype: str) -> str:
    """A pattern for the lane backend's conversion of ``value`` to ``dtype``."""
    if _backend() == "cute":
        return rf"cutlass\.{CUTE_TYPES[dtype]}\({value}\)"
    return rf"tl\.cast\({value}, tl\.{dtype}\)"


def _negation(value: str) -> str:
    """A pattern for the lane backend's floating-point negation of ``value``."""
    # Before Triton 3.8 unary minus was 0 - x, so preserving the sign
    # change at +0.0 requires multiplying by -1.0.
    if _backend() == "triton" and _compat.get_triton_version().release < (3, 8):
        return rf"{value} \* -1\.0"
    return rf"-{value}"


@functools.cache
def _bound(fn: Any, dtype: torch.dtype, cuda: bool = True) -> Any:
    """``fn`` bound on the CPU for the lane's backend; ``cuda`` traces the
    tensors as cuda:0, the device whose lowerings a kernel gets (Inductor
    lowers ``addcmul`` to ``ops.fma`` and ``ops.mul_rn`` there only)."""
    kernel = helion.kernel(
        fn,
        static_shapes=True,
        autotune_effort="none",
        ignore_warnings=[exc.FastMathUnused],
    )
    operands: list[Any] = [torch.ones(64, dtype=dtype) for _ in range(3)]
    if fn in HOST_SCALAR:
        operands[2] = 0.3
    elif fn is _integer_scaled_difference:
        operands[2] = 3
    elif fn is _scaled_product_of_an_integer:
        operands[2] = torch.ones(64, dtype=torch.int32)
    elif fn is _interpolated_by_a_zero_dim_weight:
        operands[2] = torch.tensor(0.3)
    elif fn is _sum_scaled_in_place_beside_a_double:
        operands[1] = torch.ones(64, dtype=torch.float64)
    elif fn is _broadcast_interpolations:
        operands = [torch.ones(32, 64, dtype=dtype) for _ in range(2)] + [0.3]
    with ExitStack() as stack:
        stack.enter_context(cpu_target())
        if cuda:
            stack.enter_context(cuda_metadata_trace())
        bound = cpu_bind(kernel, tuple(operands))
        code = bound.to_code(bound.config_spec.default_config())
    return bound, code


def _operations(fn: Any, dtype: torch.dtype, cuda: bool = True) -> list[torch.fx.Node]:
    """The nodes of the kernel's aten operations."""
    bound, _ = _bound(fn, dtype, cuda)
    return [
        node
        for graph in bound.host_function.device_ir.graphs
        for node in graph.graph.nodes
        if node.op == "call_function" and str(node.target).startswith("aten.")
    ]


def _operation(fn: Any, dtype: torch.dtype, cuda: bool = True) -> torch.fx.Node:
    """The node of the kernel's one aten operation."""
    (node,) = _operations(fn, dtype, cuda)
    assert isinstance(node.meta["lowering"], PointwiseLowering)
    return node


def _statements(fn: Any, dtype: torch.dtype, cuda: bool = True) -> list[str]:
    """The statements of the device function between the loads and the store."""
    _, code = _bound(fn, dtype, cuda)
    body = code.split("def _helion_")[1].split("\ndef ")[0]
    lines = [line.strip() for line in body.splitlines()]
    last_load = max(
        i for i, line in enumerate(lines) if re.match(r"load(_\d+)? = ", line)
    )
    store = next(
        i
        for i, line in enumerate(lines)
        if i > last_load and re.search(r"\.store\(|tl\.store\(|_store_", line)
    )
    return [
        line
        for line in lines[last_load + 1 : store]
        if re.match(r"\w+ = ", line) and "# src[" not in line
    ]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_which_operations_are_compound(dtype: torch.dtype) -> None:
    for fn in COMPOUND:
        assert computes_in_fp32(_operation(fn, dtype)), fn.__name__
    for fn in SINGLE:
        assert not computes_in_fp32(_operation(fn, dtype)), fn.__name__
    # A host scalar scales in fp32 too: it is not rounded to the dtype.
    assert computes_in_fp32(_operation(_host_scaled_difference, dtype))
    # The fp32 operation is computed as it was.
    for fn in COMPOUND:
        assert not computes_in_fp32(_operation(fn, torch.float32)), fn.__name__


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_a_compound_operation_reads_widened_operands_and_rounds_once(
    dtype: torch.dtype,
) -> None:
    widened = _conversion(r"load(_\d+)?", "float32")
    # _host_scaled_number: a Python number operand makes the node one whose
    # result the pointwise lowering rounds itself; the compound lowering
    # has rounded it.
    for fn in (*COMPOUND, _host_scaled_difference, _host_scaled_number):
        statements = _statements(fn, dtype)
        # Every 16-bit operand is read once, by its conversion to fp32 ...
        reads = [line for line in statements if re.search(r"\bload(_\d+)?\b", line)]
        assert reads, fn.__name__
        for line in reads:
            assert re.fullmatch(rf"\w+ = {widened}", line), (fn.__name__, line)
        # ... and the last statement rounds the fp32 result to the dtype,
        # which no other statement names.
        assert re.fullmatch(
            rf"\w+ = {_conversion(NAME, NAMES[dtype])}", statements[-1]
        ), (fn.__name__, statements)
        named = [line for line in statements if _type_name(NAMES[dtype]) in line]
        assert named == statements[-1:], (fn.__name__, statements)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_an_interpolation_is_computed_in_fp32(dtype: torch.dtype) -> None:
    # torch.lerp is a difference, a product and a sum of its own nodes: none
    # of them computes in the 16-bit dtype, where each would round.
    widened = _conversion(r"load(_\d+)?", "float32")
    for fn in INTERPOLATIONS:
        operations = _operations(fn, dtype)
        assert len(operations) >= 2, fn.__name__
        for node in operations:
            assert node.meta["val"].dtype in (torch.float32, torch.bool), node
        statements = _statements(fn, dtype)
        for line in statements:
            if re.search(r"\bload(_\d+)?\b", line):
                assert re.fullmatch(rf"\w+ = {widened}", line), (fn.__name__, line)
        assert re.fullmatch(
            rf"\w+ = {_conversion(NAME, NAMES[dtype])}", statements[-1]
        ), statements


FMA = {
    "cute": r"cute\.math\.fma\(cutlass\.Float32\((\w+)\), "
    r"cutlass\.Float32\((\w+)\), cutlass\.Float32\((\w+)\)\)",
    "triton": r"tl\.fma\((\w+), (\w+), (\w+)\)",
}


def _fused(statements: list[str]) -> re.Match[str]:
    """The one fma among ``statements``."""
    (call,) = (
        match for line in statements if (match := re.search(FMA[_backend()], line))
    )
    return call


def test_an_interpolation_takes_eagers_formula_for_its_weight() -> None:
    # Below one half start + weight * (end - start), else
    # end - (end - start) * (1 - weight), each one fma (Lerp.h), with the
    # weight rounded to the dtype the operation computes in.
    for fn, weight, base in (
        (_interpolated, "0.30000001192092896", "load"),
        (_interpolated_far, "-0.30000001192092896", "load_1"),
    ):
        statements = _statements(fn, torch.float32)
        difference, scale, addend = _fused(statements).groups()
        assert addend == base, statements
        assert any(
            re.fullmatch(rf"{difference} = load_1 - load", line) for line in statements
        ), statements
        assert any(
            re.fullmatch(rf"{scale} = .*{re.escape(weight)}.*", line)
            for line in statements
        ), statements
    # A host scalar's size is unknown when the kernel is traced: the kernel
    # selects the formula, as it does for a tensor of weights.
    for fn in (_interpolated_by_a_host_scalar, _interpolated_by_a_tensor):
        statements = _statements(fn, torch.float32)
        call = _fused(statements)
        assert call.group(1).startswith("where"), statements
        assert call.group(3).startswith("where"), statements


@pytest.mark.parametrize(
    "dtype,complement", [(torch.float32, 0.0), (torch.float64, 1 - 0.99999999)]
)
def test_a_weight_is_rounded_before_its_complement(
    dtype: torch.dtype, complement: float
) -> None:
    # 0.99999999 is 1 in fp32, where eager's 1 - weight is 0: the result is
    # ``end``.  The complement of the unrounded number is 1e-8.
    (scaled_sum,) = (
        node
        for node in _operations(_interpolated_almost_to_the_end, dtype)
        if node.target is torch.ops.aten.add.Tensor
    )
    assert scaled_sum.kwargs["alpha"] == -complement


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float64])
def test_an_int_weight_is_rounded_once(dtype: torch.dtype) -> None:
    # Eager reads an int as an integer scalar, an int64 or a uint64 past it,
    # and rounds it once to the dtype it computes in.  2**62 + 2**38 + 1 is
    # 2**62 + 2**39 in fp32; its double, 2**62 + 2**38, lies in the middle of
    # two fp32 values and rounds to 2**62.  1 - weight is -weight this far up.
    in_fp32 = dtype != torch.float64
    expected = [
        2.0**62 + (2.0**39 if in_fp32 else 2.0**38),
        -(2.0**62) - (2.0**39 if in_fp32 else 2.0**38),
        2.0**63 + (2.0**40 if in_fp32 else 2.0**39),
    ]
    scaled_sums = [
        node
        for node in _operations(_interpolated_by_ints, dtype)
        if node.target is torch.ops.aten.add.Tensor
    ]
    assert [node.kwargs["alpha"] for node in scaled_sums] == expected


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float64])
def test_an_interpolation_is_exact_at_its_ends(dtype: torch.dtype) -> None:
    # A weight of 0 is start + 0 * (end - start) and a weight of 1 is
    # end - (end - start) * 0; one half and the fp32 value above it take the
    # formula of the end, the fp32 value below one half that of the start.
    scaled_sums = [
        node
        for node in _operations(_interpolation_ends, dtype)
        if node.target is torch.ops.aten.add.Tensor
    ]
    # (the addend is the difference's minuend ``end``, the scale)
    expected = [
        (False, 0.0),
        (True, -0.0),
        (True, -0.5),
        (False, 0.4999999701976776),
        (True, -(1.0 - 0.5000000596046448)),
    ]
    assert len(scaled_sums) == len(expected)
    for node, (from_end, scale) in zip(scaled_sums, expected, strict=True):
        addend, difference = node.args
        assert difference.target is torch.ops.aten.sub.Tensor, node
        end, start = difference.args
        assert addend is (end if from_end else start), node
        alpha = node.kwargs["alpha"]
        assert alpha == scale, node
        assert math.copysign(1.0, alpha) == math.copysign(1.0, scale), node


def test_an_interpolation_broadcasts_its_operands() -> None:
    # A start or an end of one column, and a column of weights: the fma
    # takes operands of unlike shapes where addcmul's shape inference does
    # not.
    for dtype in (torch.float16, torch.float32):
        _, code = _bound(_broadcast_interpolations, dtype)
        body = code.split("def _helion_")[1].split("\ndef ")[0]
        calls = list(re.finditer(FMA[_backend()], body))
        assert len(calls) == 3, body
        for call in calls:
            assert call.group(1).startswith("where"), body
            assert call.group(3).startswith("where"), body


@pytest.fixture(
    params=[
        pytest.param(None, id="installed"),
        pytest.param("3.7.2", marks=skipUnlessBackends(["triton"])),
    ]
)
def scaled_difference_triton_version(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    if request.param is not None:
        version = Version(request.param)
        monkeypatch.setattr(_compat, "get_triton_version", lambda: version)
        # Bypass the cache because its key omits the Triton version.
        monkeypatch.setitem(globals(), "_bound", _bound.__wrapped__)


@pytest.mark.usefixtures("scaled_difference_triton_version")
def test_a_scaled_difference_is_the_fma_of_a_scaled_sum() -> None:
    # torch.sub(x, y, alpha=0.3) is x + (-0.3) * y, eager's fma; Inductor
    # lowers it to a product and a difference.
    for fn, multiplicand, addend in (
        (_scaled_difference, "load_1", "load"),
        (_reversed_scaled_difference, "load", "load_1"),
    ):
        statements = _statements(fn, torch.float32)
        factor, scale, base = _fused(statements).groups()
        assert (factor, base) == (multiplicand, addend), statements
        assert any(
            re.fullmatch(rf"{scale} = .*-0\.3\b.*", line) for line in statements
        ), statements
    # A scalar kernel argument is negated and fused as well.
    statements = _statements(_host_scaled_difference, torch.float32)
    factor, scale, base = _fused(statements).groups()
    assert (factor, base) == ("load_1", "load"), statements
    negated_scale = _negation("scale")
    assert any(
        re.fullmatch(rf"{scale} = {negated_scale}", line) for line in statements
    ), statements
    # With a Python number for the subtrahend too: nothing is folded when the
    # kernel is traced, so it is the fma, not a product and a sum.
    _fused(_statements(_host_scaled_number, torch.float32))
    # An integer argument is converted before it is negated: its negation
    # wraps at the minimum of its type.
    statements = _statements(_integer_scaled_difference, torch.float32)
    _, scale, _ = _fused(statements).groups()
    negated_conversion = _negation(r"\(?(\w+)\)?")
    (converted,) = (
        match.group(1)
        for line in statements
        if (match := re.fullmatch(rf"{scale} = {negated_conversion}", line))
    )
    assert any(
        re.fullmatch(rf"{converted} = {_conversion('count', 'float32')}", line)
        for line in statements
    ), statements
    # A 16-bit one is compound: its fma is that of the fp32 operands, with
    # the number or the scalar unrounded, and not a product and a sum that
    # the device compiler may or may not fuse.
    for fn, scale in (
        (_scaled_difference, r"\w+ = .*-0\.3\b.*"),
        (_host_scaled_difference, rf"\w+ = {negated_scale}"),
    ):
        statements = _statements(fn, torch.bfloat16)
        factor, scaled_by, base = _fused(statements).groups()
        for name, load in ((factor, "load_1"), (base, "load")):
            widened = rf"{name} = {_conversion(load, 'float32')}"
            assert any(re.fullmatch(widened, line) for line in statements), statements
        assert any(
            re.fullmatch(scale, line) and line.startswith(f"{scaled_by} = ")
            for line in statements
        ), statements


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_symbolic_scales_compute_in_fp32(dtype: torch.dtype) -> None:
    _, code = _bound(_symbolic_scales, dtype)
    body = code.rsplit("def _helion_", 1)[1].split("\ndef ")[0]
    assert len(_operations(_symbolic_scales, dtype)) == 5
    assert all(computes_in_fp32(n) for n in _operations(_symbolic_scales, dtype))
    for name in ("scale", r"_BLOCK_SIZE_0\w*"):
        assert re.search(_conversion(name, "float32"), body), body
    for name in ("e", "h"):
        if _backend() == "triton":
            assert f"tl.full([], {name}, tl.float32)" in body
        elif name == "e":
            assert "_cute_constant_bits(e, 'float32')" in body
            assert "cutlass.Float32(e_fp32)" in body
        else:
            assert f"cutlass.Float32({name})" in body
    # Each addcmul selects the fused product for a unit scale, and the
    # fused scaling of the rounded product for all other scales.
    assert len(re.findall(FMA[_backend()], body)) == 7, body
    if helion.Settings().backend != "tileir":
        assert body.count("mul.rn.f32") == 2, body
        assert ("tl.div_rn(" if _backend() == "triton" else "NEAREST_EVEN") in body


@skipUnlessBackends(["triton"])
@skipIfTileIR("interprets Triton source")
def test_symbolic_scales_use_each_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bound, code = _bound(_symbolic_scales, torch.float64, cuda=False)
    block = bound.config_spec.default_config()["block_sizes"][0]
    x = torch.arange(64, dtype=torch.float64)
    y = torch.full_like(x, 2)
    s = 0.5
    got = interpret_triton_selection(
        code, (x, y, s), tmp_path / "scales.py", monkeypatch
    )
    # Powers of two make all products exact even in the interpreter,
    # which implements fma with a separate product and sum.
    expected = torch.stack(
        [
            torch.add(x, y, alpha=s),
            torch.addcmul(x, y, y, value=0.7),
            torch.addcdiv(x, x, y, value=0.35),
            torch.add(x, y, alpha=block),
            torch.addcmul(x, x, y, value=s),
        ]
    )
    torch.testing.assert_close(got, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.int8, torch.uint8])
def test_integer_alpha_is_checked_before_launch(dtype: torch.dtype) -> None:
    @helion.kernel(static_shapes=False, autotune_effort="none")
    def apply(x, y, s: int):
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = torch.add(x[tile], y[tile], alpha=s)
        return out

    x = torch.ones(16, dtype=dtype)
    launch = Mock()
    with cpu_target():
        bound = cpu_bind(apply, (x, x, 1))
        run = load_host_function(bound, bound.config_spec.default_config(), launch)
    # Unsigned tensors accept negative integer scales down to -255.
    low, high = (-128, 127) if dtype is torch.int8 else (-255, 255)
    for scale in (low, high):
        torch.add(x, x, alpha=scale)
        run(x, x, scale)
    assert launch.call_count == 2
    for scale in (low - 1, high + 1):
        with pytest.raises(RuntimeError, match="without overflow") as eager:
            torch.add(x, x, alpha=scale)
        with pytest.raises(RuntimeError, match=re.escape(str(eager.value))):
            run(x, x, scale)
    assert launch.call_count == 2
    # The operation isn't reached on an empty grid.
    run(x[:0], x[:0], high + 1)


def test_tunable_alpha_is_checked_for_each_config() -> None:
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def apply(x):
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            s = hl.register_tunable("s", EnumFragment((127, 128)))
            out[tile] = torch.add(x[tile], x[tile], alpha=s)
        return out

    x = torch.ones(16, dtype=torch.int8)
    launch = Mock()
    with cpu_target():
        bound = cpu_bind(apply, (x,))
        config = bound.config_spec.default_config()
        load_host_function(bound, config, launch)(x)
        config.config["s"] = 128
        invalid = load_host_function(bound, config, launch)
    with pytest.raises(RuntimeError, match="int8_t without overflow"):
        invalid(x)
    launch.assert_called_once()


def test_nested_alpha_checks_the_rounded_copy_of_a_tunable() -> None:
    @helion.kernel(static_shapes=False, autotune_effort="none")
    def apply(x):
        out = torch.empty_like(x)
        for t in hl.tile(x.size(0)):
            e = hl.register_tunable("e", EnumFragment((1.0, 1.0 + 2**-30, math.inf)))
            for _ in hl.grid(2):
                alpha = math.ceil(e) + 126
                for _ in hl.grid(2):
                    out[t] = torch.add(x[t], x[t], alpha=alpha)
        return out

    # The inner graph captures an integer expression of the middle
    # loop's copy of e. The two configs are indistinguishable in fp32.
    x = torch.ones(16, dtype=torch.int8)
    launch = Mock()
    with cpu_target(), cuda_metadata_trace():
        bound = cpu_bind(apply, (x,))
        config = bound.config_spec.default_config()
        load_host_function(bound, config, launch)(x)
        config.config["e"] = 1.0 + 2**-30
        invalid = load_host_function(bound, config, launch)
        config.config["e"] = math.inf
        nonfinite = load_host_function(bound, config, launch)
    with pytest.raises(RuntimeError, match="int8_t without overflow"):
        invalid(x)
    launch.assert_called_once()
    # The wrapper must guard the rounding itself on an empty grid.
    nonfinite(x[:0])


@pytest.mark.parametrize("shift", ["direct", "add", "divide", "later", "trunc"])
def test_nested_scales_with_the_same_expression_keep_their_sources(shift: str) -> None:
    @helion.kernel(static_shapes=True)
    def apply(x, m: int, shift: hl.constexpr):
        out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
        for t in hl.tile(x.size(0)):
            e = hl.register_tunable("e", EnumFragment((1.0, 2.0)))
            for _ in hl.grid(2):
                a = math.ceil(e)
                b = math.ceil((e + 1e18) - 1e18)
                if shift == "later":
                    b = b + 1
                for _ in hl.grid(2):
                    u = x[t]
                    if shift == "trunc":
                        out[0, t] = torch.addcmul(
                            u, u, u, value=math.trunc(a * 1.5) + 0.5
                        )
                        out[1, t] = torch.addcmul(
                            u, u, u, value=math.trunc(b * 1.5) + 0.5
                        )
                    elif shift == "later":
                        out[0, t] = torch.addcmul(u, u, u, value=a // m)
                        out[1, t] = torch.addcmul(u, u, u, value=(b - 1) // m)
                    elif shift == "divide":
                        out[0, t] = torch.addcmul(u, u, u, value=a // m)
                        out[1, t] = torch.addcmul(u, u, u, value=b // m)
                    else:
                        out[0, t] = torch.addcmul(
                            u, u, u, value=a + 1 if shift == "add" else a
                        )
                        out[1, t] = torch.addcmul(
                            u, u, u, value=b + 1 if shift == "add" else b
                        )
        return out

    # Only the second rounding gives zero. The two expressions can
    # coincide at capture or only after arithmetic in the inner loop.
    with (
        cpu_target(),
        cuda_metadata_trace(),
        pytest.raises(exc.BackendUnsupported, match="unreplayable scale"),
    ):
        cpu_bind(apply, (torch.ones(16, dtype=torch.int8), 2, shift))


def test_nested_truncated_scales_keep_their_operands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def apply(x):
        out = torch.empty([3, x.size(0)], dtype=x.dtype, device=x.device)
        for t in hl.tile(x.size(0)):
            e = hl.register_tunable("e", EnumFragment((1.0, 2.0)))
            n = math.ceil(e)
            outer = math.trunc(n * 1.5) + 0.5
            for _ in hl.grid(2):
                u = x[t]
                out[0, t] = torch.addcmul(u, u, u, value=outer)
                out[1, t] = torch.addcmul(u, u, u, value=math.trunc(n * 1.5) + 0.5)
                shifted = (n * 1.5 + 1e18) - 1e18
                out[2, t] = torch.addcmul(u, u, u, value=math.trunc(shifted) + 0.5)
        return out

    x = torch.ones(16, dtype=torch.int8)
    launch = Mock()
    with cpu_target(), cuda_metadata_trace():
        bound = cpu_bind(apply, (x,))
        config = bound.config_spec.default_config()
        run = load_host_function(bound, config, launch)
        code = bound.to_code(config)
    run(x)
    # SymPy cancels the shift. Only the last scale loses the product
    # in Python, so it must not reuse either of the first two scales.
    assert [v for v in launch.call_args.args if type(v) is int] == [1, 1, 0]
    if helion.Settings().backend == "triton":
        got = interpret_triton_selection(
            code, (x,), tmp_path / "nested_trunc.py", monkeypatch
        )
        torch.testing.assert_close(got, torch.stack([2 * x, 2 * x, x]))


def test_nested_scales_reuse_only_matching_outer_operands() -> None:
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def apply(x):
        out = torch.empty([4, x.size(0)], dtype=x.dtype, device=x.device)
        for t in hl.tile(x.size(0)):
            e = hl.register_tunable("e", EnumFragment((-0.3, 0.1)))
            n = math.ceil(e + 0.1 + 2.2)
            m = math.ceil(e + (0.1 + 2.2))
            offset = math.floor(e)
            first = (n + offset) * 1.5
            second = (m + offset) * 1.5
            for _ in hl.grid(2):
                u = x[t]
                out[0, t] = torch.addcmul(
                    u, u, u, value=math.trunc((n + offset) * 1.5) + 0.5
                )
                out[1, t] = torch.addcmul(
                    u, u, u, value=math.trunc((m + offset) * 1.5) + 0.5
                )
                out[2, t] = torch.addcmul(u, u, u, value=first)
                out[3, t] = torch.addcmul(u, u, u, value=second)
        return out

    x = torch.ones(16, dtype=torch.int8)
    launch = Mock()
    with cpu_target(), cuda_metadata_trace():
        bound = cpu_bind(apply, (x,))
        config = bound.config_spec.default_config()
        load_host_function(bound, config, launch)(x)
    # The child can replay offset. Only the parent graph knows which
    # product uses ceil(2.0) and which uses ceil(2.0000000000000004).
    assert [v for v in launch.call_args.args if type(v) is int] == [1, 3, 1, 3]


def test_nested_scale_stays_independent_of_a_carried_float() -> None:
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def apply(x):
        out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
        for t in hl.tile(x.size(0)):
            e = hl.register_tunable("e", EnumFragment((1.0, 2.0)))
            n = math.ceil(e)
            outer = n * -1.5 + 0.5
            for _ in hl.grid(2):
                u = x[t]
                out[0, t] = torch.addcmul(u, u, u, value=n * -1.5 + 0.5)
                out[1, t] = u * outer
                outer = outer + 1.0
        return out

    x = torch.ones(16)
    with cpu_target(), cuda_metadata_trace():
        bound = cpu_bind(apply, (x,))
        bound.to_code(bound.config_spec.default_config())


@pytest.mark.parametrize("copied", [False, True])
def test_nested_scale_does_not_cancel_a_rounded_difference(copied: bool) -> None:
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def apply(x, copy: hl.constexpr):
        out = torch.empty_like(x)
        for t in hl.tile(x.size(0)):
            g = hl.register_tunable("g", EnumFragment((1.0, 2.0)))
            e = hl.register_tunable("e", EnumFragment((2.0**55, 2.0)))
            whole = math.ceil(e)
            for _ in hl.grid(2):
                u = x[t]
                n = math.trunc(whole * 1.5)
                value = n + (g - n)
                if copy:
                    value = value + 0.25
                out[t] = torch.addcmul(u, u, u, value=value)
        return out

    # The double g - n rounds to -n. With the original operation order
    # n + (g - n) is zero, even though its symbolic expression is g.
    x = torch.ones(16, dtype=torch.float64)
    with cpu_target(), cuda_metadata_trace():
        bound = cpu_bind(apply, (x, copied))
        config = bound.config_spec.default_config()
        launch = Mock()
        run = load_host_function(bound, config, launch)
    run(x, copied)
    expected = 0.25 if copied else 0.0
    bits = torch.tensor(expected, dtype=torch.float64).view(torch.int64).item()
    assert [v for v in launch.call_args.args if type(v) is int] == [bits]


def test_nested_truncation_can_still_name_a_local_tunable() -> None:
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def apply(x):
        out = torch.empty_like(x)
        for t in hl.tile(x.size(0)):
            g = hl.register_tunable("g", EnumFragment((0.2, 0.4)))
            h = hl.register_tunable("h", EnumFragment((0.1, 0.7)))
            whole = math.floor(h + g)
            for _ in hl.grid(2):
                n = math.trunc(whole * 1.5)
                out[t] = x[t] * (n + (g - n))
        return out

    x = torch.ones(16, dtype=torch.float64)
    with cpu_target():
        bound = cpu_bind(apply, (x,))
        bound.to_code(bound.config_spec.default_config())


def test_nested_float_consumers_read_the_rounded_tunable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @helion.kernel(static_shapes=False, autotune_effort="none")
    def apply(x):
        out = torch.zeros([7, x.size(0)], dtype=x.dtype, device=x.device)
        for t in hl.tile(x.size(0)):
            e = hl.register_tunable("e", EnumFragment((1.0, 1.0 + 2**-30)))
            f = hl.register_tunable("f", EnumFragment((-2.0 + 2**-30, -2.0)))
            outer = math.ceil(f)
            for _ in hl.grid(2):
                v = x[t].int()
                out[0, t] = x[t] * outer
                out[1, t] = torch.addcmul(v, v, v, value=outer)
                n = math.ceil(e)
                for _ in hl.grid(2):
                    u = x[t].int()
                    out[2, t] = x[t] * n
                    out[3, t] = torch.addcmul(u, u, u, value=n)
                    out[4, t] = n
                    out[5, t] = torch.full_like(x[t], n)
                    hl.atomic_add(out, [6, t], n)
        return out

    x = torch.arange(16, dtype=torch.float64)
    with cpu_target(), cuda_metadata_trace():
        bound = cpu_bind(apply, (x,))
        config = bound.config_spec.default_config()
        config.config["e"] = 1.0 + 2**-30
        code = bound.to_code(config)
    # The rounded declaration and the rounded copy both cross an integer
    # boundary if read through fp32. Ordinary uses must agree with the scales.
    for number in ("-1", "2"):
        # TileIR names the integer on the line before the cast. Check
        # that the same name supplies the operand, or the cast is direct.
        direct = _conversion(number, "float64")
        named = _conversion(r"(?P=literal)", "float64")
        via_name = rf"(?m)^[ \t]*(?P<literal>\w+) = {number}\n\s+\w+ = {named}"
        assert re.search(direct, code) or re.search(via_name, code), code
    assert "libdevice.ceil(" not in code and "cute.math.ceil(" not in code, code
    if helion.Settings().backend == "triton":
        got = interpret_triton_selection(
            code, (x,), tmp_path / "nested_product.py", monkeypatch
        )
        two = torch.full_like(x, 2)
        expected = torch.stack([-x, x - x * x, x * 2, x + 2 * x * x, two, two, two * 4])
        torch.testing.assert_close(got, expected, rtol=0, atol=0)


@pytest.mark.parametrize("carry", [False, True])
def test_nested_scale_needs_a_direct_invariant_tunable(carry: bool) -> None:
    @helion.kernel(static_shapes=True)
    def apply(x, carry: hl.constexpr):
        out = torch.empty_like(x)
        for t in hl.tile(x.size(0)):
            e = hl.register_tunable("e", EnumFragment((1.0, 2.0)))
            q = e
            for _ in hl.grid(2):
                if carry:
                    scale = math.ceil(q)
                else:
                    scale = math.ceil((e + 1e18) - 1e18)
                for _ in hl.grid(2):
                    u = x[t]
                    out[t] = torch.addcmul(u, u, u, value=scale)
                if carry:
                    q = e + 1.0
        return out

    # The copy of q can disappear before lowering. The sum and
    # difference simplify to e in SymPy but give zero in Python.
    with (
        cpu_target(),
        cuda_metadata_trace(),
        pytest.raises(exc.BackendUnsupported, match="unreplayable scale"),
    ):
        cpu_bind(apply, (torch.ones(16, dtype=torch.int8), carry))


def test_configured_width_and_literal_alpha_are_checked_when_reached() -> None:
    @helion.kernel(static_shapes=False, autotune_effort="none")
    def apply(x, literal: hl.constexpr):
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            if literal:
                out[tile] = torch.add(x[tile], x[tile], alpha=128)
            else:
                out[tile] = torch.add(x[tile], x[tile], alpha=tile.block_size)
        return out

    x = torch.ones(256, dtype=torch.int8)
    with cpu_target():
        for literal in (True, False):
            bound = cpu_bind(apply, (x, literal))
            config = bound.config_spec.default_config()
            config.config["block_sizes"] = [128]
            launch = Mock()
            run = load_host_function(bound, config, launch)
            with pytest.raises(RuntimeError, match="int8_t without overflow"):
                run(x, literal)
            launch.assert_not_called()
            run(x[:0], literal)


def test_xpu_scale_limits_follow_the_accumulator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from helion._compiler import inductor_lowering
    from helion._compiler.inductor_lowering_extra import check_scale

    def check_xpu(node, scalar, dtype):
        # Model the device on the FX result during the scale check only.
        original = node.meta["val"]
        try:
            node.meta["val"] = Mock(device=torch.device("xpu"))
            check_scale(node, scalar, dtype)
        finally:
            node.meta["val"] = original

    monkeypatch.setattr(inductor_lowering, "check_scale", check_xpu)

    @helion.kernel(static_shapes=True, autotune_effort="none")
    def apply(x, y, scale: float):
        a = torch.empty_like(x)
        b = torch.empty_like(y)
        for tile in hl.tile(x.size(0)):
            a[tile] = torch.add(x[tile], x[tile], alpha=scale)
            b[tile] = torch.addcmul(y[tile], y[tile], y[tile], value=scale)
        return a, b

    x, y = torch.ones(16, dtype=torch.float16), torch.ones(16, dtype=torch.int8)
    launch = Mock()
    with cpu_target(), cuda_metadata_trace():
        bound = cpu_bind(apply, (x, y, 1.0))
        run = load_host_function(bound, bound.config_spec.default_config(), launch)
    run(x, y, 1e5)
    with pytest.raises(RuntimeError, match="int64_t without overflow"):
        run(x, y, 2.0**63)
    launch.assert_called_once()


def test_cuda_addcmul_checks_its_accumulator_type() -> None:
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def apply(x, scale: float):
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            u = x[tile]
            out[tile] = torch.addcmul(u, u, u, value=scale)
        return out

    x = torch.ones(16, dtype=torch.int8)
    launch = Mock()
    with cpu_target(), cuda_metadata_trace():
        bound = cpu_bind(apply, (x, 1.0))
        run = load_host_function(bound, bound.config_spec.default_config(), launch)
    # CUDA converts the scale to acc_type (int64), even with int8 inputs.
    run(x, 128.5)
    with pytest.raises(RuntimeError, match="int64_t without overflow"):
        run(x, 2.0**63)
    launch.assert_called_once()


def test_addcmul_copied_scale_expression() -> None:
    @helion.kernel(static_shapes=False, autotune_effort="none")
    def apply(x, scale: float):
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            q = scale
            u = x[tile]
            out[tile] = torch.addcmul(u, u, u, value=q * 2.0)
        return out

    x = torch.ones(16, dtype=torch.int8)
    launch = Mock()
    with cpu_target(), cuda_metadata_trace():
        bound = cpu_bind(apply, (x, 1.0))
        run = load_host_function(bound, bound.config_spec.default_config(), launch)
    run(x, 128.5)
    with pytest.raises(RuntimeError, match="int64_t without overflow"):
        run(x, 2.0**62)
    launch.assert_called_once()


def test_addcmul_conditional_scale() -> None:
    @helion.kernel(static_shapes=False, autotune_effort="none")
    def apply(x, scale: float, limit: int, divide: hl.constexpr):
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            if tile.begin < limit:
                u = x[tile]
                if divide:
                    out[tile] = torch.addcmul(u, u, u, value=1.0 / scale)
                else:
                    out[tile] = torch.addcmul(u, u, u, value=scale)
        return out

    x = torch.ones(16, dtype=torch.int8)
    with cpu_target(), cuda_metadata_trace():
        for divide in (False, True):
            bound = cpu_bind(apply, (x, 1.0, 4, divide))
            run = load_host_function(bound, bound.config_spec.default_config(), Mock())
            invalid = 2.0**-63 if divide else 2.0**63
            run(x, 128.5, 4, divide)
            run(x, invalid, 0, divide)
            run(x[:0], invalid, 4, divide)
            if divide:
                # Guard the division itself, too.
                run(x[:0], 0.0, 4, divide)
                run(x, 0.0, 0, divide)
            with pytest.raises(RuntimeError, match="int64_t without overflow"):
                run(x, invalid, 4, divide)


def test_scale_in_a_computed_range() -> None:
    @helion.kernel(static_shapes=False, autotune_effort="none")
    def apply(x, scale: int):
        out = torch.zeros_like(x)
        for tile in hl.tile(x.size(0), block_size=16):
            q = scale
            for _ in hl.grid(tile.begin):
                out[tile] = torch.add(x[tile], x[tile], alpha=q * 2)
        return out

    x = torch.ones(32, dtype=torch.int8)
    launch = Mock()
    with cpu_target():
        bound = cpu_bind(apply, (x, 1))
        run = load_host_function(bound, bound.config_spec.default_config(), launch)
    # Only the second tile reaches the add.
    run(x[:16], 64)
    run(x, 63)
    with pytest.raises(RuntimeError, match="int8_t without overflow"):
        run(x[:17], 64)
    assert launch.call_count == 2


def test_scale_guard_under_a_tensor_condition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def apply(x, scale: float):
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            u = x[tile]
            if u.sum() > 0:
                out[tile] = torch.addcmul(u, u, u, value=1.0 / scale)
            else:
                out[tile] = u
        return out

    x = torch.ones(16, dtype=torch.int8)
    launch = Mock()
    with cpu_target(), cuda_metadata_trace():
        bound = cpu_bind(apply, (x, 1.0))
        config = bound.config_spec.default_config()
        code = bound.to_code(config)
        run = load_host_function(bound, config, launch)
    # Specialize on overflow alone. The device reports it only in the
    # arm with the addcmul, so a valid untaken branch still works.
    run(x, 1.0 / 16777217.9)
    assert 16777217 in launch.call_args.args[4:]
    assert launch.call_args.args[-1] is False
    for invalid in (2.0**-63, 0.0):
        run(-x, invalid)
        assert launch.call_args.args[-1] is True
    assert "if scale_overflow" in code
    if _backend() == "triton":
        assert "device_error('value cannot be converted to type int64_t" in code
        if helion.Settings().backend == "triton" and compiles_for_nvidia((9, 0)):
            for s in (1.0, 2.0**-63):
                ir, _ = compile_ttgir(
                    code, (x, s), tmp_path / "overflow.py", capability=(9, 0)
                )
                assert ("tt.assert" in ir) == (s == 2.0**-63), ir
        for data, scale, expected in ((x, 1.0 / 16777217.9, x + 1), (-x, 0.0, -x)):
            got = interpret_triton_selection(
                code, (data, scale), tmp_path / "branch.py", monkeypatch
            )
            torch.testing.assert_close(got, expected, rtol=0, atol=0)
    else:
        assert "trap;" in code


def test_addcmul_integer_scale_precision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def apply(x, y, scale: float):
        h = hl.register_tunable("h", EnumFragment((16777217.0, 1.0)))
        out = torch.empty([6, x.size(0)], dtype=x.dtype, device=x.device)
        for tile in hl.tile(x.size(0)):
            e = hl.register_tunable("e", EnumFragment((16777217.0, 1.0)))
            u, v = x[tile], y[tile]
            out[0, tile] = torch.addcmul(u, v, v, value=h)
            out[1, tile] = torch.addcmul(u, v, v, value=e)
            out[2, tile] = torch.addcmul(u, v, v, value=scale)
            out[3, tile] = torch.addcmul(u, v, v, value=16777217.0)
            q = scale
            out[4, tile] = torch.addcmul(u, v, v, value=(q + 1e18) - 1e18)
            out[5, tile] = torch.addcmul(u, v, v, value=(e + 1e18) - 1e18)
        return out

    x = torch.zeros(16, dtype=torch.int8)
    y = torch.ones_like(x)
    tunable = 16777217.0
    launch = Mock()
    with cpu_target(), cuda_metadata_trace():
        bound = cpu_bind(apply, (x, y, tunable))
        config = bound.config_spec.default_config()
        run = load_host_function(bound, config, launch)
        code = bound.to_code(config)
    for scale in (tunable, -16777217.9):
        args = (x, y, scale)
        run(*args)
        integers = [v for v in launch.call_args.args if type(v) is int]
        assert int(scale) in integers
        assert int(tunable) in integers
        assert int((scale + 1e18) - 1e18) in integers
        if helion.Settings().backend == "triton":
            got = interpret_triton_selection(
                code, args, tmp_path / "integer.py", monkeypatch
            )
            # CPU eager checks against the tensor dtype. Model CUDA's
            # int64 accumulator, then wrap once to int8.
            expected = torch.stack(
                [
                    torch.addcmul(x.long(), y.long(), y.long(), value=s).to(x.dtype)
                    for s in (
                        tunable,
                        tunable,
                        scale,
                        tunable,
                        (scale + 1e18) - 1e18,
                        (tunable + 1e18) - 1e18,
                    )
                ]
            )
            torch.testing.assert_close(got, expected, rtol=0, atol=0, msg=code)


def test_cuda_addcdiv_checks_finite_scales_in_float32() -> None:
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def apply(x, scale: float):
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            u = x[tile]
            out[tile] = torch.addcdiv(u, u, u, value=scale)
        return out

    x = torch.ones(16, dtype=torch.float16)
    launch = Mock()
    with cpu_target(), cuda_metadata_trace():
        bound = cpu_bind(apply, (x, 1.0))
        run = load_host_function(bound, bound.config_spec.default_config(), launch)
    for scale in (65536.0, torch.finfo(torch.float32).max, math.inf, math.nan):
        run(x, scale)
    for scale in (-1e39, 1e39):
        with pytest.raises(RuntimeError, match="float without overflow"):
            run(x, scale)
    assert launch.call_count == 4


def test_an_int_scale_is_the_number_eager_reads() -> None:
    # Eager's opmath kernels read an int scalar once: 2**62 + 2**38 + 1 is
    # 2**62 + 2**39 in fp32, where its double, 2**62 + 2**38, lies in the
    # middle of two fp32 values and rounds to 2**62.
    read = re.escape(repr(2.0**62 + 2.0**39))
    unread = (repr(2.0**62 + 2.0**38), "4611686293305294849")
    # torch.sub negates the number it reads, in fp32 and for 16-bit
    # operands; in fp64 the number is the int's double.
    for dtype in (torch.float32, torch.bfloat16):
        statements = _statements(_difference_scaled_by_an_int, dtype)
        _, scale, _ = _fused(statements).groups()
        assert any(
            re.fullmatch(rf"{scale} = .*-{read}\b.*", line) for line in statements
        ), statements
        assert not any(text in line for line in statements for text in unread)
    statements = _statements(_difference_scaled_by_an_int, torch.float64)
    assert any(f"-{unread[0]}" in line for line in statements), statements
    # torch.add, torch.addcmul and torch.addcdiv are handed that number, in
    # fp32 and for 16-bit operands: Inductor's lowerings build the constant
    # from the int, which the backends print from its double.
    for fn, dtype in (
        (_sum_scaled_by_an_int, torch.float32),
        (_product_scaled_by_an_int, torch.float32),
        (_product_scaled_by_an_int, torch.bfloat16),
        (_quotient_scaled_by_an_int, torch.float32),
    ):
        statements = _statements(fn, dtype)
        assert any(re.search(rf"[ (,]{read}\b", line) for line in statements), (
            statements
        )
        assert not any(text in line for line in statements for text in unread)
    # The dtype is the one the sum is computed in: an in-place sum of a
    # float32 tensor and a float64 one is computed in float64, with the
    # int's double, and only its result is the destination's float32.
    statements = _statements(_sum_scaled_in_place_beside_a_double, torch.float32)
    assert not any(re.search(rf"[ (,]{read}\b", line) for line in statements), (
        statements
    )
    assert any(text in line for line in statements for text in unread), statements
    # An int that a double holds is handed on as the int it is (Triton's
    # printer writes any constant of a float dtype as a float).
    statements = _statements(_difference_scaled_by_a_small_int, torch.float32)
    _, scale, _ = _fused(statements).groups()
    small = {"cute": "-3", "triton": "tl.full([], -3.0, tl.float32)"}[_backend()]
    assert f"{scale} = {small}" in statements, statements
    # An alpha past 2**63: eager's subtraction wraps it to an int64 for
    # every dtype but fp32.  In fp32 it is read as any int is (2**63 +
    # 2**39 + 1 is 2**63 + 2**40); elsewhere it keeps Inductor's product and
    # difference, in the 16-bit dtype too.
    statements = _statements(_difference_scaled_past_two_to_the_63, torch.float32)
    _, scale, _ = _fused(statements).groups()
    past = re.escape(repr(2.0**63 + 2.0**40))
    assert any(
        re.fullmatch(rf"{scale} = .*-{past}\b.*", line) for line in statements
    ), statements
    fused = {"cute": r"cute\.math\.fma\(", "triton": r"tl\.fma\("}[_backend()]
    for dtype in (torch.float64, torch.bfloat16):
        statements = _statements(_difference_scaled_past_two_to_the_63, dtype)
        assert not any(re.search(fused, line) for line in statements), statements
        widened = rf"\w+ = {_conversion('load(?:_[0-9]+)?', 'float32')}"
        assert not any(re.fullmatch(widened, line) for line in statements), statements


def test_an_int_of_an_fp32_computation_is_the_number_eager_reads() -> None:
    # A power with a number base and the remainders of 16-bit operands are
    # computed in fp32, from a number rounded to the dtype.  Eager reads an
    # int once to fp32 and rounds that: 2**30 + 2**22 + 1 is 2**30 + 2**22 in
    # fp32 and 2**30 in bf16, and 2**30 + 2**23 + 2**22 - 1 is 2**30 + 2**23 +
    # 2**22 in fp32 and 2**30 + 2**24 in bf16.  The double of either int
    # rounds to 2**30 + 2**23.
    from_its_double = repr(2.0**30 + 2.0**23)
    for fn, read in (
        (_power_of_an_int, 2.0**30),
        (_remainder_of_an_int, 2.0**30),
        (_remainder_by_an_int, 2.0**30 + 2.0**24),
        (_truncated_remainder_by_an_int, 2.0**30 + 2.0**24),
    ):
        statements = _statements(fn, torch.bfloat16)
        number = re.escape(repr(read))
        assert any(re.search(rf"[ (,]{number}\b", line) for line in statements), (
            statements
        )
        assert not any(from_its_double in line for line in statements), statements


def test_a_zero_dim_weight_of_another_dtype_is_rounded_first() -> None:
    # torch.lerp(x, y, w) with bf16 x, y and a 0-dim fp32 w: eager rounds w
    # to bf16, the common dtype, before it computes in fp32.
    statements = _statements(_interpolated_by_a_zero_dim_weight, torch.bfloat16)
    converted = re.compile(rf"(\w+) = {_conversion('load_2', 'bfloat16')}")
    (narrow,) = (m.group(1) for line in statements if (m := converted.fullmatch(line)))
    assert any(
        re.fullmatch(rf"\w+ = {_conversion(narrow, 'float32')}", line)
        for line in statements
    ), statements
    for line in statements:
        if re.search(r"\bload_2\b", line):
            assert converted.fullmatch(line), line


def test_a_tensor_of_another_dtype_is_converted_to_the_dtype_first() -> None:
    # torch.addcmul(x, y, k, value=0.5) with fp16 x, y and an int32 k: eager
    # converts k to fp16, the common dtype, before it computes in fp32, and
    # so does the lowering's own promotion.
    statements = _statements(_scaled_product_of_an_integer, torch.float16)
    converted = re.compile(rf"(\w+) = {_conversion('load_2', 'float16')}")
    (narrow,) = (m.group(1) for line in statements if (m := converted.fullmatch(line)))
    assert any(
        re.fullmatch(rf"\w+ = {_conversion(narrow, 'float32')}", line)
        for line in statements
    ), statements
    assert not any(
        re.search(_conversion("load_2", "float32"), line) for line in statements
    ), statements


def test_the_product_of_a_scaled_product_is_an_fp32_product() -> None:
    # torch.addcmul(x, y, z, value=0.5) is fma(0.5, y * z, x): the product of
    # the widened operands, where the product of two fp16 values overflowed
    # at 300 * 300.
    statements = _statements(_scaled_product, torch.float16)
    names = {}
    for line in statements[:3]:
        match = re.fullmatch(
            rf"(\w+) = {_conversion('(load(?:_[0-9]+)?)', 'float32')}", line
        )
        assert match, line
        names[match.group(2)] = match.group(1)
    y, z = names["load_1"], names["load_2"]
    # Rounded before it is scaled: a ``mul.rn`` on either backend, and on
    # TileIR, whose compiler takes no ``libdevice.mul_rn``, a plain product,
    # which no contraction takes into the fma it is a multiplicand of.
    product = {
        "cute": rf"\w+ = _cute_inline_asm_elementwise\(\(cutlass\.Float32\({y}\), "
        rf"cutlass\.Float32\({z}\)\), asm='mul\.rn\.f32 \$0, \$1, \$2;'.*",
        "triton": rf"\w+ = tl\.inline_asm_elementwise\('mul\.rn\.f32 .*"
        rf"\[tl\.cast\({y}, tl\.float32\), tl\.cast\({z}, tl\.float32\)\].*",
    }[_backend()]
    if helion.Settings().backend == "tileir":
        product = rf"\w+ = {y} \* {z}"
    assert any(re.fullmatch(product, line) for line in statements), statements
    fused = {"cute": r"cute\.math\.fma\(cutlass\.Float32\(", "triton": r"tl\.fma\("}[
        _backend()
    ]
    assert sum(bool(re.search(fused, line)) for line in statements) == 1, statements


@pytest.mark.usefixtures("scaled_difference_triton_version")
def test_a_host_scalar_is_not_rounded_to_the_dtype() -> None:
    # torch.sub(x, y, alpha=scale) of bf16 tensors: eager scales by the fp32
    # scalar; the lowering converted it to bf16 first.  It is the fma of the
    # negated scalar, as for a Python number.
    statements = _statements(_host_scaled_difference, torch.bfloat16)
    assert not any(
        re.search(_conversion("scale", "bfloat16"), line) for line in statements
    )
    _, scale, _ = _fused(statements).groups()
    assert any(
        re.fullmatch(rf"{scale} = {_negation('scale')}", line) for line in statements
    ), statements


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_a_single_step_stays_in_the_dtype(dtype: torch.dtype) -> None:
    widened = _conversion(r"load(_\d+)?", "float32")
    for fn in (_product, _square, _fused_product, _cube):
        statements = _statements(fn, dtype)
        assert not any(re.search(widened, line) for line in statements), (
            fn.__name__,
            statements,
        )


@skipIfTileIR(
    "TileIR's float floor division is Inductor's (KNOWN_GAPS.md, "
    "float-floor-division-on-pallas-tileir-flydsl)"
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_a_floor_division_keeps_the_roundings_of_eagers_kernel(
    dtype: torch.dtype,
) -> None:
    """A floor division takes many rounding steps and is not compound: its
    lowering is eager's CUDA kernel step for step, which rounds to the dtype
    twice before its result, the floored quotient and the whole number above
    it.  Lowered again on fp32 operands it would round once, and differ."""
    assert not computes_in_fp32(_operation(_floor_quotient, dtype))
    statements = _statements(_floor_quotient, dtype)
    rounded = [line for line in statements if _type_name(NAMES[dtype]) in line]
    assert len(rounded) == 3, statements
    # The lowering is the backend's, whatever device the kernel is traced for.
    assert statements == _statements(_floor_quotient, dtype, cuda=False)


def test_a_kernel_traced_for_another_device_keeps_its_lowering() -> None:
    # The rule is that of eager's CUDA kernels.  Traced on the CPU, Inductor
    # lowers addcmul to products and a sum, which stay in the dtype, and
    # torch.lerp is not converted.
    assert not computes_in_fp32(_operation(_scaled_product, torch.float16, False))
    for fn in (_scaled_product, _interpolated):
        statements = _statements(fn, torch.float16, False)
        assert not any(_type_name("float32") in line for line in statements), (
            fn.__name__,
            statements,
        )
    # Its weight is read as eager reads it on every device, in fp32: a
    # Python number is not rounded to the 16-bit dtype (0.3 is 0.30078125
    # in bf16), and a scalar kernel argument is no 16-bit tensor.
    (scaled_sum,) = (
        node
        for node in _operations(_interpolated, torch.bfloat16, False)
        if node.target is torch.ops.aten.add.Tensor
    )
    assert scaled_sum.kwargs["alpha"] == 0.30000001192092896
    targets = [
        node.target
        for node in _operations(_interpolated_by_a_host_scalar, torch.bfloat16, False)
    ]
    assert torch.ops.aten.full.default not in targets, targets
    assert torch.ops.aten.where.self not in targets, targets


def test_copied_scale_keeps_rounding_under_abs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def apply(x, scale: float, m: int):
        out = torch.empty([4, x.size(0)], dtype=x.dtype, device=x.device)
        for tile in hl.tile(x.size(0)):
            e = hl.register_tunable("e", EnumFragment((1 - 2**-30, 0.7)))
            q = scale
            u = x[tile]
            out[0, tile] = torch.addcmul(u, u, u, value=abs((q + 1e18) - 1e18))
            out[1, tile] = torch.addcmul(u, u, u, value=math.floor((q + 1e18) - 1e18))
            out[2, tile] = torch.add(u, u, alpha=math.floor((q + 1e18) - 1e18))
            out[3, tile] = torch.addcmul(u, u, u, value=math.floor(e * m))
        return out

    x = torch.ones(16, dtype=torch.int8)
    launch = Mock()
    with cpu_target(), cuda_metadata_trace():
        bound = cpu_bind(apply, (x, 1.0, 2))
        config = bound.config_spec.default_config()
        code = bound.to_code(config)
        run = load_host_function(bound, config, launch)
    run(x, 1.0, 2)
    integers = [v for v in launch.call_args.args[2:] if type(v) is int]
    assert integers.count(0) == 3
    assert 1 in integers
    if helion.Settings().backend == "triton":
        got = interpret_triton_selection(
            code, (x, 1.0, 2), tmp_path / "copied.py", monkeypatch, libdevice=True
        )
        torch.testing.assert_close(got, torch.stack([x, x, x, x + 1]), rtol=0, atol=0)


def test_unreached_rounding_of_nan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def apply(x, scale: float):
        out = torch.empty_like(x)
        for t in hl.tile(x.size(0)):
            u = x[t]
            if u.sum() > 0:
                a = torch.addcmul(u, u, u, value=math.floor(scale))
                out[t] = torch.addcmul(a, u, u, value=round(scale))
            else:
                out[t] = u
        return out

    x = torch.ones(16, dtype=torch.int8)
    launch = Mock()
    with cpu_target(), cuda_metadata_trace():
        bound = cpu_bind(apply, (x, 1.0))
        config = bound.config_spec.default_config()
        code = bound.to_code(config)
        run = load_host_function(bound, config, launch)
    # Only the device knows which branch will execute.
    run(-x, math.nan)
    assert [v for v in launch.call_args.args if type(v) is bool] == [True, True]
    run(x, 1 - 2**-30)
    assert [v for v in launch.call_args.args if type(v) is bool] == [False, False]
    if helion.Settings().backend == "triton":
        for data, scale, expected in ((-x, math.nan, -x), (x, 1 - 2**-30, x + 1)):
            got = interpret_triton_selection(
                code, (data, scale), tmp_path / "floor.py", monkeypatch, libdevice=True
            )
            torch.testing.assert_close(got, expected, rtol=0, atol=0)


@skipIfTileIR("rounds in libdevice")
def test_device_scale_rounds_ties_to_even(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @helion.kernel(static_shapes=False)
    def apply(x):
        out = torch.empty_like(x)
        for t in hl.tile(x.size(0), block_size=16):
            u = x[t]
            # The tiles round 256.5 down and 257.5 up, then wrap into int8.
            out[t] = torch.addcmul(u, u, u, value=round((t.begin // 8 + 513) / 2))
        return out

    x = torch.ones(32, dtype=torch.int8)
    with cpu_target(), cuda_metadata_trace():
        bound = cpu_bind(apply, (x,))
        code = bound.to_code(bound.config_spec.default_config())
    if _backend() == "cute":
        assert "cute.math.roundeven(" in code
    else:
        got = interpret_triton_selection(
            code, (x,), tmp_path / "ties.py", monkeypatch, libdevice=True
        )
        torch.testing.assert_close(got, torch.cat([x[:16], x[16:] + 2]))


def test_integer_scale_checked_on_each_tile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @helion.kernel(static_shapes=True)
    def apply(x, y):
        out = torch.empty_like(x)
        for t in hl.tile(x.size(0), block_size=128):
            out[t] = torch.add(x[t], y[t], alpha=t.begin)
        return out

    for dtype in (torch.int32, torch.int8):
        x = torch.ones(256, dtype=dtype)
        with cpu_target(), cuda_metadata_trace():
            bound = cpu_bind(apply, (x, x))
            code = bound.to_code(bound.config_spec.default_config())
        if dtype is torch.int8:
            assert "> 127" in code
            assert ("trap;" if _backend() == "cute" else "device_error(") in code
        if helion.Settings().backend == "triton":
            from helion.runtime.triton import helpers

            if dtype is torch.int8 and compiles_for_nvidia((9, 0)):
                ir, _ = compile_ttgir(
                    code, (x, x), tmp_path / "alpha.py", capability=(9, 0)
                )
                assert "tt.assert" in ir
            # The interpreter cannot execute the fatal assertion itself.
            error = Mock()
            with monkeypatch.context() as mp:
                mp.setattr(helpers, "device_error", error)
                got = interpret_triton_selection(
                    code, (x, x), tmp_path / "coordinate.py", mp
                )
            if dtype is torch.int8:
                error.assert_called_once_with(
                    "value cannot be converted to type int8_t without overflow"
                )
            else:
                error.assert_not_called()
                torch.testing.assert_close(got, torch.cat([x[:128], x[128:] + 128]))


def test_floating_scale_checked_before_narrowing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def apply(x, scale: float):
        out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
        for t in hl.tile(x.size(0), block_size=16):
            u = x[t]
            out[0, t] = torch.addcmul(u, u, u, value=t.begin * 1e38)
            out[1, t] = torch.add(u, u, alpha=t.begin + scale)
        return out

    x = torch.ones(32)
    # Trace the CPU product so the interpreter can execute both tiles.
    # CUDA emits inline assembly to round the product.
    with cpu_target():
        bound = cpu_bind(apply, (x, 1.0))
        code = bound.to_code(bound.config_spec.default_config())
    assert _type_name("float64") in code
    assert ("trap;" if _backend() == "cute" else "device_error(") in code
    if helion.Settings().backend == "triton":
        from helion.runtime.triton import helpers

        if compiles_for_nvidia((9, 0)):
            ir, _ = compile_ttgir(
                code, (x, 1.0), tmp_path / "large.py", capability=(9, 0)
            )
            assert "tt.assert" in ir
        error = Mock()
        monkeypatch.setattr(helpers, "device_error", error)
        # The literal product overflows only on the second tile. A
        # finite runtime operand larger than fp32 must trip both tiles,
        # even though the normal scalar ABI would turn it into infinity.
        for scale, count in ((1.0, 1), (math.inf, 1), (math.nan, 1), (1e39, 3)):
            error.reset_mock()
            interpret_triton_selection(
                code, (x, scale), tmp_path / "finite.py", monkeypatch
            )
            assert error.call_count == count
            error.assert_called_with(
                "value cannot be converted to type float without overflow"
            )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_scale_arithmetic_uses_the_python_operand(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
) -> None:
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def apply(x, scale: float, k: int):
        out = torch.empty([4, x.size(0)], dtype=x.dtype, device=x.device)
        for t in hl.tile(x.size(0), block_size=16):
            u = x[t]
            out[0, t] = torch.add(
                u, u, alpha=(scale - 1.0) * (t.begin + 1) * 1073741824
            )
            out[1, t] = torch.addcmul(u, u, u, value=t.begin**2)
            out[2, t] = torch.addcdiv(u, u, u, value=(scale - 1.0) * 1073741824)
            out[3, t] = torch.addcmul(u, u, u, value=k / 3)
        return out

    x = torch.ones(32, dtype=dtype)
    k = 2**53 + 1
    args = (x, 1 + 2**-30, k)
    with cpu_target():
        bound = cpu_bind(apply, args)
        code = bound.to_code(bound.config_spec.default_config())
    assert "scalar_bits" in code
    if helion.Settings().backend == "triton":
        if compiles_for_nvidia((9, 0)):
            compile_ttgir(code, args, tmp_path / "scaled.py", capability=(9, 0))
        got = interpret_triton_selection(
            code, args, tmp_path / "scaled_math.py", monkeypatch
        )
        offsets = torch.arange(32, dtype=torch.int32) // 16 * 16
        expected = torch.stack([x + (offsets + 1), x + offsets**2, x + 1, x + k / 3])
        torch.testing.assert_close(got, expected, rtol=0, atol=0, msg=code)


def test_device_integer_scale_overflows_before_wrapping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def apply(x, scale: int):
        out = torch.empty_like(x)
        for t in hl.tile(x.size(0), block_size=16):
            u = x[t]
            out[t] = torch.addcmul(u, u, u, value=t.begin * scale)
        return out

    x = torch.ones(32, dtype=torch.int8)
    with cpu_target(), cuda_metadata_trace():
        bound = cpu_bind(apply, (x, 2))
        code = bound.to_code(bound.config_spec.default_config())
    assert ("trap;" if _backend() == "cute" else "device_error(") in code
    if helion.Settings().backend == "triton":
        from helion.runtime.triton import helpers

        if compiles_for_nvidia((9, 0)):
            ir, _ = compile_ttgir(
                code, (x, 2**60), tmp_path / "mul.py", capability=(9, 0)
            )
            assert "tt.assert" in ir
        error = Mock()
        monkeypatch.setattr(helpers, "device_error", error)
        # A scale of 512 fits the accumulator and wraps in the result.
        # The last product is 2**64, indistinguishable from 0 after wrapping.
        for scale in (0, -1, 32, 2**60):
            got = interpret_triton_selection(
                code, (x, scale), tmp_path / "product.py", monkeypatch
            )
            if scale == 2**60:
                error.assert_called_once_with(
                    "value cannot be converted to type int64_t without overflow"
                )
            else:
                error.assert_not_called()
                expected = torch.cat([x[:16], (x[16:].long() + 16 * scale).to(x.dtype)])
                torch.testing.assert_close(got, expected, rtol=0, atol=0)
        from triton.runtime.errors import InterpreterError

        with pytest.raises(InterpreterError, match="scale operand must fit int64"):
            interpret_triton_selection(
                code, (x, 2**63), tmp_path / "unsigned.py", monkeypatch
            )


def test_addcmul_refuses_a_scale_already_rounded_by_the_loop() -> None:
    @helion.kernel(static_shapes=True)
    def apply(x, scale: float):
        out = torch.empty_like(x)
        for t in hl.tile(x.size(0)):
            q = scale + t.begin
            for _ in hl.grid(2):
                u = x[t]
                out[t] = torch.addcmul(u, u, u, value=q)
                q = q * 2.0
        return out

    # The second iteration would see an infinity, hiding the finite
    # Python scale that overflows fp32.
    with (
        cpu_target(),
        cuda_metadata_trace(),
        pytest.raises(exc.BackendUnsupported, match="loop-carried"),
    ):
        cpu_bind(apply, (torch.ones(16), 2.0**127))


@pytest.mark.parametrize(
    ("case", "k", "reason"),
    [
        ("power", 2, "overflow int64"),
        ("shift", 2, "overflow int64"),
        ("quotient", -(2**63), "overflow int64"),
        ("product", 2**60, "overflow int64"),
        ("captured", 2**60, "unreplayable"),
        ("divide", 2**53 + 1, "dividing wide integers"),
        ("rounded_divide", 2**53 + 1, "dividing wide integers"),
    ],
)
def test_addcmul_refuses_unchecked_integer_steps(
    case: str, k: int, reason: str
) -> None:
    @helion.kernel(static_shapes=True)
    def apply(x, k: int, case: hl.constexpr):
        out = torch.empty_like(x)
        for t in hl.tile(x.size(0), block_size=16):
            u = x[t]
            if case == "power":
                s = t.begin**7
            elif case == "shift":
                s = (t.begin + 1) << 62
            elif case == "quotient":
                s = k // (t.begin - 1)
            elif case == "divide":
                # On tile zero float(k) / 3 loses 0.5.
                s = k / (t.begin + 3)
            elif case == "rounded_divide":
                s = round(k / (t.begin + 3), 0)
            else:
                # At offset 16, the quotient fits (15), but the product
                # would wrap to zero. An inner loop sees only the SymPy expression.
                s = (t.begin * k) // (2**60 + 1)
            if case == "captured":
                for _ in hl.grid(2):
                    out[t] = torch.addcmul(u, u, u, value=s)
            else:
                out[t] = torch.addcmul(u, u, u, value=s)
        return out

    dtype = torch.float64 if case in ("divide", "rounded_divide") else torch.int8
    with (
        cpu_target(),
        cuda_metadata_trace(),
        pytest.raises(exc.BackendUnsupported, match=reason),
    ):
        cpu_bind(apply, (torch.ones(528, dtype=dtype), k, case))


def test_unreached_scale_with_decimal_rounding() -> None:
    @helion.kernel(static_shapes=True)
    def apply(x, scale: float):
        out = torch.empty_like(x)
        for t in hl.tile(x.size(0)):
            u = x[t]
            if u.sum() > 0:
                out[t] = torch.addcmul(u, u, u, value=round(1.0 / scale, 0))
            else:
                out[t] = u
        return out

    x = torch.ones(16, dtype=torch.int8)
    launch = Mock()
    with cpu_target(), cuda_metadata_trace():
        bound = cpu_bind(apply, (x, 1.0))
        run = load_host_function(bound, bound.config_spec.default_config(), launch)
    run(-x, 0.0)
    assert any(arg is True for arg in launch.call_args.args)


def test_decimal_scale_passes_the_rounded_double(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @helion.kernel(static_shapes=True)
    def apply(x, scale: float):
        out = torch.empty_like(x)
        for t in hl.tile(x.size(0)):
            u = x[t]
            out[t] = torch.addcmul(u, u, u, value=round(scale, -1))
        return out

    x = torch.ones(16, dtype=torch.float64)
    launch = Mock()
    # The interpreter can execute the CPU product. CUDA uses inline assembly.
    with cpu_target():
        bound = cpu_bind(apply, (x, 17.0))
        config = bound.config_spec.default_config()
        code = bound.to_code(config)
        run = load_host_function(bound, config, launch)
    # Rounding the input to fp32 first would round up to 100_000_020.
    scale = 100_000_013.0
    rounded = round(scale, -1)
    run(x, scale)
    bits = torch.tensor(rounded, dtype=torch.float64).view(torch.int64).item()
    assert bits in [arg for arg in launch.call_args.args if type(arg) is int]
    if helion.Settings().backend == "triton":
        got = interpret_triton_selection(
            code, (x, scale), tmp_path / "decimal.py", monkeypatch
        )
        torch.testing.assert_close(got, x + rounded, rtol=0, atol=0)


def test_add_checks_a_bounded_integer_quotient(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @helion.kernel(static_shapes=True)
    def apply(x):
        out = torch.empty_like(x)
        for t in hl.tile(x.size(0), block_size=16):
            u = x[t]
            # The product provably fits int64. The second alpha is 128.
            out[t] = torch.add(u, u, alpha=(t.begin * 16) // 2)
        return out

    x = torch.ones(32, dtype=torch.int8)
    args = (x,)
    with cpu_target(), cuda_metadata_trace():
        bound = cpu_bind(apply, args)
        code = bound.to_code(bound.config_spec.default_config())
    assert "> 127" in code
    if _backend() == "triton":
        from helion.runtime.triton import helpers

        error = Mock()
        monkeypatch.setattr(helpers, "device_error", error)
        interpret_triton_selection(code, args, tmp_path / "quotient.py", monkeypatch)
        error.assert_called_once_with(
            "value cannot be converted to type int8_t without overflow"
        )


def test_add_keeps_a_previously_supported_integer_quotient(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @helion.kernel(static_shapes=True)
    def apply(x, k: int, m: int):
        out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
        for t in hl.tile(x.size(0), block_size=16):
            u = x[t]
            out[0, t] = torch.add(u, u, alpha=(t.begin * k) // (2**60 + 1))
            out[1, t] = torch.add(u, u, alpha=(t.begin * m) // 2**56 - 128)
        return out

    x = torch.ones(32, dtype=torch.int8)
    args = (x, 2**58, 2**59)
    with cpu_target(), cuda_metadata_trace():
        bound = cpu_bind(apply, args)
        code = bound.to_code(bound.config_spec.default_config())
    # The second product at offset 16 wraps to -2**63. Narrowing -256
    # recovers the valid alpha of zero, but checking -256 would trap.
    if _backend() == "cute":
        assert "trap;" not in code
    elif helion.Settings().backend == "triton":
        from helion.runtime.triton import helpers

        error = Mock()
        monkeypatch.setattr(helpers, "device_error", error)
        got = interpret_triton_selection(code, args, tmp_path / "alpha.py", monkeypatch)
        error.assert_not_called()
        expected = torch.tensor([[1, 4], [-127, 1]], dtype=x.dtype)
        torch.testing.assert_close(got, expected.repeat_interleave(16, dim=1))


@skipUnlessBackends(["triton"])
@skipIfTileIR("rounds in libdevice")
def test_add_replays_rounded_tunable_in_integer_alpha(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @helion.kernel(static_shapes=True)
    def apply(x, m: int):
        out = torch.empty_like(x)
        for t in hl.tile(x.size(0), block_size=16):
            e = hl.register_tunable("e", EnumFragment((1 - 2**-30, 0.7)))
            u = x[t]
            out[t] = torch.add(u, u, alpha=math.floor(e * m) + t.begin)
        return out

    x = torch.ones(32, dtype=torch.int8)
    args = (x, 2)
    with cpu_target(), cuda_metadata_trace():
        bound = cpu_bind(apply, args)
        code = bound.to_code(bound.config_spec.default_config())
    # The nested floor needs double precision even on the Inductor path.
    got = interpret_triton_selection(
        code, args, tmp_path / "rounded_alpha.py", monkeypatch, libdevice=True
    )
    torch.testing.assert_close(got, torch.cat([x[:16] + 1, x[16:] + 17]))


def test_unchecked_integer_alpha(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # KNOWN_GAPS.md, integer-alpha-intermediate-overflow. Keep the
    # quotient cases independent of support for rounding a loop carry.
    @helion.kernel(static_shapes=True)
    def apply(x, k: int, m: int):
        out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
        for t in hl.tile(x.size(0), block_size=16):
            u = x[t]
            out[0, t] = torch.add(u, u, alpha=(t.begin * k) // (2**60 + 1))
            out[1, t] = torch.add(u, u, alpha=(t.begin * m) // 2)
        return out

    x = torch.ones(32, dtype=torch.int8)
    args = (x, 2**60, 16)
    with cpu_target(), cuda_metadata_trace():
        bound = cpu_bind(apply, args)
        code = bound.to_code(bound.config_spec.default_config())
    assert ("trap;" if _backend() == "cute" else "device_error(") not in code
    if _backend() == "cute":
        assert code.count("cutlass.Int8(floordiv") == 2
    elif helion.Settings().backend == "triton":
        got = interpret_triton_selection(
            code, args, tmp_path / "unchecked_alpha.py", monkeypatch
        )
        # The first quotient should be 15 on tile two. Eager rejects
        # alpha 128 in row two.
        expected = torch.tensor([[1, 1], [1, -127]], dtype=x.dtype)
        torch.testing.assert_close(got, expected.repeat_interleave(16, dim=1))


def test_unchecked_integer_alpha_from_a_loop_carry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @helion.kernel(static_shapes=True)
    def apply(x, scale: float):
        out = torch.empty_like(x)
        for t in hl.tile(x.size(0), block_size=16):
            u = x[t]
            q = scale + t.begin
            for _ in hl.grid(2):
                out[t] = torch.add(u, u, alpha=math.floor(q))
                q = q * 2.0
        return out

    x = torch.ones(32, dtype=torch.int8)
    args = (x, 100.0)
    with cpu_target(), cuda_metadata_trace():
        bound = cpu_bind(apply, args)
        # The fallback uses the scalar printer. When torch keeps the
        # floor of an integer symbol, CuTe refuses this runtime rounding
        # to avoid introducing a floor of the fp32 argument.
        if _backend() == "cute" and isinstance(
            FloorToInt(sympy.Symbol("n", integer=True)), FloorToInt
        ):
            with pytest.raises(
                exc.BackendUnsupported, match=r"'cute'.*scalar expression FloorToInt\("
            ):
                bound.to_code(bound.config_spec.default_config())
            return
        code = bound.to_code(bound.config_spec.default_config())
    assert ("trap;" if _backend() == "cute" else "device_error(") not in code
    if _backend() == "cute":
        assert "cute.math.floor(" in code and "cutlass.Int8(floor)" in code
    elif helion.Settings().backend == "triton":
        got = interpret_triton_selection(
            code, args, tmp_path / "carried_alpha.py", monkeypatch, libdevice=True
        )
        # Eager rejects alphas 200 and 232 on the second iteration.
        expected = torch.tensor([-55, -23], dtype=x.dtype)
        torch.testing.assert_close(got, expected.repeat_interleave(16))
