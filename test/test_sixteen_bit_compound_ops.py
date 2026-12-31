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
from typing import Any

from packaging.version import Version
import pytest
import torch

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
import helion.language as hl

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
    _host_scaled_difference,
    _host_scaled_number,
    _interpolated_by_a_host_scalar,
)
NAMES = {torch.float16: "float16", torch.bfloat16: "bfloat16"}
NAME = r"\w+"
CUTE_TYPES = {"float16": "Float16", "bfloat16": "BFloat16", "float32": "Float32"}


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
