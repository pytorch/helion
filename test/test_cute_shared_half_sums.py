"""A CuTe kernel that takes one of two values somewhere has no 16-bit operations: it adds
and compares in fp32, and rounds by an instruction of its own.

ptxas joins two 16-bit operations in one instruction, and reads their operands in
registers that a select has written over (``_standalone_widen_halves``).
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING
from typing import Any

import pytest
import torch

pytest.importorskip("cutlass")

from cutlass._mlir import ir as _ir

import helion
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_offline import compile_offline
import helion.language as hl
from helion.runtime.cute.standalone_launcher import _standalone_finalize_trace

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


@helion.kernel(backend="cute", static_shapes=True)
def _beside_a_maximum(
    a: torch.Tensor, b: torch.Tensor, total: torch.Tensor, larger: torch.Tensor
) -> None:
    for i in hl.tile(a.size(0)):
        x = a[i].to(torch.float32)
        y = b[i].to(torch.float32)
        total[i] = (x + y).to(total.dtype)
        larger[i] = torch.maximum(y + y, x).to(larger.dtype)


@helion.kernel(backend="cute", static_shapes=True)
def _beside_a_where(
    a: torch.Tensor, b: torch.Tensor, total: torch.Tensor, larger: torch.Tensor
) -> None:
    for i in hl.tile(a.size(0)):
        x = a[i]
        y = b[i]
        total[i] = x - y
        larger[i] = torch.where(x > y, x, y)


@helion.kernel(backend="cute", static_shapes=True)
def _without_a_select(
    a: torch.Tensor, b: torch.Tensor, total: torch.Tensor, product: torch.Tensor
) -> None:
    for i in hl.tile(a.size(0)):
        x = a[i]
        y = b[i]
        total[i] = x + y
        product[i] = x * y


@helion.kernel(backend="cute", static_shapes=True)
def _beside_a_masked_value(
    a: torch.Tensor, b: torch.Tensor, total: torch.Tensor, larger: torch.Tensor
) -> None:
    for i in hl.tile(a.size(0)):
        x = a[i]
        y = b[i]
        total[i] = x + y
        larger[i] = torch.where(x > y, x, 0.0)


def _half_operations(kernel: Any, dtype: torch.dtype, n: int, path: Path) -> list[str]:
    """The instructions in the PTX of the kernel that take 16-bit floats and no others,
    and those that round an fp32 value to one."""
    args = tuple(torch.zeros(n, dtype=dtype) for _ in range(4))
    bound = cpu_bind(kernel, args)
    config = {"block_sizes": [128], "num_threads": [128], "cute_vector_widths": [1]}
    values = {**bound.config_spec.default_config().config, **config}
    code = bound.to_code(bound.config_spec.normalized_config(helion.Config(**values)))
    ptx = compile_offline(bound, args, code, path).ptx
    found = r"^\s*((?:\w+(?:\.rn)?|setp\.\w+|(?:max|min)\.NaN)\.b?f16\S*)"
    return re.findall(found, ptx, re.MULTILINE)


@pytest.mark.parametrize(
    ("dtype", "name"), [(torch.bfloat16, "bf16"), (torch.float16, "f16")]
)
@pytest.mark.parametrize(
    # (The maximum is taken in fp32 and rounded as well.)
    ("kernel", "rounded"),
    [(_beside_a_maximum, 2), (_beside_a_where, 1)],
)
def test_a_kernel_with_a_select_has_no_16_bit_operations(
    kernel: Any, rounded: int, dtype: torch.dtype, name: str, tmp_path: Path
) -> None:
    # Otherwise the first is add.bf16, and the comparison setp.gt.bf16. ptxas can lose an
    # operand of two of them that it joins.
    found = _half_operations(kernel, dtype, 256, tmp_path)
    assert found == [f"cvt.rn.{name}.f32"] * rounded


@pytest.mark.parametrize(
    ("kernel", "operations"),
    [
        (_without_a_select, ["add.bf16", "mul.bf16"]),
        # (a number on one side of torch.where)
        (_beside_a_masked_value, ["add.bf16", "setp.gt.bf16"]),
    ],
)
def test_kernels_without_a_select_keep_their_16_bit_operations(
    kernel: Any, operations: list[str], tmp_path: Path
) -> None:
    # 200 elements in tiles of 128: a masked load, a[i] if i < 200 else 0, is no select.
    found = _half_operations(kernel, torch.bfloat16, 200, tmp_path)
    assert sorted(set(found)) == operations


_TENSOR = '!cute.memref<f32, rmem, align<32>, "(4):(1)">'


@pytest.mark.parametrize(
    ("choice", "dtype", "widens"),
    [
        ("arith.maximumf %a, %b : f32", "f32", True),
        ("arith.select %c, %a, %b : f32", "f32", True),
        (
            "scf.if %c -> (f32) { scf.yield %a : f32 } else { scf.yield %b : f32 }",
            "f32",
            True,
        ),
        # torch.relu(a), a masked load, and choices that are no floats
        ("arith.maximumf %a, %zero : f32", "f32", False),
        ("arith.select %c, %a, %zero : f32", "f32", False),
        (
            "scf.if %c -> (f32) { scf.yield %a : f32 } else { scf.yield %zero : f32 }",
            "f32",
            False,
        ),
        ("arith.select %c, %i, %i : i32", "i32", False),
        (
            f"scf.if %c -> ({_TENSOR}) {{ scf.yield %t : {_TENSOR} }} else {{ scf.yield %t : {_TENSOR} }}",
            _TENSOR,
            False,
        ),
    ],
)
def test_a_choice_of_two_computed_floats_widens_the_sums(
    choice: str, dtype: str, widens: bool
) -> None:
    with _ir.Context(), _ir.Location.unknown():
        module = _ir.Module.parse(f"""
            func.func @kernel(%c: i1, %i: i32, %a: f32, %b: f32, %x: bf16, %y: bf16,
                              %t: {_TENSOR}) -> (bf16, f8E4M3FN, i16, {dtype}) {{
              %zero = arith.constant 0.0 : f32
              %sum = arith.addf %x, %y : bf16
              %small = arith.truncf %x : bf16 to f8E4M3FN
              %bits = arith.bitcast %x : bf16 to i16
              %choice = {choice}
              return %sum, %small, %bits, %choice : bf16, f8E4M3FN, i16, {dtype}
            }}""")
        _standalone_finalize_trace(None, module, "kernel")
        assert module.operation.verify()
        ops = list(next(iter(module.body)).regions[0].blocks[0])
        # (the old operations stay, and no one reads them)
        total, small, bits = (ops[-1].operands[i].owner for i in range(3))
        assert total.name == ("arith.truncf" if widens else "arith.addf")
        half = _ir.BF16Type.get()
        assert small.operands[0].type == (_ir.F32Type.get() if widens else half)
        assert bits.operands[0].type == half
