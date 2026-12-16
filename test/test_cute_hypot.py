"""``torch.hypot`` is lowered on CuTe, to the CUDA math library's routine.

CuTe DSL has no ``hypot``, and the backend had no lowering for
``ops.hypot``.  The generated code calls ``_cute_hypot``
(``helion/_compiler/cute/hypot.py``), which is eager's ``hypotf`` or
``hypot`` step by step, in the dtype the node computes in; a 16-bit result
is the fp32 result rounded, as on the Triton backend.  These tests read the
generated statements; the device results are checked against eager in
``test_cute_backend.py``.
"""

from __future__ import annotations

import re

import pytest
import torch

import helion
from helion._compiler.cute.scalar_recipe import PURE_HELPERS
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

pytestmark = pytest.mark.cpu_only


@helion.kernel(backend="cute", static_shapes=True)
def _hypot(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.hypot(x[tile], y[tile])
    return out


def _code(dtype: torch.dtype) -> str:
    with cpu_render_target(fake_device_sm_count=148):
        bound = cpu_bind(_hypot, (torch.zeros(64, dtype=dtype),) * 2)
        return bound.to_code(helion.Config(block_sizes=[32]))


def _body(code: str) -> str:
    return code.split("def _helion_")[1].split("\ndef ")[0]


CALL = r"(\w+) = _cute_hypot\((cutlass\.\w+)\((\w+)\), \2\((\w+)\)\)"


@pytest.mark.parametrize(
    "dtype,cute_type",
    [(torch.float32, "cutlass.Float32"), (torch.float64, "cutlass.Float64")],
)
def test_hypot_calls_the_helper_in_the_result_dtype(
    dtype: torch.dtype, cute_type: str
) -> None:
    code = _code(dtype)
    assert "from helion._compiler.cute.hypot import hypot as _cute_hypot" in code, code
    (call,) = re.finditer(CALL, _body(code))
    assert call.group(2, 3, 4) == (cute_type, "load", "load_1"), call.group(0)


@pytest.mark.parametrize(
    "dtype,cute_type",
    [(torch.float16, "cutlass.Float16"), (torch.bfloat16, "cutlass.BFloat16")],
)
def test_a_sixteen_bit_hypot_is_the_fp32_one_rounded(
    dtype: torch.dtype, cute_type: str
) -> None:
    body = _body(_code(dtype))
    (call,) = re.finditer(CALL, body)
    result, compute_type, first, second = call.groups()
    assert compute_type == "cutlass.Float32", call.group(0)
    # The operands are the loads widened to fp32, and the result is rounded
    # to the dtype.
    for name, load in ((first, "load"), (second, "load_1")):
        assert re.search(rf"\b{name} = cutlass\.Float32\({load}\)", body), body
    assert re.search(rf"= {re.escape(cute_type)}\({result}\)", body), body


def test_the_helper_is_a_registered_pure_helper() -> None:
    # The passes that prove a region free of effects accept a registered
    # pure helper, each of them checked for every helper in
    # test_cute_scalar_recipe.py; an unknown call makes them decline.
    assert "_cute_hypot" in PURE_HELPERS
