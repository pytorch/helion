"""The casts that HelionOverrides and HelionCSEProxy emit for a kernel of the
mps device, HelionScheduling's as with the Metal backend, under Inductor's
emulate_precision_casts: no device is touched and no kernel compiled."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import sympy
import torch
from torch._inductor import config
from torch._inductor.codegen import common
from torch._inductor.codegen.common import CSEVariable
from torch._inductor.codegen.simd_kernel_features import SIMDKernelFeatures
from torch._inductor.graph import GraphLowering
from torch._inductor.virtualized import V
from torch.utils._sympy.value_ranges import ValueRanges

from helion._compat import requires_torch_version
from helion._testing import skipUnlessBackends

if TYPE_CHECKING:
    from collections.abc import Iterator

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]

if not requires_torch_version("2.16"):
    pytest.skip("helion.inductor needs torch 2.16", allow_module_level=True)

from helion.inductor.codegen.kernel import HelionCSEProxy  # noqa: E402
from helion.inductor.codegen.kernel import HelionKernel  # noqa: E402
from helion.inductor.codegen.overrides import HelionOverrides  # noqa: E402
from helion.inductor.codegen.scheduling import HelionScheduling  # noqa: E402


@contextlib.contextmanager
def mps_kernel() -> Iterator[tuple[HelionKernel, HelionCSEProxy]]:
    """A pointwise HelionKernel on the mps device, as in a compile, and its ops
    handler: from PyTorch 2.17 on, a 16-bit dtype's compute type is asked of
    the device's scheduling (upcast_compute_type())."""
    common.init_backend_registration()
    graph = GraphLowering(torch.fx.symbolic_trace(lambda x: x + 1))
    # The loop-body node of the casts, which feeds a store, not a dot.
    node = SimpleNamespace(target="to_dtype", users=[SimpleNamespace(target="store")])
    with patch.dict(common.device_codegens):
        stock = common.device_codegens["mps"]
        common.register_backend_for_device(
            "mps", HelionScheduling, stock.wrapper_codegen
        )
        with (
            V.set_graph_handler(graph),
            V.set_interpreter_handler(SimpleNamespace(current_node=node)),
            graph.set_current_device(torch.device("mps")),
        ):
            features = SIMDKernelFeatures([], sympy.Integer(64))
            kernel = HelionKernel({"x": 64}, features=features)
            with V.set_kernel_handler(kernel):
                yield kernel, HelionCSEProxy(kernel, HelionOverrides())


def variable(dtype: torch.dtype) -> CSEVariable:
    return CSEVariable("value", ValueRanges.unknown(), dtype=dtype)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_compute_cast_rounds_before_rewidening(dtype: torch.dtype) -> None:
    # There is no preceding explicit downcast: the input lives in FP32.
    value = variable(torch.float32)
    with mps_kernel():
        with config.patch(emulate_precision_casts=True):
            assert (
                HelionOverrides.to_dtype(value, dtype)
                == f"value.to({dtype}).to(torch.float32)"
            )
            assert (
                HelionOverrides.to_dtype(value, dtype, use_compute_types=False)
                == f"value.to({dtype})"
            )
            # Inductor's own rounding leaves a value of dtype, which only widens.
            assert (
                HelionOverrides.to_dtype(variable(dtype), dtype)
                == "value.to(torch.float32)"
            )
        with config.patch(emulate_precision_casts=False):
            assert HelionOverrides.to_dtype(value, dtype) is value


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_rounded_value_is_float32_to_a_bitcast(dtype: torch.dtype) -> None:
    # The rounded value is float32, which a bitcast casts back to dtype before
    # reinterpreting its 16 bits.
    with config.patch(emulate_precision_casts=True), mps_kernel() as (kernel, ops):
        rounded = ops.to_dtype(variable(torch.float32), dtype)
        assert rounded.dtype == torch.float32
        ops.to_dtype_bitcast(rounded, torch.int16, dtype)
    assert kernel.compute.getvalue().splitlines() == [
        f"tmp0 = value.to({dtype}).to(torch.float32)",
        f"tmp1 = tmp0.to({dtype}).view(torch.int16)",
    ]


def test_bitcast_of_a_bitcast_reinterprets_the_first_bits() -> None:
    # x.view(torch.bfloat16).view(torch.float16): the first view's value is
    # float32; the second reinterprets x's own 16 bits, with no cast back.
    with mps_kernel() as (kernel, ops):
        bf16 = ops.to_dtype_bitcast(variable(torch.int16), torch.bfloat16, torch.int16)
        assert bf16.dtype == torch.float32
        fp16 = ops.to_dtype_bitcast(bf16, torch.float16, torch.bfloat16)
        assert fp16.dtype == torch.float32
    assert kernel.compute.getvalue().splitlines() == [
        "tmp0 = value.view(torch.bfloat16).to(torch.float32)",
        "tmp1 = value.view(torch.float16).to(torch.float32)",
    ]


def test_bitcast_after_a_no_op_cast_reinterprets_its_input() -> None:
    # x.view(torch.float16).float().view(torch.int32): the cast returns the
    # first view's float32 value, which the last view reinterprets.
    with mps_kernel() as (kernel, ops):
        fp16 = ops.to_dtype_bitcast(variable(torch.int16), torch.float16, torch.int16)
        ops.to_dtype_bitcast(
            ops.to_dtype(fp16, torch.float32), torch.int32, torch.float32
        )
    assert kernel.compute.getvalue().splitlines()[-1] == "tmp1 = tmp0.view(torch.int32)"


@pytest.mark.parametrize(
    ("emulate", "source", "exact"),
    [(True, torch.int8, True), (True, torch.int16, False), (False, torch.int16, True)],
)
def test_cast_back_skips_only_exact_casts(
    emulate: bool, source: torch.dtype, exact: bool
) -> None:
    # A cast to bf16 and back is the value where bf16 holds each of its values,
    # int8's but not int16's, or where the cast computes in float32, without
    # emulate_precision_casts.
    value = variable(source)
    with config.patch(emulate_precision_casts=emulate), mps_kernel() as (_, ops):
        back = ops.to_dtype(ops.to_dtype(value, torch.bfloat16), source)
    assert (back is value) is exact
