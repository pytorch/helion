"""The casts that HelionOverrides and HelionCSEProxy emit for a kernel of the
mps device, HelionScheduling's as with the Metal backend, with and without
Inductor's emulate_precision_casts: no device is touched and no kernel
compiled."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import sympy
import torch
from torch._inductor import config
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

from helion.inductor import config as helion_config  # noqa: E402
from helion.inductor.codegen.kernel import HelionCSEProxy  # noqa: E402
from helion.inductor.codegen.kernel import HelionKernel  # noqa: E402
from helion.inductor.codegen.overrides import HelionOverrides  # noqa: E402
from helion.inductor.codegen.overrides import rounds_narrow_casts  # noqa: E402


@contextlib.contextmanager
def mps_kernel() -> Iterator[tuple[HelionKernel, HelionCSEProxy]]:
    """A pointwise HelionKernel on the mps device, as in a compile with
    cuda_backend "helion" and helion.backend "metal", and its ops handler: from
    PyTorch 2.17 on, a 16-bit dtype's compute type is asked of the device's
    scheduling (upcast_compute_type())."""
    graph = GraphLowering(torch.fx.symbolic_trace(lambda x: x + 1))
    # The loop-body node of the casts, which feeds a store, not a dot.
    node = SimpleNamespace(target="to_dtype", users=[SimpleNamespace(target="store")])
    with (
        config.patch(cuda_backend="helion"),
        helion_config.patch(backend="metal"),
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
    # There is no preceding explicit downcast: the input lives in FP32. Metal
    # rounds the cast under emulate_precision_casts or not, as stock MPS does;
    # other backends round it only with precision emulation enabled.
    value = variable(torch.float32)
    with mps_kernel():
        for emulate in (True, False):
            with config.patch(emulate_precision_casts=emulate):
                assert (
                    HelionOverrides.to_dtype(value, dtype)
                    == f"value.to({dtype}).to(torch.float32)"
                )
        assert (
            HelionOverrides.to_dtype(value, dtype, use_compute_types=False)
            == f"value.to({dtype})"
        )
        with helion_config.patch(backend="triton"):
            for emulate in (True, False):
                with config.patch(emulate_precision_casts=emulate):
                    assert rounds_narrow_casts() == emulate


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


def test_bitcast_value_is_float32_to_the_next_bitcast() -> None:
    # x.view(torch.bfloat16).view(torch.float16): the first view's value is
    # float32, which the second casts back to bf16 before reinterpreting it.
    with mps_kernel() as (kernel, ops):
        bf16 = ops.to_dtype_bitcast(variable(torch.int16), torch.bfloat16, torch.int16)
        assert bf16.dtype == torch.float32
        fp16 = ops.to_dtype_bitcast(bf16, torch.float16, torch.bfloat16)
        assert fp16.dtype == torch.float32
    assert kernel.compute.getvalue().splitlines() == [
        "tmp0 = value.view(torch.bfloat16).to(torch.float32)",
        "tmp1 = tmp0.to(torch.bfloat16).view(torch.float16).to(torch.float32)",
    ]


@pytest.mark.parametrize(
    ("emulate", "source", "exact"),
    [(True, torch.int8, True), (True, torch.int16, False), (False, torch.int16, False)],
)
def test_cast_back_skips_only_exact_casts(
    emulate: bool, source: torch.dtype, exact: bool
) -> None:
    # A cast to bf16 and back is the value where bf16 holds each of its values,
    # int8's but not int16's, under emulate_precision_casts or not: Metal rounds
    # the cast to bf16 either way.
    value = variable(source)
    with config.patch(emulate_precision_casts=emulate), mps_kernel() as (_, ops):
        back = ops.to_dtype(ops.to_dtype(value, torch.bfloat16), source)
    assert (back is value) is exact


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_cast_back_respects_the_consumers_compute_type(dtype: torch.dtype) -> None:
    # A dot takes value directly. A pointwise op still reads the widened
    # float32 value, even if both request the same 16-bit result dtype.
    value = variable(dtype)
    with mps_kernel() as (_, ops):
        V.interpreter.current_node.users = [
            SimpleNamespace(target="dot"),
            SimpleNamespace(target="add"),
        ]
        wide = ops.to_dtype(value, torch.float32)
        assert ops.to_dtype(wide, dtype, use_compute_types=False) is value
        assert ops.to_dtype(wide, dtype).dtype == torch.float32
