"""Where a tensor argument lies in its storage, read by a kernel.

The first two tests hold what happens today for the reads that
``KNOWN_GAPS.md`` lists under tensor-storage-property-taken-at-trace-time; the
fix of that gap has to turn them around.

With static shapes a kernel is traced with a tensor that starts its storage,
whatever view it is called with, so ``x.storage_offset()`` is 0 in the trace
and a constant of the generated code: for a view at offset 2 the code adds 0
where the kernel's own Python adds 2.  The generated code runs on the CPU,
in Triton's interpreter.

With dynamic shapes ``x.is_contiguous()`` is the answer of the tensor a trace
was made with, and under ``torch.compile(dynamic=True)`` Inductor's lowering
traces with strides of 1: for a dense matrix the read answers True at the
capture and False at the lowering, and the fusion path refuses the pair.

With dynamic shapes the storage offset is a symbol, 0 too: a trace with a
tensor that starts its storage serves a view at offset 2 with code that adds 2.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from torch._inductor.exc import InductorError

import helion
from helion._compat import supports_torch_compile_fusion
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cpu_generated_code import default_code_once
from helion._testing.cpu_generated_code import eager_reference
from helion._testing.cpu_generated_code import run_on_cpu
from helion._testing.triton_codegen import cpu_codegen as cpu_codegen
from helion._utils import triton_is_available
import helion.language as hl

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [
    pytest.mark.cpu_only,
    skipIfRefEagerMark("needs generated code, which ref mode does not make"),
]


def offset_read_ahead_of_the_loop(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(y)
    offset = x.storage_offset()
    for tile in hl.tile(y.size(0)):
        out[tile] = y[tile] + offset
    return out


def contiguity_read_ahead_of_the_loop(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(y)
    contiguous = x.is_contiguous()
    for tile in hl.tile(y.size(0)):
        out[tile] = y[tile] + contiguous
    return out


@pytest.mark.skipif(not triton_is_available(), reason="Triton is required")
@skipUnlessBackends(["triton"])
def test_static_shapes_compute_with_a_storage_offset_of_zero(
    cpu_codegen: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    x = torch.arange(24.0)[2:18].reshape(4, 4)
    y = torch.arange(16.0) / 4
    assert x.storage_offset() == 2
    code = default_code_once("triton", offset_read_ahead_of_the_loop, (x, y))
    actual = run_on_cpu("triton", code, (x, y), tmp_path, monkeypatch)
    torch.testing.assert_close(
        eager_reference(offset_read_ahead_of_the_loop, (x, y)), y + 2
    )
    # The gap: the code adds the offset of the tensor it was traced with.
    torch.testing.assert_close(actual, y + 0)


@pytest.mark.skipif(not triton_is_available(), reason="Triton is required")
@skipUnlessBackends(["triton"])
def test_dynamic_shapes_compute_with_the_calls_storage_offset(
    cpu_codegen: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The binding keys no storage offset: the one a trace at offset 0 makes
    # serves the view at offset 2. PyTorch's nightlies since 2.17.0.dev20261212
    # make a zero offset static; the ShapeEnv keeps it a symbol.
    x = torch.arange(24.0)
    y = torch.arange(16.0) / 4
    kernel = helion.kernel(
        offset_read_ahead_of_the_loop, static_shapes=False, autotune_effort="none"
    )
    bound = kernel._bind_isolated((x[:16].reshape(4, 4), y))
    code = bound.to_code(bound.config_spec.default_config())
    view = x[2:18].reshape(4, 4)
    actual = run_on_cpu("triton", code, (view, y), tmp_path, monkeypatch)
    torch.testing.assert_close(actual, y + 2)


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not supports_torch_compile_fusion(),
    reason="the refusal is the fusion path's: this build traces the call inline",
)
def test_a_dynamic_capture_refuses_a_dense_matrixs_contiguity() -> None:
    # The compile raises ahead of any launch, so CPU tensors do.
    kernel = helion.kernel(contiguity_read_ahead_of_the_loop, static_shapes=False)
    y = torch.arange(8, dtype=torch.float32)
    torch._dynamo.reset()
    compiled = torch.compile(lambda x, y: kernel(x, y), fullgraph=True, dynamic=True)
    try:
        with pytest.raises(
            InductorError, match="trace or compile environment differed"
        ):
            compiled(torch.zeros(4, 6), y)
    finally:
        torch._dynamo.reset()
