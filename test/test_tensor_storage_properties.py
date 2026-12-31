"""Where a tensor argument lies in its storage, read by a kernel.

Two tests hold what happens today for the reads that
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
from unittest.mock import patch

import pytest
import torch
from torch._inductor.exc import InductorError

import helion
from helion._compat import supports_torch_compile_fusion
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.host_function import HostFunction
from helion._compiler.variable_origin import ArgumentOrigin
from helion._testing import _get_backend
from helion._testing import cpu_render_target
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


@skipUnlessBackends(["triton", "cute"])
def test_dynamic_storage_offset_comparison_records_a_guard() -> None:
    storage = torch.arange(16.0, requires_grad=True)
    first, view = storage.chunk(2)
    with torch.inference_mode():
        inference = torch.empty(4)
    with (
        cpu_render_target(),
        CompileEnvironment(storage.device, helion.Settings(static_shapes=False)) as env,
    ):
        base = env.to_fake(first, ArgumentOrigin("base"))
        shifted = env.to_fake(view, ArgumentOrigin("shifted"))
        assert isinstance(base, torch.Tensor) and isinstance(shifted, torch.Tensor)
        assert base.untyped_storage() == shifted.untyped_storage()
        assert env.to_fake(first, ArgumentOrigin("alias")) is base
        # Bumping the version in a multi-view operation invalidates its
        # backward, and an inference tensor has no version counter.
        assert base.grad_fn is not None and shifted.grad_fn is not None
        inferred = env.to_fake(inference, ArgumentOrigin("inferred"))
        assert isinstance(inferred, torch.Tensor) and inferred.is_inference()
        assert isinstance(inferred.storage_offset(), torch.SymInt)
        for tensor, at_zero in ((base, True), (shifted, False)):
            offset = tensor.storage_offset()
            assert isinstance(offset, torch.SymInt)
            symbol = offset.node.expr
            assert not symbol.is_positive
            assert env.shape_env.var_to_range[symbol].lower == 0
            before = len(env.shape_env.guards)
            assert bool(offset == 0) is at_zero
            assert any(
                symbol in guard.expr.free_symbols
                for guard in env.shape_env.guards[before:]
            )


@skipUnlessBackends(["triton", "cute"])
@pytest.mark.parametrize("scalar", [False, True])
def test_dynamic_offset_comparison_keys_nonzero_first(
    scalar: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @helion.kernel(static_shapes=False, autotune_effort="none")
    def add_flag(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        at_start = bool(x.storage_offset() == 0)
        out = torch.empty_like(y)
        for tile in hl.tile(y.size(0)):
            out[tile] = y[tile] + at_start
        return out

    x, y = torch.empty(24), torch.arange(8.0)
    with (
        cpu_render_target(),
        # The profiler suppresses the trace's guards. The comparison
        # still needs a key for both orders of the calls.
        patch.object(
            HostFunction,
            "_suppress_guards_if_profiler_enabled",
            lambda env: env.shape_env.suppress_guards(),
        ),
    ):
        # Keep the CuTe vector-alignment class fixed.
        first, second, third = (
            (x[0], x[8], x[16]) if scalar else (x[:8], x[8:16], x[16:])
        )
        shifted = add_flag.bind((second, y))
        base = add_flag.bind((first, y))
        assert base is not shifted
        assert add_flag.bind((third, y)) is shifted
        assert add_flag.bind((first, y)) is base
        for value, bound, delta in ((first, base, 1), (second, shifted, 0)):
            code = bound.to_code(bound.config_spec.default_config())
            actual = run_on_cpu(_get_backend(), code, (value, y), tmp_path, monkeypatch)
            torch.testing.assert_close(actual, y + delta)


def _offset_of(x: torch.Tensor) -> int:
    return x.storage_offset()


@skipUnlessBackends(["triton", "cute"])
@pytest.mark.parametrize("scalar", [False, True])
def test_dynamic_storage_offset_in_device_loop(
    scalar: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @helion.kernel(static_shapes=False, autotune_effort="none")
    def offsets(x, out):
        for i in hl.grid(out.size(0)):
            w = x
            out[i] = (
                x.storage_offset()
                + torch.Tensor.storage_offset(w)
                + _offset_of(w)
                + torch.ops.aten.sym_storage_offset.default(w)
                + torch.ops.aten.storage_offset.default(x)
            )
        return out

    storage, out = torch.arange(16), torch.empty(3, dtype=torch.int32)
    with cpu_render_target():
        bound = offsets.bind((storage[4] if scalar else storage[4:12], out))
        code = bound.to_code(bound.config_spec.default_config())
        for start in (4, 0, 8):
            x = storage[start] if scalar else storage[start : start + 8]
            assert offsets.bind((x, out)) is bound
            actual = run_on_cpu(_get_backend(), code, (x, out), tmp_path, monkeypatch)
            torch.testing.assert_close(actual, torch.full_like(out, 5 * start))


def _read_metadata(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for i in hl.grid(out.size(0)):
        out[i] = (
            max(x.size(0), 1)
            + 3 ** min(x.size(0), 1)
            + (x.size(0) - 1) % 3
            + min(65536 * x.size(0), 1)
            + max(x.stride(0), 1)
            + 3 ** min(x.stride(0), 1)
            + min(x.stride(0) * 65536, 1)
        )
    return out


@skipUnlessBackends(["triton", "cute"])
def test_dynamic_sizes_and_strides_can_be_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kernel = helion.kernel(_read_metadata, static_shapes=False, autotune_effort="none")
    backend = _get_backend()
    out = torch.empty(3, dtype=torch.int32)
    codes = {}
    with cpu_render_target():
        for size, stride in (
            (4, 1),
            (0, 1),
            (4, 0),
            (65536, 2),
            (0, 0),
            (4, 65536),
            (1, 1),
        ):
            x = torch.empty_strided((size,), (stride,))
            bound = kernel.bind((x, out))
            if bound not in codes:
                codes[bound] = bound.to_code(bound.config_spec.default_config())
            actual = run_on_cpu(backend, codes[bound], (x, out), tmp_path, monkeypatch)
            expected = eager_reference(_read_metadata, (x, torch.empty_like(out)))
            torch.testing.assert_close(actual, expected)
        if backend == "triton":
            # Only the zero predicates matter for this kernel.
            assert len(codes) == 4


@skipUnlessBackends(["triton", "cute"])
def test_dynamic_comparisons_include_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @helion.kernel(static_shapes=False, autotune_effort="none")
    def flags(x, out):
        for i in hl.grid(out.size(0)):
            out[i, 0] = (x.size(0),) == (0,)
            out[i, 1] = x.stride(0) > 0
        return out

    with cpu_render_target():
        out = torch.empty((2, 2), dtype=torch.int32)
        for size, stride in ((8, 1), (0, 1), (8, 0)):
            x = torch.empty_strided((size,), (stride,))
            bound = flags.bind((x, out))
            code = bound.to_code(bound.config_spec.default_config())
            actual = run_on_cpu(_get_backend(), code, (x, out), tmp_path, monkeypatch)
            expected = eager_reference(flags.fn, (x, torch.empty_like(out)))
            torch.testing.assert_close(actual, expected)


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
    # make a zero offset static. Helion installs a symbol in _to_fake_tensor.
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


@skipUnlessBackends(["triton"])
def test_variance_over_a_dynamic_size_of_zero(tmp_path, monkeypatch):
    @helion.kernel(static_shapes=False, autotune_effort="none")
    def var(x):
        out = torch.empty([x.size(0)], device=x.device, dtype=x.dtype)
        for t in hl.tile(x.size(0)):
            out[t] = torch.var(x[t, :], dim=1)
        return out

    with cpu_render_target():
        x = torch.arange(32.0).reshape(4, 8)
        bound = var.bind((x,))
        empty = torch.empty(4, 0)
        assert var.bind((empty,)) is bound
        code = bound.to_code(bound.config_spec.default_config())
        for arg in (x, empty):
            got = run_on_cpu("triton", code, (arg,), tmp_path, monkeypatch)
            expected = (
                torch.var(x, dim=1) if arg.numel() else torch.full((4,), torch.nan)
            )
            torch.testing.assert_close(got, expected, equal_nan=True)
