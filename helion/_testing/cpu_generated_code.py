"""Kernels bound and rendered on the CPU, for tests that read or execute
generated code without a GPU."""

from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING

import torch

import helion
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_scalar_threads import run_scalar_threads
from helion._testing.triton_codegen import interpret_triton_selection
from helion.runtime.ref_mode import RefMode

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    import pytest

    from helion.runtime.kernel import BoundKernel


def bind_on_cpu(
    backend: str, fn: Callable[..., object], args: tuple[object, ...]
) -> BoundKernel:
    """``fn`` bound on the CPU for ``backend``, with static shapes and no
    autotuning: ``"cute"`` against the modelled device, ``"triton"`` under
    the ``cpu_codegen`` fixture."""
    kernel = helion.kernel(
        fn, backend=backend, static_shapes=True, autotune_effort="none"
    )
    if backend == "cute":
        with cpu_render_target():
            return cpu_bind(kernel, args)
    return kernel._bind_isolated(args)


def default_code(backend: str, bound: BoundKernel) -> str:
    """The code that ``backend`` generates for ``bound`` at its default
    config."""
    with cpu_render_target() if backend == "cute" else nullcontext():
        return bound.to_code(bound.config_spec.default_config())


_DEFAULT_CODE: dict[tuple[str, Callable[..., object]], str] = {}


def default_code_once(
    backend: str, fn: Callable[..., object], args: tuple[object, ...]
) -> str:
    """``default_code`` of ``fn`` bound with ``args``, built on the first
    call and kept, so that a test which runs one kernel on several values
    compiles it once.  Kept per backend and function: every call for a
    function passes arguments of the same shapes and dtypes."""
    key = backend, fn
    if key not in _DEFAULT_CODE:
        _DEFAULT_CODE[key] = default_code(backend, bind_on_cpu(backend, fn, args))
    return _DEFAULT_CODE[key]


def run_on_cpu(
    backend: str,
    code: str,
    args: tuple[object, ...],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> object:
    """What the generated ``code`` computes for ``args`` without a GPU:
    Triton's in Triton's interpreter, CuTe's thread by thread through
    stand-ins for the DSL's scalars (``run_scalar_threads`` says what they do
    not run)."""
    if backend == "cute":
        return run_scalar_threads(code, args)
    return interpret_triton_selection(code, args, tmp_path / "kernel.py", monkeypatch)


def small_rows() -> torch.Tensor:
    """A 4 x 3 fp32 input for kernels that ``run_on_cpu`` executes.  Three
    columns: with an even row stride CuTe's default config loads two columns
    as one vector, which the stand-ins do not run."""
    return torch.arange(1.0, 13.0).reshape(4, 3) / 8


def eager_reference(
    fn: Callable[..., torch.Tensor], args: tuple[object, ...]
) -> torch.Tensor:
    """What the kernel's own Python computes, run eagerly (ref mode)."""
    return helion.kernel(fn, ref_mode=RefMode.EAGER, autotune_effort="none")(*args)
