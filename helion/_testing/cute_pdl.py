"""Host helpers for dependent-launch correctness tests.

Triton stays lazy so CPU source tests can import these helpers without it.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

from torch._inductor.codecache import PyCodeCache

from helion._compiler.cute.pdl_release import device_kernels

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

    import torch

    from helion.runtime.kernel import BoundKernel


WAIT_CALL = "cute.arch.griddepcontrol_wait()"

PRODUCER_GRID = 128
PRODUCER_BLOCK = 1024
# The producer's spin count ahead of its stores in the missing-wait controls.
# Launched eagerly, the producer must outlive the host's launch latency for a
# control to expose its race; in a CUDA graph it keeps the stores well after
# the dependent's start.
CONTROL_DELAY = 4096


def triton_kernels() -> ModuleType:
    """Import the native producer/consumer kernels only when executed."""
    import helion._testing.cute_pdl_kernels as kernels

    return kernels


def produce(
    src: torch.Tensor,
    dst: torch.Tensor,
    *,
    delay: int = 64,
    release: bool = True,
    grid: int = PRODUCER_GRID,
    block: int = PRODUCER_BLOCK,
) -> None:
    """Copy through an optionally releasing, delayed Triton producer."""
    n = dst.numel()
    elements = (n + grid - 1) // grid
    per_program = (elements + block - 1) // block * block
    triton_kernels()._late_writer[(grid,)](
        src.view(-1),
        dst.view(-1),
        n,
        per_program,
        delay,
        RELEASE=release,
        BLOCK=block,
    )


def attribute_only_control(
    bound: BoundKernel,
    source: str,
    *,
    expected_waits: int = 1,
    strip_count: int | None = None,
) -> Callable[..., object]:
    """Keep the real dependent-launch attribute but remove wait(s).

    By default expects a single wait and replaces it. Multi-role kernels that
    need to keep a later role's wait (e.g. a CLC scheduler warp) can pass
    ``expected_waits`` and ``strip_count`` to strip only the leading wait(s).
    """
    lines = source.splitlines()
    assert sum(WAIT_CALL in line for line in lines) == expected_waits
    # A guarded wait may be the only statement in an if-body. Preserve that
    # empty control arm while removing the synchronization being tested.
    remaining = expected_waits if strip_count is None else strip_count
    kept = []
    for line in lines:
        if remaining > 0 and WAIT_CALL in line:
            kept.append(line.replace(WAIT_CALL, "pass"))
            remaining -= 1
        else:
            kept.append(line)
    control_source = "\n".join(kept) + "\n"
    module = PyCodeCache.load(control_source)
    bound.env.backend.annotate_compiled_module(
        module, control_source, bound.kernel.name
    )
    return getattr(module, bound.kernel.name)


def kernel_definition(code: str) -> ast.FunctionDef:
    """Select the kernel proper, excluding auxiliary zero-fill kernels."""
    (kernel,) = device_kernels(ast.parse(code))
    return kernel
