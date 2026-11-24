"""Helpers shared by the SM120 native plan tests (``test_cute_mxfp8_sm120``, ``test_cute_nvfp4_sm120``,
``test_cute_w4a8_sm120``)."""

from __future__ import annotations

from contextlib import ExitStack
from contextlib import contextmanager
from typing import TYPE_CHECKING
from typing import cast
from unittest.mock import patch

import torch

from .._compiler.cute.target_facts import RTX5090
from .._compiler.cute.target_facts import SM12X_MAX_SMEM_PER_BLOCK
from . import cpu_render_target
from . import is_cuda

if TYPE_CHECKING:
    from collections.abc import Iterator

__all__ = [
    "SM120_NUM_SM",
    "not_sm100",
    "not_sm120",
    "sm120_render_target",
]

# The modelled RTX 5090's SM count, which the plans bake in as their persistent grids.
SM120_NUM_SM: int = cast("int", RTX5090.num_sm)


@contextmanager
def sm120_render_target(*, forbid_native: bool = True) -> Iterator[None]:
    """CPU CuTe source generation for a modelled RTX 5090 (``target_facts.RTX5090``): capability 12.0, 170 SMs,
    99 KiB of SMEM.

    ``forbid_native=False`` permits offline device compilation and pins the SDK's target to sm_120a without
    probing a device, as ``cute_codegen.cpu_target`` pins sm_100a for the B200 model.
    """
    with ExitStack() as stack:
        stack.enter_context(
            cpu_render_target(
                RTX5090,
                smem_budget_bytes=SM12X_MAX_SMEM_PER_BLOCK,
                forbid_native=forbid_native,
            )
        )
        if not forbid_native:
            from cutlass.cutlass_dsl import CuTeDSL

            # The SDK caches its environment at import, and its lazy architecture getter can probe CUDA: set the
            # plain backing field its module cache key reads, restored on every exit (as ``cpu_target`` does).
            stack.enter_context(
                patch.object(CuTeDSL._get_dsl().envar, "_arch", "sm_120a")
            )
        yield


def not_sm120() -> bool:
    """The skip condition of the SM120 GPU tests (``skipIfFn``)."""
    return not is_cuda() or torch.cuda.get_device_capability()[0] != 12


def not_sm100() -> bool:
    """The skip condition of tests for an SM100 GPU (CI's B200), e.g. of the plans' sources on the Triton backend."""
    return not is_cuda() or torch.cuda.get_device_capability()[0] != 10
