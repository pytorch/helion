"""Helpers shared by the SM120 native plan tests (``test_cute_mxfp8_sm120``, ``test_cute_nvfp4_sm120``,
``test_cute_w4a8_sm120``, ``test_cute_sm120_prepared``, ``test_cute_nvfp4_attention_sm120``,
``test_cute_bf16_kv_attention_sm120``)."""

from __future__ import annotations

from contextlib import ExitStack
from contextlib import contextmanager
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from unittest.mock import patch

import torch

from .._compiler.cute.sm120_block_scaled_plan import SM120_KIND
from .._compiler.cute.target_facts import RTX5090
from .._compiler.cute.target_facts import SM12X_MAX_SMEM_PER_BLOCK
from . import cpu_render_target
from . import is_cuda
from .cute_dense_tcgen05 import wrapper_plans
import helion

if TYPE_CHECKING:
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Sequence

    from helion.runtime.kernel import Kernel

__all__ = [
    "SM120_NUM_SM",
    "not_sm89_sm100_or_sm120",
    "not_sm100",
    "not_sm100_or_sm120",
    "not_sm120",
    "run_preparation",
    "sm89_render_target",
    "sm100_as_sm120",
    "sm120_plan",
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


@contextmanager
def sm89_render_target() -> Iterator[None]:
    """CPU CuTe source generation for a modelled RTX 4090: capability 8.9, 128 SMs, the same 99 KiB of opt-in SMEM
    per CTA as the RTX 5090 model (``sm120_render_target``)."""
    with cpu_render_target(
        RTX5090,
        capability=(8, 9),
        num_sm=128,
        smem_budget_bytes=SM12X_MAX_SMEM_PER_BLOCK,
    ):
        yield


def sm120_plan(
    kernel: Kernel[object], args: Sequence[object], **config: object
) -> dict[str, object]:
    """The SM120 block-scaled wrapper plan of ``kernel`` bound to ``args`` (CPU tensors) for the modelled RTX 5090,
    under its default config updated by ``config``."""
    with sm120_render_target():
        bound = kernel._bind_isolated(tuple(args))
        default = bound.config_spec.default_config().config
        source = bound.to_code(helion.Config.from_dict(default | config))
    (plan,) = [plan for plan in wrapper_plans(source) if plan["kind"] == SM120_KIND]
    return plan


def not_sm120() -> bool:
    """The skip condition of the SM120 GPU tests (``skipIfFn``)."""
    return not is_cuda() or torch.cuda.get_device_capability()[0] != 12


def not_sm100_or_sm120() -> bool:
    """The skip condition of the GPU tests of an SM120 plan whose runtime also runs on SM100 (``sm100_as_sm120``)."""
    return not is_cuda() or torch.cuda.get_device_capability()[0] not in (10, 12)


def not_sm89_sm100_or_sm120() -> bool:
    """The skip condition of the GPU tests of an SM120 plan that also matches on SM89 and whose runtime also runs on
    SM100 (``sm100_as_sm120``)."""
    if not is_cuda():
        return True
    capability = torch.cuda.get_device_capability()
    return capability != (8, 9) and capability[0] not in (10, 12)


@contextmanager
def sm100_as_sm120() -> Iterator[None]:
    """On an SM100 GPU, kernels bind as for SM120 (capability 12.0, the SM120 plans' gate) and launch as for the
    device: the launch compiles for the GPU it runs on (``CUTE_DSL_ARCH`` from ``torch.cuda.get_device_capability``).
    For an SM120 plan whose runtime has no SM120-only instruction (the NVFP4-KV attention's f16 ``mma.sync`` and
    ``cvt.rn.f16x2.e2m1x2`` assemble for sm_100a); the block-scaled ``mma.sync`` of the GEMM plans does not.  A no-op
    on other GPUs."""
    if torch.cuda.get_device_capability()[0] != 10:
        yield
        return
    with patch("helion._compat._target_device_capability", return_value=(12, 0)):
        yield


def not_sm100() -> bool:
    """The skip condition of tests for an SM100 GPU (CI's B200), e.g. of the plans' sources on the Triton backend."""
    return not is_cuda() or torch.cuda.get_device_capability()[0] != 10


def run_preparation(
    plan: Mapping[str, object], operands: Sequence[torch.Tensor]
) -> None:
    """Run the host entry of an SM120 block-scaled wrapper ``plan`` (``sm120_block_scaled_entry.make_sm120_entry``)
    without its GEMM, on the current CUDA device: the format's preparation kernel alone, which (unlike the block-scaled
    GEMM) needs no SM120 instruction.  ``operands`` are the plan's ``operands`` tensors in order."""
    from cuda.bindings.driver import CUstream  # pyrefly: ignore [missing-import]
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack

    from .._compiler.cute import sm120_block_scaled_entry
    from .._compiler.cute.mxfp8_prepare import exec_entry

    def without_gemm(
        plan: Mapping[str, object],
        source: str,
        *,
        namespace: Mapping[str, object] | None = None,
        **gemm_options: object,
    ) -> object:
        entry_namespace: dict[str, Any] = {
            "cutlass": cutlass,
            "cute": cute,
            "CUstream": CUstream,
            # Called while the entry traces: the GEMM's launch is left out.
            "_gemm": lambda *args: None,
            **(namespace or {}),
        }
        return exec_entry(
            source, f"helion_sm120_{plan['format']}_prepare", entry_namespace
        )

    with patch.object(sm120_block_scaled_entry, "build_entry", without_gemm):
        entry = sm120_block_scaled_entry.make_sm120_entry(plan)
    cast_entry: Any = entry
    cast_entry(
        *(from_dlpack(tensor, assumed_align=16) for tensor in operands),
        cutlass.Float32(1.0),
        CUstream(torch.cuda.current_stream().cuda_stream),
    )
