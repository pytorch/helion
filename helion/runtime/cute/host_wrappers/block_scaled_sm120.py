"""Host wrapper emitter of the SM120 native block-scaled GEMMs (warp-level block-scaled MMA).

Like ``block_scaled_mma``: the device root is ``pass`` and the wrapper calls the plan's rendered host entry
(``sm120_block_scaled_entry.make_sm120_entry``: the format's preparation, then the SM120 GEMM) with the plan's
``operands`` tensors in order, the fp32 alpha and the stream.  A new plan format needs no change here.
"""

from __future__ import annotations

from typing import cast

from .... import exc
from .block_scaled import entry_host_call
from .block_scaled import entry_namespace
from .context import HostWrapperContext
from .context import HostWrapperEmitter

_PREFIX = "_helion_block_scaled_sm120"


def emit_block_scaled_sm120(ctx: HostWrapperContext, plan: dict[str, object]) -> None:
    """Re-prove the wrapper geometry; the host call replaces the launch."""
    if (
        any(
            ctx.plan_int(key) <= 0
            for key in ("m", "n", "k", "num_sm", "workspace_bytes")
        )
        or ctx.plan_int("k") % 32
    ):
        raise exc.BackendUnsupported(
            "cute", "invalid SM120 block-scaled wrapper geometry"
        )


def block_scaled_sm120_namespace(plan: dict[str, object]) -> dict[str, object]:
    from ...._compiler.cute.sm120_block_scaled_entry import make_sm120_entry

    return entry_namespace(_PREFIX, make_sm120_entry(plan), plan)


def block_scaled_sm120_host_call(body: list[str], plan: dict[str, object]) -> None:
    entry_host_call(
        body,
        plan,
        _PREFIX,
        tuple(f"{role}_idx" for role in cast("tuple[str, ...]", plan["operands"])),
    )


EMITTERS = (
    HostWrapperEmitter(
        "block_scaled_warp_mma_sm120",
        emit_block_scaled_sm120,
        namespace=block_scaled_sm120_namespace,
        host_call=block_scaled_sm120_host_call,
        # The entry is rendered and exec'd (``__module__`` None) and its
        # imports are function-local, so the helper walk cannot reach these.
        # ``mxfp8_sm120`` and ``sm120_block_scaled_plan`` are host planners.
        source_dependencies=(
            "exc.py",
            "_compiler/cute/block_scaled_config.py",
            "_compiler/cute/mxfp8_prepare.py",
            "_compiler/cute/mxfp8_sm120.py",
            "_compiler/cute/sm120_block_scaled_plan.py",
            "_compiler/cute/sm120_block_scaled_entry.py",
            "_compiler/cute/sm120_block_scaled_runtime.py",
        ),
    ),
)
