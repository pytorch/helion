"""Host wrapper emitter of the SM120 native block-scaled GEMMs (warp-level block-scaled MMA).

Like ``block_scaled_mma``: the device root is ``pass`` and the wrapper calls the plan's rendered host entry
(``sm120_block_scaled_entry.make_sm120_entry``: the format's preparation, then the SM120 GEMM) with the plan's
``operands`` tensors in order, the fp32 alpha and the stream.  A new plan format adds its planner module to this
emitter's ``source_dependencies`` (and to ``_HOST_PLANNERS`` in ``test/test_cute_helper_cache_dependencies.py``), so
that an edit of the planner invalidates the helper cache; nothing else here changes
(``sm120_block_scaled_plan`` lists the other steps).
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
        # ``mxfp8_sm120``, ``nvfp4_sm120``, ``w4a8_sm120``, ``sm120_block_scaled_plan`` and
        # ``sm120_prepared_scales`` are host planners; the W4A8 pre-pass calls
        # ``device.ptx`` rows.
        source_dependencies=(
            "exc.py",
            "_compiler/cute/block_scaled_config.py",
            "_compiler/cute/device/ptx.py",
            "_compiler/cute/mxfp8_prepare.py",
            "_compiler/cute/mxfp8_sm120.py",
            "_compiler/cute/nvfp4_sm120.py",
            "_compiler/cute/w4a8_sm120.py",
            "_compiler/cute/sm120_block_scaled_plan.py",
            "_compiler/cute/sm120_prepared_scales.py",
            "_compiler/cute/sm120_block_scaled_entry.py",
            "_compiler/cute/sm120_block_scaled_runtime.py",
            # ``block_scaled_config`` imports the provenance tag; its closure.
            "_compiler/cute/block_scaled_provenance.py",
            "_compiler/compile_environment.py",
            "_compiler/host_function.py",
            "_compiler/indexing_strategy.py",
            "_compiler/variable_origin.py",
            "language/_tracing_ops.py",
            "language/memory_ops.py",
            "language/quantized_ops.py",
            "language/tile_ops.py",
            "language/view_ops.py",
        ),
    ),
)
