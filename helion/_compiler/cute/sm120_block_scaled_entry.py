"""Host entries of the SM120 block-scaled GEMM plans (wrapper kind ``block_scaled_warp_mma_sm120``).

An entry is a small CuTe DSL module rendered from the wrapper plan and executed once per launcher: the format's
preparation kernel(s) and

    @cute.jit
    def _entry(<the plan's ``operands`` tensors>, alpha: cutlass.Float32, stream: CUstream)

which launches the preparation and calls ``_gemm``, an ``Sm120BlockScaledGemmKernel`` built for the plan (its
epilogue mode and schedule are constructor arguments, ``build_entry``), on [rows, K, 1] views of the operands,
the blocked scale factors in the workspace and the epilogue mode's ``epilogue_args`` (``gemm_call``).

A new plan format registers its builder (plan -> ``_entry``) in ``ENTRY_BUILDERS``; ``operand_view``,
``scale_factor_views`` and ``gemm_call`` render the GEMM's tensor views and call, and ``build_entry`` constructs the
GEMM and executes the source.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

from .block_scaled_config import SM120_EPI_TILE
from .block_scaled_config import SM120_TILE
from .block_scaled_config import block_scaled_workspace_shape
from .mxfp8_prepare import exec_entry
from .mxfp8_prepare import scale_preparation_source

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Mapping
    from collections.abc import Sequence

    from .sm120_block_scaled_runtime import Sm120Epilogue
    from .sm120_block_scaled_runtime import Sm120Schedule

# The host entry's parameters after its tensor operands.
ENTRY_TAIL_PARAMETERS = "alpha: cutlass.Float32, stream: CUstream"


def operand_view(
    name: str, pointer: str, rows: int, columns: int, row_stride: str
) -> str:
    """``name = `` a [rows, columns, 1] view with unit column stride at ``pointer`` (the GEMM's A, B and C)."""
    return (
        f"    {name} = cute.make_tensor({pointer}, cute.make_layout(({rows}, {columns}, 1), "
        f"stride=({row_stride}, 1, {row_stride} * {rows})))"
    )


def scale_factor_views(dtype: str, lhs_count: int, rhs_count: int) -> list[str]:
    """``sfa`` / ``sfb``: the blocked scale factors in the workspace, lhs first (``scale_preparation_source``)."""
    return [
        f"    sf = cute.recast_ptr(workspace.iterator, dtype={dtype})",
        f"    sfa = cute.make_tensor(sf, cute.make_layout({lhs_count}))",
        f"    sfb = cute.make_tensor(sf + {lhs_count}, cute.make_layout({rhs_count}))",
    ]


def gemm_call(plan: Mapping[str, object], epilogue_args: str) -> str:
    """The GEMM on ``a3`` / ``b3`` / ``sfa`` / ``sfb`` / ``c3``: a persistent grid of the plan's ``num_sm`` CTAs."""
    return f"    _gemm(a3, b3, sfa, sfb, c3, {epilogue_args}, {plan['num_sm']}, stream)"


def build_entry(
    plan: Mapping[str, object],
    source: str,
    *,
    sf_vec_size: int,
    epilogue: Sm120Epilogue,
    schedule: Sm120Schedule | None = None,
    tile_mnk: Sequence[int] = SM120_TILE,
    namespace: Mapping[str, object] | None = None,
) -> object:
    """Execute an entry ``source`` with ``_gemm`` built for ``plan`` and return its ``_entry``.

    ``schedule`` defaults to the plan's tile-scheduler swizzle with the remaining ``Sm120Schedule`` defaults;
    ``tile_mnk`` is the CTA tile (a format with a K-tile knob passes its own); ``namespace`` adds the helpers the
    format's preparation source calls.  The epilogue subtile is ``SM120_EPI_TILE``.
    """
    import cutlass
    import cutlass.cute as cute

    from .sm120_block_scaled_runtime import Sm120BlockScaledGemmKernel
    from .sm120_block_scaled_runtime import Sm120Schedule

    gemm = Sm120BlockScaledGemmKernel(
        cutlass.Float32,
        sf_vec_size,
        tuple(tile_mnk),
        SM120_EPI_TILE,
        epilogue=epilogue,
        schedule=schedule or Sm120Schedule(swizzle_size=cast("int", plan["swizzle"])),
    )
    entry_namespace: dict[str, Any] = {
        "cutlass": cutlass,
        "cute": cute,
        "CUstream": importlib.import_module("cuda.bindings.driver").CUstream,
        "_gemm": gemm,
        **(namespace or {}),
    }
    return exec_entry(source, f"helion_sm120_{plan['format']}", entry_namespace)


def mxfp8_entry_source(plan: Mapping[str, object]) -> str:
    """``mxfp8``: byte scale preparation (``mxfp8_prepare``) + the E4M3 x E4M3 GEMM with the alpha epilogue."""
    m, n, k = (cast("int", plan[key]) for key in ("m", "n", "k"))
    prepare, threads = scale_preparation_source(
        m,
        n,
        k,
        SM120_TILE[1],
        SM120_TILE[2],
        str(plan["lhs_scale_address"]),
        str(plan["rhs_scale_address"]),
    )
    mp, np_, kp = block_scaled_workspace_shape(m, n, k, SM120_TILE[1], SM120_TILE[2])
    rhs_rows = "b.stride[1]" if plan["rhs_transposed"] else "b.stride[0]"
    return prepare + "\n".join(
        [
            "",
            "",
            "@cute.jit",
            (
                "def _entry(a: cute.Tensor, b: cute.Tensor, sa: cute.Tensor, sb: cute.Tensor, "
                f"workspace: cute.Tensor, output: cute.Tensor, {ENTRY_TAIL_PARAMETERS}):"
            ),
            f"    _prepare(sa, sb, workspace).launch(grid=({(threads + 255) // 256}, 1, 1), block=(256, 1, 1), stream=stream)",
            operand_view("a3", "a.iterator", m, k, "a.stride[0]"),
            operand_view("b3", "b.iterator", n, k, rhs_rows),
            operand_view("c3", "output.iterator", m, n, "output.stride[0]"),
            *scale_factor_views("cutlass.Float8E8M0FNU", mp * kp // 32, np_ * kp // 32),
            gemm_call(plan, "(alpha,)"),
            "",
        ]
    )


def _mxfp8_entry(plan: Mapping[str, object]) -> object:
    from .sm120_block_scaled_runtime import Sm120AlphaEpilogue

    return build_entry(
        plan,
        mxfp8_entry_source(plan),
        sf_vec_size=32,
        epilogue=Sm120AlphaEpilogue(),
    )


# Plan ``format`` -> host entry builder.
ENTRY_BUILDERS: dict[str, Callable[[Mapping[str, object]], object]] = {
    "mxfp8": _mxfp8_entry,
}


def make_sm120_entry(plan: Mapping[str, object]) -> object:
    """The host entry of an SM120 block-scaled wrapper plan."""
    return ENTRY_BUILDERS[cast("str", plan["format"])](plan)
