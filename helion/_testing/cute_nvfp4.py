"""Shared CPU fixtures for the ordinary NVFP4 contraction."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import helion
from helion._testing import import_example
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_dense_tcgen05 import sole_block_scaled_plan as _wrapper_plan
import helion.language as hl

if TYPE_CHECKING:
    from helion.runtime.kernel import BoundKernel

_nvfp4_w4a4_matmul_kernel = import_example("nvfp4_gemm")._nvfp4_w4a4_matmul_kernel


def config(compute: str = "tcgen05", *, bk: int = 2) -> helion.Config:
    return helion.Config(
        block_sizes=[64, 32, bk],
        num_threads=[4, 32, 1],
        cute_vector_widths=[1, 1, 1],
        cute_lane_layouts=["blocked"] * 3,
        loop_orders=[[0, 1]],
        cute_collective_mma=compute != "scalar",
        cute_collective_compute="warp" if compute == "scalar" else compute,
    )


def inputs(m: int = 73, groups: int = 5, n: int = 41) -> tuple[object, ...]:
    return (
        torch.empty((m, groups, 8), dtype=torch.float4_e2m1fn_x2),
        torch.empty((groups, 8, n), dtype=torch.float4_e2m1fn_x2),
        torch.empty(
            ((m + 127) // 128 * ((groups + 3) // 4) * 512,),
            dtype=torch.float8_e4m3fn,
        ),
        torch.empty(
            ((n + 127) // 128 * ((groups + 3) // 4) * 512,),
            dtype=torch.float8_e4m3fn,
        ),
        torch.empty((m, n), dtype=torch.bfloat16),
        1.0,
    )


@helion.kernel(backend="cute", autotune_effort="none")
def plain_scales(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    out: torch.Tensor,
    row_scale: torch.Tensor | None = None,
    final_scale: torch.Tensor | None = None,
    output_index: str = "tile",
    operand_index: str = "tile",
) -> torch.Tensor:
    """``operand_index`` names one subscript of an operand's load by its
    tile's ``.index`` where "tile" passes the tile: of the packed data
    ("lhs_row", "lhs_group", "rhs_group", "rhs_column") or of its scales
    (the same names with "_scale" behind the side)."""
    m, groups, _ = a.shape
    n = b.size(2)
    for row, col in hl.tile([m, n]):
        acc = hl.zeros([row, col], dtype=torch.float32)
        for group in hl.tile(groups):
            left_scale = sa[
                row.index if operand_index == "lhs_scale_row" else row,
                group.index if operand_index == "lhs_scale_group" else group,
            ].to(torch.float32)
            right_scale = sb[
                group.index if operand_index == "rhs_scale_group" else group,
                col.index if operand_index == "rhs_scale_column" else col,
            ].to(torch.float32)
            for byte in hl.static_range(8):
                a0, a1 = hl.float4_e2m1fn_x2_to_float32(
                    a[
                        row.index if operand_index == "lhs_row" else row,
                        group.index if operand_index == "lhs_group" else group,
                        byte,
                    ]
                )
                b0, b1 = hl.float4_e2m1fn_x2_to_float32(
                    b[
                        group.index if operand_index == "rhs_group" else group,
                        byte,
                        col.index if operand_index == "rhs_column" else col,
                    ]
                )
                acc = acc + (
                    (
                        a0.unsqueeze(2) * b0.unsqueeze(0)
                        + a1.unsqueeze(2) * b1.unsqueeze(0)
                    )
                    * left_scale.unsqueeze(2)
                    * right_scale.unsqueeze(0)
                ).sum(1)
        if output_index == "index":
            out[row.index + 0, col] = acc
        elif output_index == "shifted":
            out[row.index + 1, col] = acc
        elif row_scale is None or final_scale is None:
            out[row, col] = acc
        else:
            out[row, col] = ((acc * row_scale[row].unsqueeze(1)) * final_scale[0]).to(
                torch.bfloat16
            )
    return out


def native_config(**kwargs: object) -> helion.Config:
    return helion.Config.from_dict(
        {
            **config(),
            "cute_scaled_mma": True,
            "cute_collective_mma": False,
            **kwargs,
        }
    )


def bind_native(
    shape: tuple[int, int, int] = (73, 5, 41),
    *,
    static: bool = True,
    dtype: torch.dtype = torch.bfloat16,
    generic: bool = False,
) -> tuple[BoundKernel, tuple[object, ...]]:
    m, groups, n = shape
    args = inputs(*shape)
    if generic:
        args = (
            args[0],
            args[1],
            torch.empty((m, groups), dtype=torch.float8_e4m3fn),
            torch.empty((groups, n), dtype=torch.float8_e4m3fn),
            torch.empty((m, n), dtype=dtype),
        )
    else:
        args = (*args[:4], torch.empty((m, n), dtype=dtype), args[5])
    with cpu_target():
        kernel = helion.kernel(
            plain_scales.fn if generic else _nvfp4_w4a4_matmul_kernel.fn,
            backend="cute",
            static_shapes=static,
            autotune_effort="none",
        )
        return kernel._bind_isolated(args), args


def fused_plan(shape: tuple[int, int, int], **config: object) -> dict[str, object]:
    bound, _ = bind_native(shape)
    settings: dict[str, object] = {
        "cute_scaled_tile_k": 256,
        "cute_scaled_tile_n": 64,
        "cute_scaled_cluster_m": 1,
        "cute_scaled_prepare": "fused",
        **config,
    }
    with cpu_target():
        return _wrapper_plan(bound.to_code(native_config(**settings)))
