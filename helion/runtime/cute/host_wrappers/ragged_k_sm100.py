"""Host wrapper emitter for the SM100 persistent ragged-K grouped GEMM (``ragged_k_sm100``).

The device root is ``pass``; the wrapper delegates to the standalone CuTe-DSL
``@cute.jit`` entry built by ``_ragged_k_sm100_runtime.make_ragged_k_sm100_launch``
passing the launcher's already-wrapped ``cute.Tensor`` arguments and ``stream``.
"""

from __future__ import annotations

from typing import cast

import torch

from .... import exc
from ...._compiler.cute.ragged_k_gemm_config import RAGGED_K_SM100_MODE_CHOICES
from ...._compiler.cute.ragged_k_gemm_config import RAGGED_K_SM100_SWIZZLE_CHOICES
from ...._compiler.cute.ragged_k_gemm_config import RAGGED_K_SM100_TILE_SHAPES
from ...._compiler.cute.ragged_k_gemm_config import sm100_operand_fetch_window_refusal
from .context import HostWrapperContext
from .context import HostWrapperEmitter

_VALID_TILES = frozenset(RAGGED_K_SM100_TILE_SHAPES.values())
_VALID_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}
_OFFSET_DTYPES = (torch.int32, torch.int64)


def _tensor_arg(
    plan: dict[str, object], args: tuple[object, ...], key: str, label: str
) -> torch.Tensor:
    idx = plan.get(key)
    if type(idx) is not int or not 0 <= idx < len(args):
        raise exc.BackendUnsupported(
            "cute", f"SM100 ragged-K grouped GEMM missing {label} argument"
        )
    tensor = args[idx]
    if not isinstance(tensor, torch.Tensor):
        raise exc.BackendUnsupported(
            "cute", f"SM100 ragged-K grouped GEMM {label} must be a tensor"
        )
    return tensor


def validate_ragged_k_sm100_launch_args(
    plan: dict[str, object], args: tuple[object, ...]
) -> None:
    """Validate runtime operand spans, alignment, and layouts on every launch.

    The wrapped 4-D TMA descriptors built by ``_ragged_k_sm100_runtime`` always
    fall in the hardware's large-allocation class (128 KiB fetch window), so a
    compiled kernel invoked with shorter tensors must refuse operands below
    ``fetch_window_elements(itemsize)`` before building descriptors."""
    a_mode = plan.get("a_mode")
    dtype_name = plan.get("dtype_name")
    if dtype_name not in _VALID_DTYPES:
        raise exc.BackendUnsupported(
            "cute", "invalid SM100 ragged-K grouped GEMM dtype"
        )
    expected_dtype = _VALID_DTYPES[cast("str", dtype_name)]
    itemsize = expected_dtype.itemsize
    expected_groups = plan.get("groups")
    expected_m = plan.get("m")
    expected_n = plan.get("n")
    if (
        type(expected_groups) is not int
        or type(expected_m) is not int
        or type(expected_n) is not int
        or expected_groups <= 0
        or expected_m <= 0
        or expected_n <= 0
    ):
        raise exc.BackendUnsupported(
            "cute", "invalid SM100 ragged-K grouped GEMM compiled shape"
        )

    mat_a = _tensor_arg(plan, args, "rk_a_idx", "lhs")
    mat_b = _tensor_arg(plan, args, "rk_b_idx", "rhs")
    out = _tensor_arg(plan, args, "rk_out_idx", "output")
    offsets = _tensor_arg(plan, args, "rk_offsets_idx", "offsets")
    gathered = a_mode != "tma"

    for label, tensor, is_wrapped, expected_cols in (
        ("lhs", mat_a, not gathered, expected_m),
        ("rhs", mat_b, True, expected_n),
    ):
        if tensor.ndim != 2 or tensor.dtype is not expected_dtype:
            raise exc.BackendUnsupported(
                "cute",
                f"SM100 ragged-K grouped GEMM {label} must be a 2-D {dtype_name} tensor",
            )
        rows, cols = int(tensor.size(0)), int(tensor.size(1))
        stride0, stride1 = int(tensor.stride(0)), int(tensor.stride(1))
        if cols != expected_cols:
            raise exc.BackendUnsupported(
                "cute",
                f"SM100 ragged-K grouped GEMM {label} has {cols} columns, "
                f"expected the compiled width {expected_cols}",
            )
        if (
            rows < 1
            or rows >= 1 << 30
            or stride1 != 1
            or stride0 < cols
            or cols * itemsize % 16 != 0
            or stride0 * itemsize % 16 != 0
            or tensor.data_ptr() % 16 != 0
        ):
            raise exc.BackendUnsupported(
                "cute",
                f"SM100 ragged-K grouped GEMM {label} violates 16-byte row-major TensorMap alignment or row bounds",
            )
        window_reason = sm100_operand_fetch_window_refusal(
            expression=label,
            rows=rows,
            pitch=stride0,
            features=cols,
            itemsize=itemsize,
            wrapped=is_wrapped,
        )
        if window_reason is not None:
            raise exc.BackendUnsupported("cute", window_reason)

    if (
        out.ndim != 3
        or out.dtype is not expected_dtype
        or (int(out.size(0)), int(out.size(1)), int(out.size(2)))
        != (expected_groups, expected_m, expected_n)
        or int(out.stride(2)) != 1
        or int(out.stride(1)) * itemsize % 16 != 0
        or int(out.stride(0)) * itemsize % 16 != 0
        or out.data_ptr() % 16 != 0
    ):
        raise exc.BackendUnsupported(
            "cute",
            "SM100 ragged-K grouped GEMM output must match the compiled "
            f"shape ({expected_groups}, {expected_m}, {expected_n}) with 16-byte TensorMap alignment",
        )

    offsets_has_zero = bool(plan.get("offsets_has_zero", True))
    min_offsets = int(out.size(0)) + (1 if offsets_has_zero else 0)
    if (
        offsets.ndim != 1
        or offsets.dtype not in _OFFSET_DTYPES
        or int(offsets.size(0)) < min_offsets
    ):
        raise exc.BackendUnsupported(
            "cute",
            "SM100 ragged-K grouped GEMM offsets must be a 1-D int32/int64 tensor covering all groups",
        )

    if gathered:
        idx = _tensor_arg(plan, args, "rk_idx_idx", "gather indices")
        if (
            idx.ndim != 1
            or idx.dtype not in _OFFSET_DTYPES
            or int(idx.stride(0)) != 1
            or int(idx.size(0)) < int(mat_b.size(0))
            or int(idx.size(0)) >= 1 << 30
        ):
            raise exc.BackendUnsupported(
                "cute",
                "SM100 ragged-K grouped GEMM gather indices must be a contiguous 1-D "
                "int32/int64 tensor of length in [rhs rows, 2**30)",
            )


def emit_ragged_k_sm100(ctx: HostWrapperContext, plan: dict[str, object]) -> None:
    """Validate wrapper plan geometry; the host call replaces the launch."""
    a_mode = plan.get("a_mode")
    dtype_name = plan.get("dtype_name")
    tile = (ctx.plan_int("tile_m"), ctx.plan_int("tile_n"))
    swizzle = ctx.plan_int("swizzle_size")
    num_sm = ctx.plan_int("num_sm")
    if (
        a_mode not in RAGGED_K_SM100_MODE_CHOICES
        or a_mode == "off"
        or dtype_name not in _VALID_DTYPES
        or tile not in _VALID_TILES
        or swizzle not in RAGGED_K_SM100_SWIZZLE_CHOICES
        or num_sm <= 0
    ):
        raise exc.BackendUnsupported(
            "cute", "invalid SM100 ragged-K grouped GEMM wrapper geometry"
        )


def ragged_k_sm100_namespace(plan: dict[str, object]) -> dict[str, object]:
    from ...._compiler.cute._ragged_k_sm100_runtime import make_ragged_k_sm100_launch

    launch = make_ragged_k_sm100_launch(
        dtype_name=str(plan["dtype_name"]),
        tile_m=int(plan["tile_m"]),  # type: ignore[arg-type]
        tile_n=int(plan["tile_n"]),  # type: ignore[arg-type]
        a_mode=str(plan["a_mode"]),
        use_clc=bool(plan["use_clc"]),
        use_pdl=bool(plan["use_pdl"]),
        swizzle_size=int(plan["swizzle_size"]),  # type: ignore[arg-type]
        raster_along_m=bool(plan["raster_along_m"]),
        offsets_has_zero=bool(plan["offsets_has_zero"]),
        num_sm=int(plan["num_sm"]),  # type: ignore[arg-type]
    )
    return {"_helion_ragged_k_sm100_launch": launch}


def ragged_k_sm100_host_call(body: list[str], plan: dict[str, object]) -> None:
    if plan["a_mode"] == "tma":
        args = (
            f"arg{plan['rk_a_idx']}",
            f"arg{plan['rk_b_idx']}",
            f"arg{plan['rk_out_idx']}",
            f"arg{plan['rk_offsets_idx']}",
            "stream",
        )
    else:
        args = (
            f"arg{plan['rk_a_idx']}",
            f"arg{plan['rk_idx_idx']}",
            f"arg{plan['rk_b_idx']}",
            f"arg{plan['rk_out_idx']}",
            f"arg{plan['rk_offsets_idx']}",
            "stream",
        )
    body.extend(
        (
            "    _helion_cute_kernel_tag = 'ragged_k_sm100'",
            f"    _helion_ragged_k_sm100_launch({', '.join(args)})",
        )
    )


EMITTERS = (
    HostWrapperEmitter(
        "ragged_k_sm100",
        emit_ragged_k_sm100,
        namespace=ragged_k_sm100_namespace,
        host_call=ragged_k_sm100_host_call,
        source_dependencies=(
            "exc.py",
            "autotuner/config_fragment.py",
            "_compiler/cute/ragged_k_gemm_config.py",
            "_compiler/cute/tensormap_fetch_window.py",
            "_compiler/cute/_tcgen05_ptx_helpers.py",
            "_compiler/cute/_ragged_k_sm100_runtime.py",
            "runtime/cute/launch_descriptor.py",
        ),
    ),
)
