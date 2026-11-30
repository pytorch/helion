"""Host wrapper emitter of the SM120 NVFP4-KV prefill attention (``nvfp4_attention_sm120``).

The device root is ``pass``; the wrapper calls the standalone CuTe-DSL launch of
``sm120_nvfp4_attention_runtime.make_kernel`` with the tensor addresses (the run-time positions ``pos`` among
them) and the score scale argument (log2(e) is folded into it by the source's exp2 softmax).
"""

from __future__ import annotations

from .... import exc
from ...._compiler.cute.nvfp4_attention_config import NVFP4_ATTENTION_CHOICES
from .context import HostWrapperContext
from .context import HostWrapperEmitter

_ROLES = ("q", "kq", "ks", "kg", "vq", "vs", "vg", "out", "pos")


def emit_nvfp4_attention(ctx: HostWrapperContext, plan: dict[str, object]) -> None:
    """Re-prove the wrapper geometry; the host call replaces the launch."""
    if (
        ctx.plan_int("bn") not in NVFP4_ATTENTION_CHOICES["cute_nvfp4_attn_bn"]
        or ctx.plan_int("warps") not in NVFP4_ATTENTION_CHOICES["cute_nvfp4_attn_warps"]
        or ctx.plan_int("lq") % ctx.plan_int("warps")
        or ctx.plan_int("window") < 0
        or ctx.plan_int("lk") <= 0
    ):
        raise exc.BackendUnsupported(
            "cute", "invalid SM120 NVFP4-KV attention wrapper geometry"
        )


def nvfp4_attention_namespace(plan: dict[str, object]) -> dict[str, object]:
    from ...._compiler.cute.sm120_nvfp4_attention_runtime import make_kernel

    launch = make_kernel(
        int(plan["window"]), int(plan["lk"]), int(plan["hkv"]), int(plan["lq"]),  # type: ignore[arg-type]
        P=int(plan["warps"]), BN=int(plan["bn"]), REV=bool(plan["rev"]), FAST_MATH=bool(plan["fast_math"]),  # type: ignore[arg-type]
    )  # fmt: skip
    return {"_helion_nvfp4_attention_launch": launch}


def nvfp4_attention_host_call(body: list[str], plan: dict[str, object]) -> None:
    pointers = [
        f"cutlass.Int64(arg{plan[f'attn_{role}_idx']}.iterator.toint())"
        for role in _ROLES
    ]
    scale = f"cutlass.Float32(arg{plan['attn_scale_idx']})"
    body.extend(
        [
            "    _helion_cute_kernel_tag = 'nvfp4_attention_sm120'",
            "    _helion_nvfp4_attention_launch("
            + ", ".join([*pointers, scale, "stream"])
            + ")",
        ]
    )


EMITTERS = (
    HostWrapperEmitter(
        "nvfp4_attention_sm120",
        emit_nvfp4_attention,
        namespace=nvfp4_attention_namespace,
        host_call=nvfp4_attention_host_call,
        source_dependencies=(
            "exc.py",
            "_compiler/cute/nvfp4_attention_sm120.py",
            "_compiler/cute/nvfp4_attention_config.py",
            "_compiler/cute/sm120_nvfp4_attention_runtime.py",
            "_compiler/cute/_flash_row_mma_runtime.py",
            "_compiler/cute/device/ptx.py",
        ),
    ),
)
