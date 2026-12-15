"""Host wrapper emitter of the SM120 BF16-KV pool prefill attention (``bf16_kv_attention_sm120``).

The device root is ``pass``; the wrapper calls the standalone CuTe-DSL launch (over BF16 or, by ``kv_format``,
q4_gs32_zpf16 or NVFP4 storage) of ``sm120_bf16_kv_attention_runtime.make_kernel`` with the tensor addresses (the
run-time segment table ``seq_info`` among them; over packed storage the codes views as K and V, whose pairs or scales
the launch reads 64 bytes past each row's codes) and the score scale (log2(e) is folded into it by the source's exp2 softmax): the call's scalar argument,
or the value of a constant of the source, which leaves the launch with tensor arguments only.
"""

from __future__ import annotations

from .... import exc
from ...._compiler.cute.bf16_kv_attention_config import BF16_KV_ATTENTION_CHOICES
from ...._compiler.cute.bf16_kv_attention_config import KV_FORMAT_BF16
from ...._compiler.cute.bf16_kv_attention_config import KV_FORMAT_NVFP4
from ...._compiler.cute.bf16_kv_attention_config import KV_FORMAT_Q4_GS32_ZPF16
from ...._compiler.cute.bf16_kv_attention_config import MAX_SHARED_KIB_PER_SM
from ...._compiler.cute.bf16_kv_attention_config import MAX_WARPS_PER_SM
from ...._compiler.cute.bf16_kv_attention_config import bf16_kv_attention_shared_kib
from .context import HostWrapperContext
from .context import HostWrapperEmitter

_ROLES = ("q", "k", "v", "out", "info")


def emit_bf16_kv_attention(ctx: HostWrapperContext, plan: dict[str, object]) -> None:
    """Re-prove the wrapper geometry; the host call replaces the launch."""
    if (
        ctx.plan_int("bn") not in BF16_KV_ATTENTION_CHOICES["cute_bf16_kv_attn_bn"]
        or ctx.plan_int("warps")
        not in BF16_KV_ATTENTION_CHOICES["cute_bf16_kv_attn_warps"]
        or (ctx.plan_optional_int("lq") or 0) % ctx.plan_int("warps")
        or ctx.plan_int("ctas")
        not in BF16_KV_ATTENTION_CHOICES["cute_bf16_kv_attn_ctas"]
        or ctx.plan_int("ctas") * ctx.plan_int("warps") > MAX_WARPS_PER_SM
        or ctx.plan_int("tail")
        not in BF16_KV_ATTENTION_CHOICES["cute_bf16_kv_attn_tail"]
        or (ctx.plan_int("tail") and ctx.plan_int("warps") != 4)
        or ctx.plan_int("ctas")
        * bf16_kv_attention_shared_kib(
            ctx.plan_int("bn"), ctx.plan_int("tail"), ctx.plan_int("kv_format")
        )
        > MAX_SHARED_KIB_PER_SM
        or ctx.plan_int("kv_format")
        not in (KV_FORMAT_BF16, KV_FORMAT_Q4_GS32_ZPF16, KV_FORMAT_NVFP4)
        or ctx.plan_int("window") < 0
        or (ctx.plan_int("kv_format") != KV_FORMAT_BF16 and ctx.plan_int("window") != 0)
        or ctx.plan_int("lk") <= 0
        or ctx.plan_int("columns") <= 0
        or ctx.plan_int("lk") * ctx.plan_int("columns") >= 1 << 31
        or ctx.plan_int("segments") < 1
    ):
        raise exc.BackendUnsupported(
            "cute", "invalid SM120 BF16-KV attention wrapper geometry"
        )


def bf16_kv_attention_namespace(plan: dict[str, object]) -> dict[str, object]:
    from ...._compiler.cute.sm120_bf16_kv_attention_runtime import make_kernel

    lq = None if plan["lq"] is None else int(plan["lq"])  # type: ignore[arg-type]
    launch = make_kernel(
        int(plan["window"]), int(plan["lk"]), int(plan["columns"]), int(plan["hkv"]), lq,  # type: ignore[arg-type]
        P=int(plan["warps"]), BN=int(plan["bn"]), REV=bool(plan["rev"]), FAST_MATH=bool(plan["fast_math"]),  # type: ignore[arg-type]
        CTAS=int(plan["ctas"]), TAIL=int(plan["tail"]), SEGS=int(plan["segments"]),  # type: ignore[arg-type]
        MULTI=bool(plan["segmented"]), KV_FORMAT=int(plan["kv_format"]),  # type: ignore[arg-type]
    )  # fmt: skip
    return {"_helion_bf16_kv_attention_launch": launch}


def bf16_kv_attention_host_call(body: list[str], plan: dict[str, object]) -> None:
    pointers = [
        f"cutlass.Int64(arg{plan[f'attn_{role}_idx']}.iterator.toint())"
        for role in _ROLES
    ]
    # the score scale: a launch argument, or the value of a constant of the source
    scale = (
        f"cutlass.Float32({float(plan['scale'])!r})"  # pyrefly: ignore[bad-argument-type]
        if "scale" in plan
        else f"cutlass.Float32(arg{plan['attn_scale_idx']})"
    )
    layout: list[str] = []
    if plan["lq"] is None:
        # a runtime length: the [Hkv, G, Lq, D] query's length, and the query's and output's q-head (dim 1) and row
        # (dim 2) strides in elements
        q, out = plan["attn_q_idx"], plan["attn_out_idx"]
        layout = [
            f"cutlass.Int32(arg{q}_shape2)",
            f"cutlass.Int64(arg{q}_stride1)",
            f"cutlass.Int64(arg{q}_stride2)",
            f"cutlass.Int64(arg{out}_stride1)",
            f"cutlass.Int64(arg{out}_stride2)",
        ]
    body.extend(
        [
            "    _helion_cute_kernel_tag = 'bf16_kv_attention_sm120'",
            "    _helion_bf16_kv_attention_launch("
            + ", ".join([*pointers, scale, *layout, "stream"])
            + ")",
        ]
    )


EMITTERS = (
    HostWrapperEmitter(
        "bf16_kv_attention_sm120",
        emit_bf16_kv_attention,
        namespace=bf16_kv_attention_namespace,
        host_call=bf16_kv_attention_host_call,
        source_dependencies=(
            "exc.py",
            "_compiler/cute/bf16_kv_attention_sm120.py",
            "_compiler/cute/bf16_kv_attention_config.py",
            "_compiler/cute/kv_attention_proof.py",
            "_compiler/cute/q4_gs32_zpf16.py",
            "_compiler/cute/q4_gs32_zpf16_proof.py",
            "_compiler/cute/nvfp4_pool.py",
            "_compiler/cute/nvfp4_pool_proof.py",
            "_compiler/cute/nvfp4_pool_attention_sm120.py",
            "_compiler/cute/q4_kv_attention_sm120.py",
            "_compiler/cute/sm120_bf16_kv_attention_runtime.py",
            "_compiler/cute/sm120_nvfp4_attention_runtime.py",
            "_compiler/cute/nvfp4_attention_config.py",
            "_compiler/cute/_flash_row_mma_runtime.py",
            "_compiler/cute/device/ptx.py",
            "runtime/cute/launch_descriptor.py",
        ),
    ),
)
