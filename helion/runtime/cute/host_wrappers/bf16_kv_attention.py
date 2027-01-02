"""Host wrapper emitter of the BF16-KV pool prefill attention (``bf16_kv_attention``).

The device root is ``pass``; the wrapper calls the standalone CuTe-DSL launch (over BF16 or, by ``kv_format``,
q4_gs32_zpf16 or NVFP4 storage) of ``bf16_kv_attention_runtime.make_kernel`` with the tensor addresses (the
run-time segment table ``seq_info`` among them, or, in the varlen spelling, the per-sequence position vectors and the
one-element row stride; over packed storage the codes views as K and V, whose pairs or scales the launch reads 64
bytes past each row's codes) and the score scale (log2(e) is folded into it by the source's exp2 softmax): the call's
scalar argument, or the value of a constant of the source, which leaves the launch with tensor arguments only.
"""

from __future__ import annotations

import torch

from .... import exc
from ...._compiler.cute.bf16_kv_attention_config import BF16_KV_ATTENTION_CHOICES
from ...._compiler.cute.bf16_kv_attention_config import KV_FORMAT_BF16
from ...._compiler.cute.bf16_kv_attention_config import KV_FORMAT_NVFP4
from ...._compiler.cute.bf16_kv_attention_config import KV_FORMAT_Q4_GS32_ZPF16
from ...._compiler.cute.bf16_kv_attention_config import MAX_WARPS_PER_SM
from ...._compiler.cute.bf16_kv_attention_config import attention_shared_budget_kib
from ...._compiler.cute.bf16_kv_attention_config import bf16_kv_attention_shared_kib
from .context import HostWrapperContext
from .context import HostWrapperEmitter

# The launch's position operands, in its order (``make_kernel``'s fields q_start, q_len, kv_base and kv_len, then
# the row stride): the varlen spelling's roles; the table's spelling passes ``info`` for each (the launch reads its
# columns at the table's offsets).  The one-segment varlen spelling reads no ``q_start``: it passes ``q_len`` there.
_VARLEN_OPERANDS = ("q_start", "q_len", "kv_base", "kv_len", "kv_stride")


def _varlen_geometry_ok(ctx: HostWrapperContext, plan: dict[str, object]) -> bool:
    """The varlen spelling's geometry: a ring of lk slots or none (0), below 2^31 like the pool's rows, a window or
    none, four element strides of the position vectors below 2^31, and packed storage only on a flat history."""
    strides = plan.get("field_strides")
    return (
        0 <= ctx.plan_int("lk") < 1 << 31
        and ctx.plan_int("columns") == 0
        and 0 < ctx.plan_int("rows") < 1 << 31
        and isinstance(strides, list)
        and len(strides) == 4
        and all(type(s) is int and 0 <= s < 1 << 31 for s in strides)
        and (
            ctx.plan_int("kv_format") == KV_FORMAT_BF16
            or (ctx.plan_int("lk") == 0 and ctx.plan_int("window") == 0)
        )
    )


def emit_bf16_kv_attention(ctx: HostWrapperContext, plan: dict[str, object]) -> None:
    """Re-prove the wrapper geometry; the host call replaces the launch."""
    # A live device takes precedence over the offline compilation target.
    target_sm = ctx.plan_optional_int("target_sm")
    capability = None
    if ctx.device is None and target_sm is not None:
        capability = divmod(target_sm, 10)
    elif ctx.device is not None and ctx.device.type == "cuda":
        capability = torch.cuda.get_device_capability(ctx.device)
    varlen = plan.get("varlen") is True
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
        > attention_shared_budget_kib(capability, ctx.plan_int("kv_format"))
        or ctx.plan_int("kv_format")
        not in (KV_FORMAT_BF16, KV_FORMAT_Q4_GS32_ZPF16, KV_FORMAT_NVFP4)
        or ctx.plan_int("window") < 0
        or ctx.plan_int("segments") < 1
        or (
            not _varlen_geometry_ok(ctx, plan)
            if varlen
            else (
                (
                    ctx.plan_int("kv_format") != KV_FORMAT_BF16
                    and ctx.plan_int("window") != 0
                )
                or ctx.plan_int("lk") <= 0
                or ctx.plan_int("columns") <= 0
                or ctx.plan_int("lk") * ctx.plan_int("columns") >= 1 << 31
            )
        )
    ):
        raise exc.BackendUnsupported(
            "cute", "invalid BF16-KV attention wrapper geometry"
        )


def bf16_kv_attention_namespace(plan: dict[str, object]) -> dict[str, object]:
    from ...._compiler.cute.bf16_kv_attention_runtime import make_kernel

    lq = None if plan["lq"] is None else int(plan["lq"])  # type: ignore[arg-type]
    varlen = plan.get("varlen") is True
    launch = make_kernel(
        int(plan["window"]), int(plan["lk"]), int(plan["columns"]), int(plan["hkv"]), lq,  # type: ignore[arg-type]
        P=int(plan["warps"]), BN=int(plan["bn"]), REV=bool(plan["rev"]), FAST_MATH=bool(plan["fast_math"]),  # type: ignore[arg-type]
        CTAS=int(plan["ctas"]), TAIL=int(plan["tail"]), SEGS=int(plan["segments"]),  # type: ignore[arg-type]
        MULTI=bool(plan["segmented"]), KV_FORMAT=int(plan["kv_format"]),  # type: ignore[arg-type]
        VARLEN=varlen,
        FIELD_STRIDES=tuple(int(s) for s in plan["field_strides"]) if varlen else (),  # type: ignore[union-attr]
    )  # fmt: skip
    return {"_helion_bf16_kv_attention_launch": launch}


def bf16_kv_attention_host_call(body: list[str], plan: dict[str, object]) -> None:
    def pointer(role: str) -> str:
        return f"cutlass.Int64(arg{plan[f'attn_{role}_idx']}.iterator.toint())"

    if plan.get("varlen") is True:
        # the one-segment form reads no q_start: q_len's address stands in for it (and only for it)
        stand_in = {"q_start": "q_len"} if plan["segmented"] is False else {}
        positions = [pointer(stand_in.get(role, role)) for role in _VARLEN_OPERANDS]
    else:
        positions = [pointer("info")] * len(_VARLEN_OPERANDS)
    pointers = [pointer(role) for role in ("q", "k", "v", "out")] + positions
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
            "    _helion_cute_kernel_tag = 'bf16_kv_attention'",
            "    _helion_bf16_kv_attention_launch("
            + ", ".join([*pointers, scale, *layout, "stream"])
            + ")",
        ]
    )


EMITTERS = (
    HostWrapperEmitter(
        "bf16_kv_attention",
        emit_bf16_kv_attention,
        namespace=bf16_kv_attention_namespace,
        host_call=bf16_kv_attention_host_call,
        source_dependencies=(
            "exc.py",
            "_compiler/cute/bf16_kv_attention.py",
            "_compiler/cute/bf16_kv_attention_config.py",
            "_compiler/cute/kv_attention_proof.py",
            "_compiler/cute/q4_gs32_zpf16.py",
            "_compiler/cute/q4_gs32_zpf16_proof.py",
            "_compiler/cute/nvfp4_pool.py",
            "_compiler/cute/nvfp4_pool_proof.py",
            "_compiler/cute/nvfp4_pool_attention.py",
            "_compiler/cute/q4_kv_attention.py",
            "_compiler/cute/bf16_kv_attention_runtime.py",
            "_compiler/cute/sm120_nvfp4_attention_runtime.py",
            "_compiler/cute/nvfp4_attention_config.py",
            "_compiler/cute/_flash_row_mma_runtime.py",
            "_compiler/cute/device/ptx.py",
            "runtime/cute/launch_descriptor.py",
        ),
    ),
)
