"""Shared SM100 PTX and gather4/cp.async device primitives for tcgen05 kernels.

Reused by both ``_tcgen05_grouped_a_producer_runtime.py`` and
``_ragged_k_sm100_runtime.py``.
"""

from __future__ import annotations

from typing import Any
from typing import cast

import cutlass
from cutlass._mlir.dialects import llvm
import cutlass._mlir.dialects.cute as _cute_ir
import cutlass._mlir.dialects.cute_nvgpu as _cute_nvgpu_ir
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync
from cutlass.cutlass_dsl import Int32
from cutlass.cutlass_dsl import Int64
from cutlass.cutlass_dsl import T
from cutlass.cutlass_dsl import dsl_user_op

__all__ = [
    "GATHER4_BOX_COLS",
    "cp_async_16",
    "cp_async_16_zfill",
    "cp_async_commit",
    "cp_async_wait",
    "gather4_desc_addr",
    "gather4_load",
    "ld_global_i32_pred",
    "ld_global_i64_pred",
    "load_gathered_row",
    "make_gather4_atom",
    "st_shared_zero_16b",
]

GATHER4_BOX_COLS = 64  # 64 16-bit elements = 128 B = one SW128 row


def make_gather4_atom(
    gmem_rows_major: cute.Tensor, box_cols: int, smem_swizzle: object
) -> cute.CopyAtom:
    """Build a 2-D TMA descriptor atom suitable for ``tile::gather4`` loads
    from a contiguous K-major 2-D tensor ``(rows, cols)``."""
    shape = cast("tuple[object, object]", gmem_rows_major.shape)
    rows, cols = shape
    transposed = cute.make_tensor(
        gmem_rows_major.iterator,
        cute.make_layout((cols, rows), stride=(1, gmem_rows_major.stride[0])),
    )
    box = cute.make_composed_layout(
        cast("Any", smem_swizzle),
        0,
        cute.make_layout((box_cols, 1), stride=(1, box_cols)),
    )
    atom, _ = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), transposed, box, (box_cols, 1)
    )
    return atom


@dsl_user_op
def gather4_desc_addr(
    atom: cute.CopyAtom,
    any_mbar_ptr: object,
    *,
    loc: object = None,
    ip: object = None,
) -> Int64:
    """Return the generic 64-bit address of a tiled TMA atom's descriptor."""
    ptr_ty = cast("Any", _cute_ir).PtrType.get(
        cast("Any", _cute_nvgpu_ir).TmaDescriptorTiledType.get(),
        cute.AddressSpace.generic,
        64,
    )
    exec_atom = cast("Any", atom)._trait.unpack(
        tma_bar_ptr=any_mbar_ptr, loc=loc, ip=ip
    )
    ptr = cast("Any", _cute_nvgpu_ir).get_tma_desc_addr(
        ptr_ty, exec_atom, loc=loc, ip=ip
    )
    return ptr.toint(loc=loc, ip=ip)


@dsl_user_op
def gather4_load(
    dst_smem: Int32,
    desc: Int64,
    col: Int32,
    r0: Int32,
    r1: Int32,
    r2: Int32,
    r3: Int32,
    mbar_smem: Int32,
    two_cta: bool = False,
    *,
    loc: object = None,
    ip: object = None,
) -> None:
    """Issue one SM100 ``tile::gather4`` TMA load from the calling lane."""
    args = [
        Int32(dst_smem).ir_value(loc=loc, ip=ip),
        Int64(desc).ir_value(loc=loc, ip=ip),
        Int32(col).ir_value(loc=loc, ip=ip),
        Int32(r0).ir_value(loc=loc, ip=ip),
        Int32(r1).ir_value(loc=loc, ip=ip),
        Int32(r2).ir_value(loc=loc, ip=ip),
        Int32(r3).ir_value(loc=loc, ip=ip),
        Int32(mbar_smem).ir_value(loc=loc, ip=ip),
    ]
    if two_cta:
        # Clear peer CTA bit (0xFEFFFFFF) to signal the leader CTA's mbarrier.
        asm = (
            "{\n\t.reg .b32 mb;\n\tand.b32 mb, $7, 0xFEFFFFFF;\n\t"
            "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
            ".mbarrier::complete_tx::bytes.cta_group::2 "
            "[$0], [$1, {$2, $3, $4, $5, $6}], [mb];\n\t}"
        )
    else:
        asm = (
            "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
            ".mbarrier::complete_tx::bytes "
            "[$0], [$1, {$2, $3, $4, $5, $6}], [$7];"
        )
    llvm.inline_asm(
        None,
        args,
        asm,
        "r,l,r,r,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async_16(
    dst_smem: Int32,
    src_gmem: Int64,
    *,
    loc: object = None,
    ip: object = None,
) -> None:
    """Unpredicated 16-byte ``cp.async.cg`` with 256-byte L2 prefetch hint."""
    llvm.inline_asm(
        None,
        [
            Int32(dst_smem).ir_value(loc=loc, ip=ip),
            Int64(src_gmem).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global.L2::256B [$0], [$1], 16;",
        "r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async_16_zfill(
    dst_smem: Int32,
    src_gmem: Int64,
    src_bytes: Int32,
    *,
    l2_prefetch_256b: bool = False,
    loc: object = None,
    ip: object = None,
) -> None:
    """``cp.async.cg`` 16 bytes from global to shared; reads ``src_bytes``
    (0 or 16) and zero-fills the remainder."""
    asm = (
        "cp.async.cg.shared.global.L2::256B [$0], [$1], 16, $2;"
        if l2_prefetch_256b
        else "cp.async.cg.shared.global [$0], [$1], 16, $2;"
    )
    llvm.inline_asm(
        None,
        [
            Int32(dst_smem).ir_value(loc=loc, ip=ip),
            Int64(src_gmem).ir_value(loc=loc, ip=ip),
            Int32(src_bytes).ir_value(loc=loc, ip=ip),
        ],
        asm,
        "r,l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async_commit(*, loc: object = None, ip: object = None) -> None:
    llvm.inline_asm(
        None,
        [],
        "cp.async.commit_group;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async_wait(n: int, *, loc: object = None, ip: object = None) -> None:
    """Wait until at most ``n`` committed ``cp.async`` groups remain pending."""
    llvm.inline_asm(
        None,
        [],
        f"cp.async.wait_group {int(n)};",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_shared_zero_16b(
    dst_smem: Int32,
    *,
    loc: object = None,
    ip: object = None,
) -> None:
    """Store 16 zero bytes to a 16-byte-aligned shared-memory address."""
    llvm.inline_asm(
        None,
        [Int32(dst_smem).ir_value(loc=loc, ip=ip)],
        "st.shared.v4.b32 [$0], {0, 0, 0, 0};",
        "r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_global_i32_pred(
    addr: cutlass.Int64,
    pred: cutlass.Boolean,
    *,
    loc: object = None,
    ip: object = None,
) -> cutlass.Int32:
    """Branchless predicated 32-bit global load returning 0 when ``pred`` is false.

    Intentionally uses ``has_side_effects=False`` (unlike ``device/ptx.py``'s
    memory-clobbering ``ldg_s32_pred``) for read-only index/keep preloads so
    LLVM schedules all per-thread ``J`` loads in parallel.
    """
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [
                addr.ir_value(loc=loc, ip=ip),
                cutlass.Int32(pred).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .pred p; setp.ne.b32 p, $2, 0; mov.b32 $0, 0; "
            "@p ld.global.b32 $0, [$1]; }",
            "=r,l,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_i64_pred(
    addr: cutlass.Int64,
    pred: cutlass.Boolean,
    *,
    loc: object = None,
    ip: object = None,
) -> cutlass.Int64:
    """Branchless predicated 64-bit global load returning 0 when ``pred`` is false.

    Uses ``has_side_effects=False`` for read-only index/keep preloads so LLVM
    schedules all per-thread ``J`` loads in parallel.
    """
    return cutlass.Int64(
        llvm.inline_asm(
            T.i64(),
            [
                addr.ir_value(loc=loc, ip=ip),
                cutlass.Int32(pred).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .pred p; setp.ne.b32 p, $2, 0; mov.b64 $0, 0; "
            "@p ld.global.b64 $0, [$1]; }",
            "=l,l,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def load_gathered_row(
    idx: cute.Tensor,
    keep_tensor: cute.Tensor,
    global_slot: cutlass.Int32,
    local_row: cutlass.Int32,
    problem_m: cutlass.Int32,
    x_rows: cutlass.Int32,
    index_div: cutlass.Constexpr[int],
    has_keep: cutlass.Constexpr[bool],
    keep_bound: cutlass.Constexpr[int],
) -> tuple[cutlass.Int32, cutlass.Boolean]:
    """Resolve one slot's gathered source row index and validity flag."""
    valid = local_row < problem_m
    row = cutlass.Int32(0)
    if valid:
        idx_stride = cutlass.Int64(cast("Any", idx.layout).stride[0])
        raw = cutlass.Int64(
            cast("Any", idx.iterator + cutlass.Int64(global_slot) * idx_stride).load()
        )
        if cutlass.const_expr(index_div > 1):
            # Exact floor division matching ``torch.div(slot, topk, rounding_mode="floor")``.
            raw = raw // cutlass.Int64(index_div)
        if cutlass.const_expr(has_keep):
            keep_stride = cutlass.Int64(cast("Any", keep_tensor.layout).stride[0])
            ev = cutlass.Int64(
                cast(
                    "Any",
                    keep_tensor.iterator + cutlass.Int64(global_slot) * keep_stride,
                ).load()
            )
            if ev >= cutlass.Int64(keep_bound):
                valid = cutlass.Boolean(False)
        if raw < cutlass.Int64(0) or raw >= cutlass.Int64(x_rows):
            valid = cutlass.Boolean(False)
        row = cutlass.Int32(raw) if valid else cutlass.Int32(0)
    return row, valid
