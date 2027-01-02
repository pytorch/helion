"""General-purpose PTX primitive emitter: one table row per inline-asm wrapper.

Device helper.  ``ptx_op`` builds the ``@dsl_user_op`` wrapper of one PTX
instruction from a table row -- the asm text, the DSL coercion of each
operand (which fixes the constraint letter) and the result kinds -- so the
primitives several runtime modules used to carry as byte-identical copies
are declared once.  Each runtime module re-exports the rows it renders under
the old name, so generated kernels (``_helion_warp_mma.stg_b32``,
``_helion_mma_dag.sts_v4_f32``, ``_helion_flash_rowmma.lds_v2_f32``, ...)
are unchanged, and a kernel's disk-cache fingerprint follows this file
through the rows' ``__module__`` (``helion.runtime.cute.source_dependencies``).

The traced MLIR of a row is a function of its asm string, constraint string,
side-effect flag, operand coercions and result wrappers only, so a row and the
hand-written wrapper it replaces lower identically.  Rows are declared as
plain ``name = ptx_op(...)`` assignments (no loops or ``globals()``) so the
standalone exporter can copy them by name.

Not every wrapper is a row: the ones that bake a Python argument into the asm
text (``ldg_f32(nc=...)``, ``tma_store_wait_read(keep)``), pass their operands
in another order than the asm (``pack_bf16x2``, ``shfl_pick_b32``) or map a
pointer through ``mapa`` first (``device.sync``) stay hand-written.
"""

from __future__ import annotations

# Evaluable at runtime: the standalone exporter copies these definitions into
# a module without the future import.
from collections.abc import Callable  # noqa: TC003
from typing import Any
from typing import cast

import cutlass
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T
from cutlass.cutlass_dsl import dsl_user_op

from .sync import ASM_KW

# The inline-asm flags, defined once in ``device.sync`` (the common
# fingerprint set); the rows and the runtime modules read them from here.


class _PointerAddress:
    """Operand coercion of a ``cute.Pointer``: the asm operand is the
    pointer's ``toint`` address (32-bit in the shared window, 64-bit
    generic), traced the way the hand-written wrappers traced it."""

    def __init__(self, pointer: object) -> None:
        self.pointer = pointer

    def ir_value(self, *, loc: object = None, ip: object = None) -> object:
        address = cast("Any", self.pointer).toint(loc=loc, ip=ip)
        return address.ir_value(loc=loc, ip=ip)


class SharedPointer(_PointerAddress):
    """A ``cute.Pointer`` into shared memory (an ``r`` operand)."""


class GlobalPointer(_PointerAddress):
    """A ``cute.Pointer`` into global memory (an ``l`` operand)."""


# DSL coercion of an operand -> its inline-asm constraint letter.
_CONSTRAINT: dict[type, str] = {
    cutlass.Int32: "r",
    cutlass.Uint32: "r",
    cutlass.Int64: "l",
    cutlass.Float32: "f",
    SharedPointer: "r",
    GlobalPointer: "l",
}

# Result wrapper -> MLIR element type.
_RESULT: dict[type, Callable[[], object]] = {
    cutlass.Int32: T.i32,
    cutlass.Uint32: T.i32,
    cutlass.Int64: T.i64,
    cutlass.Float32: T.f32,
}


def words(result: object, count: int, *, loc: object, ip: object) -> tuple[object, ...]:
    """The ``count`` i32 members of an inline-asm result struct as Uint32."""
    return tuple(
        cutlass.Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip))
        for i in range(count)
    )


def floats(
    result: object, count: int, *, loc: object, ip: object
) -> tuple[object, ...]:
    """The ``count`` f32 members of an inline-asm result struct as Float32."""
    return tuple(
        cutlass.Float32(llvm.extractvalue(T.f32(), result, [i], loc=loc, ip=ip))
        for i in range(count)
    )


def ptx_op(
    name: str,
    asm: str,
    ins: tuple[type, ...],
    outs: tuple[type, ...] = (),
    *,
    side_effects: bool,
    memory: bool,
    doc: str,
) -> Callable[..., object]:
    """Build the ``@dsl_user_op`` wrapper of one PTX instruction.

    ``ins`` are the DSL types the positional operands are coerced to (in asm
    operand order after the results); ``outs`` the result wrappers: none (the
    row returns None), one (the row returns that scalar) or several (returned
    as a tuple, unpacked from the asm's result struct); ``memory`` appends the
    ``~{memory}`` clobber.  A row takes its operands positionally:
    ``inspect.signature`` of a row is ``(*operands, loc=None, ip=None)``, not
    the parameter names of the hand-written wrapper it replaced.
    """
    constraints = [f"={_CONSTRAINT[kind]}" for kind in outs]
    constraints.extend(_CONSTRAINT[kind] for kind in ins)
    if memory:
        constraints.append("~{memory}")
    constraint_string = ",".join(constraints)
    element_types = [_RESULT[kind] for kind in outs]

    def op(*operands: object, loc: object = None, ip: object = None) -> object:
        values = [
            kind(operand).ir_value(loc=loc, ip=ip)
            for kind, operand in zip(ins, operands, strict=True)
        ]
        if not outs:
            result_type = None
        elif len(outs) == 1:
            result_type = element_types[0]()
        else:
            result_type = llvm.StructType.get_literal(  # pyrefly: ignore[missing-attribute]
                [element_type() for element_type in element_types]
            )
        result = llvm.inline_asm(
            result_type,
            values,
            asm,
            constraint_string,
            has_side_effects=side_effects,
            loc=loc,
            ip=ip,
            **ASM_KW,
        )
        if not outs:
            return None
        if len(outs) == 1:
            return outs[0](result)
        return tuple(
            kind(llvm.extractvalue(element_type(), result, [i], loc=loc, ip=ip))
            for i, (kind, element_type) in enumerate(
                zip(outs, element_types, strict=True)
            )
        )

    op.__name__ = op.__qualname__ = name
    op.__doc__ = doc
    return dsl_user_op(op)


# ---- shared memory ---------------------------------------------------------

lds_f32 = ptx_op(
    "lds_f32",
    "ld.shared.f32 $0, [$1];",
    (cutlass.Int32,),
    (cutlass.Float32,),
    side_effects=True,
    memory=True,
    doc="``ld.shared.f32``: one fp32 value.",
)

lds_s32 = ptx_op(
    "lds_s32",
    "ld.shared.s32 $0, [$1];",
    (cutlass.Int32,),
    (cutlass.Int32,),
    side_effects=True,
    memory=True,
    doc="``ld.shared.s32``: one int32 value.",
)

lds_volatile_s32 = ptx_op(
    "lds_volatile_s32",
    "ld.volatile.shared.s32 $0, [$1];",
    (cutlass.Int32,),
    (cutlass.Int32,),
    side_effects=True,
    memory=True,
    doc=(
        "``ld.volatile.shared.s32``: one int32 value another thread of the "
        "CTA may be writing (a polled progress word).  A plain ``ld.shared`` "
        "in a polling loop is loop-invariant to ptxas, which then drops the "
        "loop: the poll passes at once."
    ),
)

lds_b32 = ptx_op(
    "lds_b32",
    "ld.shared.b32 $0, [$1];",
    (cutlass.Int32,),
    (cutlass.Uint32,),
    side_effects=True,
    memory=True,
    doc=(
        "``ld.shared.b32``: one 4-byte word (a packed 16-bit element pair of "
        "a staged tile read at the lane's fragment coordinates)."
    ),
)

lds_v2_f32 = ptx_op(
    "lds_v2_f32",
    "ld.shared.v2.f32 {$0, $1}, [$2];",
    (cutlass.Int32,),
    (cutlass.Float32, cutlass.Float32),
    side_effects=True,
    memory=True,
    doc="``ld.shared.v2.f32``: two consecutive fp32 words (8-byte aligned).",
)

lds_v4_f32 = ptx_op(
    "lds_v4_f32",
    "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
    (cutlass.Int32,),
    (cutlass.Float32, cutlass.Float32, cutlass.Float32, cutlass.Float32),
    side_effects=True,
    memory=True,
    doc="``ld.shared.v4.f32``: one 16-byte packet of four fp32 values.",
)

lds_v2_b32 = ptx_op(
    "lds_v2_b32",
    "ld.shared.v2.b32 {$0, $1}, [$2];",
    (cutlass.Int32,),
    (cutlass.Uint32, cutlass.Uint32),
    side_effects=True,
    memory=True,
    doc="``ld.shared.v2.b32``: two 4-byte words (8-byte aligned).",
)

lds_v4_b32 = ptx_op(
    "lds_v4_b32",
    "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
    (cutlass.Int32,),
    (cutlass.Uint32, cutlass.Uint32, cutlass.Uint32, cutlass.Uint32),
    side_effects=True,
    memory=True,
    doc=(
        "``ld.shared.v4.b32``: one 16-byte packet (eight 16-bit elements, an "
        "MMA operand packet half) as four words."
    ),
)

lds_f16_as_f32 = ptx_op(
    "lds_f16_as_f32",
    "{ .reg .b16 h; ld.shared.b16 h, [$1]; cvt.f32.f16 $0, h; }",
    (cutlass.Int32,),
    (cutlass.Float32,),
    side_effects=True,
    memory=True,
    doc="``ld.shared.b16`` of an fp16 element, widened to fp32 (exact).",
)

lds_bf16_as_f32 = ptx_op(
    "lds_bf16_as_f32",
    "{ .reg .b16 h; ld.shared.b16 h, [$1]; cvt.f32.bf16 $0, h; }",
    (cutlass.Int32,),
    (cutlass.Float32,),
    side_effects=True,
    memory=True,
    doc="``ld.shared.b16`` of a bf16 element, widened to fp32 (exact).",
)

sts_f32 = ptx_op(
    "sts_f32",
    "st.shared.f32 [$0], $1;",
    (cutlass.Int32, cutlass.Float32),
    side_effects=True,
    memory=True,
    doc="``st.shared.f32`` of one fp32 value.",
)

sts_b32 = ptx_op(
    "sts_b32",
    "st.shared.b32 [$0], $1;",
    (cutlass.Int32, cutlass.Uint32),
    side_effects=True,
    memory=True,
    doc=(
        "``st.shared.b32``: one 4-byte word (a packed 16-bit element pair of "
        "a cooperatively computed operand tile)."
    ),
)

sts_b16 = ptx_op(
    "sts_b16",
    "{ .reg .b16 h; cvt.u16.u32 h, $1; st.shared.b16 [$0], h; }",
    (cutlass.Int32, cutlass.Uint32),
    side_effects=True,
    memory=True,
    doc=(
        "``st.shared.b16`` of the low half of a word: a packed int8 element "
        "pair of a cooperatively computed operand tile."
    ),
)

sts_v2_f32 = ptx_op(
    "sts_v2_f32",
    "st.shared.v2.f32 [$0], {$1, $2};",
    (cutlass.Int32, cutlass.Float32, cutlass.Float32),
    side_effects=True,
    memory=True,
    doc="``st.shared.v2.f32`` of two consecutive fp32 words (8-byte aligned).",
)

sts_v4_f32 = ptx_op(
    "sts_v4_f32",
    "st.shared.v4.f32 [$0], {$1, $2, $3, $4};",
    (cutlass.Int32, cutlass.Float32, cutlass.Float32, cutlass.Float32, cutlass.Float32),
    side_effects=True,
    memory=True,
    doc="``st.shared.v4.f32``: one 16-byte packet of four fp32 values.",
)

sts_v2_b32 = ptx_op(
    "sts_v2_b32",
    "st.shared.v2.b32 [$0], {$1, $2};",
    (cutlass.Int32, cutlass.Uint32, cutlass.Uint32),
    side_effects=True,
    memory=True,
    doc="``st.shared.v2.b32``: two 4-byte words (8-byte aligned).",
)

sts_v4_b32 = ptx_op(
    "sts_v4_b32",
    "st.shared.v4.b32 [$0], {$1, $2, $3, $4};",
    (cutlass.Int32, cutlass.Uint32, cutlass.Uint32, cutlass.Uint32, cutlass.Uint32),
    side_effects=True,
    memory=True,
    doc="``st.shared.v4.b32``: four 32-bit words (one 16-byte packet).",
)

ldmatrix_x2 = ptx_op(
    "ldmatrix_x2",
    "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {$0, $1}, [$2];",
    (cutlass.Int32,),
    (cutlass.Uint32, cutlass.Uint32),
    side_effects=True,
    memory=True,
    doc=(
        "``ldmatrix ... .x2``: two 8x8 b16 tiles whose row addresses lanes "
        "0-15 supply (the other lanes' addresses are ignored)."
    ),
)

ldmatrix_x2_trans = ptx_op(
    "ldmatrix_x2_trans",
    "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {$0, $1}, [$2];",
    (cutlass.Int32,),
    (cutlass.Uint32, cutlass.Uint32),
    side_effects=True,
    memory=True,
    doc=(
        "``ldmatrix ... .x2.trans``: two 8x8 b16 tiles whose row addresses "
        "lanes 0-15 supply (the other lanes' addresses are ignored); lane "
        "(g, c) receives rows 2c, 2c+1 of column g of each tile."
    ),
)

end_thread = ptx_op(
    "end_thread",
    "exit;",
    (),
    side_effects=True,
    memory=False,
    doc=(
        "End the calling thread.  No barrier waits for a thread that has ended, "
        "so a block may end some of its threads or all of them."
    ),
)

ldmatrix_x4 = ptx_op(
    "ldmatrix_x4",
    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0, $1, $2, $3}, [$4];",
    (cutlass.Int32,),
    (cutlass.Uint32, cutlass.Uint32, cutlass.Uint32, cutlass.Uint32),
    side_effects=True,
    memory=True,
    doc=(
        "``ldmatrix ... .x4``: four 8x8 b16 tiles, one row address per lane "
        "(lanes 8t..8t+7 address tile t); lane (g, c) receives columns 2c, "
        "2c+1 of row g of each tile."
    ),
)

ldmatrix_x4_trans = ptx_op(
    "ldmatrix_x4_trans",
    "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {$0, $1, $2, $3}, [$4];",
    (cutlass.Int32,),
    (cutlass.Uint32, cutlass.Uint32, cutlass.Uint32, cutlass.Uint32),
    side_effects=True,
    memory=True,
    doc=(
        "``ldmatrix ... .x4.trans``: four 8x8 b16 tiles transposed on the "
        "way into the registers; lane (g, c) receives rows 2c, 2c+1 of "
        "column g of each tile."
    ),
)


def _movmatrix_row(name: str, kind: type, doc: str) -> Callable[..., object]:
    """One ``movmatrix.sync.aligned.m8n8.trans.b16`` row per register word type."""
    return ptx_op(
        name,
        "movmatrix.sync.aligned.m8n8.trans.b16 $0, $1;",
        (kind,),
        (kind,),
        side_effects=False,
        memory=False,
        doc=doc,
    )


movmatrix_trans = _movmatrix_row(
    "movmatrix_trans",
    cutlass.Uint32,
    "``movmatrix.sync.aligned.m8n8.trans.b16``: transpose one 8x8 16-bit "
    "tile held in the mma C/A fragment layout (lane (g, c) holds row g, "
    "columns 2c, 2c+1), yielding the mma B fragment of the transposed tile.",
)

movmatrix_b16 = _movmatrix_row(
    "movmatrix_b16",
    cutlass.Int32,
    "Transpose one 8x8 b16 register matrix (the recurrences' signed word).",
)

# ---- global memory ---------------------------------------------------------

stg_b32 = ptx_op(
    "stg_b32",
    "st.global.b32 [$0], $1;",
    (cutlass.Int64, cutlass.Uint32),
    side_effects=True,
    memory=True,
    doc="``st.global.b32``: one 4-byte word (a packed 16-bit pair).",
)

stg_lo_b16 = ptx_op(
    "stg_lo_b16",
    "{ .reg .b16 h; cvt.u16.u32 h, $1; st.global.b16 [$0], h; }",
    (cutlass.Int64, cutlass.Uint32),
    side_effects=True,
    memory=True,
    doc="The low 16 bits of a word stored (2-byte aligned).",
)

stg_f32 = ptx_op(
    "stg_f32",
    "st.global.f32 [$0], $1;",
    (cutlass.Int64, cutlass.Float32),
    side_effects=True,
    memory=True,
    doc="``st.global.f32`` of one fp32 value.",
)

stg_f16 = ptx_op(
    "stg_f16",
    "{ .reg .b16 h; cvt.rn.f16.f32 h, $1; st.global.b16 [$0], h; }",
    (cutlass.Int64, cutlass.Float32),
    side_effects=True,
    memory=True,
    doc="One fp32 value rounded (RN) to fp16 and stored (2-byte aligned).",
)

copy_s2g_b16 = ptx_op(
    "copy_s2g_b16",
    "{ .reg .b16 h; ld.shared.b16 h, [$1]; st.global.b16 [$0], h; }",
    (cutlass.Int64, cutlass.Int32),
    side_effects=True,
    memory=True,
    doc="One 16-bit element copied from shared to global memory (2-byte aligned).",
)

copy_s2g_b32 = ptx_op(
    "copy_s2g_b32",
    "{ .reg .b32 w; ld.shared.b32 w, [$1]; st.global.b32 [$0], w; }",
    (cutlass.Int64, cutlass.Int32),
    side_effects=True,
    memory=True,
    doc="One 4-byte element copied from shared to global memory.",
)

stg_bf16 = ptx_op(
    "stg_bf16",
    "{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; st.global.b16 [$0], h; }",
    (cutlass.Int64, cutlass.Float32),
    side_effects=True,
    memory=True,
    doc="One fp32 value rounded (RN) to bf16 and stored (2-byte aligned).",
)

stg_e4m3 = ptx_op(
    "stg_e4m3",
    "{ .reg .b16 h; cvt.rn.satfinite.e4m3x2.f32 h, $1, $1; st.global.b8 [$0], h; }",
    (cutlass.Int64, cutlass.Float32),
    side_effects=True,
    memory=True,
    doc=(
        "One fp32 value rounded (RN, finite values saturated, as "
        "``cutlass.Float8E4M3FN(x)`` converts it) to fp8 e4m3 and stored."
    ),
)

stg_cs_f32 = ptx_op(
    "stg_cs_f32",
    "st.global.cs.f32 [$0], $1;",
    (cutlass.Int64, cutlass.Float32),
    side_effects=True,
    memory=True,
    doc=(
        "``st.global.cs.f32`` of one fp32 value: ``stg_f32`` with the "
        "streaming cache operator (evict-first), for an output written once."
    ),
)

stg_cs_bf16 = ptx_op(
    "stg_cs_bf16",
    "{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; st.global.cs.b16 [$0], h; }",
    (cutlass.Int64, cutlass.Float32),
    side_effects=True,
    memory=True,
    doc=(
        "One fp32 value rounded (RN) to bf16 and stored with the streaming "
        "cache operator (``st.global.cs``, evict-first): the bits "
        "``stg_bf16`` and the DSL's cast and store write, for an output "
        "written once."
    ),
)

stg_v2_f32 = ptx_op(
    "stg_v2_f32",
    "st.global.v2.f32 [$0], {$1, $2};",
    (cutlass.Int64, cutlass.Float32, cutlass.Float32),
    side_effects=True,
    memory=True,
    doc="``st.global.v2.f32``: two consecutive fp32 values (8-byte aligned).",
)

stg_v4_f32 = ptx_op(
    "stg_v4_f32",
    "st.global.v4.f32 [$0], {$1, $2, $3, $4};",
    (cutlass.Int64, cutlass.Float32, cutlass.Float32, cutlass.Float32, cutlass.Float32),
    side_effects=True,
    memory=True,
    doc="``st.global.v4.f32``: four consecutive fp32 values (16-byte aligned).",
)

stg_v2_b32 = ptx_op(
    "stg_v2_b32",
    "st.global.v2.b32 [$0], {$1, $2};",
    (cutlass.Int64, cutlass.Uint32, cutlass.Uint32),
    side_effects=True,
    memory=True,
    doc="``st.global.v2.b32``: two 4-byte words (8-byte aligned; four 16-bit values).",
)

stg_v4_b32 = ptx_op(
    "stg_v4_b32",
    "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
    (cutlass.Int64, cutlass.Uint32, cutlass.Uint32, cutlass.Uint32, cutlass.Uint32),
    side_effects=True,
    memory=True,
    doc="``st.global.v4.b32``: one 16-byte packet of four words (eight 16-bit values).",
)

ldg_s64 = ptx_op(
    "ldg_s64",
    "ld.global.s64 $0, [$1];",
    (cutlass.Int64,),
    (cutlass.Int64,),
    side_effects=True,
    memory=True,
    doc=(
        "``ld.global.s64``: one int64 value (a loop bound read from a table "
        "of chunk offsets)."
    ),
)

ldcg_f32 = ptx_op(
    "ldcg_f32",
    "ld.global.cg.f32 $0, [$1];",
    (cutlass.Int64,),
    (cutlass.Float32,),
    side_effects=True,
    memory=True,
    doc=(
        "``ld.global.cg.f32``: the fp32 at the address from L2 (another "
        "CTA's partial; never a stale L1 line)."
    ),
)

ldcg_v2_f32 = ptx_op(
    "ldcg_v2_f32",
    "ld.global.cg.v2.f32 {$0, $1}, [$2];",
    (cutlass.Int64,),
    (cutlass.Float32, cutlass.Float32),
    side_effects=True,
    memory=True,
    doc=(
        "``ld.global.cg.v2.f32``: two consecutive fp32 values from L2 "
        "(another CTA's partial; 8-byte aligned)."
    ),
)

ldcg_v4_f32 = ptx_op(
    "ldcg_v4_f32",
    "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];",
    (cutlass.Int64,),
    (cutlass.Float32, cutlass.Float32, cutlass.Float32, cutlass.Float32),
    side_effects=True,
    memory=True,
    doc=(
        "``ld.global.cg.v4.f32``: four consecutive fp32 values from L2 "
        "(another CTA's partial; 16-byte aligned)."
    ),
)

ldg_nc_b32 = ptx_op(
    "ldg_nc_b32",
    "ld.global.nc.b32 $0, [$1];",
    (cutlass.Int64,),
    (cutlass.Uint32,),
    side_effects=False,
    memory=False,
    doc=(
        "``ld.global.nc.b32``: one word of a tensor the kernel never writes, "
        "through the read-only data cache (pure)."
    ),
)

# The predicated loads of a ragged root tile: a false ``pred`` (an Int32, 0
# out of bounds) reads nothing and yields zero (the frontend's masked-value
# model: a padded element loads as 0).

ldg_f32_pred = ptx_op(
    "ldg_f32_pred",
    "{ .reg .pred p; setp.ne.s32 p, $2, 0; mov.f32 $0, 0f00000000; "
    "@p ld.global.f32 $0, [$1]; }",
    (cutlass.Int64, cutlass.Int32),
    (cutlass.Float32,),
    side_effects=True,
    memory=True,
    doc="``ld.global.f32`` under ``pred`` (0.0 when it is 0).",
)

ldg_s32_pred = ptx_op(
    "ldg_s32_pred",
    "{ .reg .pred p; setp.ne.s32 p, $2, 0; mov.s32 $0, 0; @p ld.global.s32 $0, [$1]; }",
    (cutlass.Int64, cutlass.Int32),
    (cutlass.Int32,),
    side_effects=True,
    memory=True,
    doc="``ld.global.s32`` under ``pred`` (0 when it is 0).",
)

ldg_s8_pred = ptx_op(
    "ldg_s8_pred",
    "{ .reg .pred p; setp.ne.s32 p, $2, 0; mov.s32 $0, 0; @p ld.global.s8 $0, [$1]; }",
    (cutlass.Int64, cutlass.Int32),
    (cutlass.Int32,),
    side_effects=True,
    memory=True,
    doc="One signed byte widened to int32 under pred (zero when false).",
)

ldg_u8_pred = ptx_op(
    "ldg_u8_pred",
    "{ .reg .pred p; setp.ne.s32 p, $2, 0; mov.u32 $0, 0; @p ld.global.u8 $0, [$1]; }",
    (cutlass.Int64, cutlass.Int32),
    (cutlass.Uint32,),
    side_effects=True,
    memory=True,
    doc="One unsigned byte widened to uint32 under pred (zero when false).",
)

ldg_b32_pred = ptx_op(
    "ldg_b32_pred",
    "{ .reg .pred p; setp.ne.s32 p, $2, 0; mov.b32 $0, 0; @p ld.global.b32 $0, [$1]; }",
    (cutlass.Int64, cutlass.Int32),
    (cutlass.Uint32,),
    side_effects=True,
    memory=True,
    doc="``ld.global.b32`` under ``pred`` (0 when it is 0: a pair of 16-bit zeros).",
)

ldg_v2_f32_pred = ptx_op(
    "ldg_v2_f32_pred",
    "{ .reg .pred p; setp.ne.s32 p, $3, 0; mov.f32 $0, 0f00000000; "
    "mov.f32 $1, 0f00000000; @p ld.global.v2.f32 {$0, $1}, [$2]; }",
    (cutlass.Int64, cutlass.Int32),
    (cutlass.Float32, cutlass.Float32),
    side_effects=True,
    memory=True,
    doc="``ld.global.v2.f32`` under ``pred`` (two zeros when it is 0).",
)


mask_range_u4_b16 = ptx_op(
    "mask_range_u4_b16",
    "{ .reg .pred p0, p1, q0, q1; .reg .b32 m0, m1; "
    "setp.le.s32 p0, $8, 0; setp.gt.s32 q0, $9, 0; and.pred p0, p0, q0; "
    "setp.le.s32 p1, $8, 1; setp.gt.s32 q1, $9, 1; and.pred p1, p1, q1; "
    "selp.b32 m0, 0x0000ffff, 0, p0; selp.b32 m1, 0xffff0000, 0, p1; "
    "or.b32 m0, m0, m1; and.b32 $0, $4, m0; "
    "setp.le.s32 p0, $8, 2; setp.gt.s32 q0, $9, 2; and.pred p0, p0, q0; "
    "setp.le.s32 p1, $8, 3; setp.gt.s32 q1, $9, 3; and.pred p1, p1, q1; "
    "selp.b32 m0, 0x0000ffff, 0, p0; selp.b32 m1, 0xffff0000, 0, p1; "
    "or.b32 m0, m0, m1; and.b32 $1, $5, m0; "
    "setp.le.s32 p0, $8, 4; setp.gt.s32 q0, $9, 4; and.pred p0, p0, q0; "
    "setp.le.s32 p1, $8, 5; setp.gt.s32 q1, $9, 5; and.pred p1, p1, q1; "
    "selp.b32 m0, 0x0000ffff, 0, p0; selp.b32 m1, 0xffff0000, 0, p1; "
    "or.b32 m0, m0, m1; and.b32 $2, $6, m0; "
    "setp.le.s32 p0, $8, 6; setp.gt.s32 q0, $9, 6; and.pred p0, p0, q0; "
    "setp.le.s32 p1, $8, 7; setp.gt.s32 q1, $9, 7; and.pred p1, p1, q1; "
    "selp.b32 m0, 0x0000ffff, 0, p0; selp.b32 m1, 0xffff0000, 0, p1; "
    "or.b32 m0, m0, m1; and.b32 $3, $7, m0; }",
    (
        cutlass.Uint32,
        cutlass.Uint32,
        cutlass.Uint32,
        cutlass.Uint32,
        cutlass.Int32,
        cutlass.Int32,
    ),
    (cutlass.Uint32, cutlass.Uint32, cutlass.Uint32, cutlass.Uint32),
    side_effects=False,
    memory=False,
    doc=(
        "Bitwise keep 16-bit lanes ``lo <= lane < hi`` and zero all others to "
        "exact IEEE ``+0.0`` (``0x0000``), eliminating ``0 * inf = NaN`` on "
        "shifted TMA boundary K-tiles."
    ),
)

mask_bool_zero_true_u4_b16 = ptx_op(
    "mask_bool_zero_true_u4_b16",
    "{ .reg .b32 h0, h1, k0, k1, k2, k3; "
    "and.b32 h0, $8, 0x7f7f7f7f; add.u32 h0, h0, 0x7f7f7f7f; or.b32 h0, h0, $8; "
    "and.b32 h1, $9, 0x7f7f7f7f; add.u32 h1, h1, 0x7f7f7f7f; or.b32 h1, h1, $9; "
    "prmt.b32 k0, h0, 0, 0x9988; prmt.b32 k1, h0, 0, 0xbbaa; "
    "prmt.b32 k2, h1, 0, 0x9988; prmt.b32 k3, h1, 0, 0xbbaa; "
    "lop3.b32 $0, $4, k0, 0, 0x30; lop3.b32 $1, $5, k1, 0, 0x30; "
    "lop3.b32 $2, $6, k2, 0, 0x30; lop3.b32 $3, $7, k3, 0, 0x30; }",
    (
        cutlass.Uint32,
        cutlass.Uint32,
        cutlass.Uint32,
        cutlass.Uint32,
        cutlass.Uint32,
        cutlass.Uint32,
    ),
    (cutlass.Uint32, cutlass.Uint32, cutlass.Uint32, cutlass.Uint32),
    side_effects=False,
    memory=False,
    doc=(
        "Bit-exact ``where(mask_u8 != 0, 0.0, x_b16)`` over 8 packed 16-bit "
        "floats and 8 bool bytes using SWAR non-zero detection, sign-extending "
        "``prmt.b32`` and ``lop3.b32`` (``x & ~mask``)."
    ),
)

mask_bool_zero_false_u4_b16 = ptx_op(
    "mask_bool_zero_false_u4_b16",
    "{ .reg .b32 h0, h1, k0, k1, k2, k3; "
    "and.b32 h0, $8, 0x7f7f7f7f; add.u32 h0, h0, 0x7f7f7f7f; or.b32 h0, h0, $8; "
    "and.b32 h1, $9, 0x7f7f7f7f; add.u32 h1, h1, 0x7f7f7f7f; or.b32 h1, h1, $9; "
    "prmt.b32 k0, h0, 0, 0x9988; prmt.b32 k1, h0, 0, 0xbbaa; "
    "prmt.b32 k2, h1, 0, 0x9988; prmt.b32 k3, h1, 0, 0xbbaa; "
    "and.b32 $0, $4, k0; and.b32 $1, $5, k1; "
    "and.b32 $2, $6, k2; and.b32 $3, $7, k3; }",
    (
        cutlass.Uint32,
        cutlass.Uint32,
        cutlass.Uint32,
        cutlass.Uint32,
        cutlass.Uint32,
        cutlass.Uint32,
    ),
    (cutlass.Uint32, cutlass.Uint32, cutlass.Uint32, cutlass.Uint32),
    side_effects=False,
    memory=False,
    doc=(
        "Bit-exact ``where(mask_u8 != 0, x_b16, 0.0)`` over 8 packed 16-bit "
        "floats and 8 bool bytes using SWAR non-zero detection, sign-extending "
        "``prmt.b32`` and ``and.b32``."
    ),
)

ldg_f16_as_f32_pred = ptx_op(
    "ldg_f16_as_f32_pred",
    "{ .reg .pred p; .reg .b16 h; setp.ne.s32 p, $2, 0; mov.b16 h, 0; "
    "@p ld.global.b16 h, [$1]; cvt.f32.f16 $0, h; }",
    (cutlass.Int64, cutlass.Int32),
    (cutlass.Float32,),
    side_effects=True,
    memory=True,
    doc="One fp16 element widened to fp32 under ``pred`` (0.0 when it is 0).",
)

ldg_bf16_as_f32_pred = ptx_op(
    "ldg_bf16_as_f32_pred",
    "{ .reg .pred p; .reg .b16 h; setp.ne.s32 p, $2, 0; mov.b16 h, 0; "
    "@p ld.global.b16 h, [$1]; cvt.f32.bf16 $0, h; }",
    (cutlass.Int64, cutlass.Int32),
    (cutlass.Float32,),
    side_effects=True,
    memory=True,
    doc="One bf16 element widened to fp32 under ``pred`` (0.0 when it is 0).",
)

prefetch_global_l2 = ptx_op(
    "prefetch_global_l2",
    "prefetch.global.L2 [$0];",
    (GlobalPointer,),
    side_effects=True,
    memory=False,
    doc="``prefetch.global.L2`` of the line holding the global pointer.",
)

store_u32x4_if_valid = ptx_op(
    "store_u32x4_if_valid",
    "{ .reg .pred valid; setp.lt.u64 valid, $5, $6; "
    "@valid st.global.L1::no_allocate.v4.u32 [$0], {$1, $2, $3, $4}; }",
    (
        GlobalPointer,
        cutlass.Uint32,
        cutlass.Uint32,
        cutlass.Uint32,
        cutlass.Uint32,
        cutlass.Int64,
        cutlass.Int64,
    ),
    side_effects=True,
    memory=False,
    doc=(
        "Store four packed words at the global pointer only when their slot "
        "``state_index`` is below ``state_size``."
    ),
)

# ---- cp.async --------------------------------------------------------------

cp_async_4 = ptx_op(
    "cp_async_4",
    "cp.async.ca.shared.global [$0], [$1], 4;",
    (cutlass.Int32, cutlass.Int64),
    side_effects=True,
    memory=True,
    doc=(
        "``cp.async.ca.shared.global`` of one 4-byte word (a side-load "
        "element or a pair of 16-bit ones) into a per-thread shared slot."
    ),
)

cp_async_4_pred = ptx_op(
    "cp_async_4_pred",
    "{ .reg .pred p; setp.ne.s32 p, $2, 0; "
    "@p cp.async.ca.shared.global [$0], [$1], 4; }",
    (cutlass.Int32, cutlass.Int64, cutlass.Int32),
    side_effects=True,
    memory=True,
    doc="``cp_async_4`` under ``pred`` (no copy when it is 0).",
)

cp_async_4_zfill = ptx_op(
    "cp_async_4_zfill",
    "cp.async.ca.shared.global [$0], [$1], 4, $2;",
    (cutlass.Int32, cutlass.Int64, cutlass.Int32),
    side_effects=True,
    memory=True,
    doc=(
        "``cp.async.ca.shared.global`` of one 4-byte word reading "
        "``src_bytes`` (4 or 0) bytes from global memory: at 0 the word is "
        "zero-filled and nothing is read."
    ),
)

cp_async_16_ca = ptx_op(
    "cp_async_16_ca",
    "cp.async.ca.shared.global [$0], [$1], 16;",
    (cutlass.Int32, cutlass.Int64),
    side_effects=True,
    memory=True,
    doc="``cp.async.ca.shared.global`` of one 16-byte packet (L1-allocating).",
)

cp_async_16 = ptx_op(
    "cp_async_16",
    "cp.async.cg.shared.global [$0], [$1], 16;",
    (cutlass.Int32, cutlass.Int64),
    side_effects=True,
    memory=True,
    doc="``cp.async.cg.shared.global`` of one 16-byte packet (L2 only).",
)

cp_async_16_zfill = ptx_op(
    "cp_async_16_zfill",
    "cp.async.cg.shared.global [$0], [$1], 16, $2;",
    (cutlass.Int32, cutlass.Int64, cutlass.Int32),
    side_effects=True,
    memory=True,
    doc=(
        "``cp.async.cg.shared.global`` of one 16-byte packet reading "
        "``src_bytes`` (16 or 0) bytes from global memory and zero-filling "
        "the rest: a masked row costs no global read."
    ),
)

cp_async_8_zfill = ptx_op(
    "cp_async_8_zfill",
    "cp.async.ca.shared.global [$0], [$1], 8, $2;",
    (cutlass.Int32, cutlass.Int64, cutlass.Int32),
    side_effects=True,
    memory=True,
    doc=(
        "``cp.async.ca.shared.global`` of one 8-byte packet (both addresses 8-byte aligned) reading ``src_bytes`` "
        "(8 or 0) bytes from global memory and zero-filling the rest: a masked row costs no global read. (``.cg`` "
        "copies 16-byte packets only.)"
    ),
)

# The hinted packet forms are the ones ``helion.runtime.cute.sass_check``
# verifies after assembly: the CuTe DSL's assembler (cutlass-dsl 4.7.0) has
# encoded a hinted LDGSTS whose shared address it split into the
# ``[R + UR + imm]`` form with the descriptor and address-offset fields
# colliding (an illegal instruction at launch), so a kernel that emits them
# declares the check and the launcher refuses the kernel when its SASS may do
# that (see ``cute_mma_dag_codegen.emit_issue_tile``).

cp_async_16_l2 = ptx_op(
    "cp_async_16_l2",
    "cp.async.cg.shared.global.L2::cache_hint [$0], [$1], 16, $2;",
    (cutlass.Int32, cutlass.Int64, cutlass.Int64),
    side_effects=True,
    memory=True,
    doc=(
        "``cp.async.cg.shared.global.L2::cache_hint`` of one 16-byte packet "
        "under the L2 cache policy word (``l2_policy_evict_last`` / "
        "``l2_policy_evict_first``)."
    ),
)

cp_async_16_l2_zfill = ptx_op(
    "cp_async_16_l2_zfill",
    "cp.async.cg.shared.global.L2::cache_hint [$0], [$1], 16, $2, $3;",
    (cutlass.Int32, cutlass.Int64, cutlass.Int32, cutlass.Int64),
    side_effects=True,
    memory=True,
    doc=(
        "``cp_async_16_zfill`` under an L2 cache policy word: the bytes past "
        "``src_bytes`` (0 or 16) are zero-filled; at 0 nothing is read."
    ),
)

l2_policy_evict_last = ptx_op(
    "l2_policy_evict_last",
    "createpolicy.fractional.L2::evict_last.b64 $0, 1.0;",
    (),
    (cutlass.Int64,),
    side_effects=True,
    memory=False,
    doc=(
        "``createpolicy.fractional.L2::evict_last``: the cache-policy word of "
        "hinted operand packets (``cp_async_16_l2``) and TMA loads. Callers "
        "may reuse the word across multiple issues."
    ),
)

l2_policy_evict_first = ptx_op(
    "l2_policy_evict_first",
    "createpolicy.fractional.L2::evict_first.b64 $0, 1.0;",
    (),
    (cutlass.Int64,),
    side_effects=True,
    memory=False,
    doc=(
        "``createpolicy.fractional.L2::evict_first``: the cache-policy word of "
        "streamed operand packets read once, and of a balanced launch's "
        "partial stores."
    ),
)

bulk_reduce_add_f32 = ptx_op(
    "bulk_reduce_add_f32",
    "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [$0], [$1], $2;",
    (cutlass.Int64, cutlass.Int32, cutlass.Int32),
    side_effects=True,
    memory=True,
    doc=(
        "``cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32``: one "
        "bulk-group reduce-add of ``size`` contiguous bytes (a multiple of 16) "
        "of fp32 from shared into global memory, issued by one thread; "
        "completion through ``cp.async.bulk.commit_group`` / ``wait_group``."
    ),
)

# ---- tensor maps (TMA) -----------------------------------------------------

fence_tensormap_acquire = ptx_op(
    "fence_tensormap_acquire",
    "fence.proxy.tensormap::generic.acquire.gpu [$0], 128;",
    (cutlass.Int64,),
    side_effects=True,
    memory=False,
    doc=(
        "Publish a host-written tensor map to the tensormap proxy: the "
        "descriptor is written by the host and read by the TMA unit through "
        "a different proxy, so the kernel acquires it before first use."
    ),
)

tma_load_3d = ptx_op(
    "tma_load_3d",
    "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
    " [$0], [$1, {$3, $4, $5}], [$2];",
    (
        SharedPointer,
        cutlass.Int64,
        SharedPointer,
        cutlass.Int32,
        cutlass.Int32,
        cutlass.Int32,
    ),
    side_effects=True,
    memory=False,
    doc="Issue one global-to-shared 3D TMA load (smem, descriptor, mbarrier, c0..c2).",
)

tma_load_4d = ptx_op(
    "tma_load_4d",
    "cp.async.bulk.tensor.4d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
    " [$0], [$1, {$3, $4, $5, $6}], [$2];",
    (
        SharedPointer,
        cutlass.Int64,
        SharedPointer,
        cutlass.Int32,
        cutlass.Int32,
        cutlass.Int32,
        cutlass.Int32,
    ),
    side_effects=True,
    memory=False,
    doc="One ``cp.async.bulk.tensor.4d`` box, global to shared (smem, descriptor, mbarrier, c0..c3).",
)

tma_store_3d = ptx_op(
    "tma_store_3d",
    "cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group"
    " [$0, {$2, $3, $4}], [$1];",
    (cutlass.Int64, SharedPointer, cutlass.Int32, cutlass.Int32, cutlass.Int32),
    side_effects=True,
    memory=False,
    doc="Issue one shared-to-global 3D TMA store (descriptor, smem, c0..c2).",
)

tma_store_commit_group = ptx_op(
    "tma_store_commit_group",
    "cp.async.bulk.commit_group;",
    (),
    side_effects=True,
    memory=False,
    doc="Close the current bulk-store group.",
)

# ---- conversions -----------------------------------------------------------

# The asm text is the row-MMA runtime's spelling; the warp-MMA copy it also
# replaces differed by whitespace only (the fp16 warp_mma GEMM and mma_dag
# kernels compile to byte-identical cubins with either spelling).
unpack_f16x2 = ptx_op(
    "unpack_f16x2",
    "{.reg .b16 lo, hi; mov.b32 {lo, hi}, $2; cvt.f32.f16 $0, lo; cvt.f32.f16 $1, hi;}",
    (cutlass.Uint32,),
    (cutlass.Float32, cutlass.Float32),
    side_effects=False,
    memory=False,
    doc="The two f16 halves of a word (low half first) widened to fp32 (exact).",
)

splat_f16x2 = ptx_op(
    "splat_f16x2",
    "{.reg .b16 h; cvt.rn.f16.f32 h, $1; mov.b32 $0, {h, h};}",
    (cutlass.Float32,),
    (cutlass.Uint32,),
    side_effects=False,
    memory=False,
    doc="The fp32 value rounded to f16 (round to nearest even) in both halves of a word.",
)

# The W4A8 weight decode (``sm120_block_scaled_entry``, "vec" pre-pass).
scale_e2m1x8_to_e4m3x8 = ptx_op(
    "scale_e2m1x8_to_e4m3x8",
    "{.reg .b8 b0, b1, b2, b3; .reg .b32 h0, h1, h2, h3; .reg .b16 e0, e1, e2, e3;"
    " mov.b32 {b0, b1, b2, b3}, $2;"
    " cvt.rn.f16x2.e2m1x2 h0, b0; cvt.rn.f16x2.e2m1x2 h1, b1;"
    " cvt.rn.f16x2.e2m1x2 h2, b2; cvt.rn.f16x2.e2m1x2 h3, b3;"
    " mul.rn.f16x2 h0, h0, $3; mul.rn.f16x2 h1, h1, $3;"
    " mul.rn.f16x2 h2, h2, $3; mul.rn.f16x2 h3, h3, $3;"
    " cvt.rn.satfinite.e4m3x2.f16x2 e0, h0; cvt.rn.satfinite.e4m3x2.f16x2 e1, h1;"
    " cvt.rn.satfinite.e4m3x2.f16x2 e2, h2; cvt.rn.satfinite.e4m3x2.f16x2 e3, h3;"
    " mov.b32 $0, {e0, e1}; mov.b32 $1, {e2, e3};}",
    (cutlass.Uint32, cutlass.Uint32),
    (cutlass.Uint32, cutlass.Uint32),
    side_effects=False,
    memory=False,
    doc=(
        "Eight E2M1 codes (one word, low nibble first) times an f16x2 "
        "multiplier: widened to f16 (exact), multiplied (``mul.rn.f16x2``) and "
        "rounded to E4M3 (``cvt.rn.satfinite``), the eight bytes in order in "
        "two words."
    ),
)

f32_bits = ptx_op(
    "f32_bits",
    "mov.b32 $0, $1;",
    (cutlass.Float32,),
    (cutlass.Uint32,),
    side_effects=False,
    memory=False,
    doc=(
        "``mov.b32``: the bit pattern of an fp32 value (an operand word that "
        "``round_tf32`` takes)."
    ),
)

bits_f32 = ptx_op(
    "bits_f32",
    "mov.b32 $0, $1;",
    (cutlass.Uint32,),
    (cutlass.Float32,),
    side_effects=False,
    memory=False,
    doc="``mov.b32``: the fp32 value of a 32-bit word (a packet's element).",
)

round_bf16_f32 = ptx_op(
    "round_bf16_f32",
    "{ .reg .b32 w; cvt.rn.bf16x2.f32 w, $1, $1; and.b32 w, w, 0xffff0000; mov.b32 $0, w; }",
    (cutlass.Float32,),
    (cutlass.Float32,),
    side_effects=False,
    memory=False,
    doc=(
        "The value rounded to bf16 (round to nearest even) and widened back "
        "to fp32: the bits of ``float32(bfloat16(value))``.  "
        "``cvt.rn.bf16x2.f32`` of the value with itself puts the rounded "
        "half-word in the high half (``F2FP.BF16.F32.PACK_AB``, an FMA-pipe "
        "instruction) and the mask is the exact widening; the scalar "
        "``cvt.rn.bf16.f32`` the DSL's cast emits runs on the conversion "
        "unit (``F2F``, the MIO queue) and its widening is a shift behind it."
    ),
)

add_bf16x2 = ptx_op(
    "add_bf16x2",
    "add.rn.bf16x2 $0, $1, $2;",
    (cutlass.Int32, cutlass.Int32),
    (cutlass.Int32,),
    side_effects=False,
    memory=False,
    doc="Packed BF16 add of two b32 registers, rounding each sum.",
)

mul_bf16x2 = ptx_op(
    "mul_bf16x2",
    "mul.rn.bf16x2 $0, $1, $2;",
    (cutlass.Int32, cutlass.Int32),
    (cutlass.Int32,),
    side_effects=False,
    memory=False,
    doc="Packed BF16 multiply of two b32 registers, rounding each product.",
)

sub_bf16x2 = ptx_op(
    "sub_bf16x2",
    "sub.rn.bf16x2 $0, $1, $2;",
    (cutlass.Int32, cutlass.Int32),
    (cutlass.Int32,),
    side_effects=False,
    memory=False,
    doc=(
        "Packed BF16 subtract of two b32 registers, rounding each difference: "
        "both operands already BF16, the exact difference is representable, "
        "so one ``sub.rn`` reproduces the ``BF16(V - X)`` boundary for two "
        "values at once."
    ),
)

# ---- packed fp32 arithmetic (sm_100) ---------------------------------------

# ``cute.math.exp`` of an fp32 value lowers to libdevice's ``__nv_expf``
# (CUDA 13): ``t = sat(fma.rn(x, log2(e)/252, 0.5))``, ``n = fma.rm(t, 252,
# 12582913)``, ``r = fma.rn(x, log2(e)_lo, fma.rn(x, log2(e)_hi, -(n -
# 12583039)))``, then ``exp = ex2.approx.ftz(r) * (n << 23)``.  This row runs
# it on two values with the packed forms of its FMAs and its subtraction
# (``fma.rm.f32x2`` rounds each lane as ``fma.rm.f32`` does; ``-(n - c)`` is
# spelled ``c - n``, equal under round-to-nearest).  The saturating FMA has
# no packed form and the ex2 and the shift are scalar.  The final product is
# left to the caller as a plain multiply, so NVVM contracts it into a
# following add exactly as it contracts the scalar exp's own product.
exp_f32x2_parts = ptx_op(
    "exp_f32x2_parts",
    "{.reg .f32 t0, t1, n0, n1, r0, r1, c1, half, k252, kmag, kpos, l2e, c2;"
    " .reg .b64 x, t, n, nt, r, kk252, kkmag, kkpos, ll2e, cc2;"
    " mov.b32 c1, 0f3BBB989D; mov.b32 half, 0f3F000000;"
    " mov.b32 k252, 0f437C0000; mov.b32 kmag, 0f4B400001;"
    " mov.b32 kpos, 0f4B40007F; mov.b32 l2e, 0f3FB8AA3B; mov.b32 c2, 0f32A57060;"
    " fma.rn.f32 t0, $4, c1, half; cvt.sat.f32.f32 t0, t0;"
    " fma.rn.f32 t1, $5, c1, half; cvt.sat.f32.f32 t1, t1;"
    " mov.b64 t, {t0, t1}; mov.b64 x, {$4, $5};"
    " mov.b64 kk252, {k252, k252}; mov.b64 kkmag, {kmag, kmag};"
    " mov.b64 kkpos, {kpos, kpos}; mov.b64 ll2e, {l2e, l2e}; mov.b64 cc2, {c2, c2};"
    " fma.rm.f32x2 n, t, kk252, kkmag; sub.rn.f32x2 nt, kkpos, n;"
    " fma.rn.f32x2 r, x, ll2e, nt; fma.rn.f32x2 r, x, cc2, r;"
    " mov.b64 {n0, n1}, n; shl.b32 $2, n0, 23; shl.b32 $3, n1, 23;"
    " mov.b64 {r0, r1}, r; ex2.approx.ftz.f32 $0, r0; ex2.approx.ftz.f32 $1, r1;}",
    (cutlass.Float32, cutlass.Float32),
    (cutlass.Float32, cutlass.Float32, cutlass.Float32, cutlass.Float32),
    side_effects=False,
    memory=False,
    doc=(
        "``(p0, p1, s0, s1)`` with ``p_i * s_i`` bit-identical to "
        "``cute.math.exp(x_i)``: ``__nv_expf`` of two values, its FMAs and "
        "subtraction packed, the final product left to the caller."
    ),
)

# ``exact_division.exact_div_fast_f32`` of two dividends over one divisor:
# ``q = RN(a*y)``, ``r = RN(a - b*q)`` (``fma(q, -b, a)``, the same value as
# its ``fma(-q, b, a)``) and ``RN(q + r*y)``, each lane rounded as the scalar
# helper rounds it.  The scalar ``a * y`` is never contracted: both of its
# readers are FMAs.
exact_div_fast_f32x2 = ptx_op(
    "exact_div_fast_f32x2",
    "{.reg .f32 nb; .reg .b64 a, yy, nbb, q, e, r;"
    " neg.f32 nb, $4; mov.b64 a, {$2, $3};"
    " mov.b64 yy, {$5, $5}; mov.b64 nbb, {nb, nb};"
    " mul.rn.f32x2 q, a, yy; fma.rn.f32x2 e, q, nbb, a;"
    " fma.rn.f32x2 r, e, yy, q; mov.b64 {$0, $1}, r;}",
    (cutlass.Float32, cutlass.Float32, cutlass.Float32, cutlass.Float32),
    (cutlass.Float32, cutlass.Float32),
    side_effects=False,
    memory=False,
    doc=(
        "``(exact_div_fast_f32(a0, b, y), exact_div_fast_f32(a1, b, y))`` "
        "with packed instructions."
    ),
)

# ---- packed half-precision extrema (sm_80) ---------------------------------

# Half by half: a NaN half gives the canonical NaN half, -0.0 orders below
# +0.0 in either operand order (as ``cute.arch.fmax`` / ``fmin`` with
# ``nan=True`` order fp32 values), and subnormal halves are kept.
max_nan_bf16x2 = ptx_op(
    "max_nan_bf16x2",
    "max.NaN.bf16x2 $0, $1, $2;",
    (cutlass.Uint32, cutlass.Uint32),
    (cutlass.Uint32,),
    side_effects=False,
    memory=False,
    doc="Packed NaN-propagating maximum of the bf16 halves of two words.",
)

min_nan_bf16x2 = ptx_op(
    "min_nan_bf16x2",
    "min.NaN.bf16x2 $0, $1, $2;",
    (cutlass.Uint32, cutlass.Uint32),
    (cutlass.Uint32,),
    side_effects=False,
    memory=False,
    doc="Packed NaN-propagating minimum of the bf16 halves of two words.",
)

max_nan_f16x2 = ptx_op(
    "max_nan_f16x2",
    "max.NaN.f16x2 $0, $1, $2;",
    (cutlass.Uint32, cutlass.Uint32),
    (cutlass.Uint32,),
    side_effects=False,
    memory=False,
    doc="Packed NaN-propagating maximum of the f16 halves of two words.",
)

min_nan_f16x2 = ptx_op(
    "min_nan_f16x2",
    "min.NaN.f16x2 $0, $1, $2;",
    (cutlass.Uint32, cutlass.Uint32),
    (cutlass.Uint32,),
    side_effects=False,
    memory=False,
    doc="Packed NaN-propagating minimum of the f16 halves of two words.",
)

# ---- predicated selects ----------------------------------------------------

mask_key_after = ptx_op(
    "mask_key_after",
    "{.reg .pred p; setp.gt.s32 p, $2, $3; selp.f32 $0, 0fFF800000, $1, p;}",
    (cutlass.Float32, cutlass.Int32, cutlass.Int32),
    (cutlass.Float32,),
    side_effects=False,
    memory=False,
    doc="``-inf if key > query else value``: the causal mask of one score.",
)

finite_or_zero = ptx_op(
    "finite_or_zero",
    "{.reg .pred p; setp.eq.f32 p, $1, 0fFF800000; selp.f32 $0, 0f00000000, $1, p;}",
    (cutlass.Float32,),
    (cutlass.Float32,),
    side_effects=False,
    memory=False,
    doc="``0.0 if value == -inf else value`` (a fully masked row's maximum).",
)

sel_ge_f32 = ptx_op(
    "sel_ge_f32",
    "{ .reg .pred p; setp.ge.s32 p, $1, $2; selp.f32 $0, $3, $4, p; }",
    (cutlass.Int32, cutlass.Int32, cutlass.Float32, cutlass.Float32),
    (cutlass.Float32,),
    side_effects=False,
    memory=False,
    doc="``x if a >= b else y`` (``setp`` + ``selp``): the inclusive triangular mask.",
)

sel_gt_f32 = ptx_op(
    "sel_gt_f32",
    "{ .reg .pred p; setp.gt.s32 p, $1, $2; selp.f32 $0, $3, $4, p; }",
    (cutlass.Int32, cutlass.Int32, cutlass.Float32, cutlass.Float32),
    (cutlass.Float32,),
    side_effects=False,
    memory=False,
    doc="``x if a > b else y``: the strict triangular mask.",
)

sel_le_f32 = ptx_op(
    "sel_le_f32",
    "{ .reg .pred p; setp.le.s32 p, $1, $2; selp.f32 $0, $3, $4, p; }",
    (cutlass.Int32, cutlass.Int32, cutlass.Float32, cutlass.Float32),
    (cutlass.Float32,),
    side_effects=False,
    memory=False,
    doc="``x if a <= b else y``.",
)

sel_lt_f32 = ptx_op(
    "sel_lt_f32",
    "{ .reg .pred p; setp.lt.s32 p, $1, $2; selp.f32 $0, $3, $4, p; }",
    (cutlass.Int32, cutlass.Int32, cutlass.Float32, cutlass.Float32),
    (cutlass.Float32,),
    side_effects=False,
    memory=False,
    doc="``x if a < b else y``.",
)

sel_eq_f32 = ptx_op(
    "sel_eq_f32",
    "{ .reg .pred p; setp.eq.s32 p, $1, $2; selp.f32 $0, $3, $4, p; }",
    (cutlass.Int32, cutlass.Int32, cutlass.Float32, cutlass.Float32),
    (cutlass.Float32,),
    side_effects=False,
    memory=False,
    doc="``x if a == b else y``.",
)

sel_ne_f32 = ptx_op(
    "sel_ne_f32",
    "{ .reg .pred p; setp.ne.s32 p, $1, $2; selp.f32 $0, $3, $4, p; }",
    (cutlass.Int32, cutlass.Int32, cutlass.Float32, cutlass.Float32),
    (cutlass.Float32,),
    side_effects=False,
    memory=False,
    doc="``x if a != b else y``.",
)

# ---- warp shuffles ---------------------------------------------------------

shfl_up_add_f32 = ptx_op(
    "shfl_up_add_f32",
    "{.reg .f32 t; .reg .pred p; "
    "shfl.sync.up.b32 t|p, $1, $2, 0x0, 0xffffffff; "
    "@p add.f32 $0, $1, t; @!p mov.f32 $0, $1;}",
    (cutlass.Float32, cutlass.Int32),
    (cutlass.Float32,),
    side_effects=True,
    memory=False,
    doc=(
        "``value + value_of(lane - delta)``, the lanes below ``delta`` keeping "
        "``value`` (``shfl.sync.up`` and an add under its in-range predicate): "
        "one step of an inclusive prefix sum over the lanes ``delta`` apart.  "
        "Every lane must take part."
    ),
)

shfl_down_add_f32 = ptx_op(
    "shfl_down_add_f32",
    "{.reg .f32 t; .reg .pred p; "
    "shfl.sync.down.b32 t|p, $1, $2, 0x1f, 0xffffffff; "
    "@p add.f32 $0, $1, t; @!p mov.f32 $0, $1;}",
    (cutlass.Float32, cutlass.Int32),
    (cutlass.Float32,),
    side_effects=True,
    memory=False,
    doc=(
        "``value + value_of(lane + delta)``, the lanes within ``delta`` of the "
        "top keeping ``value``: one step of a reversed inclusive prefix sum."
    ),
)

# ---- mma.sync --------------------------------------------------------------

mma_e4m3 = ptx_op(
    "mma_e4m3",
    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
    "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
    (
        cutlass.Uint32,
        cutlass.Uint32,
        cutlass.Uint32,
        cutlass.Uint32,
        cutlass.Uint32,
        cutlass.Uint32,
        cutlass.Float32,
        cutlass.Float32,
        cutlass.Float32,
        cutlass.Float32,
    ),
    (cutlass.Float32, cutlass.Float32, cutlass.Float32, cutlass.Float32),
    side_effects=False,
    memory=False,
    doc=(
        "``mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32``: lane (g, c) "
        "supplies four e4m3 of rows g / g+8 at k 4c..4c+3 (a0 / a1) and "
        "16+4c.. (a2 / a3), column g of B at the same k (b0 / b1)."
    ),
)

mma_tf32 = ptx_op(
    "mma_tf32",
    "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
    "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
    (
        cutlass.Uint32,
        cutlass.Uint32,
        cutlass.Uint32,
        cutlass.Uint32,
        cutlass.Uint32,
        cutlass.Uint32,
        cutlass.Float32,
        cutlass.Float32,
        cutlass.Float32,
        cutlass.Float32,
    ),
    (cutlass.Float32, cutlass.Float32, cutlass.Float32, cutlass.Float32),
    side_effects=False,
    memory=False,
    doc=(
        "``mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32``: lane (g, c) "
        "supplies A rows g / g+8 at k c (a0 / a1) and k c+4 (a2 / a3), column "
        "g of B at the same k (b0 / b1), as fp32 bit patterns the tensor core "
        "truncates to tf32: ``round_tf32`` rounds them first."
    ),
)

mma_s8 = ptx_op(
    "mma_s8",
    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
    "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
    (
        cutlass.Uint32,
        cutlass.Uint32,
        cutlass.Uint32,
        cutlass.Uint32,
        cutlass.Uint32,
        cutlass.Uint32,
        cutlass.Int32,
        cutlass.Int32,
        cutlass.Int32,
        cutlass.Int32,
    ),
    (cutlass.Int32, cutlass.Int32, cutlass.Int32, cutlass.Int32),
    side_effects=False,
    memory=False,
    doc=(
        "``mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32``: the signed int8 "
        "MMA with int32 accumulators, wrapping a running sum that leaves the "
        "int32 range as torch's int32 matmul, the scalar int32 path and the "
        "generic warp atom (``warp_int8_mma``) do (no ``.satfinite``; RTX "
        "5080, int8 W4A8 linear 4096 x 6656 x 4096: 658 us either way). "
        "Its A / B registers hold four "
        "bytes each in the byte positions of the bf16 m16n8k16 atom's two "
        "halves (the same 32 bytes of K per row), so the ldmatrix words of a "
        "16-bit tile feed it unchanged."
    ),
)

pack_e4m3x2 = ptx_op(
    "pack_e4m3x2",
    "{ .reg .b16 h; cvt.rn.satfinite.e4m3x2.f32 h, $2, $1; cvt.u32.u16 $0, h; }",
    (cutlass.Float32, cutlass.Float32),
    (cutlass.Uint32,),
    side_effects=False,
    memory=False,
    doc=(
        "Two fp32 values rounded to fp8 e4m3 (``stg_e4m3``), the first in the "
        "low byte of the word's low half."
    ),
)

pack_e4m3x4 = ptx_op(
    "pack_e4m3x4",
    "{ .reg .b16 l, h; cvt.rn.satfinite.e4m3x2.f32 l, $2, $1; "
    "cvt.rn.satfinite.e4m3x2.f32 h, $4, $3; mov.b32 $0, {l, h}; }",
    (cutlass.Float32, cutlass.Float32, cutlass.Float32, cutlass.Float32),
    (cutlass.Uint32,),
    side_effects=False,
    memory=False,
    doc="Four fp32 values rounded to fp8 e4m3, the first in the low byte.",
)

pack_s8x4 = ptx_op(
    "pack_s8x4",
    "{ .reg .b32 t0, t1; prmt.b32 t0, $1, $2, 0x0040; prmt.b32 t1, $3, $4, 0x0040; "
    "prmt.b32 $0, t0, t1, 0x5410; }",
    (cutlass.Int32, cutlass.Int32, cutlass.Int32, cutlass.Int32),
    (cutlass.Uint32,),
    side_effects=False,
    memory=False,
    doc=(
        "The low bytes of four registers packed into one word, the first in "
        "the low byte (four int8 elements of an operand tile row)."
    ),
)

round_tf32 = ptx_op(
    "round_tf32",
    "{ .reg .pred finite; .reg .f32 x; mov.b32 x, $1; abs.f32 x, x; "
    "setp.lt.f32 finite, x, 0f7F800000; mov.b32 $0, $1; @finite add.s32 $0, $1, 4096; }",
    (cutlass.Uint32,),
    (cutlass.Uint32,),
    side_effects=False,
    memory=False,
    doc=(
        "The word that ``mma_tf32`` reads as the tf32 number nearest to an fp32 value, "
        "ties away from zero: half a tf32 step is added to a finite word, and the MMA "
        "drops the low 13 bits. ``cvt.rna.tf32.f32`` clears them as well, one more "
        "instruction for a word that goes to shared memory."
    ),
)

tf32_split = ptx_op(
    "tf32_split",
    "{ .reg .b32 h; .reg .f32 r; cvt.rna.tf32.f32 h, $2; "
    "sub.f32 r, $2, h; mov.b32 $0, h; mov.b32 $1, r; }",
    (cutlass.Uint32,),
    (cutlass.Uint32, cutlass.Uint32),
    side_effects=False,
    memory=False,
    doc=(
        "The 3xTF32 split of an fp32 operand word: its tf32 head (rounded to "
        "nearest, ties away, as Triton's tf32 conversion) and the exact fp32 "
        "remainder, whose tf32 truncation the next MMA reads "
        "(``dot_precision='tf32x3'``)."
    ),
)

# ---- fences and global atomics ---------------------------------------------

fence_acq_rel_gpu = ptx_op(
    "fence_acq_rel_gpu",
    "fence.acq_rel.gpu;",
    (),
    side_effects=True,
    memory=True,
    doc=(
        "``fence.acq_rel.gpu``: this thread's (and, after a CTA barrier, the "
        "CTA's) prior global writes are ordered before its later releases."
    ),
)

ld_acquire_gpu_u32 = ptx_op(
    "ld_acquire_gpu_u32",
    "ld.acquire.gpu.global.u32 $0, [$1];",
    (cutlass.Int64,),
    (cutlass.Uint32,),
    side_effects=True,
    memory=True,
    doc=(
        "``ld.acquire.gpu`` of the u32 at the address (the peers' writes "
        "released before their arrivals are visible afterwards), unsigned."
    ),
)

atom_add_acq_rel_gpu_u32 = ptx_op(
    "atom_add_acq_rel_gpu_u32",
    "atom.add.acq_rel.gpu.global.u32 $0, [$1], $2;",
    (cutlass.Int64, cutlass.Uint32),
    (cutlass.Uint32,),
    side_effects=True,
    memory=True,
    doc=(
        "``atom.add.acq_rel.gpu`` on the u32 at the address: the value before "
        "the add. The arrival releases this thread's earlier writes and "
        "acquires those every earlier arrival released."
    ),
)

ld_relaxed_gpu_u32 = ptx_op(
    "ld_relaxed_gpu_u32",
    "ld.relaxed.gpu.global.u32 $0, [$1];",
    (cutlass.Int64,),
    (cutlass.Uint32,),
    side_effects=True,
    memory=True,
    doc=(
        "``ld.relaxed.gpu`` of the u32 at the address: an atomic read of a "
        "counter other CTAs add to, never served from a stale L1 line."
    ),
)

st_release_gpu_u32 = ptx_op(
    "st_release_gpu_u32",
    "st.release.gpu.global.u32 [$0], $1;",
    (cutlass.Int64, cutlass.Uint32),
    side_effects=True,
    memory=True,
    doc=(
        "``st.release.gpu`` of a u32 to the address (publishes this CTA's "
        "earlier global writes to peers that acquire this flag)."
    ),
)

st_relaxed_gpu_u32 = ptx_op(
    "st_relaxed_gpu_u32",
    "st.relaxed.gpu.global.u32 [$0], $1;",
    (cutlass.Int64, cutlass.Uint32),
    side_effects=True,
    memory=True,
    doc=(
        "``st.relaxed.gpu`` of a u32 to the address (resets a self-resetting "
        "synchronization word after every peer has arrived)."
    ),
)

ld_relaxed_gpu_f32 = ptx_op(
    "ld_relaxed_gpu_f32",
    "ld.relaxed.gpu.global.f32 $0, [$1];",
    (cutlass.Int64,),
    (cutlass.Float32,),
    side_effects=True,
    memory=True,
    doc=(
        "``ld.relaxed.gpu`` of one fp32 at the address (bypasses stale L1 "
        "after an acquire edge on a peer's published workspace)."
    ),
)

st_relaxed_gpu_f32 = ptx_op(
    "st_relaxed_gpu_f32",
    "st.relaxed.gpu.global.f32 [$0], $1;",
    (cutlass.Int64, cutlass.Float32),
    side_effects=True,
    memory=True,
    doc=(
        "``st.relaxed.gpu`` of one fp32 to the address (writes a workspace "
        "value published by a subsequent ``st.release.gpu``)."
    ),
)

atom_add_relaxed_gpu_u32 = ptx_op(
    "atom_add_relaxed_gpu_u32",
    "atom.add.relaxed.gpu.global.u32 $0, [$1], $2;",
    (cutlass.Int64, cutlass.Uint32),
    (cutlass.Uint32,),
    side_effects=True,
    memory=True,
    doc=(
        "``atom.add.relaxed.gpu`` on the u32 at the address: the value before "
        "the add.  It orders nothing but the adds themselves, so the thread "
        "does not wait for it until it reads the value."
    ),
)

st_relaxed_gpu_b64 = ptx_op(
    "st_relaxed_gpu_b64",
    "st.relaxed.gpu.global.b64 [$0], $1;",
    (cutlass.Int64, cutlass.Int64),
    side_effects=True,
    memory=True,
    doc=(
        "``st.relaxed.gpu`` of one 64-bit word: an atomic store other CTAs "
        "read with ``ld_relaxed_gpu_b64`` (a record that carries its own tag)."
    ),
)

ld_relaxed_gpu_b64 = ptx_op(
    "ld_relaxed_gpu_b64",
    "ld.relaxed.gpu.global.b64 $0, [$1];",
    (cutlass.Int64,),
    (cutlass.Int64,),
    side_effects=True,
    memory=True,
    doc=(
        "``ld.relaxed.gpu`` of one 64-bit word: an atomic read of a record "
        "another CTA stored whole, never served from a stale L1 line."
    ),
)

clock_u32 = ptx_op(
    "clock_u32",
    "mov.u32 $0, %clock;",
    (),
    (cutlass.Uint32,),
    side_effects=True,
    memory=False,
    doc=(
        "``%clock``: the SM's 32-bit cycle counter (it wraps silently).  A "
        "side effect, so that two reads are never folded into one."
    ),
)

stg_u32_l2 = ptx_op(
    "stg_u32_l2",
    "st.global.L2::cache_hint.u32 [$0], $1, $2;",
    (cutlass.Int64, cutlass.Uint32, cutlass.Int64),
    side_effects=True,
    memory=True,
    doc=(
        "``st.global.L2::cache_hint.u32``: one u32 (a counter no other thread "
        "still uses) under an L2 cache policy (``l2_policy_evict_last``)."
    ),
)

stg_f32_l2 = ptx_op(
    "stg_f32_l2",
    "st.global.L2::cache_hint.f32 [$0], $1, $2;",
    (cutlass.Int64, cutlass.Float32, cutlass.Int64),
    side_effects=True,
    memory=True,
    doc=(
        "``st.global.L2::cache_hint.f32``: ``stg_f32`` under an L2 cache "
        "policy word (``l2_policy_evict_last``), for an output whose lines "
        "should stay in L2."
    ),
)

stg_bf16_l2 = ptx_op(
    "stg_bf16_l2",
    (
        "{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; "
        "st.global.L2::cache_hint.b16 [$0], h, $2; }"
    ),
    (cutlass.Int64, cutlass.Float32, cutlass.Int64),
    side_effects=True,
    memory=True,
    doc=(
        "One fp32 value rounded (RN) to bf16 and stored under an L2 cache "
        "policy word (``l2_policy_evict_last``): the bits ``stg_bf16`` and "
        "the DSL's cast and store write, for an output whose lines should "
        "stay in L2."
    ),
)

stg_v2_f32_l2 = ptx_op(
    "stg_v2_f32_l2",
    "st.global.L2::cache_hint.v2.f32 [$0], {$1, $2}, $3;",
    (cutlass.Int64, cutlass.Float32, cutlass.Float32, cutlass.Int64),
    side_effects=True,
    memory=True,
    doc=(
        "``st.global.L2::cache_hint.v2.f32``: two consecutive fp32 values "
        "(8-byte aligned) under an L2 cache policy."
    ),
)

stg_v4_f32_l2 = ptx_op(
    "stg_v4_f32_l2",
    "st.global.L2::cache_hint.v4.f32 [$0], {$1, $2, $3, $4}, $5;",
    (
        cutlass.Int64,
        cutlass.Float32,
        cutlass.Float32,
        cutlass.Float32,
        cutlass.Float32,
        cutlass.Int64,
    ),
    side_effects=True,
    memory=True,
    doc=(
        "``st.global.L2::cache_hint.v4.f32``: four consecutive fp32 values "
        "(16-byte aligned) under an L2 cache policy."
    ),
)

cp_bulk_global_to_shared = ptx_op(
    "cp_bulk_global_to_shared",
    "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];",
    (SharedPointer, cutlass.Int64, cutlass.Int32, SharedPointer),
    side_effects=True,
    memory=True,
    doc=(
        "``cp.async.bulk`` of a contiguous byte range of global memory into "
        "this CTA's shared memory (smem, address, bytes, mbarrier): both "
        "16-byte aligned and the size a multiple of 16; the bytes complete "
        "on the mbarrier, which the issuer told to expect them."
    ),
)

round_f32x2_to_bf16_f32x2 = ptx_op(
    "round_f32x2_to_bf16_f32x2",
    (
        "{\n"
        ".reg .b32 p;\n"
        "cvt.rn.bf16x2.f32 p, $3, $2;\n"
        "shl.b32 $0, p, 16;\n"
        "and.b32 $1, p, 0xffff0000;\n"
        "}"
    ),
    (cutlass.Float32, cutlass.Float32),
    (cutlass.Float32, cutlass.Float32),
    side_effects=False,
    memory=False,
    doc=(
        "Round two fp32 values to bf16 (round-to-nearest-even) via "
        "``cvt.rn.bf16x2.f32`` and widen both back to fp32."
    ),
)

round_f32x2_to_fp16_f32x2 = ptx_op(
    "round_f32x2_to_fp16_f32x2",
    (
        "{\n"
        ".reg .b32 p;\n"
        ".reg .b16 h0, h1;\n"
        "cvt.rn.f16x2.f32 p, $3, $2;\n"
        "mov.b32 {h0, h1}, p;\n"
        "cvt.f32.f16 $0, h0;\n"
        "cvt.f32.f16 $1, h1;\n"
        "}"
    ),
    (cutlass.Float32, cutlass.Float32),
    (cutlass.Float32, cutlass.Float32),
    side_effects=False,
    memory=False,
    doc=(
        "Round two fp32 values to fp16 (round-to-nearest-even) via "
        "``cvt.rn.f16x2.f32`` and widen both back to fp32."
    ),
)

bf16x4_to_f32x4 = ptx_op(
    "bf16x4_to_f32x4",
    (
        "shl.b32 $0, $4, 16;\n"
        "and.b32 $1, $4, 0xffff0000;\n"
        "shl.b32 $2, $5, 16;\n"
        "and.b32 $3, $5, 0xffff0000;"
    ),
    (cutlass.Uint32, cutlass.Uint32),
    (cutlass.Float32, cutlass.Float32, cutlass.Float32, cutlass.Float32),
    side_effects=False,
    memory=False,
    doc="Unpack two little-endian bf16x2 words into four fp32 values.",
)

fp16x4_to_f32x4 = ptx_op(
    "fp16x4_to_f32x4",
    (
        "{\n"
        ".reg .b16 h0, h1, h2, h3;\n"
        "mov.b32 {h0, h1}, $4;\n"
        "mov.b32 {h2, h3}, $5;\n"
        "cvt.f32.f16 $0, h0;\n"
        "cvt.f32.f16 $1, h1;\n"
        "cvt.f32.f16 $2, h2;\n"
        "cvt.f32.f16 $3, h3;\n"
        "}"
    ),
    (cutlass.Uint32, cutlass.Uint32),
    (cutlass.Float32, cutlass.Float32, cutlass.Float32, cutlass.Float32),
    side_effects=False,
    memory=False,
    doc="Unpack two little-endian fp16x2 words into four fp32 values.",
)
