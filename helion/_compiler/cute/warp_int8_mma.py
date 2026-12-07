"""Warp-level signed INT8 MMA atom for CuTe codegen.

CuTe DSL's warp module has no integer operation, but its SM80 MMA atom type
covers PTX's integer ``mma.sync``: built from signed ``si8`` element types it
lowers to ``mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`` (the signless
``i8`` of ``cutlass.Int8.mlir_type`` would select the ``.u8`` instruction).
The atom's integer overflow mode is ``wrapped``: a running sum that leaves
the int32 range wraps, as torch's int32 matmul and the scalar int32 path do
(the type's default, ``satfinite``, clamps it, so a dot whose partial sums
overflow would differ even where its final sum fits).
"""

from __future__ import annotations

from dataclasses import dataclass

import cutlass
from cutlass._mlir import ir
import cutlass._mlir.dialects.cute_nvgpu as _cute_nvgpu_ir
from cutlass.cute.atom import Trait
from cutlass.cute.atom import make_atom
from cutlass.cute.core import _pack_shape
from cutlass.cute.nvgpu.warp.mma import WarpMmaOp

WARP_MMA_S8_SHAPE_MNK = (16, 8, 32)


class MmaS8Trait(Trait):
    pass


@dataclass(frozen=True)
class MmaS8Op(WarpMmaOp):
    """``mma.sync`` m16n8k32 on signed int8 A (K-major) and B (K-major), int32 C/D."""

    acc_dtype: type[cutlass.Numeric] = cutlass.Int32
    shape_mnk: tuple[int, int, int] = WARP_MMA_S8_SHAPE_MNK

    def _make_trait(
        self,
        *,
        loc: object = None,
        ip: object = None,
        **kwargs: object,
    ) -> MmaS8Trait:
        shape_mnk = _pack_shape(self.shape_mnk, loc=loc, ip=ip)
        signed_i8 = ir.IntegerType.get_signed(8)  # pyrefly: ignore[missing-attribute]
        ty = _cute_nvgpu_ir.MmaAtomSM80Type.get(  # pyrefly: ignore[missing-attribute]
            shape_mnk.type.attribute,
            signed_i8,
            signed_i8,
            self.acc_dtype.mlir_type,
            intOverflow=ir.Attribute.parse(  # pyrefly: ignore[missing-attribute]
                "#cute_nvgpu.mma_int_overflow<wrapped>"
            ),
        )
        return MmaS8Trait(make_atom(ty, loc=loc, ip=ip))

    def _verify_fragment_A(
        self,
        fragment: object,
        *,
        loc: object = None,
        ip: object = None,
    ) -> bool:
        return True

    def _verify_fragment_B(
        self,
        fragment: object,
        *,
        loc: object = None,
        ip: object = None,
    ) -> bool:
        return True
