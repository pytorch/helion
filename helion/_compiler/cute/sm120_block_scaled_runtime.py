"""SM120 native block-scaled GEMM: warp-level ``mma.sync ... block_scale`` fed by a TMA producer warp.

SM120 (RTX 50xx, RTX PRO Blackwell) has no tcgen05 and no TMEM.  Its block-scaled tensor-core instructions are
``mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale`` and ``m16n8k64 ... kind::mxf4nvf4.block_scale``
(SASS ``QMMA.SF``): each warp reads A, B and their scale factors from registers.  One persistent CTA per SM runs
three roles over the static persistent tile schedule:

* the producer (warp 8) copies each output tile's A / B K-tiles and their blocked scale factors by TMA into a
  ring of ``ab_stages`` shared-memory stages (``PipelineTmaAsync``);
* math warpgroups 0 and 1 take alternate output tiles.  A warpgroup reads a stage into registers (operands by
  ``ldmatrix``, scale factors by plain shared loads) one k-block ahead of its MMAs, then runs the epilogue mode
  (``Sm120Epilogue``) on its fp32 accumulators and stores the output tile by TMA from a ring of shared-memory
  subtiles (``PipelineTmaStore``).  A two-deep order barrier (``PipelineOrder``) alternates the two warpgroups'
  mainloops and, separately, their epilogues, so one warpgroup's epilogue runs under the other's mainloop and the
  shared output subtiles have one writer at a time.

Formats (the Helion plans that run here): MXFP8, E4M3 x E4M3 with UE8M0 scales per 32 K (``warp.MmaMXF8Op``),
and NVFP4, E2M1 x E2M1 with UE4M3 scales per 16 K (``warp.MmaMXF4NVF4Op``).  The operands are K-major
``[rows, K, 1]`` views and the output a row-major ``[M, N // fold, 1]`` view (``sm120_block_scaled_entry``); the
scale factors are the blocked layout of ``blockscaled_layout.tile_atom_to_shape_SF`` that the plan's preparation
writes into its workspace.  Partial M / N / K tiles are bounded by the TMA descriptors (zero fill on load,
clipped stores).
"""

from __future__ import annotations

from collections.abc import Callable  # noqa: TC003
from collections.abc import Sequence  # noqa: TC003
import dataclasses
from typing import Any
from typing import NamedTuple
from typing import cast

from cuda.bindings.driver import (  # pyrefly: ignore [missing-import]
    CUstream,  # noqa: TC002
)
import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.nvgpu import warp
from cutlass.cute.nvgpu import warpgroup
import cutlass.pipeline as pipeline
import cutlass.utils as utils
from cutlass.utils import blackwell_helpers
from cutlass.utils import blockscaled_layout
from cutlass.utils import hopper_helpers
from cutlass.utils.layout import LayoutEnum

# Warps 0-7 are the two math warpgroups, warp 8 the TMA producer.  The CTA is padded to whole warpgroups (warps
# 9-11 idle) because ``setmaxnreg`` moves registers per warpgroup: the producer warpgroup gives up registers so
# each math thread can hold its whole 128x128 fp32 accumulator tile.
_WARPGROUP_THREADS = 128
_PRODUCER_WARP = 8
_THREADS = 3 * _WARPGROUP_THREADS
_PRODUCER_REGISTERS = 40
_MATH_REGISTERS = 232
# Shared-memory output subtiles in flight per warpgroup.
_MAX_OUTPUT_STAGES = 4
_MAX_AB_STAGES = 8
# The epilogue's named barrier (barrier 0 is ``bar.sync``).  The two warpgroups' epilogues never overlap (order
# barrier), so they share it.
_EPILOGUE_BARRIER_ID = 1
# Alignment slack for the dynamic shared-memory base when sizing the stage ring.
_SHARED_SLACK = 1024


@dataclasses.dataclass(frozen=True)
class Sm120Schedule:
    """Launch and tile-scheduling options of one ``Sm120BlockScaledGemmKernel``.

    A constructor argument (never module state): the kernel traces lazily, at its entry's first compile, so
    every entry must carry its own options.  A new launch option is a field here, read through
    ``self.schedule`` in ``__call__`` / ``kernel``.
    """

    # ``PersistentTileSchedulerParams``: CTA-rasterization swizzle and order (True: along M).
    swizzle_size: int = 1
    raster_along_m: bool = True
    # Launch as a programmatic dependent of the preceding kernel on the stream (``use_pdl``): the TMA producer
    # warp waits on that grid (``griddepcontrol.wait``) before its first load, so the launch and the CTA prologue
    # overlap the preceding kernel's tail.  For an entry whose own preparation kernel calls
    # ``griddepcontrol.launch_dependents``; the GEMM reads nothing else that kernel writes.
    pdl: bool = False


class Sm120Epilogue:
    """The epilogue mode of ``Sm120BlockScaledGemmKernel``: how a tile's fp32 accumulators become output values.

    The GEMM call's ``epilogue_args`` (a tuple of the runtime values the mode reads: scalars, tensors) reach the
    hooks unchanged.  Per output tile the kernel calls ``scale_accumulators`` once, after the mainloop, then, per
    epilogue subtile, ``combine`` on ``fold`` fragments of accumulators: fragment ``f`` of the output subtile in
    column block ``e`` holds accumulator columns ``[(e * fold + f) * epi_n, (e * fold + f + 1) * epi_n)`` of the
    CTA tile, so the CTA's output tile is ``tile_n // fold`` columns wide (``fold = 2`` pairs adjacent column
    blocks, e.g. of a gate|up interleaved weight).  A mode subclasses this and overrides what it changes.  The
    hooks run while the kernel traces: Python loops over static extents unroll, and a hook with dynamic control
    flow is ``@cute.jit``.  ``test_cute_mxfp8_sm120`` runs a per-row scale, a per-column scale (``axis = 1``)
    and a ``fold = 2`` mode on SM120.
    """

    fold = 1

    def scale_accumulators(
        self,
        accumulators: cute.Tensor,
        thr_mma: cute.ThrMma,
        tile_coord_mnl: tuple[object, ...],
        tile_shape_mnk: tuple[int, int, int],
        epilogue_args: tuple[object, ...],
    ) -> None:
        """Whole-tile register work before the epilogue (e.g. a per-row scale, reading each accumulator's
        (m, n) tile coordinate from ``thr_mma.partition_C`` of an identity tensor); none by default."""

    def combine(
        self,
        fragments: list[cute.TensorSSA],
        epilogue_args: tuple[object, ...],
        c_dtype: type[cutlass.Numeric],
    ) -> cute.TensorSSA:
        """The output subtile, a TensorSSA of ``c_dtype``, from the ``fold`` fp32 fragments (TensorSSA)."""
        return fragments[0].to(c_dtype)


class Sm120AlphaEpilogue(Sm120Epilogue):
    """``acc * alpha`` with one fp32 scalar: ``epilogue_args == (alpha,)``."""

    def combine(
        self,
        fragments: list[cute.TensorSSA],
        epilogue_args: tuple[object, ...],
        c_dtype: type[cutlass.Numeric],
    ) -> cute.TensorSSA:
        alpha = cast("cutlass.Float32", epilogue_args[0])
        return (fragments[0] * alpha).to(c_dtype)


class Sm120VectorScaleEpilogue(Sm120Epilogue):
    """``(acc * vec[i]) * pts[0]``: ``epilogue_args == (vec, pts)``, an fp32 vector and a one-element fp32 tensor.

    ``vec`` scales the whole tile first, indexed by the accumulator's M coordinate (``axis = 0``: one value per
    output row) or N coordinate (``axis = 1``: one value per B row, the output column when ``fold == 1``); indices
    past the vector (a partial tile's padding rows or columns) read its last element.  ``pts[0]`` multiplies each
    subtile before the output conversion.  The NVFP4 activation scale ``g[m]`` and per-tensor scale is
    ``axis = 0``.
    """

    def __init__(self, axis: int = 0) -> None:
        self.axis = axis

    @cute.jit
    def scale_accumulators(
        self,
        accumulators: cute.Tensor,
        thr_mma: cute.ThrMma,
        tile_coord_mnl: tuple[object, ...],
        tile_shape_mnk: tuple[int, int, int],
        epilogue_args: tuple[object, ...],
    ) -> None:
        acc, vec = _dsl(accumulators), _dsl(epilogue_args[0])
        coordinates = _accumulator_coordinates(thr_mma, tile_shape_mnk)
        base = _dsl(tile_coord_mnl[self.axis]) * tile_shape_mnk[self.axis]
        last = cute.size(vec, mode=[0]) - 1
        for i in cutlass.range(cute.size(acc), unroll_full=True):
            acc[i] = acc[i] * vec[cutlass.min(base + coordinates[i][self.axis], last)]

    def combine(
        self,
        fragments: list[cute.TensorSSA],
        epilogue_args: tuple[object, ...],
        c_dtype: type[cutlass.Numeric],
    ) -> cute.TensorSSA:
        return (fragments[0] * _dsl(epilogue_args[1])[0]).to(c_dtype)


class Sm120ColumnScaleEpilogue(Sm120VectorScaleEpilogue):
    """``acc * vec[n]``: one fp32 value per B row (the output column), ``epilogue_args == (vec,)``.  The W4A8
    per-output-channel weight scale (``w4a8_sm120``)."""

    def __init__(self) -> None:
        super().__init__(axis=1)

    def combine(
        self,
        fragments: list[cute.TensorSSA],
        epilogue_args: tuple[object, ...],
        c_dtype: type[cutlass.Numeric],
    ) -> cute.TensorSSA:
        return fragments[0].to(c_dtype)


class Sm120RowColumnScaleEpilogue(Sm120Epilogue):
    """``(acc * vec[m]) * col_scale[n]``: ``epilogue_args == (vec, col_scale)``, an fp32 value per output row and
    one per output column (``fold == 1``: the B row), multiplied on the whole tile in that order, then the output
    conversion.  Indices past either vector (a partial tile's padding) read its last element.  The NVFP4 activation
    scale ``g[m]`` with a per-output-column scale, e.g. of a fused projection (``nvfp4_sm120``)."""

    @cute.jit
    def scale_accumulators(
        self,
        accumulators: cute.Tensor,
        thr_mma: cute.ThrMma,
        tile_coord_mnl: tuple[object, ...],
        tile_shape_mnk: tuple[int, int, int],
        epilogue_args: tuple[object, ...],
    ) -> None:
        acc = _dsl(accumulators)
        vec, col_scale = _dsl(epilogue_args)
        coordinates = _accumulator_coordinates(thr_mma, tile_shape_mnk)
        row_base = _dsl(tile_coord_mnl[0]) * tile_shape_mnk[0]
        column_base = _dsl(tile_coord_mnl[1]) * tile_shape_mnk[1]
        last = cute.size(vec, mode=[0]) - 1
        column_last = cute.size(col_scale, mode=[0]) - 1
        for i in cutlass.range(cute.size(acc), unroll_full=True):
            scaled = acc[i] * vec[cutlass.min(row_base + coordinates[i][0], last)]
            acc[i] = (
                scaled
                * col_scale[cutlass.min(column_base + coordinates[i][1], column_last)]
            )


class Sm120GateUpEpilogue(Sm120VectorScaleEpilogue):
    """The fused gate_up layer of an FFN over a gate|up weight interleaved by ``epi_n`` rows (``fold = 2``: the
    gate block of each pair is fragment 0, the up block fragment 1).  Both get the row-vector scale and ``pts[0]``
    and round to the output dtype; the output is ``round(round(gate / (1 + exp(-gate))) * up)``, the arithmetic
    in fp32.  ``epilogue_args == (vec, pts)``.
    """

    fold = 2

    def combine(
        self,
        fragments: list[cute.TensorSSA],
        epilogue_args: tuple[object, ...],
        c_dtype: type[cutlass.Numeric],
    ) -> cute.TensorSSA:
        pts = _dsl(epilogue_args[1])[0]
        return _silu_product(fragments[0] * pts, fragments[1] * pts, c_dtype)


class Sm120GateUpScalesEpilogue(Sm120GateUpEpilogue):
    """``Sm120GateUpEpilogue`` with a scale per weight half: ``gate = round((acc_gate * vec[m]) * gate_scale[r])``
    and ``up = round((acc_up * vec[m]) * up_scale[r])``, ``r`` the output column (the weight row within its half),
    then the same SiLU product.  ``epilogue_args == (vec, gate_scale, up_scale)``: ``gate_scale`` / ``up_scale``
    hold one fp32 value per output column, or one element (a per-tensor scale: indices clamp to the last
    element).  Both products run on the whole tile in ``scale_accumulators``, in that order (a per-row
    scale of the gate|up weight).  ``interleave`` is the gate|up interleave of the B view, the epilogue tile's N.
    """

    def __init__(self, interleave: int) -> None:
        super().__init__()
        self.interleave = interleave

    @cute.jit
    def scale_accumulators(
        self,
        accumulators: cute.Tensor,
        thr_mma: cute.ThrMma,
        tile_coord_mnl: tuple[object, ...],
        tile_shape_mnk: tuple[int, int, int],
        epilogue_args: tuple[object, ...],
    ) -> None:
        acc = _dsl(accumulators)
        vec, gate_scale, up_scale = _dsl(epilogue_args)
        coordinates = _accumulator_coordinates(thr_mma, tile_shape_mnk)
        row_base = _dsl(tile_coord_mnl[0]) * tile_shape_mnk[0]
        column_base = _dsl(tile_coord_mnl[1]) * tile_shape_mnk[1]
        last = cute.size(vec, mode=[0]) - 1
        gate_last = cute.size(gate_scale, mode=[0]) - 1
        up_last = cute.size(up_scale, mode=[0]) - 1
        for i in cutlass.range(cute.size(acc), unroll_full=True):
            # B view row ``v`` is row ``r`` of the gate half (even ``interleave`` blocks) or of the up half.
            v = column_base + coordinates[i][1]
            r = v // (2 * self.interleave) * self.interleave + v % self.interleave
            scaled = acc[i] * vec[cutlass.min(row_base + coordinates[i][0], last)]
            half_scale = (
                gate_scale[cutlass.min(r, gate_last)]
                if v // self.interleave % 2 == 0
                else up_scale[cutlass.min(r, up_last)]
            )
            acc[i] = scaled * half_scale

    def combine(
        self,
        fragments: list[cute.TensorSSA],
        epilogue_args: tuple[object, ...],
        c_dtype: type[cutlass.Numeric],
    ) -> cute.TensorSSA:
        return _silu_product(fragments[0], fragments[1], c_dtype)


def _dsl(value: object) -> Any:  # noqa: ANN401
    """A DSL value (a tensor, a dynamic integer) as ``Any``: Pyrefly types neither their indexing nor their
    arithmetic, which the epilogue hooks are made of."""
    return value


def _accumulator_coordinates(
    thr_mma: cute.ThrMma, tile_shape_mnk: tuple[int, int, int]
) -> Any:  # noqa: ANN401
    """This thread's accumulators' ``(m, n)`` coordinates within the CTA tile, laid out like the accumulators."""
    return thr_mma.partition_C(
        cute.make_identity_tensor(cute.slice_(tile_shape_mnk, (None, None, 0)))
    )


def _silu_product(
    gate: cute.TensorSSA, up: cute.TensorSSA, c_dtype: type[cutlass.Numeric]
) -> cute.TensorSSA:
    """The gate_up epilogues' output from the scaled gate and up accumulators: ``round(round(gate / (1 + exp(-gate)))
    * up)`` with ``gate`` and ``up`` first rounded to ``c_dtype``, the arithmetic in fp32 (the precise ``exp``; the
    division compiles as the launcher's division option says, ``div.full.f32`` unless ``cute_exact_division``).
    One copy: the per-tensor and scale-per-half modes must round alike, bit for bit."""
    gate = gate.to(c_dtype).to(cutlass.Float32)
    up = up.to(c_dtype).to(cutlass.Float32)
    act = (
        (gate / (1.0 + cute.math.exp(0.0 - gate, fastmath=False)))
        .to(c_dtype)
        .to(cutlass.Float32)
    )
    return (act * up).to(c_dtype)


def _block_scaled_mma(
    a_dtype: type[cutlass.Numeric],
    b_dtype: type[cutlass.Numeric],
    sf_dtype: type[cutlass.Numeric],
    sf_vec_size: int,
) -> tuple[Any, bool]:
    """The warp MMA of a format, and whether it is the ``kind::mxf8f6f4`` K=32 shape (else ``kind::mxf4nvf4``,
    K=64), which sets the tiled MMA's K permutation."""
    fmt = (a_dtype, b_dtype, sf_dtype, sf_vec_size)
    if fmt == (cutlass.Float8E4M3FN, cutlass.Float8E4M3FN, cutlass.Float8E8M0FNU, 32):
        return warp.MmaMXF8Op(a_dtype, cutlass.Float32, sf_dtype), True
    if fmt == (cutlass.Float4E2M1FN, cutlass.Float4E2M1FN, cutlass.Float8E4M3FN, 16):
        return warp.MmaMXF4NVF4Op(a_dtype, cutlass.Float32, sf_dtype), False
    raise ValueError(
        f"SM120 block-scaled GEMM: no warp MMA for {a_dtype} x {b_dtype} with {sf_dtype} scales per "
        f"{sf_vec_size}; MXFP8 (Float8E4M3FN, Float8E8M0FNU, 32) and NVFP4 (Float4E2M1FN, Float8E4M3FN, 16) run"
    )


def _round_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


class _Plan(NamedTuple):
    """The trace-time geometry of one GEMM: its tiled MMA, staged shared-memory layouts and stage counts."""

    tiled_mma: cute.TiledMma
    a_layout: cute.ComposedLayout
    b_layout: cute.ComposedLayout
    sfa_layout: cute.Layout
    sfb_layout: cute.Layout
    c_layout: cute.ComposedLayout
    ab_stages: int
    output_stages: int
    # TMA transaction bytes of one A / B / scale-factor stage.
    stage_bytes: int
    # Byte offsets into the kernel's one shared-memory block (``_SharedOffsets``) and its size.
    offsets: _SharedOffsets
    shared_bytes: int


class _SharedOffsets(NamedTuple):
    """Where each buffer sits in the kernel's shared-memory block: one allocation at static offsets, so every
    address is the block's base plus a constant."""

    stage_barriers: int
    order_barriers: int
    a: int
    b: int
    sfa: int
    sfb: int
    c: int


class _StageReads(NamedTuple):
    """One math thread's shared -> register copies of a stage: the tiled copies and their source / destination
    views (sources indexed ``[..., k_block, stage]``, destinations ``[..., k_block]``)."""

    a_copy: Any
    a_src: Any
    a_dst: Any
    b_copy: Any
    b_src: Any
    b_dst: Any
    sfa_copy: Any
    sfa_src: Any
    sfa_dst: Any
    sfb_copy: Any
    sfb_src: Any
    sfb_dst: Any


class Sm120BlockScaledGemmKernel:
    """The SM120 block-scaled GEMM ``C = epilogue(A * SFA @ (B * SFB).T)`` (see the module docstring).

    ``tile_shape_mnk`` is the CTA tile of the accumulators (M and N multiples of 128, K a multiple of four scale
    groups), ``epi_tile`` the output subtile the epilogue stores; ``epilogue`` and ``schedule`` are fixed per
    instance because the kernel traces lazily.  Called as ``gemm(a, b, sfa, sfb, c, epilogue_args, num_ctas,
    stream)`` with ``num_ctas`` the persistent grid's CTA count.
    """

    def __init__(
        self,
        acc_dtype: type[cutlass.Numeric],
        sf_vec_size: int,
        tile_shape_mnk: Sequence[int],
        epi_tile: Sequence[int],
        *,
        epilogue: Sm120Epilogue,
        schedule: Sm120Schedule,
    ) -> None:
        tile_m, tile_n, tile_k = tile_shape_mnk
        epi_m, epi_n = epi_tile
        fold = epilogue.fold
        if acc_dtype is not cutlass.Float32:
            raise ValueError("SM120 block-scaled GEMM: the MMAs accumulate in fp32")
        if sf_vec_size not in (16, 32):
            raise ValueError(
                f"SM120 block-scaled GEMM: scale vector size {sf_vec_size}"
            )
        if tile_m % 128 or tile_n % 128 or tile_k % (4 * sf_vec_size):
            raise ValueError(
                f"SM120 block-scaled GEMM: CTA tile {tuple(tile_shape_mnk)} (M and N multiples of 128, K of "
                f"{4 * sf_vec_size})"
            )
        if tile_n % (fold * epi_n) or tile_m % epi_m:
            raise ValueError(
                f"SM120 block-scaled GEMM: epilogue tile {tuple(epi_tile)} does not divide the "
                f"{tile_m}x{tile_n // fold} output tile"
            )
        self.acc_dtype = acc_dtype
        self.sf_vec_size = sf_vec_size
        self.tile_shape_mnk = (tile_m, tile_n, tile_k)
        self.epi_tile = (epi_m, epi_n)
        self.epilogue = epilogue
        self.schedule = schedule
        # The CTA's output tile: ``fold`` accumulator column blocks make one output column block.
        self.c_tile = (tile_m, tile_n // fold)
        self.threads_per_cta = _THREADS
        self.smem_capacity = cutlass.memory.get_smem_capacity_in_bytes("sm_120")

    def _plan(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        sfa: cute.Tensor,
        c: cute.Tensor,
    ) -> _Plan:
        """Check the operand views and size the GEMM: tiled MMA, layouts, stage ring (trace time)."""
        for name, tensor in (("a", a), ("b", b), ("c", c)):
            if LayoutEnum.from_tensor(tensor) != LayoutEnum.ROW_MAJOR:
                raise ValueError(
                    f"SM120 block-scaled GEMM: {name} must have a unit stride along its last mode"
                )
        if c.element_type.width != 16:
            # The epilogue's 16-bit ``stmatrix`` partition places 32-bit values in the wrong columns.
            raise ValueError(
                f"SM120 block-scaled GEMM: output dtype {c.element_type} (bf16 / fp16 only)"
            )
        tile_m, tile_n, tile_k = self.tile_shape_mnk
        epi_m, epi_n = self.epi_tile
        a_dtype, b_dtype, c_dtype = a.element_type, b.element_type, c.element_type
        sf_dtype = sfa.element_type
        mma_op, f8f6f4 = _block_scaled_mma(a_dtype, b_dtype, sf_dtype, self.sf_vec_size)
        # Four warps per warpgroup, 2 x 2 over the CTA tile; the permutation is the scale-factor-compatible
        # M / N / K tiling of the block-scaled MMA atom.
        tiled_mma = cute.make_tiled_mma(
            mma_op,
            cute.make_layout((2, 2, 1)),
            permutation_mnk=blackwell_helpers.get_permutation_mnk(
                self.tile_shape_mnk, self.sf_vec_size, f8f6f4
            ),
        )

        def operand_layout(
            dtype: type[cutlass.Numeric], rows: int, stages: int
        ) -> cute.ComposedLayout:
            atom = warpgroup.make_smem_layout_atom(
                hopper_helpers.get_smem_layout_atom(
                    LayoutEnum.ROW_MAJOR, dtype, tile_k
                ),
                dtype,
            )
            return cute.tile_to_shape(atom, (rows, tile_k, stages), order=(0, 1, 2))

        def output_layout(stages: int) -> cute.ComposedLayout:
            atom = warpgroup.make_smem_layout_atom(
                hopper_helpers.get_smem_layout_atom(
                    LayoutEnum.ROW_MAJOR, c_dtype, epi_n
                ),
                c_dtype,
            )
            return cute.tile_to_shape(atom, (epi_m, epi_n, stages), order=(0, 1, 2))

        def scale_layouts(stages: int) -> tuple[cute.Layout, cute.Layout]:
            return (
                blockscaled_layout.sm120_make_smem_layout_sfa(
                    tiled_mma, self.tile_shape_mnk, self.sf_vec_size, stages
                ),
                blockscaled_layout.sm120_make_smem_layout_sfb(
                    tiled_mma, self.tile_shape_mnk, self.sf_vec_size, stages
                ),
            )

        def stage_of(
            layout: cute.Layout | cute.ComposedLayout,
        ) -> cute.Layout | cute.ComposedLayout:
            return cute.slice_(layout, (None, None, 0))

        sfa_one, sfb_one = scale_layouts(1)
        a_bytes = cute.size_in_bytes(
            a_dtype, stage_of(operand_layout(a_dtype, tile_m, 1))
        )
        b_bytes = cute.size_in_bytes(
            b_dtype, stage_of(operand_layout(b_dtype, tile_n, 1))
        )
        sfa_bytes = cute.size_in_bytes(sf_dtype, stage_of(sfa_one))
        sfb_bytes = cute.size_in_bytes(sf_dtype, stage_of(sfb_one))
        output_stages = min(
            _MAX_OUTPUT_STAGES, (tile_m // epi_m) * (self.c_tile[1] // epi_n)
        )
        c_bytes = (
            cute.size_in_bytes(c_dtype, stage_of(output_layout(1))) * output_stages
        )

        def shared_block(stages: int) -> tuple[_SharedOffsets, int]:
            # Stage barriers, order barriers (depth 2 x 2 warpgroups), then the 1024-byte aligned swizzled buffers
            # (the swizzle reads address bits) and the scale factors.
            end = 8 * 2 * stages
            offsets = [0, end]
            end += 8 * 4
            for size, alignment in (
                (a_bytes * stages, 1024),
                (b_bytes * stages, 1024),
                (sfa_bytes * stages, 128),
                (sfb_bytes * stages, 128),
                (c_bytes, 1024),
            ):
                offsets.append(_round_up(end, alignment))
                end = offsets[-1] + size
            return _SharedOffsets(*offsets), end

        fitting = [
            stages
            for stages in range(2, _MAX_AB_STAGES + 1)
            if shared_block(stages)[1] + _SHARED_SLACK <= self.smem_capacity
        ]
        if not fitting:
            # One stage would serialize every load behind the MMAs that read the stage before it.
            raise ValueError(
                f"SM120 block-scaled GEMM: a {self.tile_shape_mnk} tile with {self.epi_tile} {c_dtype} "
                f"epilogue subtiles fits fewer than two A/B stages in {self.smem_capacity} bytes"
            )
        ab_stages = max(fitting)
        offsets, shared_bytes = shared_block(ab_stages)
        sfa_layout, sfb_layout = scale_layouts(ab_stages)
        return _Plan(
            tiled_mma,
            operand_layout(a_dtype, tile_m, ab_stages),
            operand_layout(b_dtype, tile_n, ab_stages),
            sfa_layout,
            sfb_layout,
            output_layout(output_stages),
            ab_stages,
            output_stages,
            a_bytes + b_bytes + sfa_bytes + sfb_bytes,
            offsets,
            shared_bytes,
        )

    @cute.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        sfa: cute.Tensor,
        sfb: cute.Tensor,
        c: cute.Tensor,
        # Unannotated: the DSL passes the epilogue's tuple of scalars and tensors as the values it holds.
        epilogue_args,  # noqa: ANN001
        num_ctas: cutlass.Constexpr,
        stream: CUstream,
    ) -> None:
        """Launch the GEMM: ``a`` [M, K, 1], ``b`` [N, K, 1], ``c`` [M, N // fold, 1], ``sfa`` / ``sfb`` the
        blocked scale factors (any layout over their storage; re-viewed here), on a persistent grid of at most
        ``num_ctas`` CTAs."""
        self.a_dtype = a.element_type
        self.b_dtype = b.element_type
        self.c_dtype = c.element_type
        self.sf_dtype = sfa.element_type
        plan = self._plan(a, b, sfa, c)
        self.ab_stages = plan.ab_stages
        self.output_stages = plan.output_stages
        self.stage_bytes = plan.stage_bytes
        self.shared_offsets = plan.offsets
        self.shared_bytes = plan.shared_bytes
        tile_m, tile_n, tile_k = self.tile_shape_mnk

        # The scale factors as ((atom, rest_rows), (atom, rest_k), l) views of their blocked storage.
        sfa_view = cute.make_tensor(
            sfa.iterator,
            blockscaled_layout.tile_atom_to_shape_SF(a.shape, self.sf_vec_size),
        )
        sfb_view = cute.make_tensor(
            sfb.iterator,
            blockscaled_layout.tile_atom_to_shape_SF(b.shape, self.sf_vec_size),
        )

        tma_a, tma_tensor_a = self._tma_load(a, plan.a_layout, (tile_m, tile_k))
        tma_b, tma_tensor_b = self._tma_load(b, plan.b_layout, (tile_n, tile_k))
        # The blocked scale factors move as 16-bit TMA elements.
        tma_sfa, tma_tensor_sfa = self._tma_load(
            sfa_view, plan.sfa_layout, (tile_m, tile_k), cutlass.Int16
        )
        tma_sfb, tma_tensor_sfb = self._tma_load(
            sfb_view, plan.sfb_layout, (tile_n, tile_k), cutlass.Int16
        )
        tma_c, tma_tensor_c = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            c,
            cute.slice_(plan.c_layout, (None, None, 0)),
            self.epi_tile,
        )

        tile_counts = (
            cute.ceil_div(cute.size(c, mode=[0]), self.c_tile[0]),
            cute.ceil_div(cute.size(c, mode=[1]), self.c_tile[1]),
            cute.size(c, mode=[2]),
        )
        scheduler_params = utils.PersistentTileSchedulerParams(
            tile_counts,
            (1, 1, 1),
            swizzle_size=self.schedule.swizzle_size,
            raster_along_m=self.schedule.raster_along_m,
        )
        grid = utils.StaticPersistentTileScheduler.get_grid_shape(
            scheduler_params, num_ctas
        )
        self.kernel(
            tma_a,
            tma_tensor_a,
            tma_b,
            tma_tensor_b,
            tma_sfa,
            tma_tensor_sfa,
            tma_sfb,
            tma_tensor_sfb,
            tma_c,
            tma_tensor_c,
            epilogue_args,
            plan.tiled_mma,
            plan.a_layout,
            plan.b_layout,
            plan.sfa_layout,
            plan.sfb_layout,
            plan.c_layout,
            scheduler_params,
        ).launch(
            grid=grid,
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            # ``setmaxnreg`` needs the kernel's maximum CTA size.
            max_number_threads=[_THREADS, 1, 1],
            min_blocks_per_mp=1,
            use_pdl=self.schedule.pdl,
        )

    @staticmethod
    def _tma_load(
        tensor: cute.Tensor,
        staged_layout: cute.Layout | cute.ComposedLayout,
        tile: tuple[int, int],
        internal_type: type[cutlass.Numeric] | None = None,
    ) -> tuple[cute.CopyAtom, cute.Tensor]:
        """The TMA load atom of one stage of ``staged_layout`` and the tensor its coordinates index."""
        return cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            tensor,
            cute.slice_(staged_layout, (None, None, 0)),
            tile,
            internal_type=internal_type,
        )

    @staticmethod
    def _swizzled(
        pointer: cute.Pointer, dtype: type[cutlass.Numeric], layout: cute.ComposedLayout
    ) -> cute.Tensor:
        """The shared-memory tensor of a swizzled staged layout at ``pointer`` (1024-byte aligned)."""
        return cute.make_tensor(
            cute.recast_ptr(pointer, layout.inner, dtype=dtype), layout.outer
        )

    @staticmethod
    def _tma_views(
        atom: cute.CopyAtom, smem: cute.Tensor, gmem: cute.Tensor
    ) -> tuple[cute.Tensor, cute.Tensor]:
        """(shared stages, global tiles) of a TMA copy, its tile modes grouped."""
        return cpasync.tma_partition(
            atom,
            0,
            cute.make_layout(1),
            cute.group_modes(smem, 0, 2),
            cute.group_modes(gmem, 0, 2),
        )

    def _stage_reads(
        self,
        tiled_mma: cute.TiledMma,
        thread: cutlass.Int32,
        sA: cute.Tensor,
        sB: cute.Tensor,
        sSFA: cute.Tensor,
        sSFB: cute.Tensor,
        rA: cute.Tensor,
        rB: cute.Tensor,
        rSFA: cute.Tensor,
        rSFB: cute.Tensor,
    ) -> _StageReads:
        """The shared -> register copies of one math thread (``thread``: its index within the warpgroup)."""

        def operand(
            atom_dtype: type[cutlass.Numeric],
            make_tiled: Callable[[cute.CopyAtom, cute.TiledMma], cute.TiledCopy],
            smem: cute.Tensor,
            fragment: cute.Tensor,
        ) -> tuple[cute.TiledCopy, cute.Tensor, cute.Tensor]:
            atom = cute.make_copy_atom(
                warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), atom_dtype
            )
            copy = make_tiled(atom, tiled_mma)
            per_thread = copy.get_slice(thread)
            return copy, per_thread.partition_S(smem), per_thread.retile(fragment)

        def scales(
            thread_value_layout: cute.Layout,
            rows_permutation: object,
            smem: cute.Tensor,
            fragment: cute.Tensor,
        ) -> tuple[cute.TiledCopy, cute.Tensor, cute.Tensor]:
            copy = cute.make_tiled_copy(
                cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.sf_dtype),
                thread_value_layout,
                (
                    cute.size(rows_permutation),
                    cute.size(tiled_mma.permutation_mnk[2]),
                ),
            )
            per_thread = copy.get_slice(thread)
            # The scale fragments broadcast along K inside a scale group (stride-0 modes): copy each scale once.
            return (
                copy,
                per_thread.partition_S(smem),
                cute.filter_zeros(per_thread.retile(fragment)),
            )

        return _StageReads(
            *operand(self.a_dtype, cute.make_tiled_copy_A, sA, rA),
            *operand(self.b_dtype, cute.make_tiled_copy_B, sB, rB),
            *scales(
                blackwell_helpers.get_layoutSFA_TV(tiled_mma),
                tiled_mma.permutation_mnk[0],
                sSFA,
                rSFA,
            ),
            *scales(
                blackwell_helpers.get_layoutSFB_TV(tiled_mma),
                tiled_mma.permutation_mnk[1],
                sSFB,
                rSFB,
            ),
        )

    @staticmethod
    def _stage_sources(
        reads: _StageReads, stage: cutlass.Int32
    ) -> tuple[cute.Tensor, cute.Tensor, cute.Tensor, cute.Tensor]:
        """The A, B, SFA and SFB read sources of shared-memory stage ``stage``, sliced once per stage (the scale
        factors without their stride-0 broadcast modes)."""
        return (
            reads.a_src[None, None, None, stage],
            reads.b_src[None, None, None, stage],
            cute.filter_zeros(reads.sfa_src[None, None, None, stage]),
            cute.filter_zeros(reads.sfb_src[None, None, None, stage]),
        )

    @staticmethod
    def _read_k_block(
        reads: _StageReads,
        sources: tuple[cute.Tensor, cute.Tensor, cute.Tensor, cute.Tensor],
        k_block: int,
    ) -> None:
        """Copy k-block ``k_block`` of a stage (``_stage_sources``) into the operand and scale fragments."""
        a, b, sfa, sfb = sources
        cute.copy(
            reads.a_copy, a[None, None, k_block], reads.a_dst[None, None, k_block]
        )
        cute.copy(
            reads.b_copy, b[None, None, k_block], reads.b_dst[None, None, k_block]
        )
        cute.copy(
            reads.sfa_copy, sfa[None, None, k_block], reads.sfa_dst[None, None, k_block]
        )
        cute.copy(
            reads.sfb_copy, sfb[None, None, k_block], reads.sfb_dst[None, None, k_block]
        )

    @staticmethod
    def _mma_k_block(
        tiled_mma: cute.TiledMma,
        accumulators: cute.Tensor,
        rA: cute.Tensor,
        rB: cute.Tensor,
        rSFA: cute.Tensor,
        rSFB: cute.Tensor,
        k_block: int,
    ) -> None:
        cute.gemm(
            tiled_mma,
            accumulators,
            [rA[None, None, k_block], rSFA[None, None, k_block]],
            [rB[None, None, k_block], rSFB[None, None, k_block]],
            accumulators,
        )

    @cute.kernel
    def kernel(
        self,
        tma_a: cute.CopyAtom,
        mA: cute.Tensor,
        tma_b: cute.CopyAtom,
        mB: cute.Tensor,
        tma_sfa: cute.CopyAtom,
        mSFA: cute.Tensor,
        tma_sfb: cute.CopyAtom,
        mSFB: cute.Tensor,
        tma_c: cute.CopyAtom,
        mC: cute.Tensor,
        epilogue_args,  # noqa: ANN001
        tiled_mma: cute.TiledMma,
        a_layout: cute.ComposedLayout,
        b_layout: cute.ComposedLayout,
        sfa_layout: cute.Layout,
        sfb_layout: cute.Layout,
        c_layout: cute.ComposedLayout,
        scheduler_params: utils.PersistentTileSchedulerParams,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        warp_id = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        group = cute.arch.make_warp_uniform(tidx // _WARPGROUP_THREADS)
        tile_m, tile_n, _ = self.tile_shape_mnk
        stages = self.ab_stages
        fold = self.epilogue.fold

        if warp_id == _PRODUCER_WARP:
            # Overlap the descriptor fetches with the setup below.
            cpasync.prefetch_descriptor(tma_a)
            cpasync.prefetch_descriptor(tma_b)
            cpasync.prefetch_descriptor(tma_sfa)
            cpasync.prefetch_descriptor(tma_sfb)
            cpasync.prefetch_descriptor(tma_c)

        # ---- shared memory: one block, buffers at the plan's static offsets
        offsets = self.shared_offsets
        block = cute.arch.alloc_smem(cutlass.Uint8, self.shared_bytes, alignment=1024)
        stage_barriers = cute.recast_ptr(
            block + offsets.stage_barriers, dtype=cutlass.Int64
        )
        order_barriers = cute.recast_ptr(
            block + offsets.order_barriers, dtype=cutlass.Int64
        )
        sA = self._swizzled(block + offsets.a, self.a_dtype, a_layout)
        sB = self._swizzled(block + offsets.b, self.b_dtype, b_layout)
        sSFA = cute.make_tensor(
            cute.recast_ptr(block + offsets.sfa, dtype=self.sf_dtype), sfa_layout
        )
        sSFB = cute.make_tensor(
            cute.recast_ptr(block + offsets.sfb, dtype=self.sf_dtype), sfb_layout
        )
        sC = self._swizzled(block + offsets.c, self.c_dtype, c_layout)

        # ---- pipelines.  A stage is consumed by one warpgroup; lane 0 of each of its four warps releases it.
        load_pipe = pipeline.PipelineTmaAsync.create(
            num_stages=stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, _WARPGROUP_THREADS // 32
            ),
            tx_count=self.stage_bytes,
            barrier_storage=stage_barriers,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
            defer_sync=True,
        )
        # Depth 2 (mainloop, epilogue) x length 2 (warpgroups): 4 barriers.
        order = pipeline.PipelineOrder.create(
            barrier_storage=order_barriers,
            depth=2,
            length=2,
            group_id=group,
            producer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, _WARPGROUP_THREADS
            ),
            defer_sync=True,
        )
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()

        # ---- global tiles: (rows, K-tile, row tiles, K tiles, l) and the output's (M, N // fold, tiles, l)
        gA = cute.local_tile(mA, (tile_m, self.tile_shape_mnk[2]), (None, None, None))
        gB = cute.local_tile(mB, (tile_n, self.tile_shape_mnk[2]), (None, None, None))
        gSFA = cute.local_tile(
            mSFA, (tile_m, self.tile_shape_mnk[2]), (None, None, None)
        )
        gSFB = cute.local_tile(
            mSFB, (tile_n, self.tile_shape_mnk[2]), (None, None, None)
        )
        gC = cute.local_tile(mC, self.c_tile, (None, None, None))
        k_tiles = cute.size(gA, mode=[3])

        tAsA, tAgA = self._tma_views(tma_a, sA, gA)
        tBsB, tBgB = self._tma_views(tma_b, sB, gB)
        tAsSFA, tAgSFA = self._tma_views(tma_sfa, sSFA, gSFA)
        tBsSFB, tBgSFB = self._tma_views(tma_sfb, sSFB, gSFB)
        tAsSFA, tAgSFA = cute.filter_zeros(tAsSFA), cute.filter_zeros(tAgSFA)
        tBsSFB, tBgSFB = cute.filter_zeros(tBsSFB), cute.filter_zeros(tBgSFB)

        scheduler = utils.StaticPersistentTileScheduler.create(
            scheduler_params, cute.arch.block_idx(), cute.arch.grid_dim()
        )

        if warp_id >= _PRODUCER_WARP:
            cute.arch.setmaxregister_decrease(_PRODUCER_REGISTERS)
            if warp_id == _PRODUCER_WARP:
                load_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, stages
                )
                if cutlass.const_expr(self.schedule.pdl):
                    # The operands are written by the preceding (preparation) grid.
                    cute.arch.griddepcontrol_wait()
                work = scheduler.initial_work_tile_info()
                while work.is_valid_tile:
                    m, n, batch = work.tile_idx
                    for k in cutlass.range(k_tiles, unroll=1):
                        load_pipe.producer_acquire(load_state)
                        full = load_pipe.producer_get_barrier(load_state)
                        stage = load_state.index
                        cute.copy(
                            tma_a,
                            tAgA[(None, m, k, batch)],
                            tAsA[(None, stage)],
                            tma_bar_ptr=full,
                        )
                        cute.copy(
                            tma_b,
                            tBgB[(None, n, k, batch)],
                            tBsB[(None, stage)],
                            tma_bar_ptr=full,
                        )
                        cute.copy(
                            tma_sfa,
                            tAgSFA[(None, m, k, batch)],
                            tAsSFA[(None, stage)],
                            tma_bar_ptr=full,
                        )
                        cute.copy(
                            tma_sfb,
                            tBgSFB[(None, n, k, batch)],
                            tBsSFB[(None, stage)],
                            tma_bar_ptr=full,
                        )
                        load_pipe.producer_commit(load_state)
                        load_state.advance()
                    scheduler.advance_to_next_work()
                    work = scheduler.get_current_work()
                load_pipe.producer_tail(load_state)
        else:
            cute.arch.setmaxregister_increase(_MATH_REGISTERS)
            thread = tidx % _WARPGROUP_THREADS
            thr_mma = tiled_mma.get_slice(thread)
            rA = tiled_mma.make_fragment_A(thr_mma.partition_A(sA)[None, None, None, 0])
            rB = tiled_mma.make_fragment_B(thr_mma.partition_B(sB)[None, None, None, 0])
            rSFA = blackwell_helpers.partition_fragment_SFA(
                sSFA[None, None, 0], thr_mma, thread
            )
            rSFB = blackwell_helpers.partition_fragment_SFB(
                sSFB[None, None, 0], thr_mma, thread
            )
            # The accumulators cover the whole CTA tile (the output tile is narrower when the epilogue folds).
            accumulators = cute.make_rmem_tensor(
                thr_mma.partition_C(cute.make_identity_tensor((tile_m, tile_n))).shape,
                self.acc_dtype,
            )
            k_blocks = cute.size(rA, mode=[2])
            reads = self._stage_reads(
                tiled_mma, thread, sA, sB, sSFA, sSFB, rA, rB, rSFA, rSFB
            )

            # ---- epilogue: registers -> shared subtile (stmatrix) -> global (TMA store)
            r2s = cute.make_tiled_copy_S(
                blackwell_helpers.sm120_get_smem_store_op(
                    LayoutEnum.ROW_MAJOR,
                    elem_ty_d=self.c_dtype,
                    elem_ty_acc=self.acc_dtype,
                ),
                cute.make_tiled_copy_C_atom(
                    cute.make_copy_atom(warp.StMatrix8x8x16bOp(False, 2), self.c_dtype),
                    tiled_mma,
                ),
            )
            r2s_thread = r2s.get_slice(thread)
            subtile_dst = r2s_thread.partition_D(sC)
            acc_blocks = r2s.retile(accumulators)
            subtile_shape = cute.shape(r2s_thread.partition_S(sC))[:3]
            parts = []
            for _ in cutlass.range_constexpr(fold):
                parts.append(cute.make_rmem_tensor(subtile_shape, self.acc_dtype))
            out = cute.make_rmem_tensor(subtile_shape, self.c_dtype)
            epi_m, epi_n = self.epi_tile
            # Accumulator blocks of one subtile: rows / columns of the CTA tile each block index covers.
            m_blocks = epi_m // (tile_m // cute.size(acc_blocks, mode=[1]))
            n_blocks = epi_n // (tile_n // cute.size(acc_blocks, mode=[2]))
            subtiles_m = self.c_tile[0] // epi_m
            subtiles_n = self.c_tile[1] // epi_n
            store_pipe = pipeline.PipelineTmaStore.create(
                num_stages=self.output_stages,
                producer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, _WARPGROUP_THREADS
                ),
            )
            epilogue_barrier = pipeline.NamedBarrier(
                barrier_id=_EPILOGUE_BARRIER_ID, num_threads=_WARPGROUP_THREADS
            )

            # Warpgroup 1 starts at the schedule's second tile; each takes every other tile, and skips the other's
            # K-tiles in the stage ring.
            read_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, stages
            )
            order_state = order.state
            work = scheduler.initial_work_tile_info()
            if group == 1:
                scheduler.advance_to_next_work()
                read_state.advance(k_tiles)
                work = scheduler.get_current_work()

            while work.is_valid_tile:
                tile_coord = work.tile_idx
                accumulators.fill(0.0)

                # ---- mainloop: the reads of k-block j + 1 are issued before the MMAs of k-block j
                order.wait(order_state)
                # Probe the stage's barrier before computing its addresses, then wait on the probe's result.
                ready = load_pipe.consumer_try_wait(read_state)
                # The current stage's sources, carried across K-tiles as four tensors (the loop-carried values).
                src_a, src_b, src_sfa, src_sfb = self._stage_sources(
                    reads, read_state.index
                )
                load_pipe.consumer_wait(read_state, ready)
                self._read_k_block(reads, (src_a, src_b, src_sfa, src_sfb), 0)
                for _ in cutlass.range(k_tiles - 1, unroll=1):
                    for k_block in cutlass.range_constexpr(k_blocks):
                        if cutlass.const_expr(k_block == k_blocks - 1):
                            # This stage is in registers: hand it back and read the next one.
                            load_pipe.consumer_release(read_state)
                            read_state.advance()
                            ready = load_pipe.consumer_try_wait(read_state)
                            src_a, src_b, src_sfa, src_sfb = self._stage_sources(
                                reads, read_state.index
                            )
                            load_pipe.consumer_wait(read_state, ready)
                        self._read_k_block(
                            reads,
                            (src_a, src_b, src_sfa, src_sfb),
                            (k_block + 1) % k_blocks,
                        )
                        self._mma_k_block(
                            tiled_mma, accumulators, rA, rB, rSFA, rSFB, k_block
                        )
                # The tile's last K-tile: the next stage belongs to the other warpgroup.
                for k_block in cutlass.range_constexpr(k_blocks):
                    if cutlass.const_expr(k_block == k_blocks - 1):
                        load_pipe.consumer_release(read_state)
                        read_state.advance()
                    else:
                        self._read_k_block(
                            reads, (src_a, src_b, src_sfa, src_sfb), k_block + 1
                        )
                    self._mma_k_block(
                        tiled_mma, accumulators, rA, rB, rSFA, rSFB, k_block
                    )
                order_state = order.arrive(order_state)
                read_state.advance(k_tiles)

                # ---- epilogue
                order.wait(order_state)
                self.epilogue.scale_accumulators(
                    accumulators,
                    thr_mma,
                    tile_coord,
                    self.tile_shape_mnk,
                    epilogue_args,
                )
                m, n, batch = tile_coord
                bSG_sC, bSG_gC = cpasync.tma_partition(
                    tma_c,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sC, 0, 2),
                    cute.zipped_divide(gC[(None, None, m, n, batch)], self.epi_tile),
                )
                for sub_m in cutlass.range_constexpr(subtiles_m):
                    for sub_n in cutlass.range_constexpr(subtiles_n):
                        # Gather the subtile's accumulator blocks: part f is accumulator column block
                        # sub_n * fold + f (``Sm120Epilogue``).
                        for part in cutlass.range_constexpr(fold):
                            for j in cutlass.range_constexpr(n_blocks):
                                for i in cutlass.range_constexpr(m_blocks):
                                    src = acc_blocks[
                                        (
                                            None,
                                            sub_m * m_blocks + i,
                                            (sub_n * fold + part) * n_blocks + j,
                                        )
                                    ]
                                    dst = parts[part][(None, i, j)]
                                    for e in cutlass.range_constexpr(cute.size(dst)):
                                        dst[e] = src[e]
                        fragments = []
                        for part in cutlass.range_constexpr(fold):
                            fragments.append(parts[part].load())
                        out.store(
                            self.epilogue.combine(
                                fragments, epilogue_args, self.c_dtype
                            )
                        )
                        buffer = (sub_m * subtiles_n + sub_n) % self.output_stages
                        # The buffer's previous TMA store has read it (the issuing warp's acquire).
                        epilogue_barrier.arrive_and_wait()
                        cute.copy(r2s, out, subtile_dst[(None, None, None, buffer)])
                        cute.arch.fence_proxy("async.shared", space="cta")
                        epilogue_barrier.arrive_and_wait()
                        if warp_id % 4 == 0:
                            cute.copy(
                                tma_c,
                                bSG_sC[(None, buffer)],
                                bSG_gC[(None, (sub_m, sub_n))],
                            )
                            store_pipe.producer_commit()
                            store_pipe.producer_acquire()
                # The other warpgroup's epilogue reuses the subtiles: drain the stores before handing over.
                store_pipe.producer_tail()
                scheduler.advance_to_next_work()
                scheduler.advance_to_next_work()
                work = scheduler.get_current_work()
                order_state = order.arrive(order_state)
