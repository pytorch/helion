"""Prove ordinary dense GEMMs with an owned output and an epilogue of
multiplicative scales, additive auxiliary operands and elementwise ops of the
accumulator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from . import target_facts
from .cute_epilogue import _AuxiliaryTensorLoadExpr
from .cute_epilogue import _BinaryTensorExpr
from .cute_epilogue import _CurrentTensorExpr
from .cute_epilogue import _RuntimeScalarExpr
from .tcgen05_schedule_facts import prove_full_tile_schedule_facts

if TYPE_CHECKING:
    from .cute_epilogue import Tcgen05UnaryEpilogueChain
    from .tcgen05_schedule_facts import NativeGemm


@dataclass(frozen=True)
class DenseGemmFacts:
    """Native input and output facts in the frontend's own M,N coordinates.

    These facts prove a single dense MMA and its epilogue chain: FP32
    multiplicative scales, additive auxiliary operands (a residual of the
    output's shape, a row-broadcast bias; ``_additive_aux_supported``) and
    elementwise ops of the accumulator (a ReLU, a GELU).
    They select neither orientation nor a physical tile; the frontend supplies
    any operand transposes and the output's actual layout remains authoritative.
    ``plain_epilogue`` records an epilogue without any chain step: the
    accumulator is converted and stored once.
    """

    block_ids: tuple[int, int, int]
    shape: tuple[int, int, int]
    input_dtype: torch.dtype
    capacity_bytes: int
    # The stored element type: the C ring stages it.
    output_dtype: torch.dtype
    # B staged K-major (else N-major: each CTA's half of an N tile is one
    # swizzled SMEM row).
    rhs_k_major: bool
    output_column_major: bool = False
    plain_epilogue: bool = False
    # The epilogue adds an auxiliary operand to the accumulator (a residual,
    # a bias row: ``_additive_aux``). The aligned-N family's widths are then
    # the search's (its seeds and samples) but not the autotune-off
    # default's, which keeps the tile it was measured with
    # (``CuteTcgen05DefaultTileHeuristic``).
    additive_aux: bool = False
    # True ONLY on swapped dense GEMM facts (``tcgen05_swap_ab=True``) whose
    # epilogue is a non-empty elementwise chain reading at most one contiguous
    # 1-D length-N row-vector operand along the broadcast-N axis (which indexes
    # physical M after swapping and lowers as hoisted per-thread scalar colvec
    # loads with zero bias SMEM, followed by any elementwise pointwise ops).
    # Always False on as-written ``DenseGemmFacts`` so as-written column-major
    # bias kernels keep their own SMEM pricing and cluster rules unchanged.
    swapped_colvec_bias: bool = False
    # The epilogue applies an elementwise op to the accumulator itself: a
    # ``_UnaryTensorExpr`` over the current value, such as a ReLU or a GELU,
    # a cast or arithmetic with a scalar literal (``acc * 0.5``, ``acc + 1.0``).
    pointwise_steps: bool = False
    # The GEMM of each matrix of a leading batch (the split-K workspace
    # producer's partitions): its grid has a third, leading axis, whose
    # loop order the family leaves as the kernel has it.
    leading_batch: bool = False
    # The matrices of a batched GEMM (``hl.tile([batch, m, n])`` over rank-3
    # operands; ``shape`` is one matrix's), None for a rank-2 GEMM: its tiles
    # stop at each matrix's edges, as the batch is its own TMA dim.
    batch: int | None = None
    # The row-reduction sinks' hand-off on the bm=128 CTA pair.
    exchange_bytes: int = 0
    # Each row-reduction sink's partial columns, which an aligned-N tile
    # must take (``pipeline_smem.row_reduction_partials_take``).
    row_reduction_partials: tuple[int | None, ...] = ()
    # Whether any chain reads an exact-shape 2-D auxiliary operand (residual/mask).
    has_2d_aux: bool = False
    # Number of TMA outputs sharing the single C ring (>1 for shared fanout).
    output_count: int = 1
    # Widest stored element size across all outputs sharing the C ring (bytes).
    max_output_itemsize: int = 0

    @property
    def extended_epilogue(self) -> bool:
        """An epilogue beyond FP32 scales (an added operand, an elementwise
        op of the accumulator, or a multi-output shared fanout): the aligned-N
        family's widths are the search's but not the autotune-off default's
        (``CuteTcgen05DefaultTileHeuristic``), and it stores through the
        normal (TMA) store (``dense_aligned_n_plan``)."""
        return self.additive_aux or self.pointwise_steps or self.output_count > 1

    @property
    def matrices(self) -> int:
        """The matrices the grid tiles (1 for a rank-2 GEMM)."""
        return 1 if self.batch is None else self.batch


def _static_extents(tensor: torch.Tensor) -> bool:
    """Whether every size and stride of ``tensor`` is a non-negative int."""
    return all(
        type(value) is int and value >= 0 for value in (*tensor.shape, *tensor.stride())
    )


def _scale_view_supported(
    tensor: torch.Tensor,
    broadcast_axis: int | None,
    shape: tuple[int, int, int],
) -> bool:
    """Admit scalar, row, and column scales without rewriting their addresses."""
    if tensor.dtype != torch.float32 or not _static_extents(tensor):
        return False
    m, n, _k = shape
    return (
        broadcast_axis == 1
        and tensor.shape == (n,)
        or broadcast_axis == 0
        and tensor.ndim == 2
        and tensor.shape[1] == n
        and (tensor.shape[0] == 1 or (tensor.shape[0] == m and tensor.stride(0) == 0))
        or broadcast_axis == 2
        and tensor.shape == (m, n)
        and tensor.stride(1) == 0
    )


def _additive_aux(expr: object) -> _AuxiliaryTensorLoadExpr | None:
    """The auxiliary operand a chain step adds to the accumulator, on either
    side of the sum (Inductor's addmm epilogue puts the bias first:
    ``(bias[cols].to(torch.float32) + acc)``), or None for any other step."""
    if not (
        isinstance(expr, _BinaryTensorExpr)
        and expr.op_name == "add"
        and expr.op_template == "{lhs} + {rhs}"
    ):
        return None
    for current, other in ((expr.lhs, expr.rhs), (expr.rhs, expr.lhs)):
        if isinstance(current, _CurrentTensorExpr) and isinstance(
            other, _AuxiliaryTensorLoadExpr
        ):
            return other
    return None


def _additive_aux_supported(
    tensor: torch.Tensor,
    broadcast_axis: int | None,
    template: str,
    shape: tuple[int, int, int],
) -> bool:
    """Admit the auxiliary operand an epilogue adds to the accumulator: a
    residual of the output's shape (``broadcast_axis`` None) or a bias row
    over N (``broadcast_axis`` 1, a length-N vector), in FP32 or 16 bits,
    converted explicitly or promoted by the sum:

        out[tile_m, tile_n] = (acc + r[tile_m, tile_n].to(torch.float32)).to(out.dtype)
        out[tile_m, tile_n] = (acc + r[tile_m, tile_n]).to(out.dtype)
        out[tile_m, tile_n] = (acc + b[tile_n].to(torch.float32)).to(out.dtype)

    Neither changes the MMA the facts describe; the epilogue reads them per
    subtile at the tile's own coordinates (the aligned-N family's physical
    width included), and the SMEM a staged load mode keeps for them is the
    kernel's pipeline SMEM facts' to price (``dense_aligned_n_plan``)."""
    if (
        tensor.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or template not in ("{aux}", "({aux}).to(cutlass.Float32)")
        or not _static_extents(tensor)
    ):
        return False
    m, n, _k = shape
    return (broadcast_axis is None and tensor.shape == (m, n)) or (
        broadcast_axis == 1 and tensor.shape == (n,)
    )


def _is_contiguous_1d_rowvec_bias_leaf(
    leaf: _AuxiliaryTensorLoadExpr | None, shape: tuple[int, int, int]
) -> bool:
    """Whether ``leaf`` loads a contiguous 1-D length-N fp16/bf16/fp32 rowvec."""
    if leaf is None or leaf.broadcast_axis != 1:
        return False
    if leaf.template not in ("{aux}", "({aux}).to(cutlass.Float32)"):
        return False
    tensor_node = leaf.load_node.args[0]
    if not isinstance(tensor_node, torch.fx.Node):
        return False
    tensor = tensor_node.meta.get("val")
    if not isinstance(tensor, torch.Tensor):
        return False
    _m, n, _k = shape
    return (
        tensor.ndim == 1
        and tensor.shape == (n,)
        and tensor.stride() == (1,)
        and tensor.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and _static_extents(tensor)
    )


def is_swapped_pointwise_or_rowvec_epilogue(
    chain: Tcgen05UnaryEpilogueChain, shape: tuple[int, int, int]
) -> bool:
    """Whether ``chain`` can run on a swapped (``tcgen05_swap_ab=True``)
    column-major TMA-store epilogue: a non-empty elementwise chain reading at
    most one contiguous 1-D length-N row-vector operand (``broadcast_axis == 1``)
    in fp16/bf16/fp32 (which lowers as hoisted per-thread scalar colvec loads
    with zero SMEM, followed by any elementwise pointwise ops)."""
    if not chain.steps:
        return False
    aux_loads = chain.auxiliary_tensor_loads
    if not aux_loads:
        return True
    return len(aux_loads) == 1 and _is_contiguous_1d_rowvec_bias_leaf(
        aux_loads[0], shape
    )


def is_single_rowvec_bias_epilogue(
    chain: Tcgen05UnaryEpilogueChain, shape: tuple[int, int, int]
) -> bool:
    """Whether ``chain`` consists solely of adding one contiguous 1-D length-N
    row-vector bias (``broadcast_axis == 1``) in fp16/bf16/fp32."""
    if len(chain.steps) != 1:
        return False
    return _is_contiguous_1d_rowvec_bias_leaf(_additive_aux(chain.steps[0].expr), shape)


_GENERAL_AUX_DTYPES: frozenset[torch.dtype] = frozenset(
    (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.bool,
        torch.uint8,
        torch.int8,
        torch.int32,
    )
)


def _general_aux_leaf_supported(
    leaf: _AuxiliaryTensorLoadExpr,
    shape: tuple[int, int, int],
) -> bool:
    """Whether an auxiliary tensor leaf in a 16-bit fused epilogue chain has
    static extents, a supported dtype, and a tile-compatible shape."""
    tensor_node = leaf.load_node.args[0]
    if not isinstance(tensor_node, torch.fx.Node):
        return False
    tensor = tensor_node.meta.get("val")
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.dtype not in _GENERAL_AUX_DTYPES
        or not _static_extents(tensor)
    ):
        return False
    m, n, _k = shape
    axis = leaf.broadcast_axis
    if axis is None:
        return tensor.shape == (m, n)
    if axis == 1:
        return tensor.shape == (n,)
    if axis == 0:
        return (
            tensor.ndim == 2
            and tensor.shape[1] == n
            and (
                tensor.shape[0] == 1 or (tensor.shape[0] == m and tensor.stride(0) == 0)
            )
        )
    if axis == 2:
        return tensor.shape == (m,) or (
            tensor.ndim == 2
            and tensor.shape[0] == m
            and (
                tensor.shape[1] == 1 or (tensor.shape[1] == n and tensor.stride(1) == 0)
            )
        )
    return False


def prove_dense_gemm_facts(
    gemm: NativeGemm | None, *, leading_batch: bool = False
) -> DenseGemmFacts | None:
    """``leading_batch``: the split-K workspace producer's batch of
    partition GEMMs (``prove_full_tile_schedule_facts``), the facts those of
    one matrix of the batch. A batched GEMM of rank-3 operands takes
    ``prove_batched_dense_gemm_facts``'."""
    if not leading_batch:
        batched = prove_batched_dense_gemm_facts(gemm)
        if batched is not None:
            return batched
    # A 16-bit pair may also store FP32 (a weight gradient's accumulator);
    # its C ring is priced at the stored width.
    base = prove_full_tile_schedule_facts(
        gemm,
        output_dtypes=(torch.float16, torch.bfloat16, torch.float32),
        leading_batch=leading_batch,
        exact_shape_aux=True,
        allow_shared_fanout=not leading_batch,
    )
    if (
        base is None
        or gemm is None
        or not gemm.owns_output_ring
        # The FP8 instruction reads K-major operands only; 16-bit operands
        # may be MN-major.
        or (
            base.dtype == torch.float8_e4m3fn
            and not (base.rhs_k_major and base.lhs_k_major)
        )
        # The FP8 instruction stores a single BF16 D ring.
        or (
            base.dtype == torch.float8_e4m3fn
            and (gemm.output.dtype != torch.bfloat16 or gemm.output_count > 1)
        )
        # The TMA store clips at the destination's edge, not at the problem's.
        or tuple(gemm.output.shape[-2:]) != gemm.shape[:2]
        # (the producer's batch stores its accumulators unscaled)
        or (leading_batch and bool(gemm.chain.steps))
    ):
        return None
    all_chains = (gemm.chain, *gemm.extra_chains)
    has_any_steps = any(bool(c.steps) for c in all_chains)
    additive_aux = False
    pointwise_steps = False
    has_2d_aux = False
    if base.dtype in (torch.float16, torch.bfloat16):
        # General 16-bit fused epilogue admission: any chain lowered by the
        # tcgen05 epilogue (unary/binary/select/pointwise, 1-D rowvec/colvec,
        # 2-D residual/mask, multi-output shared fanout) leaves the MMA intact
        # and reads auxiliary operands at the tile's own physical coordinates.
        for chain in all_chains:
            for leaf in chain.auxiliary_tensor_loads:
                if not _general_aux_leaf_supported(leaf, base.shape):
                    return None
                if leaf.broadcast_axis is None:
                    has_2d_aux = True
            for step in chain.steps:
                expr = step.expr
                addend = _additive_aux(expr)
                if addend is not None:
                    tensor_node = addend.load_node.args[0]
                    assert isinstance(tensor_node, torch.fx.Node)
                    tensor = tensor_node.meta.get("val")
                    if isinstance(tensor, torch.Tensor) and _additive_aux_supported(
                        tensor, addend.broadcast_axis, addend.template, base.shape
                    ):
                        additive_aux = True
                        continue
                # Bare FP32 scale step preserves the non-extended scale family.
                if (
                    isinstance(expr, _BinaryTensorExpr)
                    and expr.op_name == "mul"
                    and expr.op_template == "{lhs} * {rhs}"
                    and isinstance(expr.lhs, _CurrentTensorExpr)
                ):
                    scale = expr.rhs
                    if isinstance(scale, _AuxiliaryTensorLoadExpr):
                        t_node = scale.load_node.args[0]
                        t_val = (
                            t_node.meta.get("val")
                            if isinstance(t_node, torch.fx.Node)
                            else None
                        )
                        if (
                            isinstance(t_val, torch.Tensor)
                            and scale.template == "{aux}"
                            and _scale_view_supported(
                                t_val, scale.broadcast_axis, base.shape
                            )
                        ):
                            continue
                    elif isinstance(scale, _RuntimeScalarExpr) and isinstance(
                        scale.source, torch.fx.Node
                    ):
                        t_node = scale.source.args[0]
                        t_val = (
                            t_node.meta.get("val")
                            if isinstance(t_node, torch.fx.Node)
                            else None
                        )
                        if (
                            isinstance(t_val, torch.Tensor)
                            and t_val.ndim == 0
                            and t_val.dtype == torch.float32
                        ):
                            continue
                pointwise_steps = True
                if chain.auxiliary_tensor_loads:
                    additive_aux = True
    else:
        # FP8 keeps the N-permuted 64-row D ring measured with FP32 scales alone.
        for step in gemm.chain.steps:
            expr = step.expr
            if not (
                isinstance(expr, _BinaryTensorExpr)
                and expr.op_name == "mul"
                and expr.op_template == "{lhs} * {rhs}"
                and isinstance(expr.lhs, _CurrentTensorExpr)
            ):
                return None
            scale = expr.rhs
            if isinstance(scale, _AuxiliaryTensorLoadExpr):
                tensor_node = scale.load_node.args[0]
                assert isinstance(tensor_node, torch.fx.Node)
                tensor = tensor_node.meta.get("val")
                if not isinstance(tensor, torch.Tensor) or scale.template != "{aux}":
                    return None
                if not _scale_view_supported(tensor, scale.broadcast_axis, base.shape):
                    return None
            elif isinstance(scale, _RuntimeScalarExpr) and isinstance(
                scale.source, torch.fx.Node
            ):
                tensor_node = scale.source.args[0]
                assert isinstance(tensor_node, torch.fx.Node)
                tensor = tensor_node.meta.get("val")
                if not (
                    isinstance(tensor, torch.Tensor)
                    and tensor.ndim == 0
                    and tensor.dtype == torch.float32
                ):
                    return None
            else:
                return None
    capacity = target_facts.per_cta_smem_capacity_bytes(
        gemm.candidate.operands.lhs.source_fake.device
    )
    return DenseGemmFacts(
        base.block_ids,
        base.shape,
        base.dtype,
        capacity,
        output_dtype=gemm.output.dtype,
        output_column_major=gemm.candidate.output_column_major,
        plain_epilogue=not has_any_steps and gemm.output_count == 1,
        additive_aux=additive_aux,
        pointwise_steps=pointwise_steps,
        rhs_k_major=base.rhs_k_major,
        leading_batch=leading_batch,
        exchange_bytes=gemm.exchange_bytes,
        row_reduction_partials=gemm.row_reduction_partials,
        has_2d_aux=has_2d_aux,
        output_count=gemm.output_count,
        max_output_itemsize=gemm.max_output_itemsize or gemm.output.dtype.itemsize,
    )


def prove_batched_dense_gemm_facts(gemm: NativeGemm | None) -> DenseGemmFacts | None:
    """The facts of a plain batched 16-bit GEMM: rank-3 operands and output
    over one leading passthrough axis (the batch), each matrix a dense MMA
    whose accumulator is converted and stored once."""
    if (
        gemm is None
        or gemm.output_count > 1
        or not gemm.owns_output_ring
        or gemm.chain.steps
    ):
        return None
    operands = gemm.candidate.operands
    lhs = operands.lhs.source_fake
    rhs = operands.rhs.source_fake
    output = gemm.output
    if (
        not operands.has_leading_passthrough
        or (operands.m_block_id, operands.n_block_id, operands.k_block_id) != gemm.axes
        or lhs.ndim != 3
        or rhs.ndim != 3
        or output.ndim != 3
        or lhs.dtype not in (torch.float16, torch.bfloat16)
        or rhs.dtype != lhs.dtype
        or output.dtype != lhs.dtype
        or operands.lhs.matrix_major not in ("row", "col")
        or operands.rhs.matrix_major not in ("row", "col")
        or operands.lhs.source_to_logical_order is not None
        or operands.rhs.source_to_logical_order is not None
        or operands.rhs.rhs_is_grouped
        or tuple(output.shape[1:]) != gemm.shape[:2]
        or not lhs.shape[0] == rhs.shape[0] == output.shape[0]
        or type(output.shape[0]) is not int
        or output.shape[0] < 1
        # each matrix its own operands (an operand expanded over the batch
        # reads one matrix for all, which the batched tile model would
        # price once per matrix)
        or (output.shape[0] > 1 and min(lhs.stride(0), rhs.stride(0)) <= 0)
    ):
        return None
    capacity = target_facts.per_cta_smem_capacity_bytes(lhs.device)
    return DenseGemmFacts(
        gemm.axes,
        gemm.shape,
        lhs.dtype,
        capacity,
        output_dtype=output.dtype,
        output_column_major=gemm.candidate.output_column_major,
        plain_epilogue=True,
        rhs_k_major=operands.rhs.matrix_major == "col",
        batch=output.shape[0],
    )
