"""Prove ordinary dense GEMMs with an owned output and a multiplicative epilogue."""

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
    from .tcgen05_schedule_facts import NativeGemm


@dataclass(frozen=True)
class DenseGemmFacts:
    """Native input and output facts in the frontend's own M,N coordinates.

    These facts prove a single dense MMA and its FP32 multiplicative scales.
    They select neither orientation nor a physical tile; the frontend supplies
    any operand transposes and the output's actual layout remains authoritative.
    ``plain_epilogue`` records an epilogue without scales: the accumulator is
    converted and stored once.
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

    @property
    def matrices(self) -> int:
        """The matrices the grid tiles (1 for a rank-2 GEMM)."""
        return 1 if self.batch is None else self.batch


def _scale_view_supported(
    tensor: torch.Tensor,
    broadcast_axis: int | None,
    shape: tuple[int, int, int],
) -> bool:
    """Admit scalar, row, and column scales without rewriting their addresses."""
    if tensor.dtype != torch.float32 or any(
        type(value) is not int or value < 0
        for value in (*tensor.shape, *tensor.stride())
    ):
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
        # The FP8 instruction stores a BF16 D ring.
        or (base.dtype == torch.float8_e4m3fn and gemm.output.dtype != torch.bfloat16)
        # The TMA store clips at the destination's edge, not at the problem's.
        or tuple(gemm.output.shape[-2:]) != gemm.shape[:2]
        # (the producer's batch stores its accumulators unscaled)
        or (leading_batch and bool(gemm.chain.steps))
    ):
        return None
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
        plain_epilogue=not gemm.chain.steps,
        rhs_k_major=base.rhs_k_major,
        leading_batch=leading_batch,
        exchange_bytes=gemm.exchange_bytes,
        row_reduction_partials=gemm.row_reduction_partials,
    )


def prove_batched_dense_gemm_facts(gemm: NativeGemm | None) -> DenseGemmFacts | None:
    """The facts of a plain batched 16-bit GEMM: rank-3 operands and output
    over one leading passthrough axis (the batch), each matrix a dense MMA
    whose accumulator is converted and stored once."""
    if gemm is None or not gemm.owns_output_ring or gemm.chain.steps:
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
