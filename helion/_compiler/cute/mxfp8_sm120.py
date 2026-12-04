"""Native MXFP8 ``hl.dot_scaled`` on SM120: the planner of the ``mxfp8`` SM120 block-scaled plan.

The SM100 native path (``mxfp8_mma.plan_mxfp8``) is gated on ``capability[0] == 10``; this plans the same proved
contraction (``_match_mxfp8``: plain full-K E4M3 loads, per-32 E8M0 scales as bytes or packed int32 words, zero
FP32 carry, a rounding-only store) for the SM120 warp-level block-scaled GEMM (``sm120_block_scaled_plan``):
``mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0`` (SASS
``QMMA.SF.16832``, ``cute.nvgpu.warp.MmaMXF8Op``).  The host entry (``sm120_block_scaled_entry``) packs the
scales into the blocked layout of the plan's workspace (``mxfp8_prepare``), then runs the GEMM with the fp32 alpha
epilogue, reading the operands in place: ``a`` [M, K] and ``b`` as [N, K] (``b[col, :].T``) or as a K-contiguous
[K, N] view (``b[:, col]``).  The scale bytes reach the MMA unchanged and it reads them as UE8M0, so a scale byte
255 is NaN, as ``hl.dot_scaled`` documents for E8M0 scales in every storage.

``sm120_mxfp8_operands`` is the whole proof short of the launch config.  ``expose_mxfp8`` records it as
``ConfigSpec.cute_sm120_block_scaled_available``, which makes ``cute_scaled_mma`` default to this plan on SM120 (the
generic CuTe lowering refuses the full-K ``b[col, :].T`` form); a matched form it declines keeps the generic path.
Where the generic lowering refuses the proved kernel under every config (``generic_lowering_refuses``), it also sets
``ConfigSpec.cute_sm120_block_scaled_native_only``: ``cute_scaled_mma`` is then True alone.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING
from typing import ClassVar

import torch

from ..compile_environment import CompileEnvironment
from ..device_function import DeviceFunction
from ..host_function import HostFunction
from .block_scaled_config import SM120_TILE
from .block_scaled_config import block_scaled_workspace_shape
from .mxfp8_mma import Mxfp8Match
from .mxfp8_mma import _match_mxfp8
from .sm120_block_scaled_plan import Sm120BlockScaledPlan
from .sm120_block_scaled_plan import Sm120Operand
from .sm120_block_scaled_plan import bindable_tensors
from .sm120_block_scaled_plan import row_major_output
from .sm120_block_scaled_plan import scale_byte_address

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..device_ir import GraphInfo


@dataclasses.dataclass(frozen=True)
class Sm120Mxfp8Plan(Sm120BlockScaledPlan):
    FORMAT: ClassVar[str] = "mxfp8"

    # ``b[:, col]``: the rhs is a K-contiguous [K, N] view (its N stride is ``stride(1)``)
    rhs_transposed: bool = False

    @property
    def workspace_bytes(self) -> int:
        mp, np_, kp = block_scaled_workspace_shape(
            self.m, self.n, self.k, SM120_TILE[1], SM120_TILE[2]
        )
        return (mp + np_) * kp // 32

    def wrapper_options(self) -> dict[str, object]:
        return {"rhs_transposed": self.rhs_transposed}


def sm120_mxfp8_operands(
    match: Mxfp8Match, *, bound: bool = True
) -> tuple[Sm120Operand, Sm120Operand] | None:
    """The plan's operands when the SM120 GEMM can run ``match``, else None.

    ``_match_mxfp8`` proved the K-contiguous 16-byte-aligned operand rows; this adds what the SM120 GEMM needs:
    no partitioned (registered) reduction, a store that rounds once to the output dtype, an output TMA can
    store, M and N above one (a statically unit extent collapses the TMA coordinate modes), keyed scale strides,
    and argument or fresh tensors none of which aliases the output.  ``bound=False`` is the expose step: the
    binding's exact-metadata fact (registered with ``cute_scaled_mma_available``) and storage proofs come later,
    and the keyed hints and live storage facts stand in for them.
    """
    env = CompileEnvironment.current()
    capability = env.config_spec.target_device_capability
    output = match.output
    if (
        capability is None
        or capability[0] != 12
        or match.partition_key is not None
        or (bound and not env.exact_input_metadata_holds())
        or match.round_dtypes not in ((), (output.dtype,))
        or match.m < 2
        or match.n < 2
        or not row_major_output(output, match.n)
    ):
        return None
    lhs_address, rhs_address = (
        scale_byte_address(match.scale_a),
        scale_byte_address(match.scale_b),
    )
    if lhs_address is None or rhs_address is None:
        return None
    if not bindable_tensors(
        (match.lhs, match.rhs, match.scale_a, match.scale_b), output, bound=bound
    ):
        return None
    return (
        Sm120Operand(match.lhs, match.scale_a, lhs_address),
        Sm120Operand(match.rhs, match.scale_b, rhs_address),
    )


def generic_lowering_refuses(match: Mxfp8Match) -> bool:
    """Whether the generic CuTe ``dot_scaled`` lowering (``cute/matmul_ops.py``, ``_cute_dot_scaled_operand``)
    refuses ``match`` under every config, so that turning the native plan off cannot compile: it takes an operand's
    scale only as the whole tensor that ``dot_scaled_scales.expose_dot_scaled_scales`` substitutes for a full-K
    scale load of a plain tile load (so not for the ``b[col, :].T`` rhs, a permute of one), and E8M0 scales only as
    ``uint8`` bytes (not ``float8_e8m0fnu`` or packed int32 words).  ``b[:, col]`` with byte scales has the
    generic lowering, for the configs it can lower."""
    return not match.rhs_transposed or any(
        scale.dtype != torch.uint8 for scale in (match.scale_a, match.scale_b)
    )


def plan_mxfp8_sm120(graphs: Sequence[GraphInfo]) -> Sm120Mxfp8Plan | None:
    """The SM120 sibling of ``plan_mxfp8``: same proof, warp-MMA GEMM."""
    env = CompileEnvironment.current()
    capability = env.config_spec.target_device_capability
    if (
        capability is None
        or capability[0] != 12
        or DeviceFunction.current().config.pid_type != "flat"
    ):
        return None
    match = _match_mxfp8(graphs, HostFunction.current().device_ir)
    if match is None:
        return None
    operands = sm120_mxfp8_operands(match)
    if operands is None:
        return None
    return Sm120Mxfp8Plan(
        match.graph_id,
        operands[0],
        operands[1],
        match.output,
        match.m,
        match.n,
        match.k,
        env.config_spec.num_sm or 1,
        rhs_transposed=match.rhs_transposed,
    )
