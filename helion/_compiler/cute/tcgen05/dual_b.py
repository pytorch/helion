"""Dual-accumulator stacked-B analysis for Blackwell tcgen05 matmuls.

Matches a K-loop carrying two ``aten.addmm`` or accumulating ``hl.dot``
contractions (BF16/FP16 or K-major FP8 ``e4m3``) over the same A operand and
identical ``(tile_m, tile_n, tile_k)`` axes with two B operands (fed by the
shared multi-dot K-loop matcher ``cute_mma._mma_member_chains``):

- Two rank-2 weight tensors (e.g. gated-MLP ``gate`` / ``up`` projections
  ``x @ wg.T`` and ``x @ wu.T``, both contiguous ``w[:I], w[I:]`` and strided
  ``w[0::2], w[1::2]``).
- A single 2-slot weight tensor with any 16B-aligned static size-2 axis indexed
  by literals ``0`` and ``1`` (rank-3 ``[2, J, K]`` / ``[J, 2, K]`` or
  head-batched rank-4 ``[H, 2, J, K]`` / ``[H, J, 2, K]``, e.g. split-half RoPE
  ``x[tile_m, tile_k] @ w4[tile_h.begin, tile_j, 0|1, tile_k].T``).

For a shared right operand, match the equivalent transposed products
``B.T @ A0.T`` and ``B.T @ A1.T`` with one column-major pointwise result.
The FX inputs and outputs keep their original shapes.

Admitted epilogues lower arbitrary cross-accumulator pointwise ops via
``pointwise_epilogue.py`` into a 2-D ``[M, I]`` output (with optional
interleaved ``[M, I, 2]`` or chunk ``[M, 2, I]`` pre-activation pair store), or
store a cross-accumulator interleaved pair ``[M, I, 2]`` / ``[M, H, J, 2]``,
supporting exact 2-D ``[M, I]``, row-vector ``[I]`` / ``[1, I]``, column-vector
``[M]`` / ``[M, 1]`` / stride-``(1, 0)`` ``[M, I]``, and rank-0 device-scalar
auxiliary loads (declining combined-store aux alongside a chunk pre-act store).

Non-swapped lowering executes both contractions in one ``2 * bn``-wide
``tcgen05`` UMMA so ``acc_0`` occupies TMEM columns ``0 .. bn - 1`` and
``acc_1`` occupies columns ``bn .. 2 * bn - 1``; swapped 1-CTA decode
(``8 <= M <= 48``) stages two A rings (``Wg``, ``Wu``) against one shared B
ring (``X^T``) into ``2 * acc_stages`` TMEM slots with direct transposed stores:

- On ``CtaGroup.TWO`` (2-CTA pairs), CTA 0 loads B0 (``bn`` rows) into its
  ``sB`` and CTA 1 loads B1 (``bn`` rows) into its ``sB`` — one B TMA copy
  per CTA, zero weight copy, and zero extra SMEM.
- On ``CtaGroup.ONE`` (1-CTA decode tiles), lowering reuses the members-loop
  stacked-B SMEM/TMA plumbing (``_emit_member_b_atoms`` and
  ``_tcgen05_member_smem_setup``) with ``G = 2`` members.
- The epilogue loads matching ``(acc_0, acc_1)`` subtiles from TMEM, loads any
  2-D auxiliary tensors in the same partition, evaluates the fused FX epilogue
  chains, and TMA-stores the output(s).
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import torch
import torch.fx

from ....language import _tracing_ops
from ....language import memory_ops as lang_memory_ops
from ...indexing_strategy import subscript_tile_info
from ...runtime_tensor_guards import tensors_have_proven_disjoint_storage
from ..cute_epilogue import Tcgen05UnaryEpilogueChain
from ..cute_epilogue import analyze_tcgen05_dual_acc_epilogue_chain
from ..cute_fx_walk import walk_carrier_to_tcgen05_matmul
from ..register_loads import host_load_is_readonly

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ...compile_environment import CompileEnvironment
    from ...device_ir import GraphInfo


@dataclasses.dataclass(frozen=True)
class DualBInterleavedStore:
    """Two stores writing slots 0 and 1 of a contiguous ``[M, I, 2]``,
    chunk ``[M, 2, I]``, or head-batched ``[M, H, J, 2]`` tensor."""

    tensor: torch.Tensor
    store0: torch.fx.Node
    store1: torch.fx.Node
    chain0: Tcgen05UnaryEpilogueChain
    chain1: Tcgen05UnaryEpilogueChain
    batched: bool = False
    chunk: bool = False


@dataclasses.dataclass(frozen=True)
class DualBMatch:
    """Verified dual-accumulator stacked-B K-loop and fused epilogue."""

    primary_dot: torch.fx.Node
    secondary_dot: torch.fx.Node
    rhs2_node: torch.fx.Node
    rhs2_tensor: torch.Tensor
    combined_store: torch.fx.Node | None
    combined_tensor: torch.Tensor | None
    combined_chain: Tcgen05UnaryEpilogueChain | None
    interleaved_store: DualBInterleavedStore | None
    all_stores: tuple[torch.fx.Node, ...]
    final_store: torch.fx.Node
    rhs_slot_axis: int | None = None
    rhs_slot_rank: int = 0
    batch_block_id: int | None = None
    shared_rhs: bool = False

    @property
    def has_preact(self) -> bool:
        return self.interleaved_store is not None

    @property
    def primary_output_tensor(self) -> torch.Tensor:
        if self.combined_tensor is not None:
            return self.combined_tensor
        assert self.interleaved_store is not None
        return self.interleaved_store.tensor


def _is_zero_offset(value: object) -> bool:
    return type(value) is int and value == 0


def _check_unshifted_tile_axis(
    env: CompileEnvironment,
    sub: object,
    expected_block_id: int,
) -> bool:
    info = subscript_tile_info(env, sub) if isinstance(sub, torch.fx.Node) else None
    return (
        info is not None
        and env.canonical_block_id(info.block_id)
        == env.canonical_block_id(expected_block_id)
        and _is_zero_offset(info.offset)
        and (info.mask_offset is None or _is_zero_offset(info.mask_offset))
    )


def _match_dual_b_store_base(
    store_node: torch.fx.Node,
    *,
    env: CompileEnvironment,
    m_block_id: int,
    n_block_id: int,
    expected_mn: tuple[int, int],
    expected_ndim: int,
    m_dim: int = 0,
    n_dim: int = 1,
) -> tuple[torch.Tensor, Sequence[object]] | None:
    """Validate common store invariants for a dual-B destination: unshifted
    ``(tile_m, tile_n)`` axes, no extra mask, and exact ``(M, I)`` extents so
    TMA clipping matches the GEMM loop domain."""
    if (
        store_node.op != "call_function"
        or store_node.target is not lang_memory_ops.store
        or len(store_node.args) < 3
    ):
        return None
    target_node = store_node.args[0]
    subscript = store_node.args[1]
    extra_mask = store_node.args[3] if len(store_node.args) > 3 else None
    if (
        extra_mask is not None
        or not isinstance(target_node, torch.fx.Node)
        or not isinstance(subscript, (list, tuple))
        or len(subscript) != expected_ndim
    ):
        return None
    tensor = target_node.meta.get("val")
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.ndim != expected_ndim
        or tensor.dtype not in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return None
    if (
        type(tensor.shape[m_dim]) is not int
        or type(tensor.shape[n_dim]) is not int
        or (tensor.shape[m_dim], tensor.shape[n_dim]) != expected_mn
    ):
        return None
    if not (
        _check_unshifted_tile_axis(env, subscript[m_dim], m_block_id)
        and _check_unshifted_tile_axis(env, subscript[n_dim], n_block_id)
    ):
        return None
    return tensor, subscript


def _is_interleaved_pair_store(
    store_node: torch.fx.Node,
    *,
    env: CompileEnvironment,
    m_block_id: int,
    n_block_id: int,
    expected_mn: tuple[int, int],
    batch_block_id: int | None = None,
    expected_batch: int | None = None,
) -> tuple[torch.Tensor, int, bool] | None:
    """Match ``y3[tile_m, tile_n, 0|1] = val`` (rank-3 ``[M, I, 2]``) or
    ``out4[tile_m, tile_h.begin, tile_n, 0|1] = val`` (rank-4 ``[M, H, J, 2]``)."""
    from ..cute_mma import _tile_begin_block_id

    if batch_block_id is not None:
        base = _match_dual_b_store_base(
            store_node,
            env=env,
            m_block_id=m_block_id,
            n_block_id=n_block_id,
            expected_mn=expected_mn,
            expected_ndim=4,
            m_dim=0,
            n_dim=2,
        )
        if base is None:
            return None
        tensor, subscript = base
        h_sub = subscript[1]
        h_bid = (
            _tile_begin_block_id(h_sub) if isinstance(h_sub, torch.fx.Node) else None
        )
        if (
            h_bid is None
            or env.canonical_block_id(h_bid) != env.canonical_block_id(batch_block_id)
            or expected_batch is None
            or tensor.shape[1] != expected_batch
            or tensor.shape[3] != 2
            or tensor.stride(3) != 1
            or tensor.stride(2) != 2
            or (tensor.stride(1) * tensor.element_size()) % 16 != 0
            or (tensor.stride(0) * tensor.element_size()) % 16 != 0
        ):
            return None
        slot = subscript[3]
        if type(slot) is not int or slot not in (0, 1):
            return None
        return tensor, slot, True

    base = _match_dual_b_store_base(
        store_node,
        env=env,
        m_block_id=m_block_id,
        n_block_id=n_block_id,
        expected_mn=expected_mn,
        expected_ndim=3,
    )
    if base is None:
        return None
    tensor, subscript = base
    if (
        tensor.shape[2] != 2
        or tensor.stride(2) != 1
        or tensor.stride(1) != 2
        or (tensor.stride(0) * tensor.element_size()) % 16 != 0
    ):
        return None
    slot = subscript[2]
    if type(slot) is not int or slot not in (0, 1):
        return None
    return tensor, slot, False


def _is_chunk_pair_store(
    store_node: torch.fx.Node,
    *,
    env: CompileEnvironment,
    m_block_id: int,
    n_block_id: int,
    expected_mn: tuple[int, int],
) -> tuple[torch.Tensor, int] | None:
    """Match ``y_chunk[tile_m, 0|1, tile_n] = val`` on a contiguous
    ``[M, 2, I]`` chunk view of ``[M, 2*I]`` with 16B-aligned slot and row
    strides."""
    base = _match_dual_b_store_base(
        store_node,
        env=env,
        m_block_id=m_block_id,
        n_block_id=n_block_id,
        expected_mn=expected_mn,
        expected_ndim=3,
        m_dim=0,
        n_dim=2,
    )
    if base is None:
        return None
    tensor, subscript = base
    if (
        tensor.shape[1] != 2
        or tensor.stride(2) != 1
        or tensor.stride(1) < expected_mn[1]
        or (tensor.shape[0] > 1 and tensor.stride(0) < 2 * tensor.stride(1))
        or (tensor.stride(1) * tensor.element_size()) % 16 != 0
        or (tensor.stride(0) * tensor.element_size()) % 16 != 0
    ):
        return None
    slot = subscript[1]
    if type(slot) is not int or slot not in (0, 1):
        return None
    return tensor, slot


def _is_plain_2d_store(
    store_node: torch.fx.Node,
    *,
    env: CompileEnvironment,
    m_block_id: int,
    n_block_id: int,
    expected_mn: tuple[int, int],
    shared_rhs: bool,
) -> torch.Tensor | None:
    """The destination is row-major in the common-input frame."""
    m_dim, n_dim = (1, 0) if shared_rhs else (0, 1)
    base = _match_dual_b_store_base(
        store_node,
        env=env,
        m_block_id=m_block_id,
        n_block_id=n_block_id,
        expected_mn=expected_mn,
        expected_ndim=2,
        m_dim=m_dim,
        n_dim=n_dim,
    )
    if base is None:
        return None
    tensor, _subscript = base
    if (
        tensor.stride(n_dim) != 1
        or (tensor.stride(m_dim) * tensor.element_size()) % 16 != 0
    ):
        return None
    if shared_rhs and tensor.stride(m_dim) < expected_mn[1]:
        return None
    return tensor


def _loads_own_output(load_node: torch.fx.Node, store_node: torch.fx.Node) -> bool:
    """Whether ``load_node`` reads exactly the tile that ``store_node`` writes:

        in_out0[tile_y, tile_x] = in_out0[tile_y, tile_x] + acc + acc1

    The epilogue loads every subtile once, before it stores that subtile, and no
    other tile touches those elements. ``in_out0[:1, tile_x]`` would read row 0
    again after the first subtile stored it.
    """
    target, output = load_node.args[0], store_node.args[0]
    return (
        isinstance(target, torch.fx.Node)
        and isinstance(output, torch.fx.Node)
        and target.meta.get("val") is output.meta.get("val")
        and bool(load_node.args[1] == store_node.args[1])
    )


def _validate_dual_b_aux_loads(
    chain: Tcgen05UnaryEpilogueChain,
    *,
    env: CompileEnvironment,
    graphs: Sequence[GraphInfo],
    m_block_id: int,
    n_block_id: int,
    expected_mn: tuple[int, int],
    combined_store: torch.fx.Node | None = None,
) -> bool:
    """Validate auxiliary tensor loads for dual-B epilogues. They are read-only,
    or the tile that ``combined_store`` overwrites:
    - exact 2-D row-major ``[M, J]`` (``broadcast_axis is None``, e.g. RoPE ``cos``/``sin``);
    - row-vector broadcast ``[J]`` or ``[1, J]`` (``broadcast_axis in (0, 1)``, e.g. FP8 ``sb`` / bias);
    - column-vector broadcast ``[M]``, ``[M, 1]``, or stride-``(1, 0)`` ``[M, J]``
      (``broadcast_axis == 2``, e.g. FP8 ``sa`` / rowwise rstd)."""
    exp_m, exp_n = expected_mn
    for aux in chain.auxiliary_tensor_loads:
        load_node = aux.load_node
        if (
            load_node.op != "call_function"
            or load_node.target is not lang_memory_ops.load
            or len(load_node.args) < 2
        ):
            return False
        extra_mask = load_node.args[2] if len(load_node.args) > 2 else None
        if extra_mask is not None:
            return False
        own = combined_store is not None and _loads_own_output(
            load_node, combined_store
        )
        if not host_load_is_readonly(
            load_node,
            env,
            graphs,
            exempt=(combined_store,) if own and combined_store is not None else (),
            allow_unbound=True,
        ):
            return False
        target_node = load_node.args[0]
        subscript = load_node.args[1]
        if not isinstance(target_node, torch.fx.Node) or not isinstance(
            subscript, (list, tuple)
        ):
            return False
        tensor = target_node.meta.get("val")
        if not isinstance(tensor, torch.Tensor) or tensor.dtype not in (
            torch.bfloat16,
            torch.float16,
            torch.float32,
        ):
            return False
        if aux.broadcast_axis is None:
            if (
                len(subscript) != 2
                or tensor.ndim != 2
                or tuple(tensor.shape) != expected_mn
                or tensor.stride(1) != 1
                or not _check_unshifted_tile_axis(env, subscript[0], m_block_id)
                or not _check_unshifted_tile_axis(env, subscript[1], n_block_id)
            ):
                return False
        elif aux.broadcast_axis in (0, 1):
            if tensor.ndim == 1:
                if (
                    len(subscript) != 1
                    or tuple(tensor.shape) != (exp_n,)
                    or tensor.stride() != (1,)
                    or not _check_unshifted_tile_axis(env, subscript[0], n_block_id)
                ):
                    return False
            elif tensor.ndim == 2:
                if (
                    len(subscript) != 2
                    or tuple(tensor.shape) != (1, exp_n)
                    or tensor.stride(1) != 1
                    or not _check_unshifted_tile_axis(env, subscript[1], n_block_id)
                    or not (
                        subscript[0] == slice(None)
                        or _check_unshifted_tile_axis(env, subscript[0], m_block_id)
                    )
                ):
                    return False
            else:
                return False
        elif aux.broadcast_axis == 2:
            if tensor.ndim == 1:
                if (
                    len(subscript) != 1
                    or tuple(tensor.shape) != (exp_m,)
                    or tensor.stride() != (1,)
                    or not _check_unshifted_tile_axis(env, subscript[0], m_block_id)
                ):
                    return False
            elif tensor.ndim == 2 and tuple(tensor.shape) == (exp_m, 1):
                if (
                    len(subscript) != 2
                    or tensor.stride(0) != 1
                    or not _check_unshifted_tile_axis(env, subscript[0], m_block_id)
                    or subscript[1] != slice(None)
                ):
                    return False
            elif tensor.ndim == 2 and tuple(tensor.shape) == expected_mn:
                if (
                    len(subscript) != 2
                    or tensor.stride(0) != 1
                    or tensor.stride(1) != 0
                    or not _check_unshifted_tile_axis(env, subscript[0], m_block_id)
                    or not _check_unshifted_tile_axis(env, subscript[1], n_block_id)
                ):
                    return False
            else:
                return False
        else:
            return False
    for rs in chain.runtime_scalars:
        if isinstance(rs.source, torch.fx.Node):
            if not host_load_is_readonly(rs.source, env, graphs, allow_unbound=True):
                return False
    return True


def match_dual_b_pair(
    dot0: torch.fx.Node,
    dot1: torch.fx.Node,
    *,
    graphs: Sequence[GraphInfo] | None,
    env: CompileEnvironment,
) -> DualBMatch | None:
    """Validate a shared-input two-dot K-loop pair (from ``cute_mma._mma_member_chains``)
    and its fused cross-accumulator epilogue stores. Returns ``None`` unless
    every consumer of both accumulators is covered by the dual-B epilogue."""
    from ..cute_mma import _analyze_mma_operands
    from ..cute_mma import _is_zero_init_acc_node
    from ..cute_mma import _member_dot_operands
    from ..cute_mma import cute_f32_mma_matches_dot

    if graphs is None or len(graphs) < 2:
        return None
    out_node = dot0.graph.output_node()
    out_args = out_node.args[0] if out_node.args else None
    if not (
        isinstance(out_args, (list, tuple))
        and len(out_args) == 2
        and out_args[0] is dot0
        and out_args[1] is dot1
    ):
        return None
    ops0 = _member_dot_operands(dot0)
    ops1 = _member_dot_operands(dot1)
    if ops0 is None or ops1 is None:
        return None
    acc0_node, lhs_node, rhs0_node = ops0
    acc1_node, lhs1_node, rhs1_node = ops1
    shared_rhs = lhs_node is not lhs1_node
    if (shared_rhs and rhs0_node is not rhs1_node) or not (
        _is_zero_init_acc_node(acc0_node, graphs=graphs)
        and _is_zero_init_acc_node(acc1_node, graphs=graphs)
    ):
        return None
    acc0_val = acc0_node.meta.get("val")
    acc1_val = acc1_node.meta.get("val")
    if not (
        isinstance(acc0_val, torch.Tensor)
        and acc0_val.dtype is torch.float32
        and isinstance(acc1_val, torch.Tensor)
        and acc1_val.dtype is torch.float32
    ):
        return None

    op0 = _analyze_mma_operands(lhs_node, rhs0_node, env, allow_slot_slice_rhs=True)
    op1 = _analyze_mma_operands(lhs1_node, rhs1_node, env, allow_slot_slice_rhs=True)
    if op0 is None or op1 is None:
        return None
    if shared_rhs:
        # A0 @ B and A1 @ B become B.T @ A0.T and B.T @ A1.T.
        # The shared frame is a view. Keep the original FX inputs for
        # fallback, the storage proofs and the two underlying TMA maps.
        if any(
            op.has_leading_passthrough
            or op.requires_pure_tma_tcgen05
            or op.prologue is not None
            or op.lhs.matrix_major != "row"
            or op.rhs.matrix_major != "col"
            or op.lhs.mma_dtype not in (torch.float16, torch.bfloat16)
            or op.rhs.rhs_fixed_n is not None
            or op.lhs.cast_dtype is not None
            or op.rhs.cast_dtype is not None
            or op.lhs.source_fake.ndim != 2
            or op.rhs.source_fake.ndim != 2
            for op in (op0, op1)
        ):
            return None
        op0, op1 = op0.shared_rhs_view(), op1.shared_rhs_view()
        rhs1_node = lhs1_node
    for dot_n, acc_n, op in ((dot0, acc0_node, op0), (dot1, acc1_node, op1)):
        if dot_n.target is torch.ops.aten.addmm.default:
            continue
        acc_val = acc_n.meta.get("val")
        acc_dtype = acc_val.dtype if isinstance(acc_val, torch.Tensor) else None
        out_dtype_arg = dot_n.args[3] if len(dot_n.args) == 4 else None
        out_dtype = out_dtype_arg if isinstance(out_dtype_arg, torch.dtype) else None
        if acc_dtype != torch.float32 or not cute_f32_mma_matches_dot(
            op.lhs.source_fake.dtype,
            op.rhs.source_fake.dtype,
            acc_dtype,
            out_dtype,
        ):
            return None
    if (
        op0.lhs.mma_dtype not in (torch.bfloat16, torch.float16, torch.float8_e4m3fn)
        or op0.rhs.mma_dtype != op0.lhs.mma_dtype
        or op1.rhs.mma_dtype != op0.lhs.mma_dtype
        or (
            op0.lhs.mma_dtype == torch.float8_e4m3fn
            and (
                op0.lhs.matrix_major != "row"
                or op0.rhs.matrix_major != "col"
                or op1.rhs.matrix_major != "col"
            )
        )
        or op0.rhs.source_to_logical_order != op1.rhs.source_to_logical_order
        or env.canonical_block_id(op0.m_block_id)
        != env.canonical_block_id(op1.m_block_id)
        or env.canonical_block_id(op0.n_block_id)
        != env.canonical_block_id(op1.n_block_id)
        or env.canonical_block_id(op0.k_block_id)
        != env.canonical_block_id(op1.k_block_id)
    ):
        return None

    lhs_fake = op0.lhs.source_fake
    rhs0_fake = op0.rhs.source_fake
    rhs1_fake = op1.rhs.source_fake
    if (
        not isinstance(lhs_fake, torch.Tensor)
        or not isinstance(rhs0_fake, torch.Tensor)
        or not isinstance(rhs1_fake, torch.Tensor)
        or lhs_fake.ndim != 2
    ):
        return None

    slot_rhs = op0.rhs.slot_index is not None or op1.rhs.slot_index is not None
    rhs_slot_axis: int | None = None
    rhs_slot_rank = 0
    batch_block_id: int | None = None
    expected_batch: int | None = None
    if slot_rhs:
        # General 2-slot RHS slice (rank-3 [2, J, K]/[J, 2, K] or head-batched
        # rank-4 [H, 2, J, K]/[H, J, 2, K]) over a single weight tensor.
        if (
            op0.rhs.slot_index != 0
            or op1.rhs.slot_index != 1
            or op0.rhs.slot_axis is None
            or op0.rhs.slot_axis != op1.rhs.slot_axis
            or op0.lhs.is_leading_passthrough
            or rhs0_fake is not rhs1_fake
            or rhs0_fake.ndim not in (3, 4)
        ):
            return None
        rhs_slot_axis = op0.rhs.slot_axis
        rhs_slot_rank = rhs0_fake.ndim
        if rhs_slot_rank == 4:
            if (
                not op0.rhs.is_leading_passthrough
                or not op1.rhs.is_leading_passthrough
                or op0.leading_passthrough_block_id is None
                or op1.leading_passthrough_block_id is None
                or env.canonical_block_id(op0.leading_passthrough_block_id)
                != env.canonical_block_id(op1.leading_passthrough_block_id)
                or type(rhs0_fake.shape[0]) is not int
            ):
                return None
            batch_block_id = op0.leading_passthrough_block_id
            expected_batch = rhs0_fake.shape[0]
        elif op0.has_leading_passthrough or op1.has_leading_passthrough:
            return None
        if lhs_fake.stride(1) == 1:
            if (lhs_fake.stride(0) * lhs_fake.element_size()) % 16 != 0:
                return None
        elif lhs_fake.stride(0) == 1:
            if (lhs_fake.stride(1) * lhs_fake.element_size()) % 16 != 0:
                return None
        else:
            return None
    else:
        if (
            op0.has_leading_passthrough
            or op1.has_leading_passthrough
            or rhs0_fake.ndim != 2
            or rhs1_fake.ndim != 2
            or tuple(rhs0_fake.shape) != tuple(rhs1_fake.shape)
            or tuple(rhs0_fake.stride()) != tuple(rhs1_fake.stride())
        ):
            return None
        # Both B operands must satisfy TMA 16-byte outer-stride alignment
        # (admits both contiguous chunk w[:I], w[I:] and strided w[0::2], w[1::2]).
        for t in (lhs_fake, rhs0_fake, rhs1_fake):
            if t.stride(1) == 1:
                if (t.stride(0) * t.element_size()) % 16 != 0:
                    return None
            elif t.stride(0) == 1:
                if (t.stride(1) * t.element_size()) % 16 != 0:
                    return None
            else:
                return None

    m_extent = op0.lhs.matrix_rows
    n_extent = op0.rhs.matrix_cols
    if type(m_extent) is not int or type(n_extent) is not int:
        return None
    expected_mn = (m_extent, n_extent)

    # Locate the K-loop graph id and the enclosing root graph.
    k_graph_id: int | None = None
    root_graph: torch.fx.Graph | None = None
    inner_outputs: dict[int, tuple[torch.fx.Node | None, ...]] = {}
    for gi, info in enumerate(graphs):
        out = info.graph.output_node()
        out_val = out.args[0] if out.args else None
        if isinstance(out_val, (list, tuple)):
            inner_outputs[gi] = tuple(
                n if isinstance(n, torch.fx.Node) else None for n in out_val
            )
        elif isinstance(out_val, torch.fx.Node):
            inner_outputs[gi] = (out_val,)
        else:
            inner_outputs[gi] = ()
        if info.graph is dot0.graph:
            k_graph_id = gi
    if k_graph_id is None:
        return None
    for info in graphs:
        for n in info.graph.nodes:
            if (
                n.op == "call_function"
                and n.target is _tracing_ops._for_loop
                and n.args
                and n.args[0] == k_graph_id
            ):
                root_graph = info.graph
                break
        if root_graph is not None:
            break
    if root_graph is None:
        return None

    # Collect every node in root_graph that depends on dot0 or dot1.
    target_set = {dot0, dot1}
    carrier_nodes: set[torch.fx.Node] = set()
    for n in root_graph.nodes:
        if walk_carrier_to_tcgen05_matmul(n, target_set, inner_outputs) is not None:
            carrier_nodes.add(n)
    if not carrier_nodes:
        return None
    reachable: set[torch.fx.Node] = set(carrier_nodes)
    for n in root_graph.nodes:
        if any(inp in reachable for inp in n.all_input_nodes):
            reachable.add(n)

    # Every side-effecting consumer of {dot0, dot1} must be a supported store.
    stores_in_order: list[torch.fx.Node] = []
    for n in root_graph.nodes:
        if n not in reachable:
            continue
        if n.op == "call_function" and n.target is lang_memory_ops.store:
            stores_in_order.append(n)
        elif n.op == "output":
            continue
        elif not n.users:
            return None
    if not stores_in_order:
        return None

    combined_store: torch.fx.Node | None = None
    combined_tensor: torch.Tensor | None = None
    combined_chain: Tcgen05UnaryEpilogueChain | None = None
    inter_slots: dict[
        int, tuple[torch.Tensor, torch.fx.Node, Tcgen05UnaryEpilogueChain, bool, bool]
    ] = {}
    inter_tensor: torch.Tensor | None = None
    inter_is_chunk: bool | None = None

    for st in stores_in_order:
        val_node = st.args[2]
        if not isinstance(val_node, torch.fx.Node):
            return None
        if batch_block_id is None:
            plain_out = _is_plain_2d_store(
                st,
                env=env,
                m_block_id=op0.m_block_id,
                n_block_id=op0.n_block_id,
                expected_mn=expected_mn,
                shared_rhs=shared_rhs,
            )
            if plain_out is not None:
                if combined_store is not None:
                    return None
                chain = analyze_tcgen05_dual_acc_epilogue_chain(
                    val_node,
                    primary_anchor=dot0,
                    secondary_anchor=dot1,
                    inner_outputs_by_graph_id=inner_outputs,
                    output_global_shape=tuple(plain_out.shape),
                )
                if (
                    chain is None
                    or not chain.uses_second_carrier
                    or not _validate_dual_b_aux_loads(
                        chain,
                        env=env,
                        graphs=graphs,
                        m_block_id=op0.m_block_id,
                        n_block_id=op0.n_block_id,
                        expected_mn=expected_mn,
                        combined_store=st,
                    )
                ):
                    return None
                if shared_rhs and (
                    chain.auxiliary_tensor_loads
                    or not all(
                        tensors_have_proven_disjoint_storage(
                            env, plain_out, source, allow_unbound=True
                        )
                        for source in (lhs_fake, rhs0_fake, rhs1_fake)
                    )
                ):
                    return None
                combined_store = st
                combined_tensor = plain_out
                combined_chain = chain
                continue
        if shared_rhs:
            return None
        inter = _is_interleaved_pair_store(
            st,
            env=env,
            m_block_id=op0.m_block_id,
            n_block_id=op0.n_block_id,
            expected_mn=expected_mn,
            batch_block_id=batch_block_id,
            expected_batch=expected_batch,
        )
        chunk = (
            _is_chunk_pair_store(
                st,
                env=env,
                m_block_id=op0.m_block_id,
                n_block_id=op0.n_block_id,
                expected_mn=expected_mn,
            )
            if inter is None and batch_block_id is None
            else None
        )
        if inter is not None or chunk is not None:
            if inter is not None:
                y_pair, slot, is_batched = inter
                is_chunk = False
            else:
                assert chunk is not None
                y_pair, slot = chunk
                is_batched = False
                is_chunk = True
            if (
                slot in inter_slots
                or (inter_tensor is not None and inter_tensor is not y_pair)
                or (inter_is_chunk is not None and inter_is_chunk != is_chunk)
            ):
                return None
            chain = analyze_tcgen05_dual_acc_epilogue_chain(
                val_node,
                primary_anchor=dot0,
                secondary_anchor=dot1,
                inner_outputs_by_graph_id=inner_outputs,
                output_global_shape=expected_mn,
            )
            if chain is None or (
                (
                    bool(chain.auxiliary_tensor_loads)
                    or any(
                        isinstance(rs.source, torch.fx.Node)
                        and not host_load_is_readonly(
                            rs.source, env, graphs, allow_unbound=True
                        )
                        for rs in chain.runtime_scalars
                    )
                )
                if is_chunk
                else not _validate_dual_b_aux_loads(
                    chain,
                    env=env,
                    graphs=graphs,
                    m_block_id=op0.m_block_id,
                    n_block_id=op0.n_block_id,
                    expected_mn=expected_mn,
                )
            ):
                return None
            inter_tensor = y_pair
            inter_is_chunk = is_chunk
            inter_slots[slot] = (y_pair, st, chain, is_batched, is_chunk)
            continue
        return None

    interleaved_store: DualBInterleavedStore | None = None
    if inter_slots:
        if 0 not in inter_slots or 1 not in inter_slots or inter_tensor is None:
            return None
        interleaved_store = DualBInterleavedStore(
            tensor=inter_tensor,
            store0=inter_slots[0][1],
            store1=inter_slots[1][1],
            chain0=inter_slots[0][2],
            chain1=inter_slots[1][2],
            batched=inter_slots[0][3],
            chunk=inter_slots[0][4],
        )

    if combined_store is not None:
        # Combined store (e.g. gated MLP) with optional preceding interleaved
        # [M, I, 2] or chunk [M, 2, I] pre-activation pair stores.
        if combined_tensor is None or combined_chain is None:
            return None
        if interleaved_store is not None:
            if stores_in_order[-1] is not combined_store:
                return None
            if (
                interleaved_store.chain0.auxiliary_tensor_loads
                or interleaved_store.chain1.auxiliary_tensor_loads
            ):
                return None
            # The chunk [M, 2, I] pre-activation emitter currently requires
            # 4-warp m128 mode on two-CTA bm=128, which auxiliary tensor loads
            # on the combined store disable. Decline chunk pre + combined aux
            # cleanly before operand loads are suppressed.
            if interleaved_store.chunk and combined_chain.auxiliary_tensor_loads:
                return None
            # Combined and pre-activation TMA stores run in one commit group
            # without inter-store completion fences; reject destinations that
            # share storage at compile time (runtime aliasing is guarded by
            # helion_mma_dag_alias).
            if (
                combined_tensor.untyped_storage()._cdata
                == interleaved_store.tensor.untyped_storage()._cdata
            ):
                return None
            c_prov = env.tensor_storage_provenance(combined_tensor)
            i_prov = env.tensor_storage_provenance(interleaved_store.tensor)
            if (
                c_prov is not None
                and i_prov is not None
                and ({o for o, _ in c_prov} & {o for o, _ in i_prov})
            ):
                return None
    else:
        # Interleaved-only pair store (rank-3 [M, I, 2] or batched [M, H, J, 2])
        # requires cross-accumulator dependence so disjoint projections stay on
        # the members-loop path.
        if (
            interleaved_store is None
            or interleaved_store.chunk
            or not (
                interleaved_store.chain0.uses_second_carrier
                and interleaved_store.chain1.uses_second_carrier
            )
        ):
            return None

    # Absorbing pre-activation stores until the combined store and issuing async
    # TMA stores without trailing completion waits is only sound when no other
    # load, store, atomic, or opaque assembly in the reachable graphs can
    # observe or mutate the destinations.
    from ...device_ir import reachable_graphs
    from ..register_loads import _host_memory_effects
    from ..register_loads import has_opaque_inline_asm

    reached = reachable_graphs(graphs)
    if has_opaque_inline_asm(reached):
        return None
    matched_effects = {
        op0.lhs.load,
        op0.rhs.load,
        op1.rhs.load,
        *stores_in_order,
    }
    if combined_chain is not None:
        matched_effects.update(
            aux.load_node for aux in combined_chain.auxiliary_tensor_loads
        )
        matched_effects.update(
            rs.source
            for rs in combined_chain.runtime_scalars
            if isinstance(rs.source, torch.fx.Node)
        )
    if interleaved_store is not None:
        for inter_chain in (interleaved_store.chain0, interleaved_store.chain1):
            matched_effects.update(
                aux.load_node for aux in inter_chain.auxiliary_tensor_loads
            )
            matched_effects.update(
                rs.source
                for rs in inter_chain.runtime_scalars
                if isinstance(rs.source, torch.fx.Node)
            )
    if any(
        effect not in matched_effects
        for effect, _target in _host_memory_effects(reached, loads=True)
    ):
        return None

    return DualBMatch(
        shared_rhs=shared_rhs,
        primary_dot=dot0,
        secondary_dot=dot1,
        rhs2_node=rhs1_node,
        rhs2_tensor=rhs1_fake,
        combined_store=combined_store,
        combined_tensor=combined_tensor,
        combined_chain=combined_chain,
        interleaved_store=interleaved_store,
        all_stores=tuple(stores_in_order),
        final_store=stores_in_order[-1],
        rhs_slot_axis=rhs_slot_axis,
        rhs_slot_rank=rhs_slot_rank,
        batch_block_id=batch_block_id,
    )
