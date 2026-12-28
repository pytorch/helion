"""Un-tiled fixed-N RHS analysis for tcgen05 row-epilogue matmuls.

Admits matmuls whose N dimension is a compile-time static extent ``D`` sliced
whole (``:``) rather than tiled by a block variable, optionally walked across
an outer unit-step tile axis ``tile_h`` (``FixedBlockSizeSource(1)`` of static
extent ``H``):

1. ``w[:, tile_k].T`` (K contiguous) or, for ``addmm``, ``b[tile_k, :]``
   (K or N contiguous):
   ``H = 1``, ``2 <= D <= 256``, ``logical_n = D``,
   ``bn = 8`` for ``D <= 8`` (TMA zero-filled when ``D < 8``) or
   ``ceil(D / 16) * 16`` for ``D > 8`` (e.g. MoE routers / small-N projections
   with ``hl.zeros([tile_m, E])``).
2. ``w3[tile_h.begin, :, tile_k].T``: ``H >= 1``, power-of-two
   ``D in {16, 32, 64, 128, 256}``, ``N = H * D``, ``bn = D``
   (e.g. per-head Q/K projection + RMSNorm ``q_proj_qknorm``).
3. Interleaved even/odd pair ``w4[tile_h.begin, :, 0, tile_k].T`` and
   ``w4[tile_h.begin, :, 1, tile_k].T`` (or rank-3 ``H = 1`` pair) with
   power-of-two ``2 * J in {16, 32, 64, 128, 256}``: folded into a single
   contiguous ``bn = 2 * J`` GEMM when ``stride(j) == 2 * stride(slot)``
   (e.g. ``q_proj_qknorm_rope``), so adjacent accumulator columns ``(2*p, 2*p+1)``
   hold ``(acc_e[p], acc_o[p])`` with one TMA B load and one tcgen05 MMA.
"""

from __future__ import annotations

from dataclasses import dataclass
import operator
from typing import TYPE_CHECKING

import torch
import torch.fx as fx

from ....language import _tracing_ops
from ....language import creation_ops
from ....language import memory_ops as lang_memory_ops
from ....language import tile_ops
from ...compile_environment import CompileEnvironment
from ...compile_environment import FixedBlockSizeSource

if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Sequence

    from ...device_ir import GraphInfo

_FIXED_N_WIDTHS: tuple[int, ...] = (16, 32, 64, 128, 256)
_MAX_FIXED_N = 256
MIN_ROW_SUM = 16


def supports_group_width(width: int) -> bool:
    """The fixed width in w[group.begin, :, tile_r].T."""
    return width in _FIXED_N_WIDTHS


def full_row_width(n: int) -> int:
    """Physical width used by fixed-N search, or zero for a tiled RHS."""
    if not 2 <= n <= _MAX_FIXED_N:
        return 0
    return 8 if n <= 8 else ((n + 15) // 16) * 16


@dataclass(frozen=True)
class Tcgen05FixedNInfo:
    """Geometry and flat 2-D TMA view facts for an un-tiled fixed-N RHS."""

    width: int
    heads: int
    head_block_id: int | None
    rhs_source_fake: torch.Tensor
    rhs_n_stride_dim: int
    rhs_k_stride_dim: int
    rhs_contig_checks: tuple[tuple[int, int, int], ...]
    logical_n: int | None = None
    tiled_n_block_id: int | None = None
    interleaved_partner_addmm: fx.Node | None = None
    interleaved_partner_load: fx.Node | None = None
    interleaved_partner_permute: fx.Node | None = None

    @property
    def valid_width(self) -> int:
        return self.width if self.logical_n is None else self.logical_n

    @property
    def total_n(self) -> int:
        return (
            self.valid_width
            if self.tiled_n_block_id is not None
            else self.heads * self.valid_width
        )

    @property
    def is_interleaved_pair(self) -> bool:
        return self.interleaved_partner_addmm is not None


def _static_int(val: object) -> int | None:
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    if isinstance(val, torch.SymInt):
        expr = val.node.expr
        if getattr(expr, "is_Integer", False):
            return int(str(expr))
    return None


def _is_full_slice(item: object) -> bool:
    return (
        isinstance(item, slice)
        and item.start is None
        and item.stop is None
        and item.step is None
    )


def _extract_unit_tile_begin_block_id(
    item: object, env: CompileEnvironment
) -> int | None:
    """Match ``tile_begin(block_size_h)`` where ``block_size_h`` is a
    ``FixedBlockSizeSource(1)`` with a positive static extent."""
    if not isinstance(item, fx.Node) or item.target is not tile_ops.tile_begin:
        return None
    if len(item.args) != 1:
        return None
    arg = item.args[0]
    sym = arg.meta.get("val") if isinstance(arg, fx.Node) else arg
    bid = env.resolve_block_id(sym)
    if bid is None or not (0 <= bid < len(env.block_sizes)):
        return None
    binfo = env.block_sizes[bid]
    if not isinstance(binfo.block_size_source, FixedBlockSizeSource):
        return None
    if binfo.block_size_source.value != 1:
        return None
    if _static_int(binfo.size) is None:
        return None
    return bid


def _extract_k_block_id(
    item: object, env: CompileEnvironment, k_extent: int | torch.SymInt
) -> int | None:
    if not isinstance(item, fx.Node):
        return None
    sym = item.meta.get("val")
    bid = env.resolve_block_id(sym)
    if bid is None or not (0 <= bid < len(env.block_sizes)):
        return None
    bsize = env.block_sizes[bid].size
    if not isinstance(bsize, (int, torch.SymInt)) or not env.known_equal(
        bsize, k_extent
    ):
        return None
    return bid


def _check_contig_triple(
    tensor: torch.Tensor, outer_dim: int, inner_dim: int, factor: int
) -> bool:
    s_out = _static_int(tensor.stride(outer_dim))
    s_in = _static_int(tensor.stride(inner_dim))
    if s_out is None or s_in is None or s_in <= 0:
        return False
    return s_out == factor * s_in


def _unwrap_permute_2d(node: fx.Node) -> tuple[fx.Node, tuple[int, int] | None]:
    if (
        node.op == "call_function"
        and node.target is torch.ops.aten.permute.default
        and len(node.args) == 2
        and isinstance(node.args[0], fx.Node)
        and isinstance(node.args[1], (list, tuple))
        and tuple(node.args[1]) == (1, 0)
    ):
        return node.args[0], (1, 0)
    return node, None


def _host_tensor_of_load(load_node: fx.Node) -> tuple[fx.Node, torch.Tensor] | None:
    if load_node.op != "call_function" or load_node.target is not lang_memory_ops.load:
        return None
    if len(load_node.args) < 2:
        return None
    if len(load_node.args) >= 3 and load_node.args[2] is not None:
        return None
    if len(load_node.args) >= 4 and load_node.args[3] is not None:
        return None
    host_node = load_node.args[0]
    if not isinstance(host_node, fx.Node):
        return None
    fake = host_node.meta.get("val")
    if not isinstance(fake, torch.Tensor):
        return None
    return host_node, fake


def _find_interleaved_partner_addmm(
    anchor_addmm: fx.Node,
    lhs_node: fx.Node,
    rhs_host: fx.Node,
    h_item: object | None,
    k_item: fx.Node,
    slot_dim: int,
    h_dim: int | None,
    j_dim: int,
    k_dim: int,
    transposed: bool,
    j_item: object | None = None,
) -> tuple[fx.Node, fx.Node, fx.Node | None] | None:
    """Look in the same K-loop graph for the slot-1 sibling ``addmm`` sharing
    ``lhs_node``, ``rhs_host``, ``tile_h``, and ``tile_k``.

    Requires the partner's load, permute, and ``addmm`` to appear strictly after
    ``anchor_addmm`` in graph order so ``anchor_addmm`` is always lowered and
    committed to ``cute_state.tcgen05.matmul_fx_nodes`` before suppression checks
    visit any partner node.
    """
    graph = anchor_addmm.graph
    node_pos = {n: idx for idx, n in enumerate(graph.nodes)}
    anchor_pos = node_pos.get(anchor_addmm)
    if anchor_pos is None:
        return None
    for cand in graph.nodes:
        if cand is anchor_addmm or cand.op != "call_function":
            continue
        if node_pos[cand] <= anchor_pos:
            continue
        if cand.target is not torch.ops.aten.addmm.default or len(cand.args) != 3:
            continue
        if cand.args[1] is not lhs_node:
            continue
        rhs_arg = cand.args[2]
        if not isinstance(rhs_arg, fx.Node):
            continue
        load_node, perm = _unwrap_permute_2d(rhs_arg)
        if (perm is not None) != transposed:
            continue
        if node_pos.get(load_node, -1) <= anchor_pos:
            continue
        if perm is not None and node_pos.get(rhs_arg, -1) <= anchor_pos:
            continue
        info = _host_tensor_of_load(load_node)
        if info is None:
            continue
        cand_host, _ = info
        if cand_host is not rhs_host:
            continue
        sub = load_node.args[1]
        if not isinstance(sub, (list, tuple)):
            continue
        expected_ndim = 4 if h_dim is not None else 3
        if len(sub) != expected_ndim:
            continue
        if h_dim is not None and sub[h_dim] is not h_item:
            continue
        if j_item is not None:
            if sub[j_dim] is not j_item:
                continue
        elif not _is_full_slice(sub[j_dim]):
            continue
        if sub[slot_dim] != 1:
            continue
        if sub[k_dim] is not k_item:
            continue
        return cand, load_node, (rhs_arg if perm is not None else None)
    return None


def analyze_fixed_n_rhs(
    rhs_node: fx.Node,
    env: CompileEnvironment,
    *,
    anchor_addmm: fx.Node | None = None,
    lhs_node: fx.Node | None = None,
) -> (
    tuple[fx.Node, torch.Tensor, tuple[int, int] | None, int, Tcgen05FixedNInfo] | None
):
    """Match an un-tiled fixed-N RHS operand (single-dot or interleaved pair).

    Returns ``(load_node, source_fake, perm_order, k_block_id, fixed_n_info)``
    or ``None`` if ``rhs_node`` is not a supported fixed-N RHS.

    For an interleaved even/odd pair (``slot == 0`` & ``slot == 1``), ONLY the
    slot-0 ``addmm`` returns a match; slot-1 returns ``None`` so it is not
    planned as a separate GEMM.
    """
    load_node, perm = _unwrap_permute_2d(rhs_node)
    info = _host_tensor_of_load(load_node)
    if info is None:
        return None
    rhs_host, source_fake = info
    if source_fake.dtype not in (torch.bfloat16, torch.float16):
        return None
    sub = load_node.args[1]
    if not isinstance(sub, (list, tuple)) or len(sub) != source_fake.ndim:
        return None
    val_fake = rhs_node.meta.get("val")
    if not isinstance(val_fake, torch.Tensor) or val_fake.ndim != 2:
        return None

    ndim = source_fake.ndim
    if ndim < 2:
        return None
    # The runtime TMA view indexes B by (N, K). Retain the source axes
    # independently of which dimension has unit stride.
    n_dim = 1 if ndim == 2 and perm is None else ndim - 2
    s_n = _static_int(source_fake.stride(n_dim))
    if s_n is None:
        return None

    # Case 1: Rank-2 [D, K].T or [K, D] (H = 1, no tile_h).
    # For H = 1, any static 2 <= D <= 256 is admitted: D <= 8 runs a native
    # 8-column tcgen05 tile (zero-filled by TMA when D < 8), and D > 8 pads
    # ``bn`` up to the next multiple of 16 while keeping ``logical_n = D``.
    if ndim == 2:
        from .search_plan import _tma_strides_aligned

        # Only addmm(acc, a, b) passes b at args[2] to the staged
        # epilogue's full-row store check. Claiming hl.dot(a, b, acc)
        # here would hide its warp and tcgen05 MMA-DAG configurations.
        if perm is None and (
            anchor_addmm is None
            or anchor_addmm.target is not torch.ops.aten.addmm.default
        ):
            return None
        k_dim = 1 - n_dim
        if _is_full_slice(sub[n_dim]):
            d = _static_int(source_fake.size(n_dim))
            k_bid = _extract_k_block_id(sub[k_dim], env, source_fake.size(k_dim))
            s_k = _static_int(source_fake.stride(k_dim))
            if (
                d is not None
                and k_bid is not None
                and (bn := full_row_width(d))
                and s_k is not None
                # b[t, :] may broadcast a column across N. Require the K
                # tile to advance even when N has unit stride.
                and s_k > 0
                and (perm is None or s_k == 1)
                and _tma_strides_aligned((s_n, s_k), source_fake.element_size())
            ):
                return (
                    load_node,
                    source_fake,
                    perm,
                    k_bid,
                    Tcgen05FixedNInfo(
                        width=bn,
                        heads=1,
                        head_block_id=None,
                        rhs_source_fake=source_fake,
                        rhs_n_stride_dim=n_dim,
                        rhs_k_stride_dim=k_dim,
                        rhs_contig_checks=(),
                        logical_n=d,
                    ),
                )
        return None

    # Higher ranks use a flat K-major TMA view with 16-byte aligned N pitch.
    if (s_n * source_fake.element_size()) % 16 != 0:
        return None

    # Case 2: Rank-3 [H, D, K].T (single-dot per-head) OR [J, 2, K].T (H=1 pair).
    if ndim == 3 and perm == (1, 0):
        # 2a: w3[tile_h.begin, :, tile_k].T
        h_bid = _extract_unit_tile_begin_block_id(sub[0], env)
        if h_bid is not None and _is_full_slice(sub[1]):
            h = _static_int(source_fake.size(0))
            d = _static_int(source_fake.size(1))
            k_bid = _extract_k_block_id(sub[2], env, source_fake.size(2))
            s_k = _static_int(source_fake.stride(2))
            h_size = env.block_sizes[h_bid].size
            if (
                h is not None
                and h >= 1
                and isinstance(h_size, (int, torch.SymInt))
                and env.known_equal(h_size, h)
                and d is not None
                and k_bid is not None
                and supports_group_width(d)
                and s_k == 1
                and (h == 1 or _check_contig_triple(source_fake, 0, 1, d))
            ):
                return (
                    load_node,
                    source_fake,
                    perm,
                    k_bid,
                    Tcgen05FixedNInfo(
                        width=d,
                        heads=h,
                        head_block_id=h_bid,
                        rhs_source_fake=source_fake,
                        rhs_n_stride_dim=1,
                        rhs_k_stride_dim=2,
                        rhs_contig_checks=((0, 1, d),) if h > 1 else (),
                    ),
                )
        # 2c: Tiled paired even/odd ``w3[tile_n2, 0, tile_k].T`` +
        # ``w3[tile_n2, 1, tile_k].T`` (e.g. NVFP4 ``block_size=[None, 8]``).
        if (
            isinstance(sub[0], fx.Node)
            and sub[1] == 0
            and _static_int(source_fake.size(1)) == 2
            and anchor_addmm is not None
            and lhs_node is not None
            and isinstance(sub[2], fx.Node)
        ):
            n_sym = sub[0].meta.get("val")
            n_bid = (
                env.resolve_block_id(n_sym) if isinstance(n_sym, torch.SymInt) else None
            )
            if n_bid is not None and 0 <= n_bid < len(env.block_sizes):
                n_src = env.block_sizes[n_bid].block_size_source
                n2 = _static_int(source_fake.size(0))
                k_bid = _extract_k_block_id(sub[2], env, source_fake.size(2))
                s_k = _static_int(source_fake.stride(2))
                n_env_size = env.block_sizes[n_bid].size
                if (
                    isinstance(n_src, FixedBlockSizeSource)
                    and isinstance(n_src.value, int)
                    and n_src.value in (8, 16)
                    and n2 is not None
                    and n2 >= 64
                    and isinstance(n_env_size, (int, torch.SymInt))
                    and env.known_equal(n_env_size, n2)
                    and k_bid is not None
                    and s_k == 1
                    and _check_contig_triple(source_fake, 0, 1, 2)
                ):
                    partner = _find_interleaved_partner_addmm(
                        anchor_addmm,
                        lhs_node,
                        rhs_host,
                        h_item=None,
                        k_item=sub[2],
                        slot_dim=1,
                        h_dim=None,
                        j_dim=0,
                        k_dim=2,
                        transposed=True,
                        j_item=sub[0],
                    )
                    if partner is not None:
                        p_addmm, p_load, p_perm = partner
                        return (
                            load_node,
                            source_fake,
                            perm,
                            k_bid,
                            Tcgen05FixedNInfo(
                                width=2 * n_src.value,
                                heads=1,
                                head_block_id=None,
                                tiled_n_block_id=n_bid,
                                rhs_source_fake=source_fake,
                                rhs_n_stride_dim=1,
                                rhs_k_stride_dim=2,
                                rhs_contig_checks=((0, 1, 2),),
                                logical_n=2 * n2,
                                interleaved_partner_addmm=p_addmm,
                                interleaved_partner_load=p_load,
                                interleaved_partner_permute=p_perm,
                            ),
                        )
        # 2b: w3[:, 0, tile_k].T paired with w3[:, 1, tile_k].T (H = 1).
        if (
            _is_full_slice(sub[0])
            and sub[1] == 0
            and _static_int(source_fake.size(1)) == 2
            and anchor_addmm is not None
            and lhs_node is not None
            and isinstance(sub[2], fx.Node)
        ):
            j = _static_int(source_fake.size(0))
            k_bid = _extract_k_block_id(sub[2], env, source_fake.size(2))
            s_k = _static_int(source_fake.stride(2))
            if (
                j is not None
                and k_bid is not None
                and (2 * j) in _FIXED_N_WIDTHS
                and s_k == 1
                and _check_contig_triple(source_fake, 0, 1, 2)
            ):
                partner = _find_interleaved_partner_addmm(
                    anchor_addmm,
                    lhs_node,
                    rhs_host,
                    h_item=None,
                    k_item=sub[2],
                    slot_dim=1,
                    h_dim=None,
                    j_dim=0,
                    k_dim=2,
                    transposed=True,
                )
                if partner is not None:
                    p_addmm, p_load, p_perm = partner
                    return (
                        load_node,
                        source_fake,
                        perm,
                        k_bid,
                        Tcgen05FixedNInfo(
                            width=2 * j,
                            heads=1,
                            head_block_id=None,
                            rhs_source_fake=source_fake,
                            rhs_n_stride_dim=1,
                            rhs_k_stride_dim=2,
                            rhs_contig_checks=((0, 1, 2),),
                            interleaved_partner_addmm=p_addmm,
                            interleaved_partner_load=p_load,
                            interleaved_partner_permute=p_perm,
                        ),
                    )
        return None

    # Case 3: Rank-4 w4[tile_h.begin, :, 0, tile_k].T paired with slot 1.
    if ndim == 4 and perm == (1, 0):
        h_bid = _extract_unit_tile_begin_block_id(sub[0], env)
        if (
            h_bid is not None
            and _is_full_slice(sub[1])
            and sub[2] == 0
            and _static_int(source_fake.size(2)) == 2
            and anchor_addmm is not None
            and lhs_node is not None
            and isinstance(sub[3], fx.Node)
        ):
            h = _static_int(source_fake.size(0))
            j = _static_int(source_fake.size(1))
            k_bid = _extract_k_block_id(sub[3], env, source_fake.size(3))
            s_k = _static_int(source_fake.stride(3))
            h_size = env.block_sizes[h_bid].size
            if (
                h is not None
                and h >= 1
                and isinstance(h_size, (int, torch.SymInt))
                and env.known_equal(h_size, h)
                and j is not None
                and k_bid is not None
                and (2 * j) in _FIXED_N_WIDTHS
                and s_k == 1
                and _check_contig_triple(source_fake, 1, 2, 2)
                and (h == 1 or _check_contig_triple(source_fake, 0, 2, 2 * j))
            ):
                partner = _find_interleaved_partner_addmm(
                    anchor_addmm,
                    lhs_node,
                    rhs_host,
                    h_item=sub[0],
                    k_item=sub[3],
                    slot_dim=2,
                    h_dim=0,
                    j_dim=1,
                    k_dim=3,
                    transposed=True,
                )
                if partner is not None:
                    p_addmm, p_load, p_perm = partner
                    return (
                        load_node,
                        source_fake,
                        perm,
                        k_bid,
                        Tcgen05FixedNInfo(
                            width=2 * j,
                            heads=h,
                            head_block_id=h_bid,
                            rhs_source_fake=source_fake,
                            rhs_n_stride_dim=2,
                            rhs_k_stride_dim=3,
                            rhs_contig_checks=(
                                ((1, 2, 2), (0, 2, 2 * j)) if h > 1 else ((1, 2, 2),)
                            ),
                            interleaved_partner_addmm=p_addmm,
                            interleaved_partner_load=p_load,
                            interleaved_partner_permute=p_perm,
                        ),
                    )
    return None


def is_zero_init_full(node: fx.Node) -> bool:
    """True iff ``node`` is a zero-filled accumulator init (``hl.zeros(...)``)."""
    return bool(
        node.op == "call_function"
        and node.target is creation_ops.full
        and len(node.args) >= 2
        and isinstance(node.args[1], (int, float))
        and not isinstance(node.args[1], bool)
        and float(node.args[1]) == 0.0
    )


def find_interleaved_partner_root_output(
    graphs: Sequence[GraphInfo], partner_addmm: fx.Node
) -> tuple[fx.Node, fx.Node] | None:
    """Map ``partner_addmm`` inside the K-loop to ``(root_phi_or_getitem, init_full)``
    in the root graph."""
    loop_gi: int | None = None
    ret_idx: int | None = None
    for gi, g in enumerate(graphs):
        if g.graph is partner_addmm.graph:
            loop_gi = gi
            for n in g.graph.nodes:
                if n.op == "output":
                    outs = n.args[0]
                    if isinstance(outs, (list, tuple)):
                        for idx, o in enumerate(outs):
                            if o is partner_addmm:
                                ret_idx = idx
                                break
            break
    if loop_gi is None or ret_idx is None:
        return None
    for g in graphs:
        for n in g.graph.nodes:
            if n.op == "call_function" and n.target is _tracing_ops._for_loop:
                if n.args and n.args[0] == loop_gi:
                    inits = n.args[3] if len(n.args) >= 4 else None
                    init_node = (
                        inits[ret_idx]
                        if isinstance(inits, (list, tuple))
                        and ret_idx < len(inits)
                        and isinstance(inits[ret_idx], fx.Node)
                        else None
                    )
                    if init_node is None:
                        return None
                    for u in n.users:
                        if (
                            u.op == "call_function"
                            and u.target is operator.getitem
                            and len(u.args) >= 2
                            and u.args[1] == ret_idx
                        ):
                            phi_users = [
                                pu
                                for pu in u.users
                                if pu.op == "call_function"
                                and pu.target is _tracing_ops._phi
                            ]
                            if len(phi_users) == 1:
                                return phi_users[0], init_node
                            return u, init_node
    return None


def is_suppressed_interleaved_partner(
    graphs: Sequence[GraphInfo],
    node: fx.Node,
    *,
    committed_anchors: Collection[fx.Node],
) -> bool:
    """Whether ``node`` is the slot-1 ``addmm`` (or its load/permute) owned by
    a committed slot-0 interleaved fixed-N tcgen05 ``addmm`` in the same K-loop."""
    if (
        not committed_anchors
        or node.op != "call_function"
        or node.target
        not in (
            torch.ops.aten.addmm.default,
            torch.ops.aten.permute.default,
            lang_memory_ops.load,
        )
        or not CompileEnvironment.has_current()
    ):
        return False
    from .epilogue_dag import analyze_tcgen05_staged_epilogue

    env = CompileEnvironment.current()
    for cand in committed_anchors:
        if (
            cand.graph is not node.graph
            or cand.op != "call_function"
            or cand.target is not torch.ops.aten.addmm.default
            or len(cand.args) != 3
            or not isinstance(cand.args[1], fx.Node)
            or not isinstance(cand.args[2], fx.Node)
        ):
            continue
        res = analyze_fixed_n_rhs(
            cand.args[2], env, anchor_addmm=cand, lhs_node=cand.args[1]
        )
        if res is None:
            continue
        fn = res[4]
        if node in (
            fn.interleaved_partner_addmm,
            fn.interleaved_partner_load,
            fn.interleaved_partner_permute,
        ):
            staged = analyze_tcgen05_staged_epilogue(graphs, cand)
            return staged is not None and staged.paired_even_odd
    return False
