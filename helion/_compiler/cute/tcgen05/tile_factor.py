"""IR/schedule-level tile-factor widening for SM100 ``tcgen05`` matmuls.

Supports fixed-granularity user tiles
(e.g. ``block_size=[128, None]`` column-reduction sinks, ``block_size=[128, 128]``
LayerNorm backward, ``block_size=[1, None, 128]``
row-strip reductions, and ``block_size=[None, 32]`` / ``[None, 16]`` sub-group
block quantization) with a pure FX/schedule descriptor:

- The user's logical tile axis keeps its exact ``FixedBlockSizeSource(logical_size)``,
  augmented with ``factor_config_key = "tcgen05_tile_factor"`` and
  ``varies_with_config = True``.
- When a config selects ``tcgen05_tile_factor = F > 1``, ``from_config(config)``
  resolves the physical tile size ``logical_size * F`` everywhere (host launch
  grid, persistent scheduler, TMA descriptors, TMEM MMA).
- The epilogue emits outputs at the user's logical granularity:
  - ``mode == "per_cta_128"`` (``M_logical=128, F=2 -> BM=256`` 2-CTA): each CTA
    writes its own 128-row column-reduction partial at ``m_tile * 2 + cta_rank``.
  - ``mode == "per_strip_128"`` (``N_logical=128, F=2 -> BN=256``): subtiles split
    into two 128-col strips written at ``(n_tile * 2, n_tile * 2 + 1)`` via
    ``stg.v2.f32``.
  - ``mode == "subgroup"`` (``N_logical=G in {16, 32}, F=BN//G -> BN in {64, 128, 256}``):
    ``epilogue_dag.py`` lowers the logical ``G``-wide reduction directly onto
    ``staged_epilogue.py``'s single-pass sub-group path (``groups_per_sub = epi_n // G``)
    and stores ``sf`` at ``n_off // G + sub * groups_per_sub + g``.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING
from typing import Literal

import torch
from torch.fx import Node

from ....language import memory_ops
from ....language import tile_ops
from ...compile_environment import CompileEnvironment
from ...compile_environment import FixedBlockSizeSource
from ..tcgen05_constants import TCGEN05_TILE_FACTOR_CONFIG_KEY
from .epilogue_dag import analyze_tcgen05_staged_epilogue
from .row_reduction import tcgen05_row_reduction_sinks

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ...device_ir import DeviceIR
    from ...device_ir import GraphInfo

_SUBGROUP_LOGICAL_WIDTHS = frozenset({16, 32})
_SUBGROUP_TARGET_BNS = (64, 128, 256)


@dataclasses.dataclass(frozen=True)
class Tcgen05TileFactor:
    """Schedule-level widening factor on one fixed logical tile axis."""

    axis: Literal["m", "n"]
    block_id: int
    logical_size: int
    extent: int
    allowed_factors: tuple[int, ...]
    mode: Literal[
        "per_cta_128",
        "per_strip_128",
        "per_cta_and_strip_128",
        "subgroup",
        "head_pair",
    ]
    paired_scale: int = 1
    secondary_block_id: int | None = None
    secondary_logical_size: int = 0


def head_pair_factors(width: int, heads: int) -> tuple[int, ...]:
    """The groups of ``width`` columns that one tile can hold."""
    return (1, 2) if width == 128 and heads >= 2 and heads % 2 == 0 else (1,)


def _fixed_int_block_size(env: CompileEnvironment, block_id: int) -> int | None:
    src = env.block_sizes[block_id].block_size_source
    if (
        isinstance(src, FixedBlockSizeSource)
        and isinstance(src.value, int)
        and not isinstance(src.value, bool)
    ):
        return src.value
    return None


def _tile_id_or_begin_nodes(
    graphs: Sequence[GraphInfo], block_id: int
) -> tuple[list[Node], list[Node]]:
    """Collect all ``tile_id(block_id)`` and ``tile_begin(block_id)`` FX nodes."""
    env = CompileEnvironment.current()
    id_nodes: list[Node] = []
    begin_nodes: list[Node] = []
    for gi in graphs:
        for item in gi.graph.nodes:
            if item.op != "call_function" or not item.args:
                continue
            if item.target not in (tile_ops.tile_id, tile_ops.tile_begin):
                continue
            arg0 = item.args[0]
            if not isinstance(arg0, Node):
                continue
            val = arg0.meta.get("val")
            if isinstance(val, torch.SymInt) and env.get_block_id(val) == block_id:
                if item.target is tile_ops.tile_id:
                    id_nodes.append(item)
                else:
                    begin_nodes.append(item)
    return id_nodes, begin_nodes


def _only_used_as_store_index(nodes: Sequence[Node], allowed_stores: set[Node]) -> bool:
    """True iff every user of every node in ``nodes`` is a store in ``allowed_stores``."""
    for item in nodes:
        for u in item.users:
            if u.op != "call_function" or u.target is not memory_ops.store:
                return False
            if u not in allowed_stores:
                return False
    return True


def analyze_tcgen05_tile_factor(
    device_ir: DeviceIR,
    mma_node: Node,
    *,
    m_block_id: int,
    n_block_id: int | None,
) -> Tcgen05TileFactor | None:
    """Inspect ``device_ir`` around ``mma_node`` for an IR-level tile-widening
    opportunity (zero AST source rewriting)."""
    env = CompileEnvironment.current()
    graphs = device_ir.graphs
    m_size = env.block_sizes[m_block_id].size
    n_size = env.block_sizes[n_block_id].size if n_block_id is not None else None

    # 1. Case ``subgroup``: fixed narrow N tile ``G in {16, 32}`` (``mm_mxfp8``)
    #    OR tiled paired even/odd ``N_logical in {8, 16}`` (``mm_nvfp4``, physical
    #    subgroup ``2 * N_logical in {16, 32}``) widened to ``BN in {128, 256}``.
    if n_block_id is not None and isinstance(n_size, int):
        n_fixed = _fixed_int_block_size(env, n_block_id)
        if n_fixed is not None and n_fixed in (8, 16, 32):
            plan = analyze_tcgen05_staged_epilogue(graphs, mma_node)
            if plan is not None and plan.subgroup_width is not None:
                p_scale = 2 if plan.paired_even_odd else 1
                phys_unit = n_fixed * p_scale
                phys_extent = n_size * p_scale
                if (
                    phys_unit in _SUBGROUP_LOGICAL_WIDTHS
                    and plan.subgroup_width == phys_unit
                    and phys_extent >= 128
                ):
                    factors = tuple(
                        bn // phys_unit
                        for bn in _SUBGROUP_TARGET_BNS
                        if phys_extent % bn == 0 and bn % phys_unit == 0
                    )
                    if factors:
                        sf_stores = {
                            s.store_node for s in plan.stores if s.kind == "sf_plain"
                        }
                        id_nodes, begin_nodes = _tile_id_or_begin_nodes(
                            graphs, n_block_id
                        )
                        if not begin_nodes and _only_used_as_store_index(
                            id_nodes, sf_stores
                        ):
                            return Tcgen05TileFactor(
                                axis="n",
                                block_id=n_block_id,
                                logical_size=n_fixed,
                                extent=n_size,
                                allowed_factors=(1, *factors),
                                mode="subgroup",
                                paired_scale=p_scale,
                            )

    # 2. Case ``per_cta_128``: fixed M=128 column-reduction partial store
    #    (``col_stats``, ``ln_bwd``) widened to BM=256 (2-CTA, factor 2).
    if isinstance(m_size, int) and m_size >= 256 and m_size % 256 == 0:
        m_fixed = _fixed_int_block_size(env, m_block_id)
        if m_fixed == 128:
            sinks = tcgen05_row_reduction_sinks(graphs, mma_node)
            col_sinks = [s for s in sinks if s.axis == 0]
            if col_sinks:
                sink_stores = {s.store for s in col_sinks}
                id_nodes, begin_nodes = _tile_id_or_begin_nodes(graphs, m_block_id)
                if (
                    id_nodes
                    and not begin_nodes
                    and _only_used_as_store_index(id_nodes, sink_stores)
                ):
                    # When N is also fixed to 128 with per-strip row sinks and
                    # N is a multiple of 512 (so BN=256 retains an even N-tile
                    # count for cluster_n=2 multicast; odd-BN=256 shapes such as
                    # N=768 stay on per_cta_128 256x128 with 2x2 multicast),
                    # widen both axes together to [256, 256] under the same knob.
                    if (
                        n_block_id is not None
                        and isinstance(n_size, int)
                        and n_size >= 512
                        and n_size % 512 == 0
                        and _fixed_int_block_size(env, n_block_id) == 128
                    ):
                        row_sinks = [s for s in sinks if s.axis == 1]
                        if row_sinks:
                            row_stores = {s.store for s in row_sinks}
                            n_ids, n_begins = _tile_id_or_begin_nodes(
                                graphs, n_block_id
                            )
                            if (
                                n_ids
                                and not n_begins
                                and _only_used_as_store_index(n_ids, row_stores)
                            ):
                                return Tcgen05TileFactor(
                                    axis="m",
                                    block_id=m_block_id,
                                    logical_size=128,
                                    extent=m_size,
                                    allowed_factors=(1, 2),
                                    mode="per_cta_and_strip_128",
                                    secondary_block_id=n_block_id,
                                    secondary_logical_size=128,
                                )
                    return Tcgen05TileFactor(
                        axis="m",
                        block_id=m_block_id,
                        logical_size=128,
                        extent=m_size,
                        allowed_factors=(1, 2),
                        mode="per_cta_128",
                    )

    # 3. Case ``per_strip_128``: fixed N=128 row-reduction partial store
    #    (``attn_score_stats``, ``fp8_out_quant``, or single-pass staged
    #    ``partial_row`` epilogues such as ``lse_ce``) widened to BN=256 (factor 2).
    if (
        n_block_id is not None
        and isinstance(n_size, int)
        and n_size >= 256
        and n_size % 256 == 0
    ):
        n_fixed = _fixed_int_block_size(env, n_block_id)
        if n_fixed == 128:
            sinks = tcgen05_row_reduction_sinks(graphs, mma_node)
            row_sinks = [s for s in sinks if s.axis == 1]
            if row_sinks and all(s.axis == 1 for s in sinks):
                sink_stores = {s.store for s in row_sinks}
                id_nodes, begin_nodes = _tile_id_or_begin_nodes(graphs, n_block_id)
                if (
                    id_nodes
                    and not begin_nodes
                    and _only_used_as_store_index(id_nodes, sink_stores)
                ):
                    return Tcgen05TileFactor(
                        axis="n",
                        block_id=n_block_id,
                        logical_size=128,
                        extent=n_size,
                        allowed_factors=(1, 2),
                        mode="per_strip_128",
                    )
            else:
                plan = analyze_tcgen05_staged_epilogue(graphs, mma_node)
                if (
                    plan is not None
                    and not plan.is_subgroup_only
                    and not plan.needs_second_tmem_pass
                    and any(s.kind == "partial_row" for s in plan.stores)
                    and all(s.kind in ("tile_tma", "partial_row") for s in plan.stores)
                    and all(
                        int(s.tensor.shape[1]) >= (n_size + 127) // 128
                        for s in plan.stores
                        if s.kind == "partial_row"
                    )
                ):
                    part_stores = {
                        s.store_node for s in plan.stores if s.kind == "partial_row"
                    }
                    id_nodes, begin_nodes = _tile_id_or_begin_nodes(graphs, n_block_id)
                    if (
                        id_nodes
                        and not begin_nodes
                        and _only_used_as_store_index(id_nodes, part_stores)
                    ):
                        return Tcgen05TileFactor(
                            axis="n",
                            block_id=n_block_id,
                            logical_size=128,
                            extent=n_size,
                            allowed_factors=(1, 2),
                            mode="per_strip_128",
                        )

    # 4. Case ``head_pair``: outer head-axis tile ``block_size=1`` over a
    #    head-interleaved 128-wide staged epilogue (``[M, H, 128]`` or
    #    ``[M, H, 64, 2]``) widened to ``F=2`` heads per tile (``BN=256``),
    #    halving A-operand TMA traffic with zero layout change.
    if n_block_id is not None and _fixed_int_block_size(env, n_block_id) == 1:
        plan = analyze_tcgen05_staged_epilogue(graphs, mma_node)
        if (
            plan is not None
            and plan.head_block_id == n_block_id
            and plan.head_dim_in_output == 1
            and len(
                factors := head_pair_factors(
                    plan.n_size * 2 if plan.paired_even_odd else plan.n_size,
                    plan.head_count,
                )
            )
            > 1
            and not plan.is_subgroup_only
            and plan.stores
            and all(s.kind in ("tile_tma", "paired_tile_tma") for s in plan.stores)
            and not any(a.int64_col_target for a in plan.aux_inputs)
        ):
            h_ids, h_begins = _tile_id_or_begin_nodes(graphs, n_block_id)
            allowed_h_users: set[Node] = {s.store_node for s in plan.stores}
            # Collect the exact RHS weight load(s) feeding the anchor MMA (and
            # its interleaved partner MMA, if paired) so tile_h.begin / tile_h.id
            # is admitted strictly as the head index of the fused weight + store.
            rhs_roots: list[Node] = []
            if len(mma_node.args) >= 3 and isinstance(mma_node.args[2], Node):
                rhs_roots.append(mma_node.args[2])
            if plan.paired_even_odd:
                for it in mma_node.graph.nodes:
                    if (
                        it is not mma_node
                        and it.op == "call_function"
                        and it.target is torch.ops.aten.addmm.default
                        and len(it.args) >= 3
                        and isinstance(it.args[2], Node)
                    ):
                        rhs_roots.append(it.args[2])
            seen_r: set[Node] = set()
            while rhs_roots:
                cur = rhs_roots.pop()
                if cur in seen_r:
                    continue
                seen_r.add(cur)
                if cur.op == "call_function" and cur.target is memory_ops.load:
                    allowed_h_users.add(cur)
                    continue
                for a in cur.args:
                    if isinstance(a, Node):
                        rhs_roots.append(a)
            if all(
                u in allowed_h_users for item in (*h_ids, *h_begins) for u in item.users
            ):
                return Tcgen05TileFactor(
                    axis="n",
                    block_id=n_block_id,
                    logical_size=1,
                    extent=plan.head_count,
                    allowed_factors=factors,
                    mode="head_pair",
                    paired_scale=128,
                )

    return None


def bind_tile_factor_to_block_source(
    env: CompileEnvironment, tile_factor: Tcgen05TileFactor
) -> None:
    """Attach ``TCGEN05_TILE_FACTOR_CONFIG_KEY`` onto the fixed logical block
    source(s) so ``from_config(config)`` resolves ``logical_size * factor``."""
    src = env.block_sizes[tile_factor.block_id].block_size_source
    assert isinstance(src, FixedBlockSizeSource)
    src.factor_config_key = TCGEN05_TILE_FACTOR_CONFIG_KEY
    src.varies_with_config = True
    if tile_factor.secondary_block_id is not None:
        sec = env.block_sizes[tile_factor.secondary_block_id].block_size_source
        assert isinstance(sec, FixedBlockSizeSource)
        sec.factor_config_key = TCGEN05_TILE_FACTOR_CONFIG_KEY
        sec.varies_with_config = True
