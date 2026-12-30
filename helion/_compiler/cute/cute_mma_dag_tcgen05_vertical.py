"""Persistent 6-warp Blackwell (SM100+) vertical GEMM chain schedule.

Lowers general multi-layer vertical GEMM chains matched by ``cute_mma_dag``::

    acc_0 = sum_{tile_k} X[tile_m, tile_k] @ W_0[:, tile_k]^T     # [BM, R_1]
    acc_l = act_l(acc_{l-1}) @ W_l^T                              # l = 1..L-2, [BM, R_{l+1}]
    for tile_n in hl.tile(N):
        Y[tile_m, tile_n] = epilogue(act_{L-1}(acc_{L-2}) @ W_{L-1}[tile_n, :]^T)

into a single persistent 1-CTA (``CtaGroup.ONE``, ``BM = 128``) 6-warp
(192-thread) warp-specialized kernel:

- **Warps 0-3 (epilogue)**: consume hidden-layer TMEM accumulators (``pt``),
  load up to 128-column chunks via ``tcgen05.ld.32x32b``, apply each layer's
  exact FX pointwise DAG via ``cute_mma_dag_emitter_base.lower_fx_scalar_node``,
  pack into one shared K-major swizzled SMEM tile ``sT``, and commit ``ps``.
  For the final layer, consume double-buffered TMEM ``py``, stage into 2-stage
  swizzled ``sC``, and issue TMA stores with epilogue-only barrier sync.
- **Warp 4 (MMA issue)**: issues ``tcgen05.mma`` over ``p1`` (layer 0) and
  ``sT`` + ``p2`` (or resident hoisted weights) for layers ``1..L-1``.
- **Warp 5 (TMA producer)**: streams ``X`` (and ``W_0`` unless hoisted) through
  ``p1``, loads loop-invariant hoisted weights once before the persistent loop
  (dropping ``p2`` when all layers fit), and streams remaining weights through
  one shared ``p2`` ring (constant SMEM in chain depth ``L``).
"""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import operator
from typing import TYPE_CHECKING
from typing import cast

import torch
from torch.fx.node import Node
from torch.fx.node import map_arg

from ...language import _tracing_ops
from ..ast_extension import expr_from_string
from ..compile_environment import CompileEnvironment
from .cute_mma_dag import AXIS_LOOP
from .cute_mma_dag import AXIS_RDIM
from .cute_mma_dag import AXIS_ROOT
from .cute_mma_dag import MMA_DAG_CHAIN_GROUPS_CHOICES
from .cute_mma_dag import MMA_DAG_CHAIN_GROUPS_KEY
from .cute_mma_dag import MMA_DAG_EPILOGUE_CHAIN
from .cute_mma_dag import MMA_DAG_EPILOGUE_KEY
from .cute_mma_dag import MMA_DAG_STAGES_KEY
from .cute_mma_dag import MMA_DAG_WARPS_KEY
from .cute_mma_dag import Access
from .cute_mma_dag import Dot
from .cute_mma_dag import MmaDagPlan
from .cute_mma_dag import MmaDagProgram
from .cute_mma_dag import Operand
from .cute_mma_dag import Reason
from .cute_mma_dag import Store
from .cute_mma_dag import _decline
from .cute_mma_dag import _is_call
from .cute_mma_dag import _is_pointwise
from .cute_mma_dag import rounded_dot_dtype
from .cute_mma_dag_codegen import emit_mma_dag_module_statements
from .cute_mma_dag_codegen import mma_dag_alias_plan
from .cute_mma_dag_emitter_base import _TmaMap
from .cute_mma_dag_emitter_base import lower_fx_scalar_node
from .cute_mma_dag_emitter_base import tma_wrapper_plan
from .cute_mma_dag_tcgen05 import _PREAMBLE
from .cute_mma_dag_tcgen05 import _PRIMS
from .cute_mma_dag_tcgen05 import _RT
from .cute_mma_dag_tcgen05 import _RUNTIME
from .cute_mma_dag_tcgen05 import SLAB_ALIGNMENT
from .cute_mma_dag_tcgen05 import TCGEN05_MAX_TMEM_COLS
from .cute_mma_dag_tcgen05 import _align
from .cute_mma_dag_tcgen05 import operand_k_major
from .cute_mma_dag_tcgen05 import tcgen05_tmem_cols
from .cute_warp_mma_gemm import _swizzled_chunk
from .memory_ops import cute_tensor_base_is_aligned
from .state import cute_codegen_state

if TYPE_CHECKING:
    from collections.abc import Iterator
    from collections.abc import Sequence

    from ..generate_ast import GenerateAST
    from .cute_mma_dag import CuteMmaDagFacts

VERTICAL_CHAIN_BM = 128
VERTICAL_CHAIN_THREADS = 6 * 32
VERTICAL_CHAIN_EPI_BARRIER_ID = 1
VERTICAL_CHAIN_MIN_R = 16
VERTICAL_CHAIN_MAX_R = 256
VERTICAL_CHAIN_BN_CHOICES: tuple[int, ...] = (16, 32, 64, 128)
VERTICAL_CHAIN_BK1_CHOICES: tuple[int, ...] = (16, 32, 64)
# Mbarriers + md_tslot (<=284 B) plus <=1024 B alignment padding before the
# 1024B-aligned main slab leave >700 B headroom inside 2048 B while keeping
# 256-wide 5-layer chains (231,424 B) within Blackwell's 232,448 B SMEM limit.
VERTICAL_CHAIN_MBAR_RESERVE_BYTES = 2048


@dataclasses.dataclass(frozen=True)
class VerticalChainFacts:
    """Config-free structural facts of a proved vertical GEMM chain."""

    m_axis: int
    k_axis: int
    n_axis: int
    m_extent: int
    k1_extent: int
    n_extent: int
    hidden_widths: tuple[int, ...]
    b_k_major: tuple[bool, ...]
    elem_bytes: int
    dtype: torch.dtype


@dataclasses.dataclass(frozen=True)
class VerticalChainLayer:
    """One layer of a planned vertical GEMM chain."""

    index: int
    weight_access: Access
    weight_tma: _TmaMap
    b_k_major: bool
    k_extent: int
    k_chunk: int
    n_tile: int
    n_chunks: int
    act_value: Node | None
    act_root: Node | None
    w_chunk_bytes: int
    w_tx_bytes: int
    w_slabs: int
    w_atom_bytes: int


@dataclasses.dataclass(frozen=True)
class _VerticalGeometry:
    """Resolved SMEM/TMEM ring geometry shared by validation, seeding, and planning."""

    num_s1: int
    num_s2: int
    num_c: int
    s1_x_bytes: int
    s1_w0_bytes: int
    s2_bytes: int
    t_bytes: int
    c_bytes: int
    t_stages: int
    epi_n: int
    total_smem: int
    hoisted_layers: tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class Tcgen05VerticalChainPlan:
    """Resolved resource and TMA plan for the 6-warp persistent vertical chain."""

    facts: VerticalChainFacts
    geom: _VerticalGeometry
    x_access: Access
    x_tma: _TmaMap
    y_access: Access
    y_tma: _TmaMap
    store: Store
    layers: tuple[VerticalChainLayer, ...]
    bm: int
    bk1: int
    bn_last: int
    n_groups: int
    m_tiles: int
    n_tiles: int
    k1_tiles: int
    grid_ctas: int
    s1_bytes: int
    s1_tx_bytes: int
    hoist_offsets: dict[tuple[int, int], int]
    hoist_tx_bytes: int
    s2_offset: int
    t_offset: int
    c_offset: int
    total_smem_bytes: int
    t_cols: int
    y_tmem_col: int
    tmem_alloc_cols: int


# ---------------------------------------------------------------------------
# Swizzle, layout, and structural analysis
# ---------------------------------------------------------------------------


def _swizzle_for_bytes(row_bytes: int) -> tuple[int, str, str]:
    if row_bytes >= 128 and row_bytes % 128 == 0:
        return 128, "s128b", "SWIZZLE_128B"
    if row_bytes == 64:
        return 64, "s64b", "SWIZZLE_64B"
    if row_bytes == 32:
        return 32, "s32b", "SWIZZLE_32B"
    raise _decline(
        f"vertical chain has no swizzled UMMA layout for {row_bytes}-byte row"
    )


def _has_swizzle_bytes(row_bytes: int) -> bool:
    return row_bytes in (32, 64) or (row_bytes >= 128 and row_bytes % 128 == 0)


def _largest_divisor(width: int, choices: tuple[int, ...]) -> int:
    return next((c for c in choices if width % c == 0), choices[-1])


def _is_pure_single_source_scalar_dag(
    value: Node, source_leaf: Node, program: MmaDagProgram
) -> bool:
    """Prove ``value`` is a pure elementwise/cast FX DAG over ``source_leaf``
    and compile-time scalar constants only."""
    root = program.resolve(source_leaf)
    visited: set[Node] = set()
    stack: list[Node] = [program.resolve(value)]
    while stack:
        cur = program.resolve(stack.pop())
        if cur is root or cur in visited:
            continue
        visited.add(cur)
        if cur.op != "call_function":
            return False
        if _is_call(cur, _tracing_ops._new_var) or _is_call(cur, _tracing_ops._mask_to):
            if not isinstance(cur.args[0], Node):
                return False
            stack.append(cur.args[0])
            continue
        if not _is_pointwise(cur):
            return False
        inputs: list[Node] = []
        map_arg(
            (cur.args, {**cur.kwargs, "_extra_deps": None}),
            lambda n, out=inputs: (out.append(n), n)[1],
        )
        if not inputs and cur.target is not torch.ops.aten.scalar_tensor.default:
            return False
        stack.extend(inputs)
    return True


def _is_2d_row_major_tma_access(
    access: Access, row_axis: int, col_axis: int, elem_bytes: int
) -> bool:
    fake = access.fake
    if fake.ndim != 2 or fake.stride(1) != 1:
        return False
    rows, cols = int(fake.shape[0]), int(fake.shape[1])
    if cols <= 0 or (cols * elem_bytes) % 16 != 0:
        return False
    if rows > 1 and (int(fake.stride(0)) * elem_bytes) % 16 != 0:
        return False
    return (
        len(access.subscripts) == 2
        and len(access.dims) == 2
        and len(access.tile_positions) == 2
        and access.dims[0].index == row_axis
        and access.dims[1].index == col_axis
        # (A box past the end of a loop over part of a longer dim would hold
        # the tensor's own elements, where a block that does not divide the
        # loop takes the end of the tensor to clip it.)
        and rows == access.dims[0].extent
        and cols == access.dims[1].extent
        and access.index_map is None
        and access.row_map is None
        and access.gather is None
        and not access.grouped
        and not access.windows
        and all(
            s.kind == "axis"
            and s.offset is None
            and s.window is None
            and s.divisor is None
            for s in access.subscripts
        )
    )


def _check_weight_operand(
    op: Operand,
    k_axis: int,
    n_axis: int,
    dtype: torch.dtype,
    elem_bytes: int,
    *,
    swizzle_width: int | None = None,
) -> bool | None:
    if (
        op.kind != "load"
        or op.load is None
        or op.pointwise
        or op.dtype != dtype
        or op.load.dtype != dtype
        or op.aux_loads
    ):
        return None
    b_km = operand_k_major(op)
    if b_km:
        return (
            True
            if _is_2d_row_major_tma_access(op.load, n_axis, k_axis, elem_bytes)
            else None
        )
    if swizzle_width is not None and not _has_swizzle_bytes(swizzle_width * elem_bytes):
        return None
    return (
        False
        if _is_2d_row_major_tma_access(op.load, k_axis, n_axis, elem_bytes)
        else None
    )


def _check_frag_a(
    op: Operand, prev_frag: Node, dtype: torch.dtype, program: MmaDagProgram
) -> bool:
    return (
        op.kind == "frag"
        and op.frag is not None
        and program.resolve(op.frag) is program.resolve(prev_frag)
        and not op.swap
        and op.dtype == dtype
        and not op.aux_loads
        and _is_pure_single_source_scalar_dag(op.value, op.frag, program)
    )


def analyze_vertical_chain(program: MmaDagProgram) -> VerticalChainFacts | None:
    """Match a general multi-layer vertical GEMM chain on ``program``."""
    if (
        len(program.loops) != 2
        or program.reduces
        or program.scans
        or program.vec_ops
        or program.vec_stores
        or program.vec_leaves
        or program.derived
        or program.windowed
        or program.windowed_stores
        or program.lead_axes
        or program.tile_index_loads
        or len(program.stores) != 1
        # The chain's kernel renders none of the forms that only the warp
        # mode and the region renderer lower (a root guard among them), nor
        # a repeated row vector.
        or program.region_forms
        or program.repeats
    ):
        return None
    loop0, loop_last = program.loops[0], program.loops[1]
    if (
        loop0.parent != -1
        or loop_last.parent != -1
        or not loop0.innermost
        or not loop_last.innermost
        or loop0.varying_end
        or loop_last.varying_end
        or len(loop0.axes) != 1
        or len(loop_last.axes) != 1
        or len(loop0.carries) != 1
        or loop_last.carries
        or len(loop0.steps) != 1
        or len(loop_last.steps) != 2
        or len(program.body) < 2
        or program.body[0] is not loop0
        or program.body[-1] is not loop_last
    ):
        return None
    root_axes = [a for a in program.axes if a.kind == AXIS_ROOT]
    if len(root_axes) != 1:
        return None
    m_axis, k_axis, n_axis = root_axes[0], loop0.axes[0], loop_last.axes[0]
    if (
        any(a.dynamic or a.extent <= 0 for a in (m_axis, k_axis, n_axis))
        or k_axis.kind != AXIS_LOOP
        or n_axis.kind != AXIS_LOOP
        or k_axis.extent % 8
        or n_axis.extent % 8
    ):
        return None
    if not all(isinstance(s, Dot) for s in program.body[1:-1]):
        return None
    mid_dots = [cast("Dot", s) for s in program.body[1:-1]]

    carry0, dot0 = loop0.carries[0], loop0.steps[0]
    if (
        carry0.init is not None
        or carry0.init_frag is not None
        or carry0.init_value is not None
        or not isinstance(dot0, Dot)
        or dot0.transposed
        or dot0.slot != carry0.slot
        or dot0.acc_slot != carry0.slot
        or dot0.acc_frag is not carry0.placeholder
        or (
            dot0.acc is not None and program.resolve(dot0.acc) is not carry0.placeholder
        )
        or dot0.rows.index != m_axis.index
        or dot0.k.index != k_axis.index
        or dot0.cols.kind != AXIS_RDIM
        or dot0.cols.dynamic
        or not (VERTICAL_CHAIN_MIN_R <= dot0.cols.extent <= VERTICAL_CHAIN_MAX_R)
        or dot0.cols.extent % 16
        or dot0.a.kind != "load"
        or dot0.a.load is None
        or dot0.a.pointwise
        or dot0.a.swap
        or dot0.a.aux_loads
    ):
        return None
    dtype = dot0.a.dtype
    if dtype not in (torch.bfloat16, torch.float16) or dot0.a.load.dtype != dtype:
        return None
    eb = dtype.itemsize
    if not _is_2d_row_major_tma_access(dot0.a.load, m_axis.index, k_axis.index, eb):
        return None
    b0_km = _check_weight_operand(
        dot0.b, k_axis.index, dot0.cols.index, dtype, eb, swizzle_width=dot0.cols.extent
    )
    if b0_km is None:
        return None

    hidden_widths, b_k_major = [dot0.cols.extent], [b0_km]
    prev_frag, prev_col = carry0.phi, dot0.cols
    for d in mid_dots:
        if (
            d.transposed
            or d.acc is not None
            or d.acc_slot is not None
            or d.acc_frag is not None
            or d.rows.index != m_axis.index
            or d.k.index != prev_col.index
            or d.cols.kind != AXIS_RDIM
            or d.cols.dynamic
            or not (VERTICAL_CHAIN_MIN_R <= d.cols.extent <= VERTICAL_CHAIN_MAX_R)
            or d.cols.extent % 16
            or not _check_frag_a(d.a, prev_frag, dtype, program)
        ):
            return None
        b_km = _check_weight_operand(
            d.b, prev_col.index, d.cols.index, dtype, eb, swizzle_width=d.cols.extent
        )
        if b_km is None:
            return None
        hidden_widths.append(d.cols.extent)
        b_k_major.append(b_km)
        prev_frag, prev_col = d.node, d.cols

    dot_last, store_last = loop_last.steps[0], loop_last.steps[1]
    if (
        not isinstance(dot_last, Dot)
        or not isinstance(store_last, Store)
        or dot_last.transposed
        or dot_last.acc is not None
        or dot_last.acc_slot is not None
        or dot_last.acc_frag is not None
        or dot_last.rows.index != m_axis.index
        or dot_last.k.index != prev_col.index
        or dot_last.cols.index != n_axis.index
        or not _check_frag_a(dot_last.a, prev_frag, dtype, program)
    ):
        return None
    bl_km = _check_weight_operand(dot_last.b, prev_col.index, n_axis.index, dtype, eb)
    if bl_km is None:
        return None
    b_k_major.append(bl_km)
    if (
        store_last.swap
        or program.resolve(store_last.frag) is not program.resolve(dot_last.node)
        or store_last.access.dtype != dtype
        or not _is_2d_row_major_tma_access(
            store_last.access, m_axis.index, n_axis.index, eb
        )
        or not _is_pure_single_source_scalar_dag(
            store_last.value, store_last.frag, program
        )
    ):
        return None
    return VerticalChainFacts(
        m_axis.index,
        k_axis.index,
        n_axis.index,
        m_axis.extent,
        k_axis.extent,
        n_axis.extent,
        tuple(hidden_widths),
        tuple(b_k_major),
        eb,
        dtype,
    )


# ---------------------------------------------------------------------------
# Geometry, config validation, seeding, and planning
# ---------------------------------------------------------------------------


def _layer_w_chunk_bytes(
    k_chunk: int, n_tile: int, b_k_major: bool, elem_bytes: int
) -> tuple[int, int, int]:
    if b_k_major:
        atom, _, _ = _swizzle_for_bytes(k_chunk * elem_bytes)
        return _align(n_tile * k_chunk * elem_bytes, SLAB_ALIGNMENT), 1, atom
    row_bytes = n_tile * elem_bytes
    atom, _, _ = _swizzle_for_bytes(row_bytes)
    return _align(k_chunk * row_bytes, SLAB_ALIGNMENT), row_bytes // atom, atom


def _loop_invariant_layers(
    vc: VerticalChainFacts,
    bm: int,
    bk1: int,
    bn_last: int,
    n_groups: int,
    sm_count: int,
) -> dict[int, int]:
    if ((vc.m_extent + bm - 1) // bm) * n_groups <= (sm_count or 148):
        return {}
    L, eb = len(vc.hidden_widths) + 1, vc.elem_bytes
    inv: dict[int, int] = {}
    if (vc.k1_extent + bk1 - 1) // bk1 == 1:
        inv[0] = _layer_w_chunk_bytes(bk1, vc.hidden_widths[0], vc.b_k_major[0], eb)[0]
    n_tiles = (vc.n_extent + bn_last - 1) // bn_last
    for idx in range(1, L):
        if idx == L - 1 and (n_tiles != 1 or n_groups != 1):
            continue
        r_in = vc.hidden_widths[idx - 1]
        kc = _largest_divisor(r_in, (64, 32, 16))
        n_l = bn_last if idx == L - 1 else vc.hidden_widths[idx]
        inv[idx] = _layer_w_chunk_bytes(kc, n_l, vc.b_k_major[idx], eb)[0] * (
            r_in // kc
        )
    return inv


def _vertical_chain_geometry(
    vc: VerticalChainFacts,
    bm: int,
    bk1: int,
    bn_last: int,
    stages: int,
    n_groups: int,
    sm_count: int,
    smem_capacity: int,
) -> _VerticalGeometry | None:
    if (
        bm != VERTICAL_CHAIN_BM
        or bk1 not in VERTICAL_CHAIN_BK1_CHOICES
        or bn_last not in VERTICAL_CHAIN_BN_CHOICES
        or bn_last > max(16, vc.n_extent)
        or (not vc.b_k_major[-1] and not _has_swizzle_bytes(bn_last * vc.elem_bytes))
    ):
        return None
    L, eb = len(vc.hidden_widths) + 1, vc.elem_bytes
    t_cols = _align(max(vc.hidden_widths), 32)
    if t_cols + 2 * bn_last > TCGEN05_MAX_TMEM_COLS:
        return None
    t_stages = 2 if L == 2 and 2 * t_cols + 2 * bn_last <= TCGEN05_MAX_TMEM_COLS else 1
    s1_x = _align(bm * bk1 * eb, SLAB_ALIGNMENT)
    s1_w0 = _layer_w_chunk_bytes(bk1, vc.hidden_widths[0], vc.b_k_major[0], eb)[0]
    t_bytes = _align(bm * max(vc.hidden_widths) * eb, SLAB_ALIGNMENT)
    num_c = 2
    cap = smem_capacity if smem_capacity > 0 else 232448
    budget = cap - VERTICAL_CHAIN_MBAR_RESERVE_BYTES
    inv_map = _loop_invariant_layers(vc, bm, bk1, bn_last, n_groups, sm_count)
    epi_n = _largest_divisor(bn_last, (64, 32, 16))

    # All-weights-resident fast path: hoist every layer once and drop s2 ring.
    if len(inv_map) == L:
        all_w = sum(inv_map.values())
        cb = _align(bm * epi_n * eb, SLAB_ALIGNMENT)
        rem_all = budget - all_w - t_bytes - num_c * cb
        if rem_all >= (2 if stages >= 2 else 1) * s1_x:
            ns1 = min(max(1, stages), rem_all // s1_x)
            tot = (
                ns1 * s1_x
                + all_w
                + t_bytes
                + num_c * cb
                + VERTICAL_CHAIN_MBAR_RESERVE_BYTES
            )
            if smem_capacity <= 0 or tot <= smem_capacity:
                return _VerticalGeometry(
                    ns1,
                    0,
                    num_c,
                    s1_x,
                    s1_w0,
                    0,
                    t_bytes,
                    cb,
                    t_stages,
                    epi_n,
                    tot,
                    tuple(range(L)),
                )

    hoist_w0 = 0 in inv_map
    w0_fixed = s1_w0 if hoist_w0 else 0
    s1_bytes = s1_x if hoist_w0 else (s1_x + s1_w0)
    s2_bytes = max(
        _layer_w_chunk_bytes(
            _largest_divisor(vc.hidden_widths[i - 1], (64, 32, 16)),
            bn_last if i == L - 1 else vc.hidden_widths[i],
            vc.b_k_major[i],
            eb,
        )[0]
        for i in range(1, L)
    )
    max_s2_cap = 4 if stages >= 3 else max(1, stages)

    def _fit_rings(en: int) -> tuple[int, int, int, int] | None:
        cb = _align(bm * en * eb, SLAB_ALIGNMENT)
        rem = budget - w0_fixed - t_bytes - num_c * cb
        if rem < s1_bytes + s2_bytes:
            return None
        target_s2 = min(max_s2_cap, 4 if s2_bytes <= 16384 else 3)
        ns2 = min(target_s2, max(1, (rem - s1_bytes) // s2_bytes))
        ns1 = min(max(1, stages), max(1, (rem - ns2 * s2_bytes) // s1_bytes))
        ns2 += max(
            0,
            min(max_s2_cap - ns2, (rem - ns1 * s1_bytes - ns2 * s2_bytes) // s2_bytes),
        )
        tot = (
            ns1 * s1_bytes
            + w0_fixed
            + ns2 * s2_bytes
            + t_bytes
            + num_c * cb
            + VERTICAL_CHAIN_MBAR_RESERVE_BYTES
        )
        return (
            None if (smem_capacity > 0 and tot > smem_capacity) else (ns1, ns2, cb, tot)
        )

    fit = _fit_rings(epi_n)
    if epi_n == 64 and (fit is None or fit[1] < 3):
        fit32 = _fit_rings(32)
        if fit32 is not None and (fit is None or fit32[1] > fit[1]):
            epi_n, fit = 32, fit32
    if fit is None:
        return None
    num_s1, num_s2, c_bytes, total = fit
    hoisted: list[int] = [0] if hoist_w0 else []
    slack = cap - total
    for idx, l_bytes in sorted(
        ((i, b) for i, b in inv_map.items() if i >= 1), key=operator.itemgetter(1, 0)
    ):
        if l_bytes <= slack:
            hoisted.append(idx)
            total += l_bytes
            slack -= l_bytes
    hoisted.sort()
    if all(i in hoisted for i in range(1, L)):
        total -= num_s2 * s2_bytes
        num_s2, s2_bytes = 0, 0
    return _VerticalGeometry(
        num_s1,
        num_s2,
        num_c,
        s1_x,
        s1_w0,
        s2_bytes,
        t_bytes,
        c_bytes,
        t_stages,
        epi_n,
        total,
        tuple(hoisted),
    )


def vertical_chain_config_reason(
    facts: CuteMmaDagFacts,
    resolved: Sequence[int],
    warps: int,
    stages: int,
    n_groups: int = 1,
) -> Reason | None:
    """Validate a ``cute_mma_dag_epilogue='chain'`` config."""
    tc = facts.tcgen05
    if tc is None or tc.vertical_chain is None:
        return Reason(
            f"{MMA_DAG_EPILOGUE_KEY}={MMA_DAG_EPILOGUE_CHAIN!r} requires a proved vertical GEMM chain",
            MMA_DAG_EPILOGUE_KEY,
        )
    if warps != 4:
        return Reason(
            f"{MMA_DAG_EPILOGUE_KEY}={MMA_DAG_EPILOGUE_CHAIN!r} requires "
            f"{MMA_DAG_WARPS_KEY}=4 (the kernel launches 6 role-specialized warps)",
            MMA_DAG_WARPS_KEY,
        )
    vc = tc.vertical_chain
    bm, bk1, bn_last = resolved[vc.m_axis], resolved[vc.k_axis], resolved[vc.n_axis]
    if bm != VERTICAL_CHAIN_BM:
        return Reason(
            f"{MMA_DAG_EPILOGUE_KEY}={MMA_DAG_EPILOGUE_CHAIN!r} requires BM={VERTICAL_CHAIN_BM} (got {bm})"
        )
    if bk1 not in VERTICAL_CHAIN_BK1_CHOICES:
        return Reason(
            f"{MMA_DAG_EPILOGUE_KEY}={MMA_DAG_EPILOGUE_CHAIN!r} requires BK1 in {VERTICAL_CHAIN_BK1_CHOICES!r} (got {bk1})"
        )
    if bn_last not in VERTICAL_CHAIN_BN_CHOICES or bn_last > max(16, vc.n_extent):
        return Reason(
            f"{MMA_DAG_EPILOGUE_KEY}={MMA_DAG_EPILOGUE_CHAIN!r} requires BN_last in {VERTICAL_CHAIN_BN_CHOICES!r} <= {max(16, vc.n_extent)} (got {bn_last})"
        )
    nt = (vc.n_extent + bn_last - 1) // bn_last
    if n_groups not in MMA_DAG_CHAIN_GROUPS_CHOICES or n_groups > nt or nt % n_groups:
        return Reason(
            f"{MMA_DAG_CHAIN_GROUPS_KEY}={n_groups} must be in {MMA_DAG_CHAIN_GROUPS_CHOICES!r} and divide {nt} N tiles",
            MMA_DAG_CHAIN_GROUPS_KEY,
        )
    if nt // n_groups > 64:
        return Reason(
            f"{MMA_DAG_EPILOGUE_KEY}={MMA_DAG_EPILOGUE_CHAIN!r} requires at most 64 N tiles per CTA (got {nt // n_groups})"
        )
    if (
        _vertical_chain_geometry(
            vc, bm, bk1, bn_last, stages, n_groups, facts.sm_count, facts.smem_capacity
        )
        is None
    ):
        return Reason(
            f"{MMA_DAG_EPILOGUE_KEY}={MMA_DAG_EPILOGUE_CHAIN!r}: tile ({bm}, {bk1}, {bn_last}) stages={stages} exceeds SMEM or TMEM capacity",
            MMA_DAG_STAGES_KEY,
        )
    return None


def vertical_chain_seed_tuples(
    facts: CuteMmaDagFacts,
) -> list[tuple[dict[int, int], int, int]]:
    """Return ``[(sizes_by_block_id, stages, n_groups), ...]`` seeds."""
    tc = facts.tcgen05
    if tc is None or tc.vertical_chain is None:
        return []
    vc = tc.vertical_chain
    m_ax, k_ax, n_ax = (
        facts.axes[vc.m_axis],
        facts.axes[vc.k_axis],
        facts.axes[vc.n_axis],
    )
    if m_ax.fixed is not None and m_ax.fixed != VERTICAL_CHAIN_BM:
        return []
    bk1 = k_ax.fixed if k_ax.fixed is not None else min(64, vc.k1_extent)
    if bk1 not in VERTICAL_CHAIN_BK1_CHOICES:
        bk1 = next(
            (b for b in reversed(VERTICAL_CHAIN_BK1_CHOICES) if b <= vc.k1_extent), 16
        )
    if k_ax.fixed is not None and k_ax.fixed != bk1:
        return []
    t_cols = _align(max(vc.hidden_widths), 32)
    bn_ok = [
        bn
        for bn in (128, 64, 32, 16)
        if bn <= max(16, vc.n_extent) and t_cols + 2 * bn <= TCGEN05_MAX_TMEM_COLS
    ]
    bn_cands = (
        [n_ax.fixed]
        if n_ax.fixed is not None
        else ([b for b in bn_ok if vc.n_extent >= 16 and vc.n_extent % b == 0] or bn_ok)
    )
    m_tiles = (vc.m_extent + VERTICAL_CHAIN_BM - 1) // VERTICAL_CHAIN_BM
    sm_count = facts.sm_count or 148
    out: list[tuple[dict[int, int], int, int]] = []
    seen: set[tuple[int, int, int, int, int, int]] = set()
    for bn in bn_cands[:3]:
        nt = (vc.n_extent + bn - 1) // bn
        stage_cands = (4, 3, 2) if len(vc.hidden_widths) >= 2 else (4, 2)
        group_cands = [1] + (
            [g for g in (2, 4, 8) if g <= nt] if m_tiles < sm_count else []
        )
        for st in stage_cands:
            for g in group_cands:
                if st != stage_cands[0] and g != 1:
                    continue
                sizes = {
                    m_ax.block_id: VERTICAL_CHAIN_BM,
                    k_ax.block_id: bk1,
                    n_ax.block_id: bn,
                }
                resolved = [
                    cast("int", facts.block_size(i, sizes))
                    for i in range(len(facts.axes))
                ]
                if vertical_chain_config_reason(facts, resolved, 4, st, n_groups=g):
                    continue
                geom = _vertical_chain_geometry(
                    vc,
                    VERTICAL_CHAIN_BM,
                    bk1,
                    bn,
                    st,
                    g,
                    facts.sm_count,
                    facts.smem_capacity,
                )
                assert geom is not None
                key = (bk1, bn, geom.num_s1, geom.num_s2, geom.epi_n, g)
                if key not in seen:
                    seen.add(key)
                    out.append((sizes, st, g))
    return out


def plan_tcgen05_vertical_chain(
    program: MmaDagProgram,
    facts: CuteMmaDagFacts,
    sizes: tuple[int, ...],
    stages: int,
    n_groups: int = 1,
) -> Tcgen05VerticalChainPlan:
    """Build the verified resource & TMA plan for a vertical GEMM chain."""
    env = CompileEnvironment.current()
    tc = facts.tcgen05
    assert tc is not None and tc.vertical_chain is not None
    vc = tc.vertical_chain
    bm, bk1, bn_last = sizes[vc.m_axis], sizes[vc.k_axis], sizes[vc.n_axis]
    geom = _vertical_chain_geometry(
        vc, bm, bk1, bn_last, stages, n_groups, facts.sm_count, facts.smem_capacity
    )
    if geom is None:
        raise _decline(
            f"vertical chain ({bm}, {bk1}, {bn_last}) stages={stages} does not fit"
        )
    hoist_w0 = 0 in geom.hoisted_layers
    s1_bytes = geom.s1_x_bytes if hoist_w0 else (geom.s1_x_bytes + geom.s1_w0_bytes)

    loop0, loop_last = program.loops[0], program.loops[1]
    dot0 = cast("Dot", loop0.steps[0])
    all_dots = [
        dot0,
        *(cast("Dot", s) for s in program.body[1:-1]),
        cast("Dot", loop_last.steps[0]),
    ]
    store_last = cast("Store", loop_last.steps[1])
    x_access = dot0.a.load
    assert x_access is not None
    for label, access in (
        ("input X", x_access),
        ("output Y", store_last.access),
        *(
            (f"weight {d.b.load.name}", d.b.load)
            for d in all_dots
            if d.b.load is not None
        ),
    ):
        if not cute_tensor_base_is_aligned(env, access.fake, 16):
            raise _decline(f"vertical chain {label} is not 16-byte aligned for TMA")

    tma_idx = 0

    def _mk_tma(access: Access, box: tuple[int, int], swz: str) -> _TmaMap:
        nonlocal tma_idx
        spec = _TmaMap(tma_idx, f"md_vtma{tma_idx}", access, (1, 0), box, swz)
        tma_idx += 1
        return spec

    eb, L = vc.elem_bytes, len(all_dots)
    x_tma = _mk_tma(x_access, (bk1, bm), _swizzle_for_bytes(bk1 * eb)[1])
    k1_tiles = (vc.k1_extent + bk1 - 1) // bk1
    n_tiles = (vc.n_extent + bn_last - 1) // bn_last
    m_tiles = (vc.m_extent + bm - 1) // bm
    layers: list[VerticalChainLayer] = []
    for l_idx, dot in enumerate(all_dots):
        assert dot.b.load is not None
        b_km = vc.b_k_major[l_idx]
        k_ext = vc.k1_extent if l_idx == 0 else vc.hidden_widths[l_idx - 1]
        k_chunk = bk1 if l_idx == 0 else _largest_divisor(k_ext, (64, 32, 16))
        n_tile = bn_last if l_idx == L - 1 else vc.hidden_widths[l_idx]
        w_chunk_bytes, w_slabs, w_atom_bytes = _layer_w_chunk_bytes(
            k_chunk, n_tile, b_km, eb
        )
        w_swz = _swizzle_for_bytes((k_chunk if b_km else n_tile) * eb)[1]
        w_box = (k_chunk, n_tile) if b_km else (w_atom_bytes // eb, k_chunk)
        next_dot = all_dots[l_idx + 1] if l_idx + 1 < L else None
        layers.append(
            VerticalChainLayer(
                l_idx,
                dot.b.load,
                _mk_tma(dot.b.load, w_box, w_swz),
                b_km,
                k_ext,
                k_chunk,
                n_tile,
                k1_tiles if l_idx == 0 else (k_ext // k_chunk),
                next_dot.a.value if next_dot is not None else None,
                next_dot.a.frag if next_dot is not None else None,
                w_chunk_bytes,
                n_tile * k_chunk * eb,
                w_slabs,
                w_atom_bytes,
            )
        )
    y_tma = _mk_tma(
        store_last.access, (geom.epi_n, bm), _swizzle_for_bytes(geom.epi_n * eb)[1]
    )

    hoist_cursor = geom.num_s1 * s1_bytes
    hoist_offsets: dict[tuple[int, int], int] = {}
    hoist_tx_bytes = 0
    for l_idx in geom.hoisted_layers:
        for c_idx in range(layers[l_idx].n_chunks):
            hoist_offsets[(l_idx, c_idx)] = hoist_cursor
            hoist_cursor += layers[l_idx].w_chunk_bytes
            hoist_tx_bytes += layers[l_idx].w_tx_bytes
    s2_offset = hoist_cursor
    t_offset = s2_offset + geom.num_s2 * geom.s2_bytes
    c_offset = t_offset + geom.t_bytes
    t_cols = _align(max(vc.hidden_widths), 32)
    y_tmem_col = geom.t_stages * t_cols
    return Tcgen05VerticalChainPlan(
        vc,
        geom,
        x_access,
        x_tma,
        store_last.access,
        y_tma,
        store_last,
        tuple(layers),
        bm,
        bk1,
        bn_last,
        n_groups,
        m_tiles,
        n_tiles,
        k1_tiles,
        min(m_tiles * n_groups, facts.sm_count or 148),
        s1_bytes,
        (bm * bk1 * eb)
        if hoist_w0
        else (bm * bk1 * eb + vc.hidden_widths[0] * bk1 * eb),
        hoist_offsets,
        hoist_tx_bytes,
        s2_offset,
        t_offset,
        c_offset,
        c_offset + geom.num_c * geom.c_bytes,
        t_cols,
        y_tmem_col,
        tcgen05_tmem_cols(y_tmem_col + 2 * bn_last),
    )


# ---------------------------------------------------------------------------
# Activation / epilogue helpers (reusing lower_fx_scalar_node)
# ---------------------------------------------------------------------------


def _unwrap_alias(node: Node, program: MmaDagProgram) -> Node:
    cur = program.resolve(node)
    while _is_call(cur, _tracing_ops._new_var) or _is_call(cur, _tracing_ops._mask_to):
        cur = program.resolve(cast("Node", cur.args[0]))
    return cur


def _strip_cast(node: Node, dtype: torch.dtype, program: MmaDagProgram) -> Node:
    cur = _unwrap_alias(node, program)
    if (
        cur.op == "call_function"
        and cur.target is torch.ops.prims.convert_element_type.default
        and cur.args[1] is dtype
        and isinstance(cur.args[0], Node)
    ):
        return _unwrap_alias(cur.args[0], program)
    return cur


def _classify_activation(
    value_node: Node, root_node: Node, pack_dtype: torch.dtype, program: MmaDagProgram
) -> str:
    root = program.resolve(root_node)
    if rounded_dot_dtype(root) not in (None, pack_dtype):
        return "fn"
    target = _strip_cast(value_node, pack_dtype, program)
    if target is root:
        return "id"
    if target.op == "call_function" and target.target is torch.ops.aten.relu.default:
        arg0 = target.args[0]
        if isinstance(arg0, Node):
            inner = _unwrap_alias(arg0, program)
            if (
                inner is root
                or _strip_cast(
                    _strip_cast(inner, torch.float32, program), pack_dtype, program
                )
                is root
            ):
                return "relu"
    return "fn"


def _render_scalar_dag_helper(
    buf: _CodeBuf,
    cg: GenerateAST,
    program: MmaDagProgram,
    fn_name: str,
    value_node: Node,
    root_node: Node,
    pack_dtype: torch.dtype,
) -> None:
    root = program.resolve(root_node)
    root_rounded = rounded_dot_dtype(root)
    target = _strip_cast(value_node, pack_dtype, program)
    order: list[Node] = []
    visited: set[Node] = set()

    def _dfs(n: Node) -> None:
        r = program.resolve(n)
        if r is root or r in visited:
            return
        visited.add(r)
        if _is_call(r, _tracing_ops._new_var) or _is_call(r, _tracing_ops._mask_to):
            _dfs(cast("Node", r.args[0]))
        else:
            map_arg(
                (r.args, {**r.kwargs, "_extra_deps": None}), lambda a: (_dfs(a), a)[1]
            )
        order.append(r)

    _dfs(target)
    root_expr = (
        "cutlass.BFloat16(cutlass.Float32(_x))"
        if root_rounded is torch.bfloat16
        else "cutlass.Float16(cutlass.Float32(_x))"
        if root_rounded is torch.float16
        else "cutlass.Float32(_x)"
    )
    env: dict[Node, object] = {root: expr_from_string(root_expr)}
    var_idx = 0
    with buf.block(f"def {fn_name}(_x):"):

        def _bind_tmp(expr: str) -> str:
            nonlocal var_idx
            name = f"_v{var_idx}"
            var_idx += 1
            buf.line(f"{name} = {expr}")
            return name

        for n in order:
            if _is_call(n, _tracing_ops._new_var) or _is_call(n, _tracing_ops._mask_to):
                env[n] = env[program.resolve(cast("Node", n.args[0]))]
                continue
            local_env: dict[Node, object] = {}
            map_arg(
                (n.args, {**n.kwargs, "_extra_deps": None}),
                lambda a, dst=local_env: (
                    dst.__setitem__(a, env[program.resolve(a)])
                    if program.resolve(a) in env
                    else None,
                    a,
                )[1],
            )
            res_ast, stmts = lower_fx_scalar_node(cg, n, local_env, bind_tmp=_bind_tmp)
            for st in stmts:
                for ln in ast.unparse(ast.fix_missing_locations(st)).splitlines():
                    buf.line(ln)
            env[n] = expr_from_string(
                _bind_tmp(ast.unparse(ast.fix_missing_locations(res_ast)))
            )
        buf.line(f"return cutlass.Float32({ast.unparse(cast('ast.AST', env[target]))})")


# ---------------------------------------------------------------------------
# Code buffer, ring counters, and warp-role emitters
# ---------------------------------------------------------------------------


class _CodeBuf:
    """Minimal indented source builder for structured warp-role emission."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self._indent = 0

    def line(self, text: str) -> None:
        self.lines.append(f"{'    ' * self._indent}{text}")

    @contextlib.contextmanager
    def block(self, header: str) -> Iterator[None]:
        self.line(header)
        self._indent += 1
        try:
            yield
        finally:
            self._indent -= 1


@dataclasses.dataclass(frozen=True)
class _Ring:
    """Zero-division ring counter: bitmask/shift for pow2 depths and explicit
    ``(idx, phase)`` wrap for non-pow2 depths."""

    cnt: str
    idx: str
    ph: str
    depth: int
    producer: bool

    @property
    def is_pow2(self) -> bool:
        return self.depth > 0 and (self.depth & (self.depth - 1)) == 0

    def init(self, buf: _CodeBuf) -> None:
        if self.is_pow2:
            buf.line(f"{self.cnt} = cutlass.Int32(0)")
        else:
            buf.line(f"{self.idx} = cutlass.Int32(0)")
            buf.line(f"{self.ph} = cutlass.Int32({1 if self.producer else 0})")

    def wait(self, buf: _CodeBuf, mbar: str) -> None:
        if not self.is_pow2:
            buf.line(f"cute.arch.mbarrier_wait({mbar} + {self.idx}, {self.ph})")
            return
        d, shift = self.depth, self.depth.bit_length() - 1
        buf.line(
            f"{self.idx} = {'cutlass.Int32(0)' if d == 1 else f'{self.cnt} & cutlass.Int32({d - 1})'}"
        )
        if self.producer:
            ph_e = (
                f"({self.cnt} - cutlass.Int32(1)) & cutlass.Int32(1)"
                if d == 1
                else f"(({self.cnt} - cutlass.Int32({d})) >> cutlass.Int32({shift})) & cutlass.Int32(1)"
            )
            with buf.block(f"if {self.cnt} >= cutlass.Int32({d}):"):
                buf.line(f"cute.arch.mbarrier_wait({mbar} + {self.idx}, {ph_e})")
        else:
            ph_e = (
                f"{self.cnt} & cutlass.Int32(1)"
                if d == 1
                else f"({self.cnt} >> cutlass.Int32({shift})) & cutlass.Int32(1)"
            )
            buf.line(f"cute.arch.mbarrier_wait({mbar} + {self.idx}, {ph_e})")

    def advance(self, buf: _CodeBuf) -> None:
        if self.is_pow2:
            buf.line(f"{self.cnt} = {self.cnt} + cutlass.Int32(1)")
            return
        buf.line(f"{self.idx} = {self.idx} + cutlass.Int32(1)")
        with buf.block(f"if {self.idx} == cutlass.Int32({self.depth}):"):
            buf.line(f"{self.idx} = cutlass.Int32(0)")
            buf.line(f"{self.ph} = {self.ph} ^ cutlass.Int32(1)")


def _emit_unit_coords(buf: _CodeBuf, n_groups: int, n_per: int) -> None:
    if n_groups == 1:
        buf.line("md_mt = md_u")
        buf.line("md_j0 = cutlass.Int32(0)")
    else:
        buf.line(f"md_mt = md_u // cutlass.Int32({n_groups})")
        buf.line(f"md_g = md_u - md_mt * cutlass.Int32({n_groups})")
        buf.line(f"md_j0 = md_g * cutlass.Int32({n_per})")


def _smem_desc(base: str, atom_bytes: int, k_major: bool, k_chunk: int) -> str:
    _, _, d_swz = _swizzle_for_bytes(atom_bytes)
    lbo = 16 if k_major else k_chunk * atom_bytes
    return f"{_PRIMS}.Tcgen05SmemDesc.build({base}, leading_byte_offset={lbo}, stride_byte_offset={8 * atom_bytes}, layout={_PRIMS}.Tcgen05SmemSwizzle.{d_swz})"


def _emit_w_tma(
    buf: _CodeBuf,
    layer: VerticalChainLayer,
    elem_bytes: int,
    dst: str,
    mbar: str,
    j: str,
    c: str,
) -> None:
    if layer.b_k_major:
        buf.line(
            f"{_PRIMS}.cp_async_bulk_tensor_shared_cta_global({dst}, {layer.weight_tma.param}.get_ptr(), "
            f"[cutlass.Int32({c}) * cutlass.Int32({layer.k_chunk}), cutlass.Int32({j}) * cutlass.Int32({layer.n_tile})], {mbar})"
        )
        return
    slab_cols, slab_bytes = (
        layer.w_atom_bytes // elem_bytes,
        layer.k_chunk * layer.w_atom_bytes,
    )
    for sb in range(layer.w_slabs):
        buf.line(
            f"{_PRIMS}.cp_async_bulk_tensor_shared_cta_global({dst} + {sb * slab_bytes}, {layer.weight_tma.param}.get_ptr(), "
            f"[cutlass.Int32({j}) * cutlass.Int32({layer.n_tile}) + cutlass.Int32({sb * slab_cols}), cutlass.Int32({c}) * cutlass.Int32({layer.k_chunk})], {mbar})"
        )


def _emit_mma_steps(
    buf: _CodeBuf,
    acc: str,
    da: str,
    db: str,
    idesc: str,
    layer: VerticalChainLayer,
    first_accum: str,
) -> None:
    for step in range(layer.k_chunk // 16):
        b_adv = step * 32 if layer.b_k_major else step * 16 * layer.w_atom_bytes
        buf.line(
            f"{_PRIMS}.tcgen05_mma({_PRIMS}.Tcgen05MMAKind.F16, {_PRIMS}.CTAGroup.CTA_1, "
            f"{acc}, {da}.advance_start_address({step * 32}), {db}.advance_start_address({b_adv}), "
            f"{idesc}, {first_accum if step == 0 else 'True'})"
        )


def _emit_setup(
    buf: _CodeBuf, vp: Tcgen05VerticalChainPlan, tma_specs: list[_TmaMap]
) -> None:
    g = vp.geom
    mbars: list[tuple[str, int, int]] = [
        ("md_p1_full", g.num_s1, 1),
        ("md_p1_empty", g.num_s1, 1),
        *(
            [("md_p2_full", g.num_s2, 1), ("md_p2_empty", g.num_s2, 1)]
            if g.num_s2 > 0
            else []
        ),
        ("md_pt_full", g.t_stages, 1),
        ("md_pt_empty", g.t_stages, 4),
        ("md_ps_full", 1, 128),
        ("md_ps_empty", 1, 1),
        ("md_py_full", 2, 1),
        ("md_py_empty", 2, 4),
        *([("md_w_hoist_full", 1, 1)] if g.hoisted_layers else []),
    ]
    buf.line("md_tidx, _, _ = cute.arch.thread_idx()")
    buf.line("md_warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())")
    buf.line(
        f"md_smem = cute.arch.alloc_smem(cutlass.Uint8, {vp.total_smem_bytes}, alignment=1024)"
    )
    buf.line("md_s0 = cute.arch.make_warp_uniform(cutlass.Int32(md_smem.toint()))")
    for name, cnt, _ in mbars:
        buf.line(f"{name} = cute.arch.alloc_smem(cutlass.Int64, {cnt}, alignment=8)")
    buf.line("md_tslot = cute.arch.alloc_smem(cutlass.Int32, 1, alignment=4)")
    with buf.block("if md_tidx == 0:"):
        for name, cnt, arr in mbars:
            for i in range(cnt):
                buf.line(
                    f"{_PRIMS}.mbarrier_init({name}{f' + {i}' if cnt > 1 else ''}, {arr})"
                )
        buf.line(f"{_PRIMS}.fence_mbarrier_init()")
        buf.line("cute.arch.fence_proxy(kind='async.shared', space='cta')")
    with buf.block("if md_warp == 0:"):
        buf.line(
            f"{_PRIMS}.tcgen05_alloc(md_tslot, {vp.tmem_alloc_cols}, group={_PRIMS}.CTAGroup.CTA_1)"
        )
        buf.line(
            f"{_PRIMS}.tcgen05_relinquish_alloc_permit(group={_PRIMS}.CTAGroup.CTA_1)"
        )
    with buf.block("if md_warp == 5:"), buf.block(f"if {_PRIMS}.elect_sync():"):
        for s in tma_specs:
            buf.line(f"{_PRIMS}.prefetch_tensormap({s.param}.get_ptr())")
    # Hoist warp-uniform values before any single-lane branch (SHFL.SYNC.IDX 0xffffffff).
    buf.line("cute.arch.barrier()")
    buf.line(
        "md_tmem = cute.arch.make_warp_uniform(cute.make_tensor(md_tslot, cute.make_layout((1,)))[0])"
    )
    buf.line(
        "md_u0 = cute.arch.make_warp_uniform(cutlass.Int32(cute.arch.block_idx()[0]))"
    )


def _emit_tma_producer_role(buf: _CodeBuf, vp: Tcgen05VerticalChainPlan) -> None:
    g, eb, L = vp.geom, vp.facts.elem_bytes, len(vp.layers)
    n_per, total_units = vp.n_tiles // vp.n_groups, vp.m_tiles * vp.n_groups
    hoisted = frozenset(g.hoisted_layers)
    p1 = _Ring("md_p1_p", "md_s1_idx", "md_p1_ph", g.num_s1, producer=True)
    p2 = _Ring("md_p2_p", "md_s2_idx", "md_p2_ph", g.num_s2, producer=True)
    with buf.block("if md_warp == 5:"), buf.block(f"if {_PRIMS}.elect_sync():"):
        p1.init(buf)
        if g.num_s2 > 0:
            p2.init(buf)
        buf.line("md_u = md_u0")
        if g.hoisted_layers:
            with buf.block(f"if md_u < cutlass.Int32({total_units}):"):
                buf.line(
                    f"{_PRIMS}.mbarrier_arrive_expect_tx(md_w_hoist_full, {vp.hoist_tx_bytes})"
                )
                for h_idx in g.hoisted_layers:
                    for c_idx in range(vp.layers[h_idx].n_chunks):
                        _emit_w_tma(
                            buf,
                            vp.layers[h_idx],
                            eb,
                            f"md_smem + {vp.hoist_offsets[(h_idx, c_idx)]}",
                            "md_w_hoist_full",
                            "0",
                            str(c_idx),
                        )
        with buf.block(f"while md_u < cutlass.Int32({total_units}):"):
            _emit_unit_coords(buf, vp.n_groups, n_per)
            with buf.block(f"for md_kt in cutlass.range(0, {vp.k1_tiles}, 1):"):
                p1.wait(buf, "md_p1_empty")
                buf.line(
                    f"{_PRIMS}.mbarrier_arrive_expect_tx(md_p1_full + md_s1_idx, {vp.s1_tx_bytes})"
                )
                buf.line(f"md_s1_base = md_smem + (md_s1_idx * {vp.s1_bytes})")
                buf.line(
                    f"{_PRIMS}.cp_async_bulk_tensor_shared_cta_global(md_s1_base, {vp.x_tma.param}.get_ptr(), "
                    f"[md_kt * cutlass.Int32({vp.bk1}), md_mt * cutlass.Int32({vp.bm})], md_p1_full + md_s1_idx)"
                )
                if 0 not in hoisted:
                    _emit_w_tma(
                        buf,
                        vp.layers[0],
                        eb,
                        f"md_s1_base + {g.s1_x_bytes}",
                        "md_p1_full + md_s1_idx",
                        "0",
                        "md_kt",
                    )
                p1.advance(buf)
            for l_idx in range(1, L):
                if l_idx in hoisted:
                    continue
                layer = vp.layers[l_idx]

                def _emit_chunks(j_expr: str, lay: VerticalChainLayer = layer) -> None:
                    for c_idx in range(lay.n_chunks):
                        p2.wait(buf, "md_p2_empty")
                        buf.line(
                            f"{_PRIMS}.mbarrier_arrive_expect_tx(md_p2_full + md_s2_idx, {lay.w_tx_bytes})"
                        )
                        _emit_w_tma(
                            buf,
                            lay,
                            eb,
                            f"md_smem + ({vp.s2_offset} + md_s2_idx * {g.s2_bytes})",
                            "md_p2_full + md_s2_idx",
                            j_expr,
                            str(c_idx),
                        )
                        p2.advance(buf)

                if l_idx == L - 1:
                    with buf.block(f"for md_dj in cutlass.range(0, {n_per}, 1):"):
                        buf.line("md_j = md_j0 + md_dj")
                        _emit_chunks("md_j")
                else:
                    _emit_chunks("0")
            buf.line(f"md_u = md_u + cutlass.Int32({vp.grid_ctas})")


def _emit_mma_issue_role(
    buf: _CodeBuf, vp: Tcgen05VerticalChainPlan, dtype_name: str
) -> None:
    g, eb, L = vp.geom, vp.facts.elem_bytes, len(vp.layers)
    n_per, total_units = vp.n_tiles // vp.n_groups, vp.m_tiles * vp.n_groups
    hoisted = frozenset(g.hoisted_layers)
    p1 = _Ring("md_p1_c", "md_s1_idx", "md_p1_ph", g.num_s1, producer=False)
    p2 = _Ring("md_p2_c", "md_s2_idx", "md_p2_ph", g.num_s2, producer=False)
    pt = _Ring("md_pt_p", "md_pt_idx", "md_pt_ph", g.t_stages, producer=True)
    py = _Ring("md_py_p", "md_py_idx", "md_py_ph", 2, producer=True)

    def _emit_layer_chunks(
        l_idx: int, lay: VerticalChainLayer, acc: str, db: str
    ) -> None:
        for c_idx in range(lay.n_chunks):
            da, acc_flag = (
                f"md_da_t_{lay.k_chunk}_{c_idx}",
                "True" if c_idx > 0 else "False",
            )
            if l_idx in hoisted:
                _emit_mma_steps(
                    buf,
                    acc,
                    da,
                    f"md_db_h_{l_idx}_{c_idx}",
                    f"md_id_{l_idx}",
                    lay,
                    acc_flag,
                )
            else:
                p2.wait(buf, "md_p2_full")
                buf.line(
                    f"{db} = {_smem_desc(f'md_s0 + {vp.s2_offset} + md_s2_idx * {g.s2_bytes}', lay.w_atom_bytes, lay.b_k_major, lay.k_chunk)}"
                )
                _emit_mma_steps(buf, acc, da, db, f"md_id_{l_idx}", lay, acc_flag)
                buf.line(
                    f"{_PRIMS}.tcgen05_commit(md_p2_empty + md_s2_idx, group={_PRIMS}.CTAGroup.CTA_1)"
                )
                p2.advance(buf)

    with buf.block("if md_warp == 4:"), buf.block(f"if {_PRIMS}.elect_sync():"):
        p1.init(buf)
        if g.num_s2 > 0:
            p2.init(buf)
        pt.init(buf)
        buf.line("md_ps_c = cutlass.Int32(0)")
        py.init(buf)
        for i, lay in enumerate(vp.layers):
            buf.line(
                f"md_id_{i} = {_PRIMS}.Tcgen05InstrDesc.build(c_dtype=cutlass.Float32, "
                f"a_dtype={dtype_name}, b_dtype={dtype_name}, n_dim={lay.n_tile}, m_dim={vp.bm}, a_major=0, b_major={0 if lay.b_k_major else 1})"
            )
        buf.line("md_u = md_u0")
        t_desc_keys: set[tuple[int, int]] = set()
        for lay in vp.layers[1:]:
            t_atom = _swizzle_for_bytes(lay.k_chunk * eb)[0]
            t_chunk_bytes = vp.bm * lay.k_chunk * eb
            for c_idx in range(lay.n_chunks):
                if (lay.k_chunk, c_idx) not in t_desc_keys:
                    t_desc_keys.add((lay.k_chunk, c_idx))
                    buf.line(
                        f"md_da_t_{lay.k_chunk}_{c_idx} = {_smem_desc(f'md_s0 + {vp.t_offset + c_idx * t_chunk_bytes}', t_atom, True, lay.k_chunk)}"
                    )
        if g.hoisted_layers:
            with buf.block(f"if md_u < cutlass.Int32({total_units}):"):
                buf.line("cute.arch.mbarrier_wait(md_w_hoist_full, cutlass.Int32(0))")
                buf.line(
                    f"{_PRIMS}.tcgen05_fence({_PRIMS}.Tcgen05Fence.AFTER_THREAD_SYNC)"
                )
            for h_idx in g.hoisted_layers:
                hl = vp.layers[h_idx]
                for c_idx in range(hl.n_chunks):
                    buf.line(
                        f"md_db_h_{h_idx}_{c_idx} = {_smem_desc(f'md_s0 + {vp.hoist_offsets[(h_idx, c_idx)]}', hl.w_atom_bytes, hl.b_k_major, hl.k_chunk)}"
                    )
        l0, x_atom = vp.layers[0], _swizzle_for_bytes(vp.bk1 * eb)[0]
        with buf.block(f"while md_u < cutlass.Int32({total_units}):"):
            _emit_unit_coords(buf, vp.n_groups, n_per)
            pt.wait(buf, "md_pt_empty")
            buf.line(
                f"md_acct = cutlass.inttoptr(md_tmem + md_pt_idx * cutlass.Int32({vp.t_cols}), {_RT}.TMEM_SPACE, cutlass.Float32)"
            )
            with buf.block(f"for md_kt in cutlass.range(0, {vp.k1_tiles}, 1):"):
                p1.wait(buf, "md_p1_full")
                buf.line(
                    f"{_PRIMS}.tcgen05_fence({_PRIMS}.Tcgen05Fence.AFTER_THREAD_SYNC)"
                )
                buf.line(f"md_s1_addr = md_s0 + md_s1_idx * {vp.s1_bytes}")
                buf.line(f"md_da0 = {_smem_desc('md_s1_addr', x_atom, True, vp.bk1)}")
                if 0 not in hoisted:
                    buf.line(
                        f"md_db0 = {_smem_desc(f'md_s1_addr + {g.s1_x_bytes}', l0.w_atom_bytes, l0.b_k_major, l0.k_chunk)}"
                    )
                _emit_mma_steps(
                    buf,
                    "md_acct",
                    "md_da0",
                    "md_db_h_0_0" if 0 in hoisted else "md_db0",
                    "md_id_0",
                    l0,
                    "False"
                    if vp.k1_tiles == 1
                    else "cutlass.Boolean(md_kt != cutlass.Int32(0))",
                )
                buf.line(
                    f"{_PRIMS}.tcgen05_commit(md_p1_empty + md_s1_idx, group={_PRIMS}.CTAGroup.CTA_1)"
                )
                p1.advance(buf)
            buf.line(
                f"{_PRIMS}.tcgen05_commit(md_pt_full + md_pt_idx, group={_PRIMS}.CTAGroup.CTA_1)"
            )
            pt.advance(buf)
            for l_idx in range(1, L):
                layer = vp.layers[l_idx]
                buf.line(
                    "cute.arch.mbarrier_wait(md_ps_full, md_ps_c & cutlass.Int32(1))"
                )
                buf.line(
                    f"{_PRIMS}.tcgen05_fence({_PRIMS}.Tcgen05Fence.AFTER_THREAD_SYNC)"
                )
                if l_idx < L - 1:
                    pt.wait(buf, "md_pt_empty")
                    buf.line(
                        f"md_acct = cutlass.inttoptr(md_tmem + md_pt_idx * cutlass.Int32({vp.t_cols}), {_RT}.TMEM_SPACE, cutlass.Float32)"
                    )
                    _emit_layer_chunks(l_idx, layer, "md_acct", f"md_db_{l_idx}")
                    buf.line(
                        f"{_PRIMS}.tcgen05_commit(md_pt_full + md_pt_idx, group={_PRIMS}.CTAGroup.CTA_1)"
                    )
                    pt.advance(buf)
                else:
                    # Unroll via range_constexpr (n_per <= 64): avoids CUDA 13.4
                    # nvptxcompiler segfault on sequential dynamic MMA loops.
                    with buf.block(f"for md_dj in cutlass.range_constexpr({n_per}):"):
                        buf.line("md_j = md_j0 + cutlass.Int32(md_dj)")
                        py.wait(buf, "md_py_empty")
                        buf.line(
                            f"md_accy = cutlass.inttoptr(md_tmem + cutlass.Int32({vp.y_tmem_col}) + md_py_idx * cutlass.Int32({vp.bn_last}), {_RT}.TMEM_SPACE, cutlass.Float32)"
                        )
                        _emit_layer_chunks(l_idx, layer, "md_accy", "md_db_last")
                        buf.line(
                            f"{_PRIMS}.tcgen05_commit(md_py_full + md_py_idx, group={_PRIMS}.CTAGroup.CTA_1)"
                        )
                        py.advance(buf)
                buf.line(
                    f"{_PRIMS}.tcgen05_commit(md_ps_empty, group={_PRIMS}.CTAGroup.CTA_1)"
                )
                buf.line("md_ps_c = md_ps_c + cutlass.Int32(1)")
            buf.line(f"md_u = md_u + cutlass.Int32({vp.grid_ctas})")


def _emit_tmem_load_and_release(
    buf: _CodeBuf,
    prefix_var: str,
    col_base: str,
    width: int,
    ring: _Ring,
    full_mbar: str,
    empty_mbar: str,
) -> tuple[int, int]:
    ld_step = _largest_divisor(width, (128, 64, 32, 16))
    n_lds = width // ld_step
    ring.wait(buf, full_mbar)
    buf.line(f"{_PRIMS}.tcgen05_fence({_PRIMS}.Tcgen05Fence.AFTER_THREAD_SYNC)")
    for i in range(n_lds):
        buf.line(
            f"{prefix_var}_{i} = {_PRIMS}.tcgen05_ld('32x32b', "
            f"cutlass.inttoptr(((md_warp * 32) << 16) | ({col_base} + {i * ld_step}), {_RT}.TMEM_SPACE, cutlass.Float32), num={ld_step})"
        )
    buf.line(f"{_PRIMS}.tcgen05_wait(kind={_PRIMS}.Tcgen05Wait.LOAD)")
    buf.line(f"{_PRIMS}.tcgen05_fence({_PRIMS}.Tcgen05Fence.BEFORE_THREAD_SYNC)")
    with buf.block(f"if {_PRIMS}.elect_sync():"):
        buf.line(f"{_PRIMS}.mbarrier_arrive({empty_mbar} + {ring.idx})")
    ring.advance(buf)
    return ld_step, n_lds


def _emit_epilogue_role(
    buf: _CodeBuf,
    vp: Tcgen05VerticalChainPlan,
    layer_act_kind: list[str],
    y_is_id: bool,
    pack_fn: str,
    pack_relu_fn: str,
) -> None:
    g, eb, L = vp.geom, vp.facts.elem_bytes, len(vp.layers)
    n_per, total_units, nc = (
        vp.n_tiles // vp.n_groups,
        vp.m_tiles * vp.n_groups,
        g.num_c,
    )
    pt = _Ring("md_pt_c", "md_pt_idx", "md_pt_ph", g.t_stages, producer=False)
    py = _Ring("md_py_c", "md_py_idx", "md_py_ph", 2, producer=False)

    def _pack_pair(kind: str, l_idx: int, a: str, b: str) -> str:
        if kind == "relu":
            return f"{pack_relu_fn}({a}, {b}, md_zero_u32)"
        if kind == "id":
            return f"{pack_fn}({a}, {b})"
        return f"{pack_fn}(_vc_act_{l_idx}({a}), _vc_act_{l_idx}({b}))"

    with buf.block("if md_warp < 4:"):
        buf.line("md_zero_u32 = cutlass.Uint32(0)")
        pt.init(buf)
        buf.line("md_ps_p = cutlass.Int32(0)")
        py.init(buf)
        buf.line("md_c_step = cutlass.Int32(0)")
        buf.line("md_u = md_u0")
        with buf.block(f"while md_u < cutlass.Int32({total_units}):"):
            _emit_unit_coords(buf, vp.n_groups, n_per)
            for l_idx in range(L - 1):
                nl = vp.layers[l_idx + 1]
                r_l, kc = nl.k_extent, nl.k_chunk
                kc_bytes, cpr = kc * eb, kc // 8
                swz = _swizzled_chunk("md_tidx", "_k8", cpr)
                ld_step, n_lds = _emit_tmem_load_and_release(
                    buf,
                    f"md_vt_{l_idx}",
                    f"md_tmem + md_pt_idx * cutlass.Int32({vp.t_cols})",
                    r_l,
                    pt,
                    "md_pt_full",
                    "md_pt_empty",
                )
                pk = f"md_pk_{l_idx}"
                buf.line(
                    f"{pk} = cutlass.Array(cutlass.Uint32, {r_l // 2}, alignment=16)"
                )
                for ld_i in range(n_lds):
                    with buf.block(
                        f"for _p in cutlass.range_constexpr({ld_step // 2}):"
                    ):
                        buf.line(
                            f"{pk}[{ld_i * (ld_step // 2)} + _p] = {_pack_pair(layer_act_kind[l_idx], l_idx, f'md_vt_{l_idx}_{ld_i}[_p * 2]', f'md_vt_{l_idx}_{ld_i}[_p * 2 + 1]')}"
                        )
                with buf.block("if md_ps_p >= cutlass.Int32(1):"):
                    buf.line(
                        "cute.arch.mbarrier_wait(md_ps_empty, (md_ps_p - cutlass.Int32(1)) & cutlass.Int32(1))"
                    )
                for c_idx in range(nl.n_chunks):
                    with buf.block(f"for _k8 in cutlass.range_constexpr({cpr}):"):
                        buf.line(f"_q = {c_idx * (kc // 2)} + _k8 * 4")
                        buf.line(
                            f"{_RUNTIME}.sts_v4_b32(md_s0 + {vp.t_offset + c_idx * vp.bm * kc_bytes} + md_tidx * {kc_bytes} + {swz} * 16, "
                            f"{pk}[_q + 0], {pk}[_q + 1], {pk}[_q + 2], {pk}[_q + 3])"
                        )
                buf.line("cute.arch.fence_proxy(kind='async.shared', space='cta')")
                buf.line(f"{_PRIMS}.mbarrier_arrive(md_ps_full)")
                buf.line("md_ps_p = md_ps_p + cutlass.Int32(1)")

            epi_n = g.epi_n
            epi_bytes, epi_cpr = epi_n * eb, epi_n // 8
            epi_swz = _swizzled_chunk("md_tidx", "_k8", epi_cpr)
            cb_expr = (
                f"md_c_step & cutlass.Int32({nc - 1})"
                if (nc & (nc - 1)) == 0
                else f"md_c_step % cutlass.Int32({nc})"
            )
            with buf.block(f"for md_dj in cutlass.range(0, {n_per}, 1):"):
                buf.line("md_j = md_j0 + md_dj")
                y_ld_step, y_n_lds = _emit_tmem_load_and_release(
                    buf,
                    "md_vy",
                    f"md_tmem + cutlass.Int32({vp.y_tmem_col}) + md_py_idx * cutlass.Int32({vp.bn_last})",
                    vp.bn_last,
                    py,
                    "md_py_full",
                    "md_py_empty",
                )
                y_subs = y_ld_step // epi_n
                for y_ld_i in range(y_n_lds):
                    yv = f"md_vy_{y_ld_i}"
                    for sub_s in range(y_subs):
                        st = y_ld_i * y_subs + sub_s
                        ya = (
                            f"{yv}[_b + {{k}}]"
                            if y_is_id
                            else f"_vc_epi_y({yv}[_b + {{k}}])"
                        )
                        buf.line(f"md_cb = {cb_expr}")
                        buf.line(
                            f"md_sc_addr = md_s0 + {vp.c_offset} + md_cb * {g.c_bytes}"
                        )
                        with buf.block(
                            f"for _k8 in cutlass.range_constexpr({epi_cpr}):"
                        ):
                            buf.line(f"_b = {sub_s * epi_n} + _k8 * 8")
                            buf.line(
                                f"{_RUNTIME}.sts_v4_b32(md_sc_addr + md_tidx * {epi_bytes} + {epi_swz} * 16, "
                                f"{pack_fn}({ya.format(k=0)}, {ya.format(k=1)}), {pack_fn}({ya.format(k=2)}, {ya.format(k=3)}), "
                                f"{pack_fn}({ya.format(k=4)}, {ya.format(k=5)}), {pack_fn}({ya.format(k=6)}, {ya.format(k=7)}))"
                            )
                        buf.line(
                            "cute.arch.fence_proxy(kind='async.shared', space='cta')"
                        )
                        buf.line(
                            f"cute.arch.barrier(barrier_id={VERTICAL_CHAIN_EPI_BARRIER_ID}, number_of_threads=128)"
                        )
                        with (
                            buf.block("if md_warp == 0:"),
                            buf.block(f"if {_PRIMS}.elect_sync():"),
                        ):
                            buf.line(
                                f"{_PRIMS}.cp_async_bulk_tensor_global_shared_cta({vp.y_tma.param}.get_ptr(), "
                                f"md_smem + ({vp.c_offset} + md_cb * {g.c_bytes}), "
                                f"[md_j * cutlass.Int32({vp.bn_last}) + cutlass.Int32({st * epi_n}), md_mt * cutlass.Int32({vp.bm})])"
                            )
                            buf.line(f"{_PRIMS}.cp_async_bulk_commit_group()")
                            buf.line(
                                f"{_PRIMS}.cp_async_bulk_wait_group({nc - 1}, read=True)"
                            )
                        buf.line(
                            f"cute.arch.barrier(barrier_id={VERTICAL_CHAIN_EPI_BARRIER_ID}, number_of_threads=128)"
                        )
                        buf.line("md_c_step = md_c_step + cutlass.Int32(1)")
            buf.line(f"md_u = md_u + cutlass.Int32({vp.grid_ctas})")
        with buf.block("if md_warp == 0:"), buf.block(f"if {_PRIMS}.elect_sync():"):
            buf.line(f"{_PRIMS}.cp_async_bulk_wait_group(0, read=True)")
    buf.line("cute.arch.barrier()")
    with buf.block("if md_warp == 0:"):
        buf.line(
            f"{_PRIMS}.tcgen05_dealloc(cutlass.inttoptr(md_tmem, {_RT}.TMEM_SPACE, cutlass.Float32), {vp.tmem_alloc_cols}, group={_PRIMS}.CTAGroup.CTA_1)"
        )


def codegen_tcgen05_vertical_chain(cg: GenerateAST, plan: MmaDagPlan) -> None:
    """Emit the 6-warp persistent Blackwell vertical-chain kernel and register
    its TMA tensor maps, alias guard, block dims, and persistent grid."""
    vp = plan.vertical_chain
    assert vp is not None
    vc, df = vp.facts, cg.device_function
    emit_mma_dag_module_statements(cg)
    cg.ensure_module_statements(_PREAMBLE)

    tensor_names: dict[Node, str] = {}
    for access in (vp.x_access, *(lay.weight_access for lay in vp.layers), vp.y_access):
        name = df.tensor_arg(access.fake, prefer_name=access.name).name
        df.placeholder_args.add(name)
        tensor_names[access.node] = name

    tma_specs: list[_TmaMap] = [
        vp.x_tma,
        *(lay.weight_tma for lay in vp.layers),
        vp.y_tma,
    ]
    is_bf16 = vc.dtype is torch.bfloat16
    dtype_name = "cutlass.BFloat16" if is_bf16 else "cutlass.Float16"
    pack_fn = f"{_RUNTIME}.{'pack_bf16x2' if is_bf16 else 'pack_f16x2'}"
    pack_relu_fn = f"{_RT}.{'pack_relu_bf16x2' if is_bf16 else 'pack_relu_f16x2'}"

    buf = _CodeBuf()
    layer_act_kind: list[str] = []
    for l_idx, lay in enumerate(vp.layers[:-1]):
        assert lay.act_value is not None and lay.act_root is not None
        kind = _classify_activation(lay.act_value, lay.act_root, vc.dtype, plan.program)
        layer_act_kind.append(kind)
        if kind == "fn":
            _render_scalar_dag_helper(
                buf,
                cg,
                plan.program,
                f"_vc_act_{l_idx}",
                lay.act_value,
                lay.act_root,
                vc.dtype,
            )
    y_is_id = (
        _classify_activation(vp.store.value, vp.store.frag, vc.dtype, plan.program)
        == "id"
    )
    if not y_is_id:
        _render_scalar_dag_helper(
            buf, cg, plan.program, "_vc_epi_y", vp.store.value, vp.store.frag, vc.dtype
        )

    _emit_setup(buf, vp, tma_specs)
    _emit_tma_producer_role(buf, vp)
    _emit_mma_issue_role(buf, vp, dtype_name)
    _emit_epilogue_role(buf, vp, layer_act_kind, y_is_id, pack_fn, pack_relu_fn)

    for stmt in ast.parse("\n".join(buf.lines) + "\n").body:
        cg.add_statement(stmt)

    wrapper_plans = cute_codegen_state(cg).wrapper_plans
    wrapper_plans.append(
        tma_wrapper_plan(df, tma_specs, lambda access: tensor_names[access.node])
    )
    wrapper_plans.append(mma_dag_alias_plan(df, plan.program))
    df.cute_state.lanes.owned_root_block_dims = (VERTICAL_CHAIN_THREADS, 1, 1)
    df.cute_state.lanes.launch_ctas = vp.grid_ctas
    df.cute_state.lanes.vertical_chain_grid_ctas = vp.grid_ctas
