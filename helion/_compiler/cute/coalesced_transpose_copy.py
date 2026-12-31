# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""General affine byte-stride coalesced transpose-copy lowering.

Analyzes any pure static-shape 1-load + optional cast/permute + 1-store loop
nest of arbitrary rank from its affine byte strides on ``DeviceIR``:

- ``block_swizzle``: an inner contiguous pack (``>= 4B`` load, ``4/8/16B``
  store) read contiguously along a unit grid axis ``k`` and stored as a wider
  contiguous pack (``Q * dst_pack_bytes >= 16B``) along a permuted
  power-of-two axis ``r in {8, 16, 32}`` (Blackwell ``(128, 4)`` SF swizzles,
  Hopper ``(32, 16)`` SF swizzles, and general N-D block-permute/cast copies).
- ``tile_transpose``: 2-D / N-D tiled block transposes and cast-transposes
  where two tiled grid axes swap contiguity (``src`` along ``k``, ``dst``
  along ``r``).

Reuses ``l2_policy.py`` helpers (``has_side_effects=True``, ``~{memory}``) and
uses mathematically conflict-free (32/32 distinct banks in both phases)
XOR-swizzled ``Uint32`` shared memory.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from math import prod
from typing import TYPE_CHECKING
from typing import Literal
from typing import cast

import sympy
import torch

from ... import _compat
from ...language import _tracing_ops
from ...language import memory_ops
from ...language import tile_ops
from ..compile_environment import CompileEnvironment
from ..compile_environment import FixedBlockSizeSource
from ..host_function import HostFunction
from ..host_function import NoCurrentFunction
from ..runtime_tensor_guards import tensor_pairs_with_proven_disjoint_storage
from .thread_budget import linear_thread_index
from .tile_packing import TILES_PER_BLOCK_CHOICES
from .tile_packing import packed_grid_block
from .transposed_stores import root_tile_begin

if TYPE_CHECKING:
    from ..device_ir import DeviceIR
    from ..generate_ast import GenerateAST
    from ..tile_strategy import DeviceGridState

AxisKey = tuple[str, int]
_COPY_DTYPES = frozenset(
    {
        torch.uint8,
        torch.int8,
        torch.float8_e4m3fn,
        torch.float8_e5m2,
        torch.float16,
        torch.bfloat16,
        torch.int16,
        torch.float32,
        torch.int32,
    }
)
# Exact PyTorch eager parity casts -> (helper_name, elems_per_u32_word).
# (float32, float8_e5m2) is excluded: eager maps overflow/+-inf to inf (0x7c).
_CAST_HELPERS: dict[tuple[torch.dtype, torch.dtype], tuple[str, int]] = {
    (torch.float32, torch.float8_e4m3fn): ("_cute_ctc_ldg_f32x4_to_e4m3x4", 4),
    (torch.float32, torch.bfloat16): ("_cute_ctc_ldg_f32x2_to_bf16x2", 2),
    (torch.float32, torch.float16): ("_cute_ctc_ldg_f32x2_to_fp16x2", 2),
}
_COPY_HELPERS = {
    1: "_cute_ctc_ldg_u32",
    2: "_cute_ctc_ldg_u32x2",
    4: "_cute_ctc_ldg_u32x4",
}
# dst_itemsize -> (tile_dim, nt_r, nt_k)
_TILE_TRANSPOSE_SPEC = {4: (32, 16, 8), 2: (64, 32, 8), 1: (64, 16, 4)}
_META_OPS = (
    _tracing_ops._get_symnode,
    _tracing_ops._host_tensor,
    tile_ops.tile_begin,
    tile_ops.tile_id,
    tile_ops.tile_index,
)


@dataclass(frozen=True)
class _AffineLayout:
    tensor: torch.Tensor
    const_off: int
    k_stride: int
    r_stride: int
    q_stride: int
    batch_strides: tuple[int, ...]
    max_elem: int


@dataclass(frozen=True)
class CoalescedTransposeMatch:
    kind: Literal["block_swizzle", "tile_transpose"]
    src: _AffineLayout
    dst: _AffineLayout
    r_bid: int
    r_extent: int
    k_bid: int
    k_extent: int
    batch_bids: tuple[tuple[int, int], ...]
    q_bid: int | None
    q_extent: int
    s_bid: int | None
    src_pack_bytes: int
    dst_pack_bytes: int


def _block_size_admits(env: CompileEnvironment, bid: int, size: int) -> bool:
    for sp in env.config_spec.block_sizes:
        if sp.block_id == bid:
            return sp.min_size <= size <= sp.max_size
    return _is_unit(env, bid) and size == 1


def _static_extent(env: CompileEnvironment, bid: int) -> int | None:
    info = env.block_sizes[bid]
    if not isinstance(info.size, (int, torch.SymInt)):
        return None
    v = env.specialize_expr(sympy.sympify(info.numel))
    return int(v) if isinstance(v, sympy.Integer) and int(v) > 0 else None


def _is_unit(env: CompileEnvironment, bid: int) -> bool:
    src = env.block_sizes[bid].block_size_source
    return bool(
        (isinstance(src, FixedBlockSizeSource) and src.value == 1)
        or any(
            s.block_id == bid and s.min_size == 1 and s.max_size == 1
            for s in env.config_spec.block_sizes
        )
    )


def _symnode_bid(env: CompileEnvironment, node: torch.fx.Node) -> int | None:
    if (
        node.op == "call_function"
        and node.target is _tracing_ops._get_symnode
        and len(node.args) == 1
        and isinstance(node.args[0], str)
    ):
        name = node.args[0]
        if name.startswith("block_size_") and name[11:].isdigit():
            bid = int(name[11:])
            if 0 <= bid < len(env.block_sizes):
                return bid
        val = node.meta.get("val")
        if isinstance(val, torch.SymInt):
            return env.get_block_id(val)
    return None


def _extract_subscript(
    env: CompileEnvironment,
    idx_arg: object,
    tensor: torch.Tensor,
    allowed: set[int],
    units: set[int],
) -> tuple[int, dict[AxisKey, int], dict[AxisKey, int], list[AxisKey]] | None:
    if not isinstance(idx_arg, (list, tuple)) or len(idx_arg) != tensor.ndim:
        return None
    es = tensor.dtype.itemsize
    const_b, strides_b, extents, tile_axes, s_ord = 0, {}, {}, [], 0
    for arg, s_raw, st_raw in zip(idx_arg, tensor.size(), tensor.stride(), strict=True):
        sv = env.specialize_expr(sympy.sympify(s_raw))
        stv = env.specialize_expr(sympy.sympify(st_raw))
        if not (isinstance(sv, sympy.Integer) and isinstance(stv, sympy.Integer)):
            return None
        dim_size, bst = int(sv), int(stv) * es
        if dim_size <= 0 or bst < 0:
            return None
        if isinstance(arg, int) and not isinstance(arg, bool):
            if not (0 <= arg < dim_size):
                return None
            const_b += arg * bst
        elif isinstance(arg, slice) and arg == slice(None):
            key: AxisKey = ("slice", s_ord)
            s_ord += 1
            strides_b[key], extents[key] = bst, dim_size
            tile_axes.append(key)
        elif isinstance(arg, torch.fx.Node):
            scalar = arg.op == "call_function" and arg.target in (
                tile_ops.tile_begin,
                tile_ops.tile_id,
            )
            sym = arg.args[0] if scalar and len(arg.args) == 1 else arg
            bid = _symnode_bid(env, sym) if isinstance(sym, torch.fx.Node) else None
            if bid is None or bid not in allowed or (scalar and bid not in units):
                return None
            ext = _static_extent(env, bid)
            key = ("block", bid)
            if ext != dim_size or key in strides_b:
                return None
            strides_b[key], extents[key] = bst, ext
            if not scalar:
                tile_axes.append(key)
        else:
            return None
    return const_b, strides_b, extents, tile_axes


def _parse_value_chain(
    load_n: torch.fx.Node,
    store_val: object,
    other: list[torch.fx.Node],
    dst_dtype: torch.dtype,
) -> tuple[int, ...] | Literal[False] | None:
    if not isinstance(store_val, torch.fx.Node):
        return False
    cur, seen, cast_seen, perm = store_val, set(), False, None
    while cur is not load_n:
        if cur in seen or cur not in other or cur.op != "call_function" or cur.kwargs:
            return False
        seen.add(cur)
        arg0 = cur.args[0] if cur.args else None
        if not isinstance(arg0, torch.fx.Node):
            return False
        if (
            cur.target is torch.ops.prims.convert_element_type.default
            and len(cur.args) == 2
            and cur.args[1] is dst_dtype
            and not cast_seen
        ):
            cast_seen = True
        elif (
            cur.target is torch.ops.aten.permute.default
            and len(cur.args) == 2
            and isinstance(cur.args[1], (list, tuple))
            and all(isinstance(x, int) for x in cur.args[1])
        ):
            p = [x for x in cur.args[1] if isinstance(x, int)]
            perm = p if perm is None else [p[i] for i in perm]
        elif (
            cur.target is torch.ops.aten.transpose.int
            and len(cur.args) == 3
            and isinstance(cur.args[1], int)
            and isinstance(cur.args[2], int)
            and isinstance(arg0.meta.get("val"), torch.Tensor)
        ):
            ndim = arg0.meta["val"].ndim
            p = list(range(ndim))
            d0, d1 = cur.args[1] % ndim, cur.args[2] % ndim
            p[d0], p[d1] = p[d1], p[d0]
            perm = p if perm is None else [p[i] for i in perm]
        else:
            return False
        cur = arg0
    if seen != set(other):
        return False
    return tuple(perm) if perm is not None else None


def _proven_disjoint(
    env: CompileEnvironment,
    device_ir: DeviceIR,
    src: torch.Tensor,
    dst: torch.Tensor,
    *,
    allow_unbound: bool,
) -> bool:
    if src is dst:
        return False
    host = device_ir.host_function
    if host is None:
        try:
            host = HostFunction.current()
        except NoCurrentFunction:
            return False
    with host:
        pairs = tensor_pairs_with_proven_disjoint_storage(
            env, {"src": src, "dst": dst}, allow_unbound=allow_unbound
        )
    return frozenset(("src", "dst")) in pairs


def _make_layout(
    t: torch.Tensor,
    const_b: int,
    bmap: dict[AxisKey, int],
    k_bid: int,
    r_bid: int,
    q_bid: int | None,
    batch: tuple[tuple[int, int], ...],
    exts: tuple[int, int, int, int],
) -> _AffineLayout:
    es = t.dtype.itemsize
    c, ks, rs = (
        const_b // es,
        bmap[("block", k_bid)] // es,
        bmap[("block", r_bid)] // es,
    )
    qs = bmap[("block", q_bid)] // es if q_bid is not None else 0
    bs = tuple(bmap[("block", b)] // es for b, _ in batch)
    ke, re, qe, se = exts
    b_max = sum((e - 1) * s for (_, e), s in zip(batch, bs, strict=True))
    max_e = c + (ke - 1) * ks + (re - 1) * rs + (qe - 1) * qs + (se - 1) + b_max
    return _AffineLayout(t, c, ks, rs, qs, bs, max_e)


def _partition_nodes(graph: torch.fx.Graph) -> tuple[list[torch.fx.Node], ...]:
    loops, loads, stores, other = [], [], [], []
    for n in graph.nodes:
        if n.op in ("placeholder", "output", "get_attr"):
            continue
        if n.op == "call_function" and n.target is _tracing_ops._for_loop:
            loops.append(n)
        elif n.op == "call_function" and n.target is memory_ops.load:
            loads.append(n)
        elif n.op == "call_function" and n.target is memory_ops.store:
            stores.append(n)
        elif n.op == "call_function" and n.target in _META_OPS:
            continue
        else:
            other.append(n)
    return loops, loads, stores, other


def match_coalesced_transpose_copy(
    env: CompileEnvironment,
    device_ir: DeviceIR,
    *,
    allow_unbound: bool = False,
) -> CoalescedTransposeMatch | None:
    """Match a pure static-shape strided copy / transpose / cast-transpose."""
    cap = env.config_spec.target_device_capability
    if (
        _compat.is_hip()
        or not env.settings.static_shapes
        or cap is None
        or cap < (9, 0)
        or env.config_spec.matmul_facts
        or len(env.config_spec.reduction_loops) > 1
        or len(device_ir.root_ids) != 1
        or len(device_ir.grid_block_ids) != 1
    ):
        return None
    grid_bids = list(device_ir.grid_block_ids[0])
    if len(grid_bids) < 2 or any(root_tile_begin(device_ir, b) != 0 for b in grid_bids):
        return None

    loops, loads, stores, other = _partition_nodes(
        device_ir.graphs[device_ir.root_ids[0]].graph
    )
    q_bid: int | None = None
    if loops:
        l0 = loops[0]
        if (
            len(loops) != 1
            or loads
            or stores
            or other
            or len(l0.args) < 4
            or l0.args[3]
        ):
            return None
        if l0.args[1] not in (0, [0], (0,)):
            return None
        gid = l0.args[0]
        if not isinstance(gid, int) or gid >= len(device_ir.graphs):
            return None
        inner = device_ir.graphs[gid]
        from ..device_ir import ForLoopGraphInfo

        if not isinstance(inner, ForLoopGraphInfo) or len(inner.block_ids) != 1:
            return None
        q_bid = inner.block_ids[0]
        if not _is_unit(env, q_bid):
            return None
        inner_loops, loads, stores, other = _partition_nodes(inner.graph)
        if inner_loops:
            return None

    if len(loads) != 1 or len(stores) != 1:
        return None
    load_n, store_n = loads[0], stores[0]
    if (
        (len(load_n.args) >= 3 and load_n.args[2] is not None)
        or (len(store_n.args) >= 4 and store_n.args[3] is not None)
        or load_n.kwargs
        or store_n.kwargs
    ):
        return None
    src_n, dst_n = load_n.args[0], store_n.args[0]
    if not (isinstance(src_n, torch.fx.Node) and isinstance(dst_n, torch.fx.Node)):
        return None
    src_t, dst_t = src_n.meta.get("val"), dst_n.meta.get("val")
    if not (isinstance(src_t, torch.Tensor) and isinstance(dst_t, torch.Tensor)):
        return None
    perm = _parse_value_chain(load_n, store_n.args[2], other, dst_t.dtype)
    if perm is False:
        return None
    if src_t.dtype == dst_t.dtype:
        if src_t.dtype not in _COPY_DTYPES:
            return None
    elif (src_t.dtype, dst_t.dtype) not in _CAST_HELPERS:
        return None
    if not _proven_disjoint(env, device_ir, src_t, dst_t, allow_unbound=allow_unbound):
        return None

    allowed = set(grid_bids) | ({q_bid} if q_bid is not None else set())
    units = {b for b in allowed if _is_unit(env, b)}
    s_aff = _extract_subscript(env, load_n.args[1], src_t, allowed, units)
    d_aff = _extract_subscript(env, store_n.args[1], dst_t, allowed, units)
    if s_aff is None or d_aff is None:
        return None
    sc_b, sb, sext, s_axes = s_aff
    dc_b, db, dext, d_axes = d_aff
    exp_d = [s_axes[i] for i in perm] if perm is not None else s_axes
    if (
        exp_d != d_axes
        or set(sb) != set(db)
        or not all(("block", b) in sb for b in allowed)
        or any(sext[k] != dext[k] for k in sext)
    ):
        return None

    src_es, dst_es = src_t.dtype.itemsize, dst_t.dtype.itemsize
    slices = [k for k in sb if k[0] == "slice"]
    if len(slices) > 1:
        return None

    if slices:
        s_key = slices[0]
        s_ext = sext[s_key]
        src_pb, dst_pb = s_ext * src_es, s_ext * dst_es
        if (
            sb[s_key] != src_es
            or db[s_key] != dst_es
            or dst_pb not in (4, 8, 16)
            or src_pb < 4
        ):
            return None
        if src_t.dtype != dst_t.dtype:
            if s_ext % _CAST_HELPERS[(src_t.dtype, dst_t.dtype)][1] != 0:
                return None
        q_ext = sext[("block", q_bid)] if q_bid is not None else 1
        if q_bid is not None and (
            q_ext not in (2, 4, 8)
            or db[("block", q_bid)] != dst_pb
            or sb[("block", q_bid)] % src_pb != 0
        ):
            return None
        store_pb = q_ext * dst_pb
        if store_pb < 16 or store_pb % 16 != 0:
            return None
        r_cands = [
            b
            for b in grid_bids
            if b not in units
            and sext[("block", b)] in (8, 16, 32)
            and db[("block", b)] == store_pb
            and sb[("block", b)] % src_pb == 0
            and sb[("block", b)] != src_pb
        ]
        if len(r_cands) != 1:
            return None
        r_bid, r_ext = r_cands[0], sext[("block", r_cands[0])]
        if not _block_size_admits(env, r_bid, r_ext):
            return None
        rest = [b for b in grid_bids if b != r_bid]
        if not all(b in units for b in rest):
            return None
        k_cands = [
            b
            for b in rest
            if sb[("block", b)] == src_pb
            and sext[("block", b)] >= 2
            and db[("block", b)] % 16 == 0
        ]
        if len(k_cands) != 1:
            return None
        k_bid, k_ext = k_cands[0], sext[("block", k_cands[0])]
        batch = tuple((b, sext[("block", b)]) for b in rest if b != k_bid)
        if sc_b % src_pb != 0 or dc_b % 16 != 0:
            return None
        if any(
            sb[("block", b)] % src_pb != 0 or db[("block", b)] % 16 != 0
            for b, _ in batch
        ):
            return None
        layers = store_pb // 4
        pcounts = env.config_spec.cute_tile_pack_counts
        ok_pack = any(
            p > 1
            and 32 <= p * r_ext <= 256
            and layers * r_ext * p <= 4096
            and k_ext % p == 0
            and any(c % p == 0 for c in pcounts.values())
            for p in TILES_PER_BLOCK_CHOICES
        )
        if not ok_pack:
            return None
        s_bid = next(
            (
                sp.block_id
                for sp in env.config_spec.num_threads
                if _static_extent(env, sp.block_id) == s_ext
                and env.block_sizes[sp.block_id].reduction
            ),
            None,
        )
        exts = (k_ext, r_ext, q_ext, s_ext)
        return CoalescedTransposeMatch(
            "block_swizzle",
            _make_layout(src_t, sc_b, sb, k_bid, r_bid, q_bid, batch, exts),
            _make_layout(dst_t, dc_b, db, k_bid, r_bid, q_bid, batch, exts),
            r_bid,
            r_ext,
            k_bid,
            k_ext,
            batch,
            q_bid,
            q_ext,
            s_bid,
            src_pb,
            dst_pb,
        )

    if q_bid is not None or dst_es not in _TILE_TRANSPOSE_SPEC:
        return None
    tile_dim = _TILE_TRANSPOSE_SPEC[dst_es][0]
    k_cands = [
        b
        for b in grid_bids
        if b not in units
        and sb[("block", b)] == src_es
        and db[("block", b)] >= 16
        and db[("block", b)] % 16 == 0
    ]
    r_cands = [
        b
        for b in grid_bids
        if b not in units
        and db[("block", b)] == dst_es
        and sb[("block", b)] >= 16
        and sb[("block", b)] % 16 == 0
    ]
    if len(k_cands) != 1 or len(r_cands) != 1 or k_cands[0] == r_cands[0]:
        return None
    k_bid, r_bid = k_cands[0], r_cands[0]
    k_ext, r_ext = sext[("block", k_bid)], sext[("block", r_bid)]
    if (
        k_ext % tile_dim != 0
        or r_ext % tile_dim != 0
        or sc_b % 16 != 0
        or dc_b % 16 != 0
        or not _block_size_admits(env, r_bid, tile_dim)
        or not _block_size_admits(env, k_bid, tile_dim)
    ):
        return None
    batch = tuple((b, sext[("block", b)]) for b in grid_bids if b not in (k_bid, r_bid))
    if any(
        sb[("block", b)] % 16 != 0
        or db[("block", b)] % 16 != 0
        or not _block_size_admits(env, b, 1)
        for b, _ in batch
    ):
        return None
    src_pb = 16 if src_t.dtype == dst_t.dtype else (16 if dst_es == 1 else 8)
    exts = (k_ext, r_ext, 1, 1)
    return CoalescedTransposeMatch(
        "tile_transpose",
        _make_layout(src_t, sc_b, sb, k_bid, r_bid, None, batch, exts),
        _make_layout(dst_t, dc_b, db, k_bid, r_bid, None, batch, exts),
        r_bid,
        r_ext,
        k_bid,
        k_ext,
        batch,
        None,
        1,
        None,
        src_pb,
        16,
    )


def _addr(
    arg: str,
    ty: str,
    const_off: int,
    bvars: list[str],
    bstrides: tuple[int, ...],
    extra: list[str],
) -> str:
    terms = (
        ([f"{ty}({const_off})"] if const_off else [])
        + [
            f"{ty}({v}) * {ty}({st})"
            for v, st in zip(bvars, bstrides, strict=True)
            if st
        ]
        + extra
    )
    return f"{arg}.iterator + " + " + ".join(terms)


def _emit_loads(
    src_dt: torch.dtype,
    dst_dt: torch.dtype,
    words: int,
    ptr: str,
    ty: str,
    vs: list[str],
) -> list[str]:
    if src_dt == dst_dt:
        lhs = vs[0] if words == 1 else ", ".join(vs)
        return [f"{lhs} = {_COPY_HELPERS[words]}({ptr})"]
    helper, elems = _CAST_HELPERS[(src_dt, dst_dt)]
    return [
        f"{v} = {helper}({f'{ptr} + {ty}({w * elems})' if w else ptr})"
        for w, v in enumerate(vs)
    ]


def lower_coalesced_transpose_copy(
    codegen: GenerateAST, grid: DeviceGridState, body: list[ast.AST]
) -> bool:
    """Replace an eligible strided-copy / transpose root with the coalesced
    SMEM-transposed ``LDG`` -> ``STG.128`` body when the config matches."""
    env = CompileEnvironment.current()
    match = match_coalesced_transpose_copy(env, codegen.host_function.device_ir)
    if match is None or grid.outer_suffix:
        return False
    fn = codegen.device_function
    src_arg = fn.tensor_arg(match.src.tensor).name
    dst_arg = fn.tensor_arg(match.dst.tensor).name
    i64 = env.settings.index_dtype is torch.int64
    si = "cutlass.Int64" if i64 or match.src.max_elem >= (1 << 31) else "cutlass.Int32"
    di = "cutlass.Int64" if i64 or match.dst.max_elem >= (1 << 31) else "cutlass.Int32"
    dims = tuple(grid.thread_axis_sizes.get(i, 1) for i in range(3))
    tid_expr = linear_thread_index(
        grid.thread_axis_sizes, lambda s: f"cutlass.Int32({s})"
    )
    smem_v, tid_v = fn.new_var("ctc_smem"), fn.new_var("ctc_tid")
    src_v, dst_v = fn.new_var("ctc_src"), fn.new_var("ctc_dst")
    src_dt, dst_dt = match.src.tensor.dtype, match.dst.tensor.dtype

    if match.kind == "block_swizzle":
        packed = packed_grid_block(env.config_spec, fn.config.config)
        if packed is None:
            return False
        kp = packed[1]
        words = match.dst_pack_bytes // 4
        layers = match.q_extent * words
        if (
            kp < 2
            or match.k_extent % kp != 0
            or prod(dims) != kp * match.r_extent
            or env.block_sizes[match.r_bid].from_config(fn.config) != match.r_extent
            # The body is right for tiles of one element along these axes.  A config
            # from elsewhere can name more for a range of (1, 1): the launch has fewer
            # blocks then, and the q loop fewer steps.
            or any(
                env.block_sizes[b].from_config(fn.config) != 1
                for b in (match.k_bid, match.q_bid, *(b for b, _ in match.batch_bids))
                if b is not None
            )
            or layers % 4 != 0
            or layers * match.r_extent * kp > 4096
        ):
            return False
        kb, rb = kp.bit_length() - 1, match.r_extent.bit_length() - 1
        rsh, osh, kblks = 5 - kb, 5 - rb, match.k_extent // kp

        def swz(kv: str, rv: str) -> str:
            if rsh >= rb:
                return kv
            s = f"({rv} >> cutlass.Int32({rsh}))"
            return f"{kv} ^ ({s} << cutlass.Int32({osh}))" if osh else f"{kv} ^ {s}"

        bid_v, kblk_v, rem_v = (
            fn.new_var("ctc_bid"),
            fn.new_var("ctc_kblk"),
            fn.new_var("ctc_rem"),
        )
        tk, tr, sk = fn.new_var("ctc_tk"), fn.new_var("ctc_tr"), fn.new_var("ctc_sk")
        kidx, or_, ok_, sok = (
            fn.new_var("ctc_kidx"),
            fn.new_var("ctc_or"),
            fn.new_var("ctc_ok"),
            fn.new_var("ctc_sok"),
        )
        n_smem = layers * match.r_extent * kp
        lines = [
            f"{smem_v} = cute.make_tensor(cute.arch.alloc_smem(cutlass.Uint32, {n_smem}), cute.make_layout(({layers}, {match.r_extent}, {kp}), stride=({match.r_extent * kp}, {kp}, 1)))",
            f"{bid_v} = cutlass.Int32(cute.arch.block_idx()[0])",
            f"{tid_v} = {tid_expr}",
            f"{kblk_v} = {bid_v} % cutlass.Int32({kblks})",
        ]
        bvars: list[str] = []
        if match.batch_bids:
            lines.append(f"{rem_v} = {bid_v} // cutlass.Int32({kblks})")
            for i, (_, be) in enumerate(match.batch_bids):
                bv = fn.new_var(f"ctc_g{i}")
                bvars.append(bv)
                if i + 1 < len(match.batch_bids):
                    lines.extend(
                        (
                            f"{bv} = {rem_v} % cutlass.Int32({be})",
                            f"{rem_v} = {rem_v} // cutlass.Int32({be})",
                        )
                    )
                else:
                    lines.append(f"{bv} = {rem_v}")
        lines.extend(
            [
                f"{tk} = {tid_v} & cutlass.Int32({kp - 1})",
                f"{tr} = {tid_v} >> cutlass.Int32({kb})",
                f"{sk} = {swz(tk, tr)}",
                f"{kidx} = {kblk_v} * cutlass.Int32({kp}) + {tk}",
                f"{src_v} = {_addr(src_arg, si, match.src.const_off, bvars, match.src.batch_strides, [f'{si}({tr}) * {si}({match.src.r_stride})', f'{si}({kidx}) * {si}({match.src.k_stride})'])}",
            ]
        )
        staged: list[tuple[int, str]] = []
        for q in range(match.q_extent):
            off = q * match.src.q_stride
            wvs = [fn.new_var(f"ctc_v{q}_{w}") for w in range(words)]
            ptr = f"{src_v} + {si}({off})" if off else src_v
            lines.extend(_emit_loads(src_dt, dst_dt, words, ptr, si, wvs))
            staged.extend((q * words + w, vv) for w, vv in enumerate(wvs))
        lines.extend(f"{smem_v}[{li}, {tr}, {sk}] = {vv}" for li, vv in staged)
        dk = f"({di}({kblk_v}) * {di}({kp}) + {di}({ok_})) * {di}({match.dst.k_stride})"
        lines.extend(
            [
                "cute.arch.sync_threads()",
                f"{or_} = {tid_v} & cutlass.Int32({match.r_extent - 1})",
                f"{ok_} = {tid_v} >> cutlass.Int32({rb})",
                f"{sok} = {swz(ok_, or_)}",
                f"{dst_v} = {_addr(dst_arg, di, match.dst.const_off, bvars, match.dst.batch_strides, [dk, f'{di}({or_}) * {di}({match.dst.r_stride})'])}",
            ]
        )
        step_e = 16 // dst_dt.itemsize
        for s in range(layers // 4):
            l0, doff = s * 4, s * step_e
            dptr = f"{dst_v} + {di}({doff})" if doff else dst_v
            ws = ", ".join(f"{smem_v}[{l0 + j}, {or_}, {sok}]" for j in range(4))
            lines.append(f"_cute_ctc_stg_u32x4({dptr}, {ws})")
        src_align = min(match.src_pack_bytes, 16)
    else:
        dst_es = dst_dt.itemsize
        tdim, nt_r, nt_k = _TILE_TRANSPOSE_SPEC[dst_es]
        vws = fn.config.config.get("cute_vector_widths")
        fl = fn.config.config.get("flatten_loops")
        has_flatten = any(fl) if isinstance(fl, (list, tuple)) else bool(fl)
        if (
            packed_grid_block(env.config_spec, fn.config.config) is not None
            or fn.config.config.get("pid_type", "flat") not in ("flat", "xyz")
            or has_flatten
            or prod(dims) != nt_r * nt_k
            or env.block_sizes[match.r_bid].from_config(fn.config) != tdim
            or env.block_sizes[match.k_bid].from_config(fn.config) != tdim
            or any(
                env.block_sizes[b].from_config(fn.config) != 1
                for b, _ in match.batch_bids
            )
            or (isinstance(vws, (list, tuple)) and any(v != 1 for v in vws))
        ):
            return False
        rb_v = grid.strategy.grid_origin_var(match.r_bid)
        kb_v = grid.strategy.grid_origin_var(match.k_bid)
        bvars = [grid.strategy.grid_origin_var(b) for b, _ in match.batch_bids]
        lanes = 4 // dst_es
        tn_w = tdim // lanes
        cg, rg, rv, cw = (
            fn.new_var("ctc_cg"),
            fn.new_var("ctc_rg"),
            fn.new_var("ctc_rv"),
            fn.new_var("ctc_cw"),
        )
        # Bank-conflict-free (32/32 distinct banks in both phases) XOR-swizzled
        # power-of-two SMEM indexing over (tdim, tn_w) Uint32 words:
        # - 4B (32x32): [r, c ^ r]
        # - 2B (64x32): [r, c ^ (r & 3) ^ ((r >> 3) << 2)]
        # - 1B (64x16): [r ^ ((r >> 4) & 1), c ^ ((r >> 1) & 3) ^ ((r >> 4) << 2)]

        def _smem_idx(r_e: str, c_e: str) -> str:
            if dst_es == 4:
                return f"{smem_v}[{r_e}, ({c_e}) ^ ({r_e})]"
            if dst_es == 2:
                sc = (
                    f"(({c_e}) ^ (({r_e}) & cutlass.Int32(3)) "
                    f"^ ((({r_e}) >> cutlass.Int32(3)) << cutlass.Int32(2)))"
                )
                return f"{smem_v}[{r_e}, {sc}]"
            sr = f"(({r_e}) ^ ((({r_e}) >> cutlass.Int32(4)) & cutlass.Int32(1)))"
            sc = (
                f"(({c_e}) ^ ((({r_e}) >> cutlass.Int32(1)) & cutlass.Int32(3)) "
                f"^ ((({r_e}) >> cutlass.Int32(4)) << cutlass.Int32(2)))"
            )
            return f"{smem_v}[{sr}, {sc}]"

        s_ex = [
            f"{si}({rb_v}) * {si}({match.src.r_stride})",
            f"{si}({kb_v}) + {si}({cg}) * {si}({4 * lanes})",
        ]
        lines = [
            f"{smem_v} = cute.make_tensor(cute.arch.alloc_smem(cutlass.Uint32, {tdim * tn_w}), cute.make_layout(({tdim}, {tn_w}), stride=({tn_w}, 1)))",
            f"{tid_v} = {tid_expr}",
            f"{cg} = {tid_v} & cutlass.Int32({nt_k - 1})",
            f"{rg} = {tid_v} >> cutlass.Int32({nt_k.bit_length() - 1})",
            f"{src_v} = {_addr(src_arg, si, match.src.const_off, bvars, match.src.batch_strides, s_ex)}",
        ]
        loaded: list[tuple[int, list[str]]] = []
        for step in range(tdim // nt_r):
            wvs = [fn.new_var(f"ctc_w{step}_{i}") for i in range(4)]
            roff = f"({si}({rg}) + {si}({step * nt_r})) * {si}({match.src.r_stride})"
            lines.extend(_emit_loads(src_dt, dst_dt, 4, f"{src_v} + {roff}", si, wvs))
            loaded.append((step, wvs))
        for step, wvs in loaded:
            re = f"{rg} + cutlass.Int32({step * nt_r})" if step else rg
            lines.extend(
                f"{_smem_idx(re, f'{cg} * cutlass.Int32(4) + cutlass.Int32({i})')} = {vv}"
                for i, vv in enumerate(wvs)
            )
        ve = 16 // dst_es
        rgrp = tdim // ve
        d_ex = [f"{di}({rb_v})", f"{di}({kb_v}) * {di}({match.dst.k_stride})"]
        lines.extend(
            [
                "cute.arch.sync_threads()",
                f"{dst_v} = {_addr(dst_arg, di, match.dst.const_off, bvars, match.dst.batch_strides, d_ex)}",
                f"{rv} = ({tid_v} & cutlass.Int32({rgrp - 1})) * cutlass.Int32({ve})",
                f"{cw} = {tid_v} >> cutlass.Int32({rgrp.bit_length() - 1})",
            ]
        )
        if dst_es == 4:
            for cs in range(2):
                ce = f"({cw} + cutlass.Int32({cs * 16}))" if cs else cw
                dptr = f"{dst_v} + {di}({ce}) * {di}({match.dst.k_stride}) + {di}({rv})"
                ws = ", ".join(
                    _smem_idx(f"{rv} + cutlass.Int32({j})" if j else rv, ce)
                    for j in range(4)
                )
                lines.append(f"_cute_ctc_stg_u32x4({dptr}, {ws})")
        else:
            bits, mask = dst_es * 8, (1 << (dst_es * 8)) - 1
            uv = [fn.new_var(f"ctc_u{i}") for i in range(ve)]
            lines.extend(
                f"{u} = {_smem_idx(f'{rv} + cutlass.Int32({i})' if i else rv, cw)}"
                for i, u in enumerate(uv)
            )
            for b in range(lanes):
                sh = b * bits
                ws_l = []
                for w in range(4):
                    ps = [
                        f"((({u} >> cutlass.Uint32({sh})) & cutlass.Uint32({mask})) << cutlass.Uint32({j * bits}))"
                        if sh
                        else f"(({u} & cutlass.Uint32({mask})) << cutlass.Uint32({j * bits}))"
                        for j, u in enumerate(uv[w * lanes : (w + 1) * lanes])
                    ]
                    ws_l.append("(" + " | ".join(ps) + ")")
                ce = f"({di}({cw}) * {di}({lanes}) + {di}({b}))"
                lines.append(
                    f"_cute_ctc_stg_u32x4({dst_v} + {ce} * {di}({match.dst.k_stride}) + {di}({rv}), {', '.join(ws_l)})"
                )
        src_align = match.src_pack_bytes

    guard = ast.parse(
        f"cutlass.const_expr({src_arg}.iterator.alignment >= {src_align} "
        f"and {dst_arg}.iterator.alignment >= 16)",
        mode="eval",
    ).body
    fn.placeholder_args.update((src_arg, dst_arg))
    body[:] = [
        ast.If(
            test=guard,
            body=ast.parse("\n".join(lines)).body,
            orelse=cast("list[ast.stmt]", grid.wrap_body(body)),
        )
    ]
    return True
