"""The structural proof the KV-cache prefill attention plans share (``nvfp4_attention_sm120``,
``bf16_kv_attention``).

Both sources are GQA-packed flash attentions of one form: one program owns one kv head and a tile of query positions
for all ``G = H_q / H_kv`` q heads, reads its positions at run time from an int32 device tensor, and sweeps the keys it
may see in one KV loop with an online exp2 softmax::

    for tile_h, tile_m in hl.tile([hkv, lq], block_size=[1, None]):
        kvh = tile_h.begin
        q = q4[kvh, :, tile_m, :] (cast).reshape(G * bm, D);  qpos = q_offset + tile_m.index
        kv_len (clamped to the cache length LK on a global layer)
        end = min(q_offset + tile_m.begin + bm, kv_len)
        start = clamp(max(q_offset + tile_m.begin - W + 1, kv_len - LK), min=0) on a sliding layer, else 0
        m, l, acc = -inf, 0, 0
        for tile_n in hl.tile(start, end):
            S = the format's scaled scores of the format's K tile
            visible = (key <= qpos) & (key < end) [& live rows] [& key > qpos - W]
            m, l, acc: the online exp2 softmax over the visible keys and the PV product with the format's V tile
        o4[kvh, :, tile_m, :] = bf16(acc * (l > 0 ? 1/l : 0))

A source may also serve every segment of its position table in one launch (``SEGMENTS``): its root grid then has a
segment axis between the two, ``hl.tile([hkv, segments, lq], block_size=[1, 1, None])``, ``seg = tile_s.begin`` names
the segment whose row of the table the program reads, its query rows are ``qrow = q_start + tile_m.index`` (the
segment's first row ``q_start``, a format's load of that row), and the query load and the output store take those rows
masked to the segment's (``live[None, :, None]``)::

    q = q4[kvh, :, qrow, :] masked by live (cast).reshape(G * bm, D)
    ...
    o4[kvh, :, qrow, :] = bf16(...) masked by live

``KvAttentionProof`` proves that form op for op as the sources spell it, allowing only what changes no value
(aliases and masking, ``fx_matcher.through``, and the operand order of products, sums, maxima and conjunctions), and
leaves to a subclass what its format computes differently: the K and V tiles and the scores built from them
(``scores``, ``value_tile``), the positions (``query_offset``, ``kv_end``), the extra values its KV loop carries
(``LOOP_ARGS``, ``loop_args``) and, optionally, its output (``output``).  It names the host tensors by the roles they
play, the root's kv-head and query tiles by their block ids and the KV loop's tile by its block size (block sizes
themselves are free); the cache length and the window are integer constants the matcher reads (``LK``, ``W``).  A
source that addresses its keys through run-time vectors (``VARLEN_RANGE``, the BF16-KV source's varlen spelling) may
have a window and a ring each on its own, ``start`` the oldest key either keeps, and no clamp of a global layer's
``kv_len``.
"""

from __future__ import annotations

import functools
import logging
import math
import operator
from typing import TYPE_CHECKING
from typing import cast

import sympy
import torch

from ...language import _tracing_ops
from ...language import creation_ops
from ...language import matmul_ops
from ...language import memory_ops
from ...language import tile_ops
from ...language import view_ops
from ..compile_environment import CompileEnvironment
from ..compile_environment import FixedBlockSizeSource
from ..device_ir import ForLoopGraphInfo
from ..device_ir import RootGraphInfo
from ..fx_side_effects import is_impure_node
from ..host_function import HostFunction
from ..runtime_tensor_guards import register_tensor_alias_specializations
from ..runtime_tensor_guards import tensor_pairs_with_proven_disjoint_storage
from ..variable_origin import BlockSizeOrigin
from .analysis.match_common import MatchFailure
from .analysis.match_common import is_call
from .analysis.match_common import root_grid_origin_is_canonical
from .fx_matcher import node_calling
from .fx_matcher import operand
from .fx_matcher import require_same
from .fx_matcher import same_constant
from .fx_matcher import through
from .promote_output_axis import _fresh_tensors

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Mapping
    from collections.abc import Sequence

    from ..device_ir import DeviceIR

log = logging.getLogger(__name__)
_aten = torch.ops.aten
CONVERT = torch.ops.prims.convert_element_type.default
ALL = slice(None, None, None)
# The side-effecting ops a proved kernel may run: its output stores, in the root only.
STORE = memory_ops.store


def require_index(got: object, index: Sequence[object], what: str) -> None:
    """``got`` (a load, store or subscript index, or a shape) is ``index``: each node item the same node (past no-op
    nodes), each slice equal, each other item the same constant."""
    if not isinstance(got, list) or len(got) != len(index):
        raise MatchFailure(what)
    for item, expected in zip(got, index, strict=True):
        if isinstance(expected, torch.fx.Node):
            require_same(item, expected, what)
        elif isinstance(expected, slice):
            if item != expected:
                raise MatchFailure(what)
        elif not same_constant(item, expected):
            raise MatchFailure(what)


def commuted(
    value: object, target: object, what: str
) -> tuple[tuple[object, object], ...]:
    """Both operand orders of a commutative binary ``value = target(a, b)``."""
    a, b = node_calling(value, target, 2, what).args
    return (a, b), (b, a)


def subscript(value: object, index: Sequence[object], what: str) -> object:
    """``x`` of ``value = x[index]`` (an ``hl`` subscript of ``slice(None)`` and ``None`` items)."""
    node = node_calling(value, view_ops.subscript, 2, what)
    require_index(node.args[1], index, what)
    return through(node.args[0])


def scalar_tensor(
    value: object, constant: float, dtype: torch.dtype, what: str
) -> None:
    """``value = torch.scalar_tensor(constant, dtype=dtype)``: a literal operand of ``torch.where``."""
    node = through(value)
    if not (
        is_call(node, _aten.scalar_tensor.default)
        and len(cast("torch.fx.Node", node).args) == 1
        and same_constant(cast("torch.fx.Node", node).args[0], constant)
        and cast("torch.fx.Node", node).kwargs.get("dtype") == dtype
    ):
        raise MatchFailure(what)


def full(value: object, shape: Sequence[object], fill: float, what: str) -> None:
    """``value = hl.full(shape, fill, dtype=torch.float32)`` (``hl.zeros`` with a 0.0 fill)."""
    node = node_calling(value, creation_ops.full, 4, what)
    require_index(node.args[0], shape, what)
    if not (
        same_constant(node.args[1], fill)
        and node.args[2] == torch.float32
        and node.args[3] is None
    ):
        raise MatchFailure(what)


def expanded(value: object, shape: Sequence[object], what: str) -> object:
    """``x`` of ``value = x.expand(*shape)`` reshaped: the ``clone`` and ``view`` a traced ``reshape`` of an expanded
    tensor gives (the caller checks the ``view``)."""
    clone = through(value)
    if not (
        is_call(clone, _aten.clone.default)
        and len(cast("torch.fx.Node", clone).args) == 1
        and set(cast("torch.fx.Node", clone).kwargs) <= {"memory_format"}
    ):
        raise MatchFailure(what)
    expand = node_calling(
        cast("torch.fx.Node", clone).args[0], _aten.expand.default, 2, what
    )
    require_index(expand.args[1], shape, what)
    return through(expand.args[0])


class KvAttentionProof:
    """The structural proof of a KV-cache prefill attention source (``prove``) and the facts it collects: the host
    tensor of each role, the score scale and the source's integer constants (``LK``, the cache or ring length, ``W``,
    the window, and those a subclass reads)."""

    # The KV loop's arguments in order: the root's ``_for_loop`` arguments, and the loop's placeholders.  Every form
    # carries start, end, q, qpos, m, l and acc (a subclass may carry more, which ``loop_args`` proves).
    LOOP_ARGS: tuple[str, ...] = ("start", "end", "q", "qpos", "m", "l", "acc")
    # The dtype the source casts its queries to before the QK product (None: the queries as loaded).
    QUERY_DTYPE: torch.dtype | None = None
    # The dtype of the probabilities in the PV product.
    PROBABILITY_DTYPE: torch.dtype = torch.float16
    # The visibility mask's conjunct ``live[:, None]``: the query rows the source serves, a carried value ``live``.
    MASKS_ROWS = False
    # The number of output stores the root may hold (``output`` proves them).
    STORES: tuple[int, ...] = (1,)
    # The score scale may also be a float constant of the source (a closure value), not only a scalar of the call.
    CONSTANT_SCALE = False
    # The root grid may also have a segment axis (the module docstring's segmented form); ``segment_start`` proves the
    # first row of the program's segment.
    SEGMENTS = False
    # The key range of a source that addresses its keys through run-time vectors (``bf16_kv_attention``'s varlen
    # spelling): a window and a ring independently (``start`` the oldest key the window or the ring keeps, either
    # alone, or both: ``clamp(max(window start, kv_len - LK), min=0)``), and a global layer's ``kv_len`` not clamped
    # (no ring and no window: ``start = 0``).  Otherwise a sliding layer has both and a global layer neither, its
    # ``kv_len`` clamped to the cache length ``LK``.
    VARLEN_RANGE = False
    GROUPS = 16
    HEAD_DIM = 128

    def __init__(self, device_ir: DeviceIR) -> None:
        self.env = CompileEnvironment.current()
        self.origins = HostFunction.current().expr_to_origin
        self.grid = [
            self.env.canonical_block_id(b) for b in device_ir.grid_block_ids[0]
        ]
        self.tensors: dict[str, torch.fx.Node] = {}
        self.constants: dict[str, int] = {}
        self.scale: torch.fx.Node | float | None = None
        # set by ``kv_loop``
        self.placeholders: list[torch.fx.Node] = []
        self.kv_head = cast("torch.fx.Node", None)
        self.block = cast("torch.fx.Node", None)
        # set by ``prove``: the keys live in a ring of ``LK`` slots (key ``p`` at slot ``p % LK``), and the queries
        # see a window of ``W`` keys (a sliding layer has both; ``VARLEN_RANGE`` takes either alone too)
        self.ring = False
        self.windowed = False
        # the segmented form (``SEGMENTS``), set by ``prove`` and ``output``: the root's segment axis, its
        # ``tile_s.begin``, the query rows ``q_start + tile_m.index`` and the mask of the segment's rows
        self.segment_block: int | None = None
        self.segment: torch.fx.Node | None = None
        self.qrow: torch.fx.Node | None = None
        self.live: torch.fx.Node | None = None

    # ---- leaves
    def tensor(self, value: object, role: str, what: str) -> None:
        """``value`` is the host tensor of ``role``: one tensor per role, and no tensor in two roles."""
        node = node_calling(value, _tracing_ops._host_tensor, 1, what)
        name = node.args[0]
        if (seen := self.tensors.get(role)) is not None:
            if seen.args[0] != name:
                raise MatchFailure(what)
            return
        if any(other.args[0] == name for other in self.tensors.values()):
            raise MatchFailure(what)
        self.tensors[role] = node

    def constant(self, value: object, name: str, what: str) -> None:
        """``value`` is the source's integer constant ``name``, the same one wherever it appears."""
        if type(value) is not int or self.constants.setdefault(name, value) != value:
            raise MatchFailure(what)

    def block_size(self, value: object, block: int | None, what: str) -> torch.fx.Node:
        """``value`` is the ``_get_symnode`` of the block size of ``block`` (a canonical block id; None: any block)."""
        node = node_calling(value, _tracing_ops._get_symnode, 1, what)
        val = node.meta.get("val")
        origin = (
            self.origins.get(_tracing_ops._val_to_sympy(val))
            if isinstance(val, torch.SymInt)
            else None
        )
        if origin is None or not isinstance(origin.origin, BlockSizeOrigin):
            raise MatchFailure(what)
        if (
            block is not None
            and self.env.canonical_block_id(origin.origin.block_id) != block
        ):
            raise MatchFailure(what)
        return node

    def load(
        self, value: object, role: str, index: Sequence[object], what: str
    ) -> None:
        """``value = <role's tensor>[index]``: a load without a mask or an eviction policy."""
        tensor, got, mask, policy = node_calling(value, memory_ops.load, 4, what).args
        self.tensor(tensor, role, what)
        require_index(got, index, what)
        if mask is not None or policy is not None:
            raise MatchFailure(what)

    def stored(
        self, store: torch.fx.Node, role: str, index: Sequence[object], what: str
    ) -> object:
        """``value`` of ``store = <role's tensor>[index] = value``, a store without a mask."""
        tensor, got, value, mask = node_calling(store, STORE, 4, what).args
        self.tensor(tensor, role, what)
        require_index(got, index, what)
        if mask is not None:
            raise MatchFailure(what)
        return through(value)

    def score_scale(self, value: object, what: str) -> None:
        """``value`` is the score scale: a float scalar of the call (the launch passes it as an argument) or, with
        ``CONSTANT_SCALE``, a finite float constant of the source (the launch passes its value)."""
        if self.CONSTANT_SCALE and type(value) is float:
            if not math.isfinite(value) or (
                self.scale is not None and self.scale != value
            ):
                raise MatchFailure(what)
            self.scale = value
            return
        node = node_calling(value, _tracing_ops._get_symnode, 1, what)
        val = node.meta.get("val")
        if not (
            isinstance(val, torch.SymFloat) and isinstance(val._sympy_(), sympy.Symbol)
        ):
            raise MatchFailure(what)
        if self.scale is not None and self.scale is not node:
            raise MatchFailure(what)
        self.scale = node

    def carried(self, value: object, name: str, what: str) -> None:
        """``value`` is the KV loop's copy of its argument ``name`` (``LOOP_ARGS``)."""
        node = node_calling(value, _tracing_ops._new_var, 1, what)
        if node.args[0] is not self.placeholders[self.LOOP_ARGS.index(name)]:
            raise MatchFailure(what)

    def key_slot(self, slot: object) -> None:
        """``slot`` is the key ``tile_n.index`` of the KV loop's tile, modulo ``LK`` on a ring (sliding layers)."""
        key = slot
        if self.ring:
            key, ring = node_calling(
                slot, _aten.remainder.Scalar, 2, "the ring slot"
            ).args
            self.constant(ring, "LK", "the ring slot")
        require_same(
            node_calling(key, tile_ops.tile_index, 1, "the key").args[0],
            self.block,
            "the key",
        )

    def kv_head_of(self, value: object, what: str) -> torch.fx.Node:
        """``value`` is the KV loop's kv head: the root's ``tile_h.begin``, a capture of its value."""
        head = node_calling(value, _tracing_ops._get_symnode, 1, what)
        val, expected = head.meta.get("val"), self.kv_head.meta.get("val")
        if not (
            isinstance(val, torch.SymInt)
            and isinstance(expected, torch.SymInt)
            and _tracing_ops._val_to_sympy(val) == _tracing_ops._val_to_sympy(expected)
        ):
            raise MatchFailure(what)
        return head

    # ---- the format's steps (subclasses)
    def scores(self, value: object, what: str) -> None:
        """``value`` is the format's scaled scores of the loop's K tile against the carried queries ``q``."""
        raise NotImplementedError

    def value_tile(self, value: object, what: str) -> None:
        """``value`` is the format's V tile of the loop's keys, the PV product's right operand."""
        raise NotImplementedError

    def query_offset(self, value: object, what: str) -> None:
        """``value`` is the source's position of the first query row (``qpos = value + tile_m.index``)."""
        raise NotImplementedError

    def kv_end(self, value: object, what: str) -> None:
        """``value`` is the source's ``kv_len`` position, before a global layer clamps it to ``LK``."""
        raise NotImplementedError

    def loop_args(
        self, args: Mapping[str, object], query: torch.fx.Node, what: str
    ) -> None:
        """The root's values of the KV loop's arguments beyond the common ones (``LOOP_ARGS``)."""

    def segment_start(self, value: object, what: str) -> None:
        """``value`` is the first query row of the program's segment, ``q_start`` (the segmented form)."""
        raise MatchFailure(what)

    # ---- the segmented form
    def segment_index(self, value: object, what: str) -> torch.fx.Node:
        """``value`` is the root's ``tile_s.begin``, the program's segment: the same node wherever it appears."""
        node = node_calling(value, tile_ops.tile_begin, 1, what)
        self.block_size(node.args[0], self.segment_block, what)
        if self.segment is not None:
            require_same(node, self.segment, what)
        self.segment = node
        return node

    def segment_rows(self, value: object, query_block: int, what: str) -> torch.fx.Node:
        """The query block size of ``value = q_start + tile_m.index``, the segment's rows of the packed step."""
        for start, index in commuted(value, _aten.add.Tensor, what):
            try:
                query = self.block_size(
                    node_calling(index, tile_ops.tile_index, 1, what).args[0],
                    query_block,
                    what,
                )
                self.segment_start(start, what)
                self.qrow = cast("torch.fx.Node", through(value))
                return query
            except MatchFailure:
                continue
        raise MatchFailure(what)

    def row_mask(self, mask: object, what: str) -> None:
        """``mask`` is ``live[None, :, None]``: the segment's rows, of the query load and the output store."""
        live = subscript(mask, [None, ALL, None], what)
        if self.live is not None:
            require_same(live, self.live, what)
        self.live = cast("torch.fx.Node", live)

    def output(
        self, stores: Sequence[torch.fx.Node], head_block: int, query_block: int
    ) -> tuple[object, torch.fx.Node, torch.fx.Node]:
        """``(o, kv_head, query)``: the bf16 attention output the root's stores write (before the epilogue's
        reshape, which ``attention_output`` proves), the root's ``tile_h.begin`` and its query block size.  The
        default is the source's one store ``o4[kvh, :, tile_m, :] = o``."""
        what = "the output"
        store_index = stores[0].args[1]
        if len(stores) != 1 or not (
            isinstance(store_index, list) and len(store_index) == 4
        ):
            raise MatchFailure(what)
        kv_head = node_calling(store_index[0], tile_ops.tile_begin, 1, what)
        self.block_size(kv_head.args[0], head_block, what)
        if self.segment_block is None:
            query = self.block_size(store_index[2], query_block, what)
            o = self.stored(stores[0], "out", [kv_head, ALL, query, ALL], what)
            return o, kv_head, query
        # the segmented form: o4[kvh, :, qrow, :] = o, masked to the segment's rows
        query = self.segment_rows(store_index[2], query_block, what)
        tensor, got, value, mask = node_calling(stores[0], STORE, 4, what).args
        self.tensor(tensor, "out", what)
        require_index(got, [kv_head, ALL, self.qrow, ALL], what)
        self.row_mask(mask, what)
        return through(value), kv_head, query

    # ---- the KV loop
    def kv_loop(
        self, loop: ForLoopGraphInfo, kv_head: torch.fx.Node, windowed: bool
    ) -> None:
        """The KV loop's body is the source's: the format's scores, the visibility mask (with the window's test when
        ``windowed``), the online exp2 softmax and the PV product with the format's V tile, carrying ``(m, l,
        acc)``.  Its placeholders are the root loop's arguments (``LOOP_ARGS``)."""
        placeholders = [n for n in loop.graph.nodes if n.op == "placeholder"]
        outputs = loop.graph.output_node().args[0]
        if len(placeholders) != len(self.LOOP_ARGS) or not (
            isinstance(outputs, (list, tuple)) and len(outputs) == 3
        ):
            raise MatchFailure("the KV loop's arguments")
        self.placeholders = placeholders
        carried = self.carried
        m_new, l_new, acc_new = outputs
        # m_i = m_ij
        m_ij = through(
            node_calling(m_new, _tracing_ops._new_var, 1, "the running maximum").args[0]
        )
        # m_ij = torch.maximum(m_i, torch.amax(qk, -1))
        what = "the running maximum"
        for m_i, block_max in commuted(m_ij, _aten.maximum.default, what):
            try:
                carried(m_i, "m", what)
                qk = operand(block_max, _aten.amax.default, what, [-1])
                break
            except MatchFailure:
                continue
        else:
            raise MatchFailure(what)
        # qk = torch.where(vis3, qk, -inf)
        what = "the masked scores"
        vis3, scores, minus_inf = node_calling(qk, _aten.where.self, 3, what).args
        scalar_tensor(minus_inf, float("-inf"), torch.float32, what)
        # vis3 = visible[None, :, :].expand(groups, bm, BN).reshape(groups * bm, BN), bm = qpos.size(0)
        view = node_calling(vis3, _aten.view.default, 2, what)
        if not (isinstance(view.args[1], list) and len(view.args[1]) == 2):
            raise MatchFailure(what)
        rows, keys = view.args[1]
        groups, bm = node_calling(rows, operator.mul, 2, what).args
        if not same_constant(groups, self.GROUPS):
            raise MatchFailure(what)
        size_of, dim = node_calling(bm, _aten.sym_size.int, 2, what).args
        if size_of is not placeholders[
            self.LOOP_ARGS.index("qpos")
        ] or not same_constant(dim, 0):
            raise MatchFailure(what)
        block = self.block_size(
            keys, self.env.canonical_block_id(loop.block_ids[0]), "the KV tile"
        )
        visible = subscript(
            expanded(view.args[0], [self.GROUPS, bm, block], what),
            [None, ALL, ALL],
            what,
        )
        # key = tile_n.index; the mask compares key[None, :] with qpos[:, None] (and with end)

        def key_row(value: object, what: str) -> None:
            index = node_calling(
                subscript(value, [None, ALL], what), tile_ops.tile_index, 1, what
            )
            require_same(index.args[0], block, what)

        def query_column(value: object, name: str, what: str) -> None:
            carried(subscript(value, [ALL, None], what), name, what)

        what = "the visibility mask"
        if windowed:
            # visible = visible & (key[None, :] > qpos[:, None] - window)
            for causal, window_test in commuted(
                visible, _aten.bitwise_and.Tensor, what
            ):
                try:
                    key_side, bound = node_calling(
                        window_test, _aten.gt.Tensor, 2, what
                    ).args
                    key_row(key_side, what)
                    shifted = node_calling(bound, _aten.sub.Tensor, 2, what)
                    query_column(shifted.args[0], "qpos", what)
                    self.constant(shifted.args[1], "W", what)
                    visible = causal
                    break
                except MatchFailure:
                    continue
            else:
                raise MatchFailure(what)
        if self.MASKS_ROWS:
            # visible = (...) & live[:, None]
            for inner, rows_test in commuted(visible, _aten.bitwise_and.Tensor, what):
                try:
                    query_column(rows_test, "live", what)
                    visible = inner
                    break
                except MatchFailure:
                    continue
            else:
                raise MatchFailure(what)
        # visible = (key[None, :] <= qpos[:, None]) & (key[None, :] < end)
        for causal, in_range in commuted(visible, _aten.bitwise_and.Tensor, what):
            try:
                key_side, query_side = node_calling(
                    causal, _aten.le.Tensor, 2, what
                ).args
                key_row(key_side, what)
                query_column(query_side, "qpos", what)
                key_side, end = node_calling(in_range, _aten.lt.Tensor, 2, what).args
                key_row(key_side, what)
                carried(end, "end", what)
                break
            except MatchFailure:
                continue
        else:
            raise MatchFailure(what)
        self.kv_head, self.block = kv_head, block
        self.scores(scores, "the scores")
        # safe_m = torch.where(m_ij > -inf, m_ij, 0.0); alpha = torch.exp2(m_i - safe_m)
        # p = torch.exp2(qk - safe_m[:, None]); l_i = l_i * alpha + torch.sum(p, -1)
        what = "the softmax sums"
        alpha: object = None
        p: object = None
        for scaled, block_sum in commuted(l_new, _aten.add.Tensor, what):
            try:
                p = operand(block_sum, _aten.sum.dim_IntList, what, [-1])
                for l_i, factor in commuted(scaled, _aten.mul.Tensor, what):
                    try:
                        carried(l_i, "l", what)
                        alpha = factor
                        break
                    except MatchFailure:
                        continue
                else:
                    raise MatchFailure(what)
                break
            except MatchFailure:
                continue
        else:
            raise MatchFailure(what)
        safe_m = node_calling(
            operand(alpha, _aten.exp2.default, what), _aten.sub.Tensor, 2, what
        )
        carried(safe_m.args[0], "m", what)
        test, kept, zero = node_calling(safe_m.args[1], _aten.where.self, 3, what).args
        require_same(operand(test, _aten.gt.Scalar, what, float("-inf")), m_ij, what)
        require_same(kept, m_ij, what)
        scalar_tensor(zero, 0.0, torch.float32, what)
        shifted = node_calling(
            operand(p, _aten.exp2.default, what), _aten.sub.Tensor, 2, what
        )
        require_same(shifted.args[0], qk, what)
        require_same(
            subscript(shifted.args[1], [ALL, None], what), safe_m.args[1], what
        )
        # acc = hl.dot(p.to(PROBABILITY_DTYPE), v, acc=acc * alpha[:, None])
        what = "the PV product"
        probabilities, v_tile, rescaled, out_dtype = node_calling(
            acc_new, matmul_ops.dot, 4, what
        ).args
        if out_dtype is not None:
            raise MatchFailure(what)
        require_same(
            operand(probabilities, CONVERT, what, self.PROBABILITY_DTYPE), p, what
        )
        for acc, factor in commuted(rescaled, _aten.mul.Tensor, what):
            try:
                carried(acc, "acc", what)
                require_same(subscript(factor, [ALL, None], what), alpha, what)
                break
            except MatchFailure:
                continue
        else:
            raise MatchFailure(what)
        self.value_tile(v_tile, "the V tile")

    # ---- the root
    def attention_output(
        self, value: object, query: torch.fx.Node, what: str
    ) -> tuple[object, object]:
        """``(acc, l)`` of ``value = (acc * torch.where(l > 0, 1.0 / l, 0.0)[:, None]).to(torch.bfloat16)
        .reshape(groups, bm, d)``: the loop's carried accumulator and sum, normalized."""
        view = node_calling(value, _aten.view.default, 2, what)
        require_index(view.args[1], [self.GROUPS, query, self.HEAD_DIM], what)
        for acc, inverse in commuted(
            operand(view.args[0], CONVERT, what, torch.bfloat16),
            _aten.mul.Tensor,
            what,
        ):
            try:
                test, reciprocal, zero = node_calling(
                    subscript(inverse, [ALL, None], what), _aten.where.self, 3, what
                ).args
                total = operand(test, _aten.gt.Scalar, what, 0)
                require_same(
                    operand(
                        operand(reciprocal, _aten.mul.Tensor, what, 1.0),
                        _aten.reciprocal.default,
                        what,
                    ),
                    total,
                    what,
                )
                scalar_tensor(zero, 0.0, torch.float32, what)
                return acc, total
            except MatchFailure:
                continue
        raise MatchFailure(what)

    def prove(self, device_ir: DeviceIR) -> bool:
        """Whether the source's layer is sliding (has a window or a ring: ``windowed``, ``ring``), when ``device_ir``
        is the device IR of the source, op for op as it spells it; else raises ``MatchFailure`` naming the value that
        differs.  The kernel's only side effects are its output stores, in the root, and every other impure node
        (``fx_side_effects.is_impure_node``) declines the proof (the plan replaces the whole root)."""
        roots = [g for g in device_ir.graphs if isinstance(g, RootGraphInfo)]
        loops = [g for g in device_ir.graphs if isinstance(g, ForLoopGraphInfo)]
        if len(roots) != 1 or len(loops) != 1 or len(loops[0].block_ids) != 1:
            raise MatchFailure("the graphs: the root and one KV loop")
        root, loop = roots[0], loops[0]
        stores = [n for n in root.graph.nodes if is_call(n, STORE)]
        # The kernel's only effects: its output stores, and the KV loop's call and the phis of its results.
        allowed = {
            *stores,
            *(
                n
                for n in root.graph.nodes
                if is_call(n, _tracing_ops._for_loop, _tracing_ops._phi)
            ),
        }
        if (
            len(stores) not in self.STORES
            or any(
                n.op == "call_function" and is_impure_node(n) and n not in allowed
                for info in (root, loop)
                for n in info.graph.nodes
            )
            or root.graph.output_node().args[0] is not None
        ):
            raise MatchFailure("the side effects")
        if self.SEGMENTS and len(self.grid) == 3:
            head_block, self.segment_block, query_block = self.grid
        elif len(self.grid) == 2:
            head_block, query_block = self.grid
        else:
            raise MatchFailure("the root grid")
        o, kv_head, query = self.output(stores, head_block, query_block)
        acc_out, l_out = self.attention_output(o, query, "the output")
        # acc and l come out of the one KV loop: (m, l, acc) = loop(start, end, ..., m, l, acc)
        what = "the KV loop"
        loop_call = None
        inits = []
        for value, position in ((acc_out, 2), (l_out, 1)):
            init, out = node_calling(value, _tracing_ops._phi, 2, what).args
            call, index = node_calling(out, operator.getitem, 2, what).args
            if not same_constant(index, position) or (
                loop_call is not None and through(call) is not loop_call
            ):
                raise MatchFailure(what)
            loop_call = through(call)
            inits.append(init)
        graph_id, begin, end, args = node_calling(
            loop_call, _tracing_ops._for_loop, 4, what
        ).args
        if not (
            graph_id == loop.graph_id
            and isinstance(begin, list)
            and len(begin) == 1
            and isinstance(end, list)
            and len(end) == 1
            and isinstance(args, list)
            and len(args) == len(self.LOOP_ARGS)
        ):
            raise MatchFailure(what)
        named = dict(zip(self.LOOP_ARGS, args, strict=True))
        start, stop, qpos = named["start"], named["end"], named["qpos"]
        require_same(begin[0], start, what)
        require_same(end[0], stop, what)
        require_same(inits[0], named["acc"], what)
        require_same(inits[1], named["l"], what)
        # m_i, l_i, acc = hl.full([groups * bm], -inf), hl.zeros([groups * bm]), hl.zeros([groups * bm, d])
        what = "the softmax state"
        shape = node_calling(named["m"], creation_ops.full, 4, what).args[0]
        if not (isinstance(shape, list) and len(shape) == 1):
            raise MatchFailure(what)
        rows = node_calling(shape[0], operator.mul, 2, what)
        if not same_constant(rows.args[0], self.GROUPS):
            raise MatchFailure(what)
        require_same(rows.args[1], query, what)
        full(named["m"], [rows], float("-inf"), what)
        full(named["l"], [rows], 0.0, what)
        full(named["acc"], [rows, self.HEAD_DIM], 0.0, what)
        # q = q4[kvh, :, tile_m, :](.to(QUERY_DTYPE)).reshape(groups * bm, d)
        what = "the queries"
        view = node_calling(named["q"], _aten.view.default, 2, what)
        require_index(view.args[1], [rows, self.HEAD_DIM], what)
        loaded = view.args[0]
        if self.QUERY_DTYPE is not None:
            loaded = operand(loaded, CONVERT, what, self.QUERY_DTYPE)
        if self.segment_block is None:
            self.load(loaded, "q", [kv_head, ALL, query, ALL], what)
        else:
            # the segment's rows q4[kvh, :, qrow, :], masked to them
            tensor, got, mask, policy = node_calling(
                loaded, memory_ops.load, 4, what
            ).args
            self.tensor(tensor, "q", what)
            require_index(got, [kv_head, ALL, self.qrow, ALL], what)
            if policy is not None:
                raise MatchFailure(what)
            self.row_mask(mask, what)
        # qpos = q_offset + tile_m.index
        what = "the query positions"
        for offset, index in commuted(qpos, _aten.add.Tensor, what):
            try:
                self.query_offset(offset, what)
                require_same(
                    node_calling(index, tile_ops.tile_index, 1, what).args[0],
                    query,
                    what,
                )
                q_offset = through(offset)
                break
            except MatchFailure:
                continue
        else:
            raise MatchFailure(what)
        self.loop_args(named, query, "the KV loop's arguments")
        # end = torch.minimum(q_offset + tile_m.begin + tile_m.block_size, kv_len); kv_len clamped to lk on a flat
        # cache
        what = "the key range"

        def first_query(value: object) -> None:
            for offset, begin_ in commuted(value, _aten.add.Tensor, what):
                try:
                    require_same(offset, q_offset, what)
                    require_same(
                        node_calling(begin_, tile_ops.tile_begin, 1, what).args[0],
                        query,
                        what,
                    )
                    return
                except MatchFailure:
                    continue
            raise MatchFailure(what)

        kv_len: object = None
        for last, bound in commuted(stop, _aten.minimum.default, what):
            try:
                for first, size in commuted(last, _aten.add.Tensor, what):
                    try:
                        first_query(first)
                        require_same(size, query, what)
                        break
                    except MatchFailure:
                        continue
                else:
                    raise MatchFailure(what)
                kv_len = bound
                break
            except MatchFailure:
                continue
        else:
            raise MatchFailure(what)

        def window_start(value: object) -> None:
            # q_offset + tile_m.begin - window + 1
            shifted = node_calling(
                operand(value, _aten.add.Tensor, what, 1), _aten.sub.Tensor, 2, what
            )
            first_query(shifted.args[0])
            self.constant(shifted.args[1], "W", what)

        def ring_start(value: object) -> None:
            # kv_len - lk
            kept = node_calling(value, _aten.sub.Tensor, 2, what)
            require_same(kept.args[0], kv_len, what)
            self.constant(kept.args[1], "LK", what)

        zeros = through(start)
        if (
            is_call(zeros, _aten.full.default)
            and cast("torch.fx.Node", zeros).args[:2] == ([], 0)
            and cast("torch.fx.Node", zeros).kwargs.get("dtype") == torch.int32
        ):
            # start = torch.zeros_like(end): a global layer, its kv_len clamped to lk (a flat cache of lk positions)
            # unless the source addresses its keys through run-time vectors
            if self.VARLEN_RANGE:
                self.kv_end(kv_len, what)
            else:
                clamp = node_calling(kv_len, _aten.clamp_max.default, 2, what)
                self.kv_end(clamp.args[0], what)
                self.constant(clamp.args[1], "LK", what)
        else:
            self.kv_end(kv_len, what)
            # start = torch.clamp(torch.maximum(q_offset + tile_m.begin - window + 1, kv_len - lk), min=0); with
            # VARLEN_RANGE also the window's start or the ring's alone
            oldest = operand(start, _aten.clamp_min.default, what, 0)
            proved = self._key_start(oldest, window_start, ring_start, what)
            if proved is None:
                raise MatchFailure(what)
            self.windowed, self.ring = proved
        self.kv_loop(loop, kv_head, self.windowed)
        if self.windowed and self.constants.get("W", 0) <= 0:
            raise MatchFailure("the window")
        if self.ring and self.constants.get("LK", 0) <= 0:
            raise MatchFailure("the ring")
        return self.windowed or self.ring

    def _key_start(
        self,
        oldest: object,
        window_start: Callable[[object], None],
        ring_start: Callable[[object], None],
        what: str,
    ) -> tuple[bool, bool] | None:
        """``(windowed, ring)`` of the form of the key range's start ``clamp(oldest, min=0)`` that ``oldest`` takes:
        ``max(window start, ring start)`` or, with ``VARLEN_RANGE``, either start alone; None for none of them.  A
        form that does not match leaves the constants as they were."""
        try:
            orders = commuted(oldest, _aten.maximum.default, what)
        except MatchFailure:
            orders = ()

        def both(window_side: object, ring_side: object) -> Callable[[], None]:
            def form() -> None:
                window_start(window_side)
                ring_start(ring_side)

            return form

        forms: list[tuple[Callable[[], object], tuple[bool, bool]]] = [
            (both(w, r), (True, True)) for w, r in orders
        ]
        if self.VARLEN_RANGE:
            forms += [
                (functools.partial(window_start, oldest), (True, False)),
                (functools.partial(ring_start, oldest), (False, True)),
            ]
        for form, proved in forms:
            saved = dict(self.constants)
            try:
                form()
            except MatchFailure:
                self.constants = saved
                continue
            return proved
        return None


def kv_attention_candidate(device_ir: DeviceIR, *, allow_sm89: bool = False) -> bool:
    """``device_ir`` may be a KV-cache prefill attention source for SM120: the target is SM120 (or, with
    ``allow_sm89``, SM89) and the device IR is one root over a two-axis grid (kv heads x query positions), or a
    three-axis one (kv heads x segments x query positions: the segmented form), and one more graph (the KV loop)."""
    capability = CompileEnvironment.current().config_spec.target_device_capability
    return not (
        capability is None
        or (capability[0] != 12 and not (allow_sm89 and capability == (8, 9)))
        or len(device_ir.root_ids) != 1
        or len(device_ir.grid_block_ids) != 1
        or len(device_ir.grid_block_ids[0]) not in (2, 3)
        or len(device_ir.graphs) != 2
    )


def contiguous(x: torch.Tensor, resolve: Callable[[object], int | None]) -> bool:
    """``x``'s resolved strides are those of a dense row-major tensor of its shape (size-1 dims excepted)."""
    expect, strides = 1, [resolve(s) for s in x.stride()]
    for size, stride in zip(
        reversed([resolve(s) for s in x.shape]), reversed(strides), strict=True
    ):
        if size is None or (size != 1 and stride != expect):
            return False
        expect *= size
    return True


def canonical_kv_grid(
    device_ir: DeviceIR,
    hkv: int,
    lq: int | torch.SymInt,
    resolve: Callable[[object], int | None],
    segments: int | None = None,
) -> bool:
    """The root grid covers kv heads x query positions from 0, ``[hkv, lq]``, with one kv head per program
    (``kvh = tile_h.begin``), or with ``segments`` the segmented form's kv heads x segments x query positions,
    ``[hkv, segments, lq]``, with one segment per program too.  A symbolic ``lq`` (a runtime query length) must be
    the query axis' extent itself."""
    env = CompileEnvironment.current()
    axes = device_ir.grid_block_ids[0]
    if len(axes) != (2 if segments is None else 3):
        return False
    head_axis, query_axis = axes[0], axes[-1]
    if segments is not None:
        segment_block = env.block_sizes[axes[1]]
        if not (
            isinstance(segment_block.block_size_source, FixedBlockSizeSource)
            and segment_block.block_size_source.value == 1
            and resolve(segment_block.numel) == segments
        ):
            return False
    head_block = env.block_sizes[head_axis]
    query_numel = env.block_sizes[query_axis].numel
    if isinstance(lq, torch.SymInt):
        # the axis' extent may be recorded as a SymInt or as its sympy expression
        numel = (
            query_numel._sympy_()
            if isinstance(query_numel, torch.SymInt)
            else query_numel
        )
        replace = env.shape_env.replace
        query_ok = isinstance(numel, sympy.Expr) and bool(
            replace(numel) == replace(lq._sympy_())
        )
    else:
        query_ok = resolve(query_numel) == lq
    return bool(
        root_grid_origin_is_canonical(device_ir)
        and isinstance(head_block.block_size_source, FixedBlockSizeSource)
        and head_block.block_size_source.value == 1
        and resolve(head_block.numel) == hkv
        and query_ok
    )


def private_outputs(
    tensors: dict[str, torch.Tensor], output_roles: Sequence[str], *, bound: bool
) -> bool:
    """Every output (the roles of ``output_roles`` among ``tensors``) is a fresh host allocation or a kernel
    argument, with storage proven disjoint from every other tensor of the match: the runtime's warps store their rows
    while other warps still read the inputs (the rule of ``sm120_block_scaled_plan.bindable_tensors``; the inputs are
    views of kernel arguments, which the runtime only reads).  A source's ``torch.empty_like(q)`` is fresh.
    ``bound=False`` is the expose step: for an output that is a kernel argument it registers the storage-overlap
    fact the bound kernel keys (a fresh one is disjoint without it) and reads its live value."""
    env = CompileEnvironment.current()
    outputs = [role for role in output_roles if role in tensors]
    fresh = _fresh_tensors(HostFunction.current())
    arguments = [role for role in outputs if tensors[role] not in fresh]
    if any(env.tensor_input_source(tensors[role]) is None for role in arguments):
        return False
    if arguments and not bound:
        register_tensor_alias_specializations(env)
    disjoint = tensor_pairs_with_proven_disjoint_storage(
        env, tensors, allow_unbound=not bound
    )
    return all(
        frozenset((output, role)) in disjoint
        for output in outputs
        for role in tensors
        if role != output
    )
