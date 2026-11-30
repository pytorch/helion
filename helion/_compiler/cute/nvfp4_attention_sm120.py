"""SM120 prefill attention over an NVFP4 KV cache: proof of the Helion source and the whole-root plan.

Proves the GQA-packed form of an NVFP4-KV LLM prefill attention, the kernel
``helion._testing.nvfp4_kv_attention.nvfp4_kv_prefill_attention`` (one program owns one kv head and a tile of
query positions for all ``G = H_q / H_kv`` q heads), whose positions come at run time from an int32 device tensor
``pos = [kv_len, q_offset]``, so one compiled kernel serves every chunk of a prefill:

    K[s, d] = fp16(e2m1(kq[h, s, d/2] nibble) * fp32(e4m3(ks[h, s, d/16])))            (exact NVFP4 K decode)
    V[s, d] = fp16(e2m1(vq[h, s, d/2] nibble) * fp32(fp16(e4m3(vs[h, s, d/16]) * vg[h, s])))
    S       = (fp16(q) @ K^T) * (kg[h, s] * F)      F: a float scalar of the call (log2(e) folded in by the source)
    qpos    = q_offset + row;  visible = key <= qpos & key < kv_len [& key > qpos - window]
    global layers: kv_len clamped to Lk (a flat cache);  sliding layers: slot = key % Lk (a ring)
    online exp2 softmax over the visible keys (m, l, acc recurrences), out = bf16(acc * (l > 0 ? 1/l : 0))

``nvfp4_kv_prefill_attention_gate_mxfp8`` adds the attention tail of the model: the output gate and the MXFP8
quantization of the output projection's input, row ``t`` of ``[Lq, Hq * D]``:

    y = bf16(bf16(sigmoid(gate[t, h * D + d])) * out[h, t, d])
    per 32 elements: e = ceil(log2(r)) in [-127, 127] for r = amax(|y|) * fp32(1/448) (r 0 or subnormal: -127);
    codes = e4m3(clamp(y * 2**-e, +-448)), scales = e + 127

The proof is a structural FX matcher (``_prove_source``): it walks the device IR back from the root's output
stores and requires every value to be computed as the source computes it, op for op, with its constants (the
E2M1 decode, the scale broadcasts, the roundings, the mask, the softmax recurrences, the normalization and, for
the gated source, the gate and the quantizer), allowing only what changes no value (aliases, masking and the
operand order of commutative ops).  It names the host tensors by the roles they play, the root's kv-head and query
tiles by their block ids and the KV loop's tile by its block size (block sizes themselves are free); the score
scale is a float scalar of the call; the ring length and the window (a compile-time constant of the source) are
integer constants the matcher reads (``LK``, ``W``), checked against the tensor shapes; the positions are loads of
the ``pos`` tensor.  The root
grid must cover exactly ``[H_kv, Lq]`` from 0 with one kv head per program, and the outputs (the bf16 output, or
the gated MXFP8 codes and scales) must be fresh allocations (the sources' ``torch.empty_like`` / ``torch.empty``)
or kernel arguments, their storage disjoint from the inputs'.  The plan then replaces the root with one launch of
the standalone CuTe-DSL kernel (``sm120_nvfp4_attention_runtime``): mma.sync f16 with the 16 q heads of a kv head
as the M rows, in-register E2M1 x E4M3 decode, an exact per-warp key range; each 32-element MXFP8 block of the
gated output (32 dims of one head) is held by one thread of the epilogue.

Limits of the runtime, checked by the matcher: ``G = H_q / H_kv = 16``, head dim 128, ``Lq`` a multiple of 8, at
most 65535 kv heads (the launch's grid Y), a ring (or cache) of fewer than 2^25 rows per kv head; the gate's rows a
multiple of 8 elements apart.  Positions are 32-bit: the caller keeps them below 2^30.
Other shapes, and other spellings of the source, are not proved (the generic lowering does not compile this
kernel either).

Autotuner knobs (``NVFP4_ATTENTION_CHOICES``): ``cute_nvfp4_attn_bn`` (keys per block), ``cute_nvfp4_attn_rev``
(newest keys first), ``cute_nvfp4_attn_warps`` (query positions per CTA).  The first choice of each (BN 64, newest keys
first, 4 warps) is the config a cold full autotune of this kernel picked on an RTX 5090 for an LLM's prefill attention
(Lq 4096, 32 q / 2 kv heads, sliding and global layers); it was not re-tuned for other GPUs.
"""

from __future__ import annotations

import ast
import dataclasses
import logging
import operator
from typing import TYPE_CHECKING
from typing import NamedTuple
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
from ..device_function import DeviceFunction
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
from .block_scaled_mma import _metadata_resolver
from .fx_matcher import node_calling
from .fx_matcher import operand
from .fx_matcher import require_same
from .fx_matcher import same_constant
from .fx_matcher import through
from .nvfp4_attention_config import NVFP4_ATTENTION_CHOICES
from .promote_output_axis import _fresh_tensors
from .state import cute_codegen_state
from .state import cute_env_state

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..device_ir import DeviceIR
    from ..device_ir import GraphInfo
    from ..generate_ast import GenerateAST

log = logging.getLogger(__name__)
_aten = torch.ops.aten
_convert = torch.ops.prims.convert_element_type.default

NVFP4_ATTENTION_KIND = "nvfp4_attention_sm120"
# Host tensors in order of first appearance in the device IR.
_ROLES = ("kq", "ks", "kg", "vq", "vs", "vg", "q", "pos", "out")
_GATE_ROLES = (
    "kq",
    "ks",
    "kg",
    "vq",
    "vs",
    "vg",
    "q",
    "pos",
    "gate",
    "mx_codes",
    "mx_scales",
)
# The roles the runtime writes (``_private_outputs``).
_OUTPUT_ROLES = ("out", "mx_codes", "mx_scales")
_HEAD_DIM = 128
_GROUPS = 16
# The runtime addresses a K/V row by 32-bit byte offsets from its kv head's base: at most 64 bytes per row.
_MAX_RING = 1 << 25
# The runtime launches grid [query blocks, H_kv, 1]; CUDA caps grid Y at 65535.
_MAX_KV_HEADS = 65535
# A sanity bound, not an addressing limit: gate rows are addressed with 64-bit offsets, and the stride, a
# compile-time constant of the epilogue, stays below 2**30 elements (2 GiB of bf16 per row), far past any fused
# projection's row.
_MAX_GATE_STRIDE = 1 << 30


class _KvRow(NamedTuple):
    """The index of the KV loop's K/V cache rows: the loop's kv head and the key's slot."""

    head: torch.fx.Node
    slot: object


_ALL = slice(None, None, None)
# The side-effecting ops a proved kernel may run: its output stores, in the root only.
_STORE = memory_ops.store


def _require_index(got: object, index: Sequence[object], what: str) -> None:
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


def _commuted(
    value: object, target: object, what: str
) -> tuple[tuple[object, object], ...]:
    """Both operand orders of a commutative binary ``value = target(a, b)``."""
    a, b = node_calling(value, target, 2, what).args
    return (a, b), (b, a)


def _subscript(value: object, index: Sequence[object], what: str) -> object:
    """``x`` of ``value = x[index]`` (an ``hl`` subscript of ``slice(None)`` and ``None`` items)."""
    node = node_calling(value, view_ops.subscript, 2, what)
    _require_index(node.args[1], index, what)
    return through(node.args[0])


def _scalar_tensor(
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


def _full(value: object, shape: Sequence[object], fill: float, what: str) -> None:
    """``value = hl.full(shape, fill, dtype=torch.float32)`` (``hl.zeros`` with a 0.0 fill)."""
    node = node_calling(value, creation_ops.full, 4, what)
    _require_index(node.args[0], shape, what)
    if not (
        same_constant(node.args[1], fill)
        and node.args[2] == torch.float32
        and node.args[3] is None
    ):
        raise MatchFailure(what)


def _expanded(value: object, shape: Sequence[object], what: str) -> object:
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
    _require_index(expand.args[1], shape, what)
    return through(expand.args[0])


def _e2m1(value: object, what: str) -> object:
    """``code`` of ``value = _e2m1(code)`` (``helion._testing.nvfp4_kv_attention._e2m1``), op for op: the fp32 value
    of the E2M1 code in the low four bits of ``code``."""
    sign_test, negative, positive = node_calling(value, _aten.where.self, 3, what).args
    # torch.where((code & 8) != 0, -value, value)
    code = operand(
        operand(sign_test, _aten.ne.Scalar, what, 0), _aten.bitwise_and.Scalar, what, 8
    )
    require_same(operand(negative, _aten.neg.default, what), positive, what)
    # value = torch.where(exponent == 0, mantissa * 0.5, (1 << exponent).to(f32) * 0.5 * (mantissa * 0.5 + 1.0))
    subnormal, small, normal = node_calling(positive, _aten.where.self, 3, what).args
    exponent = operand(subnormal, _aten.eq.Scalar, what, 0)
    # exponent = magnitude >> 1, magnitude = code & 7
    magnitude = operand(exponent, _aten.__rshift__.Scalar, what, 1)
    require_same(operand(magnitude, _aten.bitwise_and.Scalar, what, 7), code, what)
    # mantissa = (magnitude & 1).to(torch.float32)
    mantissa = operand(small, _aten.mul.Tensor, what, 0.5)
    bit = operand(mantissa, _convert, what, torch.float32)
    require_same(operand(bit, _aten.bitwise_and.Scalar, what, 1), magnitude, what)
    for power, fraction in _commuted(normal, _aten.mul.Tensor, what):
        try:
            shifted = operand(
                operand(power, _aten.mul.Tensor, what, 0.5),
                _convert,
                what,
                torch.float32,
            )
            one, shift = node_calling(
                shifted, _aten.bitwise_left_shift.Scalar_Tensor, 2, what
            ).args
            if not same_constant(one, 1):
                raise MatchFailure(what)
            require_same(shift, exponent, what)
            half = operand(
                operand(fraction, _aten.add.Tensor, what, 1.0),
                _aten.mul.Tensor,
                what,
                0.5,
            )
            require_same(half, mantissa, what)
            return code
        except MatchFailure:
            continue
    raise MatchFailure(what)


class _Proof:
    """The structural proof of an attention source (``_prove_source``) and the facts it collects: the host tensor of
    each role, the score scale and the source's integer constants (``LK``, the cache or ring length, and ``W``, the
    window)."""

    def __init__(self, device_ir: DeviceIR) -> None:
        self.env = CompileEnvironment.current()
        self.origins = HostFunction.current().expr_to_origin
        self.grid = [
            self.env.canonical_block_id(b) for b in device_ir.grid_block_ids[0]
        ]
        self.tensors: dict[str, torch.fx.Node] = {}
        self.constants: dict[str, int] = {}
        self.scale: torch.fx.Node | None = None
        # set by ``kv_loop``
        self.kv_head = cast("torch.fx.Node", None)
        self.sliding = False
        self.block = cast("torch.fx.Node", None)
        self.row: _KvRow | None = None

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
        _require_index(got, index, what)
        if mask is not None or policy is not None:
            raise MatchFailure(what)

    def stored(
        self, store: torch.fx.Node, role: str, index: Sequence[object], what: str
    ) -> object:
        """``value`` of ``store = <role's tensor>[index] = value``, a store without a mask."""
        tensor, got, value, mask = node_calling(store, _STORE, 4, what).args
        self.tensor(tensor, role, what)
        _require_index(got, index, what)
        if mask is not None:
            raise MatchFailure(what)
        return through(value)

    def score_scale(self, value: object, what: str) -> None:
        """``value`` is the score scale, a float scalar of the call (the launch passes it as an argument)."""
        node = node_calling(value, _tracing_ops._get_symnode, 1, what)
        val = node.meta.get("val")
        if not (
            isinstance(val, torch.SymFloat) and isinstance(val._sympy_(), sympy.Symbol)
        ):
            raise MatchFailure(what)
        if self.scale is not None and self.scale is not node:
            raise MatchFailure(what)
        self.scale = node

    # ---- the KV loop
    def broadcast_scales(
        self, value: object, block: torch.fx.Node, what: str
    ) -> object:
        """``scales`` of ``value = scales[:, :, None].expand(BN, d // 16, 8).reshape(BN, d // 2)``: one scale per 16
        elements over the packed code pairs (8 bytes per scale)."""
        view = node_calling(value, _aten.view.default, 2, what)
        _require_index(view.args[1], [block, _HEAD_DIM // 2], what)
        return _subscript(
            _expanded(view.args[0], [block, _HEAD_DIM // 16, 8], what),
            [_ALL, _ALL, None],
            what,
        )

    def decoded_tile(self, value: object, codes: str, what: str) -> object:
        """``scale`` of ``value = hl.join(lo, hi).reshape(BN, d)``: ``lo`` / ``hi`` the fp16 products of the E2M1
        decodes of the low / high nibbles of ``<codes>[head, slot, :].to(torch.int32)`` with ``scale`` broadcast over
        their 16-element groups."""
        block = self.block
        view = node_calling(value, _aten.view.default, 2, what)
        _require_index(view.args[1], [block, _HEAD_DIM], what)
        low, high = node_calling(view.args[0], view_ops.join, 2, what).args
        found = []
        for half, target, constant in (
            (low, _aten.bitwise_and.Scalar, 15),
            (high, _aten.__rshift__.Scalar, 4),
        ):
            for decoded, scale in _commuted(
                operand(half, _convert, what, torch.float16), _aten.mul.Tensor, what
            ):
                try:
                    found.append(
                        (
                            operand(_e2m1(decoded, what), target, what, constant),
                            self.broadcast_scales(scale, block, what),
                        )
                    )
                    break
                except MatchFailure:
                    continue
            else:
                raise MatchFailure(what)
        (packed, scale), (packed_high, scale_high) = found
        require_same(packed_high, packed, what)
        require_same(scale_high, scale, what)
        load = node_calling(
            operand(packed, _convert, what, torch.int32), memory_ops.load, 4, what
        )
        if self.row is None:
            self.row = self.kv_row(load.args[1], what)
        self.load(load, codes, [self.row.head, self.row.slot, _ALL], what)
        return scale

    def kv_row(self, index: object, what: str) -> _KvRow:
        """The K/V row index ``[kvh, slot, :]`` of the KV loop's loads: ``kvh`` the root's ``tile_h.begin`` (a capture
        of its value), ``slot`` the key ``tile_n.index``, modulo ``LK`` on a ring (sliding layers)."""
        if not (isinstance(index, list) and len(index) == 3):
            raise MatchFailure(what)
        head = node_calling(index[0], _tracing_ops._get_symnode, 1, what)
        val, expected = head.meta.get("val"), self.kv_head.meta.get("val")
        if not (
            isinstance(val, torch.SymInt)
            and isinstance(expected, torch.SymInt)
            and _tracing_ops._val_to_sympy(val) == _tracing_ops._val_to_sympy(expected)
        ):
            raise MatchFailure("the kv head")
        slot = through(index[1])
        key = slot
        if self.sliding:
            key, ring = node_calling(
                slot, _aten.remainder.Scalar, 2, "the ring slot"
            ).args
            self.constant(ring, "LK", "the ring slot")
        require_same(
            node_calling(key, tile_ops.tile_index, 1, "the key").args[0],
            self.block,
            "the key",
        )
        return _KvRow(head, slot)

    def e4m3_scales(self, value: object, role: str, row: _KvRow, what: str) -> None:
        """``value = <role>[head, slot, :].view(torch.float8_e4m3fn).to(torch.float32)``."""
        raw = operand(
            operand(value, _convert, what, torch.float32),
            _aten.view.dtype,
            what,
            torch.float8_e4m3fn,
        )
        self.load(raw, role, [row.head, row.slot, _ALL], what)

    def kv_loop(
        self, loop: ForLoopGraphInfo, kv_head: torch.fx.Node, sliding: bool
    ) -> None:
        """The KV loop's body is the source's: the K and V tiles' NVFP4 decodes, the scaled and masked scores, the
        online exp2 softmax and the PV product, carrying ``(m, l, acc)``.  Its placeholders are the root loop's
        arguments ``[start, end, q16, qpos, m, l, acc]``."""
        placeholders = [n for n in loop.graph.nodes if n.op == "placeholder"]
        outputs = loop.graph.output_node().args[0]
        if len(placeholders) != 7 or not (
            isinstance(outputs, (list, tuple)) and len(outputs) == 3
        ):
            raise MatchFailure("the KV loop's arguments")

        def carried(value: object, position: int, what: str) -> None:
            node = node_calling(value, _tracing_ops._new_var, 1, what)
            if node.args[0] is not placeholders[position]:
                raise MatchFailure(what)

        m_new, l_new, acc_new = outputs
        # m_i = m_ij
        m_ij = through(
            node_calling(m_new, _tracing_ops._new_var, 1, "the running maximum").args[0]
        )
        # m_ij = torch.maximum(m_i, torch.amax(qk, -1))
        what = "the running maximum"
        for m_i, block_max in _commuted(m_ij, _aten.maximum.default, what):
            try:
                carried(m_i, 4, what)
                qk = operand(block_max, _aten.amax.default, what, [-1])
                break
            except MatchFailure:
                continue
        else:
            raise MatchFailure(what)
        # qk = torch.where(vis3, qk, -inf)
        what = "the masked scores"
        vis3, scores, minus_inf = node_calling(qk, _aten.where.self, 3, what).args
        _scalar_tensor(minus_inf, float("-inf"), torch.float32, what)
        # vis3 = visible[None, :, :].expand(groups, bm, BN).reshape(groups * bm, BN), bm = qpos.size(0)
        view = node_calling(vis3, _aten.view.default, 2, what)
        if not (isinstance(view.args[1], list) and len(view.args[1]) == 2):
            raise MatchFailure(what)
        rows, keys = view.args[1]
        sixteen, bm = node_calling(rows, operator.mul, 2, what).args
        if not same_constant(sixteen, _GROUPS):
            raise MatchFailure(what)
        size_of, dim = node_calling(bm, _aten.sym_size.int, 2, what).args
        if size_of is not placeholders[3] or not same_constant(dim, 0):
            raise MatchFailure(what)
        block = self.block_size(
            keys, self.env.canonical_block_id(loop.block_ids[0]), "the KV tile"
        )
        visible = _subscript(
            _expanded(view.args[0], [_GROUPS, bm, block], what),
            [None, _ALL, _ALL],
            what,
        )
        # key = tile_n.index; the mask compares key[None, :] with qpos[:, None] (and with end)

        def key_row(value: object, what: str) -> None:
            index = node_calling(
                _subscript(value, [None, _ALL], what), tile_ops.tile_index, 1, what
            )
            require_same(index.args[0], block, what)

        def query_column(value: object, what: str) -> None:
            carried(_subscript(value, [_ALL, None], what), 3, what)

        what = "the visibility mask"
        if sliding:
            # visible = visible & (key[None, :] > qpos[:, None] - window)
            for causal, window_test in _commuted(
                visible, _aten.bitwise_and.Tensor, what
            ):
                try:
                    key_side, bound = node_calling(
                        window_test, _aten.gt.Tensor, 2, what
                    ).args
                    key_row(key_side, what)
                    shifted = node_calling(bound, _aten.sub.Tensor, 2, what)
                    query_column(shifted.args[0], what)
                    self.constant(shifted.args[1], "W", what)
                    visible = causal
                    break
                except MatchFailure:
                    continue
            else:
                raise MatchFailure(what)
        # visible = (key[None, :] <= qpos[:, None]) & (key[None, :] < end)
        for causal, in_range in _commuted(visible, _aten.bitwise_and.Tensor, what):
            try:
                key_side, query_side = node_calling(
                    causal, _aten.le.Tensor, 2, what
                ).args
                key_row(key_side, what)
                query_column(query_side, what)
                key_side, end = node_calling(in_range, _aten.lt.Tensor, 2, what).args
                key_row(key_side, what)
                carried(end, 1, what)
                break
            except MatchFailure:
                continue
        else:
            raise MatchFailure(what)
        self.kv_head, self.sliding, self.block = kv_head, sliding, block
        # scores = hl.dot(q16, k16.T, out_dtype=torch.float32) * (gk * scale)[None, :]
        what = "the scores"
        for dot_node, key_scale in _commuted(scores, _aten.mul.Tensor, what):
            try:
                q16, kt, acc, out_dtype = node_calling(
                    dot_node, matmul_ops.dot, 4, what
                ).args
                if acc is not None or out_dtype != torch.float32:
                    raise MatchFailure(what)
                carried(q16, 2, what)
                k16 = operand(kt, _aten.permute.default, what, [1, 0])
                scale = self.decoded_tile(k16, "kq", "the K tile")
                row = cast("_KvRow", self.row)
                self.e4m3_scales(scale, "ks", row, "the K scales")
                for gk, factor in _commuted(
                    _subscript(key_scale, [None, _ALL], what), _aten.mul.Tensor, what
                ):
                    try:
                        self.load(gk, "kg", [row.head, row.slot], what)
                        self.score_scale(factor, what)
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
        # safe_m = torch.where(m_ij > -inf, m_ij, 0.0); alpha = torch.exp2(m_i - safe_m)
        # p = torch.exp2(qk - safe_m[:, None]); l_i = l_i * alpha + torch.sum(p, -1)
        what = "the softmax sums"
        alpha: object = None
        p: object = None
        for scaled, block_sum in _commuted(l_new, _aten.add.Tensor, what):
            try:
                p = operand(block_sum, _aten.sum.dim_IntList, what, [-1])
                for l_i, factor in _commuted(scaled, _aten.mul.Tensor, what):
                    try:
                        carried(l_i, 5, what)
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
        carried(safe_m.args[0], 4, what)
        test, kept, zero = node_calling(safe_m.args[1], _aten.where.self, 3, what).args
        require_same(operand(test, _aten.gt.Scalar, what, float("-inf")), m_ij, what)
        require_same(kept, m_ij, what)
        _scalar_tensor(zero, 0.0, torch.float32, what)
        shifted = node_calling(
            operand(p, _aten.exp2.default, what), _aten.sub.Tensor, 2, what
        )
        require_same(shifted.args[0], qk, what)
        require_same(
            _subscript(shifted.args[1], [_ALL, None], what), safe_m.args[1], what
        )
        # acc = hl.dot(p.to(torch.float16), v16, acc=acc * alpha[:, None])
        what = "the PV product"
        probabilities, v16, rescaled, out_dtype = node_calling(
            acc_new, matmul_ops.dot, 4, what
        ).args
        if out_dtype is not None:
            raise MatchFailure(what)
        require_same(operand(probabilities, _convert, what, torch.float16), p, what)
        for acc, factor in _commuted(rescaled, _aten.mul.Tensor, what):
            try:
                carried(acc, 6, what)
                require_same(_subscript(factor, [_ALL, None], what), alpha, what)
                break
            except MatchFailure:
                continue
        else:
            raise MatchFailure(what)
        # vs16 = (vsf * gv[:, None]).to(torch.float16).to(torch.float32)
        vs16 = self.decoded_tile(v16, "vq", "the V tile")
        row = cast("_KvRow", self.row)
        what = "the V scales"
        product = operand(
            operand(vs16, _convert, what, torch.float32), _convert, what, torch.float16
        )
        for vsf, gv in _commuted(product, _aten.mul.Tensor, what):
            try:
                self.e4m3_scales(vsf, "vs", row, what)
                self.load(
                    _subscript(gv, [_ALL, None], what), "vg", [row.head, row.slot], what
                )
                break
            except MatchFailure:
                continue
        else:
            raise MatchFailure(what)

    # ---- the root
    def attention_output(
        self, value: object, query: torch.fx.Node, what: str
    ) -> tuple[object, object]:
        """``(acc, l)`` of ``value = (acc * torch.where(l > 0, 1.0 / l, 0.0)[:, None]).to(torch.bfloat16)
        .reshape(groups, bm, d)``: the loop's carried accumulator and sum, normalized."""
        view = node_calling(value, _aten.view.default, 2, what)
        _require_index(view.args[1], [_GROUPS, query, _HEAD_DIM], what)
        for acc, inverse in _commuted(
            operand(view.args[0], _convert, what, torch.bfloat16),
            _aten.mul.Tensor,
            what,
        ):
            try:
                test, reciprocal, zero = node_calling(
                    _subscript(inverse, [_ALL, None], what), _aten.where.self, 3, what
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
                _scalar_tensor(zero, 0.0, torch.float32, what)
                return acc, total
            except MatchFailure:
                continue
        raise MatchFailure(what)

    def gated_epilogue(
        self,
        stores: Sequence[torch.fx.Node],
        kv_head: torch.fx.Node,
        query: torch.fx.Node,
    ) -> object:
        """``o`` of the gated MXFP8 epilogue of ``nvfp4_kv_prefill_attention_gate_mxfp8``, op for op: the output gate
        ``y = bf16(bf16(sigmoid(gate)) * o)`` and the MXFP8 codes and scales of ``y`` (one UE8M0 scale per 32
        elements), stored to ``codes[tile_m, kvh, :]`` and ``scales[tile_m, kvh, :]``."""
        for codes_store, scales_store in (stores, stores[::-1]):
            try:
                return self._gated(codes_store, scales_store, kv_head, query)
            except MatchFailure:
                continue
        raise MatchFailure("the gated epilogue")

    def _gated(
        self,
        codes_store: torch.fx.Node,
        scales_store: torch.fx.Node,
        kv_head: torch.fx.Node,
        query: torch.fx.Node,
    ) -> object:
        index = [query, kv_head, _ALL]
        # c3[tile_m, kvh, :] = q8.to(torch.float8_e4m3fn).view(torch.uint8).reshape(bm, groups * d)
        what = "the MXFP8 codes"
        view = node_calling(
            self.stored(codes_store, "mx_codes", index, what),
            _aten.view.default,
            2,
            what,
        )
        _require_index(view.args[1], [query, _GROUPS * _HEAD_DIM], what)
        q8 = operand(
            operand(view.args[0], _aten.view.dtype, what, torch.uint8),
            _convert,
            what,
            torch.float8_e4m3fn,
        )
        # q8 = (blocks * inv_scale[:, :, None]).clamp(-448.0, 448.0)
        scaled = operand(
            operand(q8, _aten.clamp_max.default, what, 448.0),
            _aten.clamp_min.default,
            what,
            -448.0,
        )
        # s3[tile_m, kvh, :] = (e + 127).to(torch.uint8)
        what = "the MXFP8 scales"
        e = operand(
            operand(
                self.stored(scales_store, "mx_scales", index, what),
                _convert,
                what,
                torch.uint8,
            ),
            _aten.add.Tensor,
            what,
            127,
        )
        # e = torch.clamp(torch.where(biased == 0, -127, e0), -127, 127)
        chosen = operand(
            operand(e, _aten.clamp_max.default, what, 127),
            _aten.clamp_min.default,
            what,
            -127,
        )
        zero_test, floor, e0 = node_calling(chosen, _aten.where.self, 3, what).args
        biased = operand(zero_test, _aten.eq.Scalar, what, 0)
        _scalar_tensor(floor, -127, torch.int32, what)
        # biased = (bits >> 23) & 255
        bits = operand(
            operand(biased, _aten.bitwise_and.Scalar, what, 255),
            _aten.__rshift__.Scalar,
            what,
            23,
        )
        # e0 = biased - 127 + ((bits & 8388607) != 0).to(torch.int32)
        for unbiased, round_up in _commuted(e0, _aten.add.Tensor, what):
            try:
                require_same(
                    operand(unbiased, _aten.sub.Tensor, what, 127), biased, what
                )
                mantissa = operand(
                    operand(round_up, _convert, what, torch.int32),
                    _aten.ne.Scalar,
                    what,
                    0,
                )
                require_same(
                    operand(mantissa, _aten.bitwise_and.Scalar, what, 8388607),
                    bits,
                    what,
                )
                break
            except MatchFailure:
                continue
        else:
            raise MatchFailure(what)
        # bits = (torch.amax(torch.abs(blocks), -1) * (1.0 / 448.0)).view(torch.int32)
        ratio = operand(
            operand(bits, _aten.view.dtype, what, torch.int32),
            _aten.mul.Tensor,
            what,
            1.0 / 448.0,
        )
        blocks = operand(
            operand(ratio, _aten.amax.default, what, [-1]), _aten.abs.default, what
        )
        # inv_scale = ((torch.clamp(-e, -126, 127) + 127) << 23).view(torch.float32)
        what = "the MXFP8 inverse scales"
        for value, inverse in _commuted(scaled, _aten.mul.Tensor, what):
            try:
                require_same(value, blocks, what)
                shifted = operand(
                    _subscript(inverse, [_ALL, _ALL, None], what),
                    _aten.view.dtype,
                    what,
                    torch.float32,
                )
                clamped = operand(
                    operand(shifted, _aten.__lshift__.Scalar, what, 23),
                    _aten.add.Tensor,
                    what,
                    127,
                )
                negated = operand(
                    operand(clamped, _aten.clamp_max.default, what, 127),
                    _aten.clamp_min.default,
                    what,
                    -126,
                )
                require_same(operand(negated, _aten.neg.default, what), e, what)
                break
            except MatchFailure:
                continue
        else:
            raise MatchFailure(what)
        # blocks = y.to(torch.float32).reshape(bm, groups * d // 32, 32)
        what = "the gated output"
        view = node_calling(blocks, _aten.view.default, 2, what)
        _require_index(view.args[1], [query, _GROUPS * _HEAD_DIM // 32, 32], what)
        product = operand(
            operand(view.args[0], _convert, what, torch.float32),
            _convert,
            what,
            torch.bfloat16,
        )
        # y = (sg.to(torch.float32) * o.permute(1, 0, 2).to(torch.float32)).to(torch.bfloat16)
        for gate, attention in _commuted(product, _aten.mul.Tensor, what):
            try:
                o = operand(
                    operand(attention, _convert, what, torch.float32),
                    _aten.permute.default,
                    what,
                    [1, 0, 2],
                )
                # sg = torch.sigmoid(g4[tile_m, kvh, :, :].to(torch.float32)).to(torch.bfloat16)
                sigmoid = operand(
                    operand(gate, _convert, what, torch.float32),
                    _convert,
                    what,
                    torch.bfloat16,
                )
                raw = operand(
                    operand(sigmoid, _aten.sigmoid.default, what),
                    _convert,
                    what,
                    torch.float32,
                )
                self.load(raw, "gate", [query, kv_head, _ALL, _ALL], what)
                return o
            except MatchFailure:
                continue
        raise MatchFailure(what)


def _prove_source(device_ir: DeviceIR) -> tuple[_Proof, bool, bool]:
    """``(proof, sliding, gated)`` when ``device_ir`` is the device IR of ``nvfp4_kv_prefill_attention`` or of
    ``nvfp4_kv_prefill_attention_gate_mxfp8``, op for op as they spell it, for either layer kind; else raises
    ``MatchFailure`` naming the value that differs.

    It allows only what changes no value: aliases and masking (``fx_matcher.through``: the plan computes no padded
    lane, and every reduction the source masks runs over keys, whose padded lanes the visibility mask already sets
    to -inf) and the operand order of a product, a sum, a maximum or a conjunction.  The kernel's only side effects
    are its output stores, in the root, and every other impure node (``fx_side_effects.is_impure_node``) declines
    the proof."""
    proof = _Proof(device_ir)
    roots = [g for g in device_ir.graphs if isinstance(g, RootGraphInfo)]
    loops = [g for g in device_ir.graphs if isinstance(g, ForLoopGraphInfo)]
    if len(roots) != 1 or len(loops) != 1 or len(loops[0].block_ids) != 1:
        raise MatchFailure("the graphs: the root and one KV loop")
    root, loop = roots[0], loops[0]
    stores = [n for n in root.graph.nodes if is_call(n, _STORE)]
    # The kernel's only effects: its output stores, and the KV loop's call and the phis of its results (the plan
    # replaces the whole root).
    allowed = {
        *stores,
        *(
            n
            for n in root.graph.nodes
            if is_call(n, _tracing_ops._for_loop, _tracing_ops._phi)
        ),
    }
    if (
        len(stores) not in (1, 2)
        or any(
            n.op == "call_function" and is_impure_node(n) and n not in allowed
            for info in (root, loop)
            for n in info.graph.nodes
        )
        or root.graph.output_node().args[0] is not None
    ):
        raise MatchFailure("the side effects")
    gated = len(stores) == 2
    head_block, query_block = proof.grid
    # kvh = tile_h.begin; the query tile's block size names tile_m in an index
    what = "the output"
    if gated:
        store_index = stores[0].args[1]
        if not (isinstance(store_index, list) and len(store_index) == 3):
            raise MatchFailure(what)
        query = proof.block_size(store_index[0], query_block, what)
        kv_head = node_calling(store_index[1], tile_ops.tile_begin, 1, what)
        proof.block_size(kv_head.args[0], head_block, what)
        o = proof.gated_epilogue(stores, kv_head, query)
    else:
        store_index = stores[0].args[1]
        if not (isinstance(store_index, list) and len(store_index) == 4):
            raise MatchFailure(what)
        kv_head = node_calling(store_index[0], tile_ops.tile_begin, 1, what)
        proof.block_size(kv_head.args[0], head_block, what)
        query = proof.block_size(store_index[2], query_block, what)
        # o4[kvh, :, tile_m, :] = ...
        o = proof.stored(stores[0], "out", [kv_head, _ALL, query, _ALL], what)
    acc_out, l_out = proof.attention_output(o, query, what)
    # acc and l come out of the one KV loop: (m, l, acc) = loop(start, end, q16, qpos, m, l, acc)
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
        and len(args) == 7
    ):
        raise MatchFailure(what)
    start, stop, q16, qpos, m_init, l_init, acc_init = args
    require_same(begin[0], start, what)
    require_same(end[0], stop, what)
    require_same(inits[0], acc_init, what)
    require_same(inits[1], l_init, what)
    # m_i, l_i, acc = hl.full([groups * bm], -inf), hl.zeros([groups * bm]), hl.zeros([groups * bm, d])
    what = "the softmax state"
    shape = node_calling(m_init, creation_ops.full, 4, what).args[0]
    if not (isinstance(shape, list) and len(shape) == 1):
        raise MatchFailure(what)
    rows = node_calling(shape[0], operator.mul, 2, what)
    if not same_constant(rows.args[0], _GROUPS):
        raise MatchFailure(what)
    require_same(rows.args[1], query, what)
    _full(m_init, [rows], float("-inf"), what)
    _full(l_init, [rows], 0.0, what)
    _full(acc_init, [rows, _HEAD_DIM], 0.0, what)
    # q16 = q4[kvh, :, tile_m, :].to(torch.float16).reshape(groups * bm, d)
    what = "the queries"
    view = node_calling(q16, _aten.view.default, 2, what)
    _require_index(view.args[1], [rows, _HEAD_DIM], what)
    proof.load(
        operand(view.args[0], _convert, what, torch.float16),
        "q",
        [kv_head, _ALL, query, _ALL],
        what,
    )
    # kv_len = pos[0]; q_offset = pos[1]; qpos = q_offset + tile_m.index
    what = "the query positions"
    for offset, index in _commuted(qpos, _aten.add.Tensor, what):
        try:
            proof.load(offset, "pos", [1], what)
            require_same(
                node_calling(index, tile_ops.tile_index, 1, what).args[0], query, what
            )
            q_offset = through(offset)
            break
        except MatchFailure:
            continue
    else:
        raise MatchFailure(what)
    # end = torch.minimum(q_offset + tile_m.begin + tile_m.block_size, kv_len); kv_len clamped to lk on a flat cache
    what = "the key range"

    def first_query(value: object) -> None:
        for offset, begin_ in _commuted(value, _aten.add.Tensor, what):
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
    for last, bound in _commuted(stop, _aten.minimum.default, what):
        try:
            for first, size in _commuted(last, _aten.add.Tensor, what):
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
    sliding = not is_call(through(kv_len), _aten.clamp_max.default)
    if sliding:
        proof.load(kv_len, "pos", [0], what)
        # start = torch.clamp(torch.maximum(q_offset + tile_m.begin - window + 1, kv_len - lk), min=0)
        oldest = operand(start, _aten.clamp_min.default, what, 0)
        for window_start, ring_start in _commuted(oldest, _aten.maximum.default, what):
            try:
                shifted = node_calling(
                    operand(window_start, _aten.add.Tensor, what, 1),
                    _aten.sub.Tensor,
                    2,
                    what,
                )
                first_query(shifted.args[0])
                proof.constant(shifted.args[1], "W", what)
                kept = node_calling(ring_start, _aten.sub.Tensor, 2, what)
                require_same(kept.args[0], kv_len, what)
                proof.constant(kept.args[1], "LK", what)
                break
            except MatchFailure:
                continue
        else:
            raise MatchFailure(what)
    else:
        clamp = node_calling(kv_len, _aten.clamp_max.default, 2, what)
        proof.load(clamp.args[0], "pos", [0], what)
        proof.constant(clamp.args[1], "LK", what)
        # start = torch.zeros_like(end)
        zeros = through(start)
        if not (
            is_call(zeros, _aten.full.default)
            and cast("torch.fx.Node", zeros).args[:2] == ([], 0)
            and cast("torch.fx.Node", zeros).kwargs.get("dtype") == torch.int32
        ):
            raise MatchFailure(what)
    proof.kv_loop(loop, kv_head, sliding)
    if sliding and proof.constants.get("W", 0) <= 0:
        raise MatchFailure("the window")
    return proof, sliding, gated


@dataclasses.dataclass(frozen=True)
class Nvfp4AttentionMatch:
    q: torch.Tensor  # [Hkv, G, Lq, D] bf16 view of q [Hq, Lq, D]
    kq: torch.Tensor
    ks: torch.Tensor
    kg: torch.Tensor
    vq: torch.Tensor
    vs: torch.Tensor
    vg: torch.Tensor
    out: (
        torch.Tensor | None
    )  # [Hkv, G, Lq, D] bf16 view of the output (None: the gated MXFP8 epilogue)
    pos: torch.Tensor  # int32 [2]: kv_len, q_offset (read at run time)
    # the score scale F (log2(e) included), a scalar argument of the launch
    scale: torch.SymFloat
    window: int  # 0: global layer (flat cache)
    lk: int
    hkv: int
    lq: int
    # The gated MXFP8 epilogue: the gate [Lq, Hkv, G, D] bf16 view with rows ``gate_stride`` elements apart, the
    # MXFP8 codes [Lq, Hkv, G * D] and scales [Lq, Hkv, G * D / 32] uint8 views.
    gate: torch.Tensor | None = None
    mx_codes: torch.Tensor | None = None
    mx_scales: torch.Tensor | None = None
    gate_stride: int = 0

    def tensors(self) -> dict[str, torch.Tensor]:
        """The match's tensors by role."""
        return {
            field.name: value
            for field in dataclasses.fields(self)
            if isinstance(value := getattr(self, field.name), torch.Tensor)
        }


def match_nvfp4_attention_sm120(device_ir: DeviceIR) -> Nvfp4AttentionMatch | None:
    env = CompileEnvironment.current()
    capability = env.config_spec.target_device_capability
    if (
        capability is None
        or capability[0] != 12
        or len(device_ir.root_ids) != 1
        or len(device_ir.grid_block_ids) != 1
        or len(device_ir.grid_block_ids[0]) != 2  # kv heads x query positions
        or len(device_ir.graphs) != 2  # the KV loop and the root
    ):
        return None
    try:
        proof, sliding, gated = _prove_source(device_ir)
    except MatchFailure as error:
        log.debug("not the attention source: %s", error)
        return None
    roles = _GATE_ROLES if gated else _ROLES
    assert set(proof.tensors) == set(roles) and proof.scale is not None
    scale = proof.scale.meta["val"]
    t = {role: cast("torch.Tensor", proof.tensors[role].meta["val"]) for role in roles}
    resolve = _metadata_resolver(env)

    def shape(x: torch.Tensor) -> tuple[int | None, ...]:
        return tuple(resolve(s) for s in x.shape)

    def contiguous(x: torch.Tensor) -> bool:
        expect, strides = 1, [resolve(s) for s in x.stride()]
        for size, stride in zip(reversed(shape(x)), reversed(strides), strict=True):
            if size is None or (size != 1 and stride != expect):
                return False
            expect *= size
        return True

    qs = shape(t["q"])
    if (
        len(qs) != 4
        or None in qs
        or qs[1] != _GROUPS
        or qs[3] != _HEAD_DIM
        or (not gated and shape(t["out"]) != qs)
    ):
        return None
    hkv, groups, lq, d = cast("tuple[int, int, int, int]", qs)
    if lq <= 0 or lq % 8:
        return None
    if hkv > _MAX_KV_HEADS:
        log.debug("%d kv heads exceed the launch's grid Y", hkv)
        return None
    lk = resolve(t["kq"].shape[1])
    if lk is None or lk >= _MAX_RING:
        return None
    expect: dict[str, tuple[int, ...]] = {
        "kq": (hkv, lk, d // 2), "ks": (hkv, lk, d // 16), "kg": (hkv, lk), "vq": (hkv, lk, d // 2),
        "vs": (hkv, lk, d // 16), "vg": (hkv, lk), "pos": (2,)}  # fmt: skip
    dtypes = {"kq": torch.uint8, "ks": torch.uint8, "kg": torch.float32, "vq": torch.uint8, "vs": torch.uint8,
              "vg": torch.float32, "q": torch.bfloat16, "out": torch.bfloat16, "pos": torch.int32,
              "gate": torch.bfloat16, "mx_codes": torch.uint8, "mx_scales": torch.uint8}  # fmt: skip
    if gated:
        expect.update(
            gate=(lq, hkv, groups, d),
            mx_codes=(lq, hkv, groups * d),
            mx_scales=(lq, hkv, groups * d // 32),
        )
    if any(shape(t[r]) != s for r, s in expect.items()) or any(
        t[r].dtype != dtypes[r] for r in roles
    ):
        log.debug("tensor shapes or dtypes differ")
        return None
    if not all(contiguous(x) for r, x in t.items() if r != "gate"):
        log.debug("non-contiguous tensor")
        return None
    gate_stride = 0
    if gated:
        # the gate's rows may be apart (a view of a fused projection); within a row it is dense, and every
        # row starts 16-byte aligned like its base (the launcher stages a misaligned base)
        gate_stride = resolve(t["gate"].stride()[0]) or 0
        if (
            not contiguous(t["gate"][0])
            or gate_stride < hkv * groups * d
            or gate_stride % 8
            or gate_stride >= _MAX_GATE_STRIDE
        ):
            log.debug("gate rows not dense, 16-byte aligned rows")
            return None
    # The root grid: kv heads x query positions from 0, one kv head per program (``kvh = tile_h.begin``).
    head_axis, query_axis = device_ir.grid_block_ids[0]
    head_block = env.block_sizes[head_axis]
    if (
        not root_grid_origin_is_canonical(device_ir)
        or not isinstance(head_block.block_size_source, FixedBlockSizeSource)
        or head_block.block_size_source.value != 1
        or resolve(head_block.numel) != hkv
        or resolve(env.block_sizes[query_axis].numel) != lq
    ):
        log.debug("root grid is not [Hkv, Lq] with one kv head per program")
        return None
    window = proof.constants.get("W", 0)
    if proof.constants["LK"] != lk or sliding != (window > 0):
        log.debug("constants %s inconsistent with lk=%d", proof.constants, lk)
        return None
    return Nvfp4AttentionMatch(t["q"], t["kq"], t["ks"], t["kg"], t["vq"], t["vs"], t["vg"], t.get("out"), t["pos"],
                               scale, window, lk, hkv, lq, t.get("gate"), t.get("mx_codes"), t.get("mx_scales"),
                               gate_stride)  # fmt: skip


def _private_outputs(match: Nvfp4AttentionMatch, *, bound: bool) -> bool:
    """Every output (``_OUTPUT_ROLES``) is a fresh host allocation or a kernel argument, with storage proven disjoint
    from every other tensor of the match: the runtime's warps store their rows while other warps still read the
    inputs (the rule of ``sm120_block_scaled_plan.bindable_tensors``; the inputs are views of kernel arguments,
    which the runtime only reads).  The source's ``torch.empty_like(q)`` is fresh.  ``bound=False`` is the expose
    step: for an output that is a kernel argument it registers the storage-overlap fact the bound kernel keys (a
    fresh one is disjoint without it) and reads its live value."""
    env = CompileEnvironment.current()
    tensors = match.tensors()
    outputs = [role for role in _OUTPUT_ROLES if role in tensors]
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


def expose_nvfp4_attention_sm120(device_ir: DeviceIR) -> bool:
    env = CompileEnvironment.current()
    match = match_nvfp4_attention_sm120(device_ir)
    if match is not None and not _private_outputs(match, bound=False):
        log.debug(
            "an output is not a fresh allocation or argument disjoint from the inputs"
        )
        match = None
    cute_env_state(env).nvfp4_attention_match = match
    if match is None:
        return False
    env.config_spec.cute_nvfp4_attention_available = True
    return True


@dataclasses.dataclass(frozen=True)
class Nvfp4AttentionPlan:
    root_graph_id: int
    match: Nvfp4AttentionMatch
    bn: int
    rev: bool
    warps: int
    # ``Settings.fast_math``: exp2 may flush results below the normal fp32 range (``ex2.approx.ftz``)
    fast_math: bool


def plan_nvfp4_attention_sm120(
    graphs: Sequence[GraphInfo],
) -> Nvfp4AttentionPlan | None:
    """The whole-root plan of a proved attention, when the binding's exact input sizes and strides hold in every
    call (``env.exact_input_metadata_holds()``: the proof read them); else None.  The generic lowering cannot
    compile the kernel (its scale broadcast binds one block id to two axes), so a proved kernel bound without
    exact input metadata does not compile.  The launcher stages an operand whose base is not 16-byte aligned
    (``STAGED_PLAN_OPERANDS``) for the runtime's vector accesses."""
    env, df = CompileEnvironment.current(), DeviceFunction.current()
    match = cute_env_state(env).nvfp4_attention_match
    if (
        match is None
        or not env.exact_input_metadata_holds()
        or not _private_outputs(match, bound=True)
    ):
        return None
    roots = [g for g in graphs if isinstance(g, RootGraphInfo)]
    if len(roots) != 1:
        return None
    choices = NVFP4_ATTENTION_CHOICES
    return Nvfp4AttentionPlan(
        roots[0].graph_id,
        match,
        cast(
            "int", df.config.get("cute_nvfp4_attn_bn", choices["cute_nvfp4_attn_bn"][0])
        ),
        cast(
            "bool",
            df.config.get("cute_nvfp4_attn_rev", choices["cute_nvfp4_attn_rev"][0]),
        ),
        cast(
            "int",
            df.config.get("cute_nvfp4_attn_warps", choices["cute_nvfp4_attn_warps"][0]),
        ),
        env.settings.fast_math,
    )


def codegen_nvfp4_attention(cg: GenerateAST) -> bool:
    df = cg.device_function
    plan = df.cute_state.root_plans.nvfp4_attention_plan
    if (
        plan is None
        or cg.current_root_graph_info is None
        or cg.current_root_graph_info.graph_id != plan.root_graph_id
    ):
        return False
    m = plan.match
    wrapper: dict[str, object] = {"kind": NVFP4_ATTENTION_KIND}
    tensors = {
        "q": m.q,
        "kq": m.kq,
        "ks": m.ks,
        "kg": m.kg,
        "vq": m.vq,
        "vs": m.vs,
        "vg": m.vg,
        "out": m.out,
        "pos": m.pos,
        "gate": m.gate,
        "mx_codes": m.mx_codes,
        "mx_scales": m.mx_scales,
    }
    tensors = {role: tensor for role, tensor in tensors.items() if tensor is not None}
    for role, tensor in tensors.items():
        wrapper[f"attn_{role}_name"] = df.tensor_arg(tensor).name
    # F is a symbol (``match_nvfp4_attention_sm120``), so its expression is the launch argument's name
    wrapper["attn_scale_name"] = df.literal_expr(m.scale)
    wrapper.update(window=m.window, lk=m.lk, hkv=m.hkv, lq=m.lq, bn=plan.bn, rev=plan.rev, warps=plan.warps,
                   fast_math=plan.fast_math, gate_stride=m.gate_stride)  # fmt: skip
    codegen_state = cute_codegen_state(cg)
    codegen_state.wrapper_plans.append(wrapper)
    df.placeholder_args.update(
        cast("str", wrapper[f"attn_{role}_name"]) for role in (*tensors, "scale")
    )
    df.preamble = []
    df.body = [ast.Pass()]
    codegen_state.declare_matmul()
    return True


__all__ = [
    "NVFP4_ATTENTION_CHOICES",
    "codegen_nvfp4_attention",
    "expose_nvfp4_attention_sm120",
    "match_nvfp4_attention_sm120",
    "plan_nvfp4_attention_sm120",
]
