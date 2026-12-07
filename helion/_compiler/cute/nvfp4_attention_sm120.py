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
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import cast

import torch

from ...language import matmul_ops
from ...language import memory_ops
from ...language import tile_ops
from ...language import view_ops
from ..compile_environment import CompileEnvironment
from ..device_function import DeviceFunction
from ..device_ir import RootGraphInfo
from .analysis.match_common import MatchFailure
from .block_scaled_mma import _metadata_resolver
from .fx_matcher import node_calling
from .fx_matcher import operand
from .fx_matcher import require_same
from .fx_matcher import same_constant
from .fx_matcher import through
from .kv_attention_proof import ALL as _ALL
from .kv_attention_proof import CONVERT as _convert
from .kv_attention_proof import KvAttentionProof
from .kv_attention_proof import canonical_kv_grid
from .kv_attention_proof import commuted as _commuted
from .kv_attention_proof import contiguous
from .kv_attention_proof import expanded as _expanded
from .kv_attention_proof import kv_attention_candidate
from .kv_attention_proof import private_outputs
from .kv_attention_proof import require_index as _require_index
from .kv_attention_proof import scalar_tensor as _scalar_tensor
from .kv_attention_proof import subscript as _subscript
from .nvfp4_attention_config import NVFP4_ATTENTION_CHOICES
from .state import cute_codegen_state
from .state import cute_env_state

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..device_ir import DeviceIR
    from ..device_ir import GraphInfo
    from ..generate_ast import GenerateAST

log = logging.getLogger(__name__)
_aten = torch.ops.aten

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


class _Proof(KvAttentionProof):
    """The structural proof of an NVFP4-KV attention source (``_prove_source``): ``KvAttentionProof``'s form with
    fp16 queries and probabilities, the NVFP4 decodes of the K and V tiles, the per-key K scale in the scores, the
    positions ``pos = [kv_len, q_offset]`` and, for the gated source, the gated MXFP8 epilogue."""

    QUERY_DTYPE = torch.float16
    PROBABILITY_DTYPE = torch.float16
    STORES = (1, 2)

    def __init__(self, device_ir: DeviceIR) -> None:
        super().__init__(device_ir)
        self.row: _KvRow | None = None
        self.gated = False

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
        head = self.kv_head_of(index[0], "the kv head")
        slot = through(index[1])
        self.key_slot(slot)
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

    def scores(self, value: object, what: str) -> None:
        """``value = hl.dot(q16, k16.T, out_dtype=torch.float32) * (gk * scale)[None, :]``: the scores of the decoded
        K tile, scaled per key by its row scale ``kg`` and the score scale."""
        for dot_node, key_scale in _commuted(value, _aten.mul.Tensor, what):
            try:
                q16, kt, acc, out_dtype = node_calling(
                    dot_node, matmul_ops.dot, 4, what
                ).args
                if acc is not None or out_dtype != torch.float32:
                    raise MatchFailure(what)
                self.carried(q16, "q", what)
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
                return
            except MatchFailure:
                continue
        raise MatchFailure(what)

    def value_tile(self, value: object, what: str) -> None:
        """``value`` is the decoded V tile, its block scales ``vs16 = (vsf * gv[:, None]).to(torch.float16)
        .to(torch.float32)``."""
        vs16 = self.decoded_tile(value, "vq", what)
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
                return
            except MatchFailure:
                continue
        raise MatchFailure(what)

    # ---- the root
    def query_offset(self, value: object, what: str) -> None:
        """``q_offset = pos[1]``."""
        self.load(value, "pos", [1], what)

    def kv_end(self, value: object, what: str) -> None:
        """``kv_len = pos[0]``."""
        self.load(value, "pos", [0], what)

    def output(
        self, stores: Sequence[torch.fx.Node], head_block: int, query_block: int
    ) -> tuple[object, torch.fx.Node, torch.fx.Node]:
        """The plain source's output store, or the gated source's two (``gated_epilogue``)."""
        if len(stores) != 2:
            return super().output(stores, head_block, query_block)
        self.gated = True
        what = "the output"
        store_index = stores[0].args[1]
        if not (isinstance(store_index, list) and len(store_index) == 3):
            raise MatchFailure(what)
        query = self.block_size(store_index[0], query_block, what)
        kv_head = node_calling(store_index[1], tile_ops.tile_begin, 1, what)
        self.block_size(kv_head.args[0], head_block, what)
        return self.gated_epilogue(stores, kv_head, query), kv_head, query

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
    ``MatchFailure`` naming the value that differs (``KvAttentionProof.prove``).

    It allows only what changes no value: aliases and masking (``fx_matcher.through``: the plan computes no padded
    lane, and every reduction the source masks runs over keys, whose padded lanes the visibility mask already sets
    to -inf) and the operand order of a product, a sum, a maximum or a conjunction.  The kernel's only side effects
    are its output stores, in the root, and every other impure node (``fx_side_effects.is_impure_node``) declines
    the proof."""
    proof = _Proof(device_ir)
    sliding = proof.prove(device_ir)
    return proof, sliding, proof.gated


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
    if not kv_attention_candidate(device_ir):
        return None
    try:
        proof, sliding, gated = _prove_source(device_ir)
    except MatchFailure as error:
        log.debug("not the attention source: %s", error)
        return None
    roles = _GATE_ROLES if gated else _ROLES
    assert set(proof.tensors) == set(roles) and proof.scale is not None
    scale = cast("torch.fx.Node", proof.scale).meta["val"]
    t = {role: cast("torch.Tensor", proof.tensors[role].meta["val"]) for role in roles}
    resolve = _metadata_resolver(env)

    def shape(x: torch.Tensor) -> tuple[int | None, ...]:
        return tuple(resolve(s) for s in x.shape)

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
    if not all(contiguous(x, resolve) for r, x in t.items() if r != "gate"):
        log.debug("non-contiguous tensor")
        return None
    gate_stride = 0
    if gated:
        # the gate's rows may be apart (a view of a fused projection); within a row it is dense, and every
        # row starts 16-byte aligned like its base (the launcher stages a misaligned base)
        gate_stride = resolve(t["gate"].stride()[0]) or 0
        if (
            not contiguous(t["gate"][0], resolve)
            or gate_stride < hkv * groups * d
            or gate_stride % 8
            or gate_stride >= _MAX_GATE_STRIDE
        ):
            log.debug("gate rows not dense, 16-byte aligned rows")
            return None
    # The root grid: kv heads x query positions from 0, one kv head per program (``kvh = tile_h.begin``).
    if not canonical_kv_grid(device_ir, hkv, lq, resolve):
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
    """Every output (``_OUTPUT_ROLES``) is a fresh host allocation (the source's ``torch.empty_like(q)`` /
    ``torch.empty``) or a kernel argument, with storage proven disjoint from every other tensor of the match
    (``kv_attention_proof.private_outputs``)."""
    return private_outputs(match.tensors(), _OUTPUT_ROLES, bound=bound)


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
