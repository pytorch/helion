"""CuTe prefill attention over a BF16 KV pool: proof of the Helion source and the whole-root plan.

Proves the GQA-packed prefill attention of a packed step of sequences over a KV pool in the batched-sequence layout of
ExecuTorch's off-graph KV cache, the kernel ``helion._testing.bf16_kv_attention.bf16_kv_prefill_attention`` (one
program owns one kv head, one segment and a tile of its query positions for all ``G = H_q / H_kv`` q heads).  The
segments come at run time from the rows ``(q_start, q_len, col, kv_end)`` of the int32 device table ``seq_info``, so
one compiled kernel serves every chunk of a prefill and every packing of sequences into a step:

    row(key)  = slot * C + col;  slot = key % LK on a sliding layer's ring, key on a global layer's flat history
    K, V      = k[row, h, :], v[row, h, :]  (bf16 as stored: the storage [LK, C, H_kv, D] viewed [LK * C, H_kv, D])
    S         = (q @ K^T) * F      F: a float scalar of the call or a float constant of the source (log2(e)
                                    folded in by the source)
    qpos      = kv_end - q_len + r;  visible = key <= qpos & key < kv_len & r < q_len [& key > qpos - window]
    kv_len    = kv_end, clamped to LK on a global layer
    online exp2 softmax over the visible keys (m, l, acc recurrences), P rounded to bf16 for the PV product,
    out[q_start + r] = bf16(acc * (l > 0 ? 1/l : 0)) for r < q_len; the rows no segment covers zero (the source's
    ``torch.zeros_like(q)``)

These are the semantics of ExecuTorch's ``triton::sdpa_varlen`` on BF16 storage (causal, the per-query window, every
storage row backed, segments of disjoint rows), whose math is the same: bf16 operands, fp32 scores and softmax, bf16
probabilities.  The source's earlier spelling, which serves the first row of ``seq_info`` only, as a step of one
sequence that starts at query row 0, over a root grid ``[H_kv, Lq]`` (its rows past ``q_len`` written with zeros), is
proved and planned too (``KvAttentionProof``'s unsegmented form).  The plan computes each query row over exactly its
visible keys: for finite K and V that is the source's value, while for a non-finite V value the source, whose PV dot
spans its query tile's key range with p = 0 for the keys a row does not see, may give NaN in a row that does not see
that key.

The proof is ``kv_attention_proof.KvAttentionProof``'s structural FX matcher with this format's steps: plain BF16
loads of the K and V rows of the pool (the row ``slot * C + col`` with ``col`` a load of ``seq_info``, ``C`` the
storage's columns, an integer constant of the source), the scores scaled by one float (the call's scalar, or a finite
float constant of the source: the tensor-only form, whose launch then passes the constant's value), the positions as
loads of ``seq_info`` and the rows of the segment (``r < q_len``) in the mask.  The root grid must cover
exactly ``[H_kv, S, Lq]`` (``[H_kv, Lq]`` in the earlier spelling) from 0 with one kv head and one segment per
program, and the output must be a fresh allocation (the source's ``torch.zeros_like(q)``) or a kernel argument, its
storage disjoint from the inputs'.  The plan then replaces the root
with one launch of the standalone CuTe-DSL kernel (``bf16_kv_attention_runtime``): mma.sync bf16 with the 16 q
heads of a kv head as the M rows, one query position per warp, the K and V rows of a CTA's positions' key blocks
staged through shared memory, each row computed over exactly its visible keys.

Limits of the runtime, checked by the matcher: ``G = H_q / H_kv = 16``, head dim 128, ``LK * C`` below 2^31 (the
source's int32 pool row ``slot * C + col`` does not overflow; the runtime's byte offsets are 64-bit), and:

- with ``static_shapes=True`` (a launch per query length), ``Lq`` a multiple of 8, ``(U + 3 * min(64, U)) * H_kv``
  below 2^31 with ``U = Lq / 4 + S - 1`` position groups (``Lq / 4`` for the one-segment spelling; the most CTAs
  of the launch's one-dimensional grid at any knob setting: 4 warps and the largest tail split; head and byte
  offsets are 64-bit) and every tensor contiguous, the binding's exact input metadata held;
- with ``static_shapes=False``, a query under 2^31 elements, which bounds ``Lq`` and the grid. An int32 binding
  can also take a fixed length at run time. With int64 indexing the runtime-length plan requires automatic
  indexing, a symbolic length and per-call facts; a fixed length falls back to the static plan. The pool's,
  ``seq_info``'s and the query's head-dim layouts are the source's specializations. The output must be fresh;
  the query and output need a unit head-dim stride and a kv-head stride 16 times their q-head stride. The launch
  takes ``Lq`` and their q-head and row strides as arguments (``_dynamic_layout_keyed``).

The plan also serves the source's layout-agnostic spelling, ``bf16_kv_varlen_prefill_attention`` (and its one-segment
form): each field of a segment a load ``<vector>[seg]`` of its own int32 vector (``q_start``, ``q_len``, ``kv_len``,
``kv_base``; any stride below 2^31, which the launch bakes: a runtime passes its table's columns as they are), the pool
row ``kv_base + slot * stride`` with the row stride ``kv_stride[0]`` loaded at run time, the storage seen as flat
``[slots, H_kv, D]`` rows (``slots`` below 2^31), and the key range of a window and a ring each on its own (``slot = key
% LK`` with a ring, ``key`` without; no clamp of ``kv_len``).  The ``seq_info`` spelling is its special case (``kv_base
= col``, ``stride = C``, a sliding layer's ring of ``LK`` rows), and both take one launch: the runtime reads the table's
columns at their offsets and multiplies by the constant ``C``, or reads the vectors at their strides and the stride from
memory, the arithmetic otherwise the same, so on a storage whose row stride is its declared columns the two give the
same bits.  A storage whose physical row pitch is narrower than its declared columns (a runtime that allocates fewer
columns than it declares) is served by passing that pitch as the row stride.  The q4_gs32_zpf16 and NVFP4 spellings
below have varlen forms of their own (``q4_kv_varlen_prefill_attention``, ``nvfp4_pool_varlen_prefill_attention``: flat
history, no window or ring).

The plan also serves a global layer's q4_gs32_zpf16 pool: ``helion._testing.q4_kv_attention.q4_kv_prefill_attention``
is the segmented source over a flat history with each K and V tile decoded from the pool's packed rows
(``q4_gs32_zpf16_proof.decoded_tile``, proved by ``_Q4Proof``), the codes, scales and offsets the source's views of two
``uint8 [LK, C, Hkv, D/2 + D/8]`` storage inputs (``_q4_layout_holds``).  Its match has ``kv_format``
``KV_FORMAT_Q4_GS32_ZPF16``, the codes views as ``k`` and ``v`` and the scales and offsets views beside them; its
launch takes the codes views only, reads each row's pairs 64 bytes past its codes, and decodes each block's packed
rows into the BF16 tiles the compute reads (``bf16_kv_attention_runtime``'s ``Q4``), the values the rows hold,
bit for bit, so the output is the BF16 plan's over the decoded pool.  A binding keys the views' sizes and strides, not
their storage offsets: the generated host code checks, before every launch, that the scales and offsets views start
where the launch reads the pairs, and stages a storage whose codes are not 16-byte aligned whole
(``helion.runtime.cute.q4_kv_views``, ``_check_q4_kv_views_in_host_code``), into host variables of the compiler's
own.  The scales and offsets views are not
launch operands, so a caller that lowers the call into a graph (ExecuTorch) computes no dtype view there.
``q4_kv_attention.plan_q4_kv_attention`` is that plan.

It serves a global layer's NVFP4 pool the same way (``kv_format`` ``KV_FORMAT_NVFP4``):
``helion._testing.nvfp4_pool_attention.nvfp4_pool_prefill_attention`` decodes each tile from ``uint8 [LK, C, Hkv,
D/2 + D/16]`` rows, D/2 bytes of E2M1 codes then D/16 E4M3 scales (``nvfp4_pool_proof.decoded_tile``, proved by
``_Nvfp4Proof``); the match has the codes views as ``k`` and ``v`` and the float8_e4m3fn scales views as ``ks`` and
``vs``; the launch reads each row's scales 64 bytes past its codes, in 8-byte packets (a row's kv heads lie 72 bytes
apart), and the host code checks the four views (``checked_nvfp4_kv_views``).
``nvfp4_pool_attention.plan_nvfp4_pool_attention`` is that plan.

The caller keeps the positions below 2^30, ``col`` in ``[0, C)``, every segment's rows ``[q_start, q_start + q_len)``
within ``[0, Lq)`` and disjoint from the others' (``sdpa_varlen``'s contract: the runtime writes such a ``seq_info``),
and, in the varlen spelling, ``kv_base`` and the row stride non-negative and every row a visible key reads, ``kv_base +
slot * stride``, within the flat view (as the source's loads require): then ``slot * stride``, which the runtime
computes in int32 as the source does, is below 2^31 too.
Other shapes, and other spellings of the source, are not proved (the generic lowering does not compile this kernel).

Autotuner knobs (``BF16_KV_ATTENTION_CHOICES``): ``cute_bf16_kv_attn_bn`` (keys per block), ``cute_bf16_kv_attn_rev``
(newest keys first), ``cute_bf16_kv_attn_warps`` (query positions per CTA), ``cute_bf16_kv_attn_ctas`` (the CTAs
per SM the launch declares to ptxas, which caps the registers per thread) and ``cute_bf16_kv_attn_tail`` (the last
position groups of each kv head that split their keys across a CTA's warps).
"""

from __future__ import annotations

import ast
import builtins
import dataclasses
import logging
from typing import TYPE_CHECKING
from typing import TypeVar
from typing import cast

import sympy
import torch
from torch._dynamo.source import TensorProperty
from torch._dynamo.source import TensorPropertySource
from torch.multiprocessing.reductions import StorageWeakRef

from ...language import matmul_ops
from ...language import memory_ops
from ...language import tile_ops
from ..ast_extension import statement_from_string
from ..compile_environment import CompileEnvironment
from ..device_function import DeviceFunction
from ..device_ir import RootGraphInfo
from ..host_function import HostFunction
from .analysis.match_common import MatchFailure
from .bf16_kv_attention_config import BF16_KV_ATTENTION_CHOICES
from .bf16_kv_attention_config import KV_FORMAT_BF16
from .bf16_kv_attention_config import KV_FORMAT_NVFP4
from .bf16_kv_attention_config import KV_FORMAT_Q4_GS32_ZPF16
from .bf16_kv_attention_config import NVFP4_ROW_BYTES
from .bf16_kv_attention_config import NVFP4_SCALES_BYTES
from .bf16_kv_attention_config import Q4_PAIRS_BYTES
from .bf16_kv_attention_config import Q4_ROW_BYTES
from .bf16_kv_attention_config import SM10X_POOL_CAPABILITIES
from .bf16_kv_attention_config import bf16_kv_attention_knobs
from .block_scaled_mma import _metadata_resolver
from .fx_matcher import node_calling
from .fx_matcher import operand
from .fx_matcher import require_same
from .fx_matcher import through
from .kv_attention_proof import ALL
from .kv_attention_proof import KvAttentionProof
from .kv_attention_proof import canonical_kv_grid
from .kv_attention_proof import commuted
from .kv_attention_proof import contiguous
from .kv_attention_proof import kv_attention_candidate
from .kv_attention_proof import private_outputs
from .nvfp4_pool_proof import decoded_tile as nvfp4_decoded_tile
from .q4_gs32_zpf16_proof import decoded_tile
from .state import cute_codegen_state
from .state import cute_env_state

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Mapping
    from collections.abc import Sequence

    from torch._guards import Source
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    from ..device_ir import DeviceIR
    from ..device_ir import GraphInfo
    from ..generate_ast import GenerateAST

log = logging.getLogger(__name__)
_aten = torch.ops.aten

BF16_KV_ATTENTION_KIND = "bf16_kv_attention"
# Targets advertised to export callers. kv_attention_candidate also accepts the
# entire SM12x family. SM89 can run the BF16 pool's sm_80 instructions (cp.async,
# bf16 mma.sync and cvt.rn.bf16x2). The NVFP4 decode needs cvt.rn.f16x2.e2m1x2
# from sm_100. Keep q4_gs32_zpf16 on SM12x until its distinct packed layout and
# add.f32.f16 decode have native SM10x binding and numerical coverage.
NVFP4_POOL_CAPABILITIES = ((12, 0), *SM10X_POOL_CAPABILITIES)
PLAN_CAPABILITIES = (*NVFP4_POOL_CAPABILITIES, (8, 9))
_ROLES = ("k", "v", "q", "info", "out")
# Host tensors of the q4_gs32_zpf16 pool's spelling (``q4_kv_attention``): the codes, scales and offsets views of
# the K and V storage in place of the BF16 pool's K and V; and of the NVFP4 pool's (``nvfp4_pool_attention``):
# the codes and scales views.  ``Bf16KvAttentionMatch.kv_format`` (``KV_FORMAT_*``): the pool's storage format.
_Q4_ROLES = ("kc", "ks", "ko", "vc", "vs", "vo", "q", "info", "out")
_NVFP4_ROLES = ("kc", "ks", "vc", "vs", "q", "info", "out")
# The views each packed format's spelling takes beside the codes views, per side.
_SIDE_ROLES = {
    KV_FORMAT_Q4_GS32_ZPF16: ("ks", "ko", "vs", "vo"),
    KV_FORMAT_NVFP4: ("ks", "vs"),
}
# The varlen spelling's position vectors (int32 ``[S]``, any stride below 2^31) in place of ``info``, and its row stride
# (int32 ``[1]``); its one-segment spelling does not read ``q_start``.  ``_VARLEN_FIELDS``: the vectors in the order the
# launch takes them (``bf16_kv_attention_runtime``'s fields: q_start, q_len, kv_base, kv_len).
_VARLEN_VECTORS = ("q_start", "q_len", "kv_len", "kv_base", "kv_stride")
_VARLEN_FIELDS = ("q_start", "q_len", "kv_base", "kv_len")
# A segment's fields: their columns of the seq_info table, and the varlen spelling's vectors (roles) of them.
_TABLE_FIELDS = {"q_start": 0, "q_len": 1, "col": 2, "kv_end": 3}
_FIELD_VECTORS = {
    "q_start": "q_start",
    "q_len": "q_len",
    "col": "kv_base",
    "kv_end": "kv_len",
}
# The roles the runtime writes (``_private_outputs``).
_OUTPUT_ROLES = ("out",)
_HEAD_DIM = 128
_GROUPS = 16
# The source computes the pool row ``slot * C + col`` in int32 (the runtime's byte offsets are 64-bit).
_MAX_POOL_ROWS = 1 << 31
# The runtime launches a one-dimensional grid of (Lq / warps + 3 * min(tail, Lq / warps)) * H_kv CTAs (tail-split
# units take 4 CTAs each); CUDA caps grid X at 2^31 - 1. The matcher bounds it for every knob setting: 4 warps, the
# largest tail.
_MAX_GRID_X = (1 << 31) - 1
_INT32_MAX = (1 << 31) - 1
_MAX_TAIL = max(
    cast("int", t) for t in BF16_KV_ATTENTION_CHOICES["cute_bf16_kv_attn_tail"]
)


class _Proof(KvAttentionProof):
    """The structural proof of the BF16-KV pool attention source (``_prove_source``): ``KvAttentionProof``'s form
    with the queries as loaded, bf16 probabilities, the K and V rows of the pool, the scores scaled by the call's
    scalar or a float constant of the source, the positions of the program's segment (the root's segment, or the first
    in the unsegmented spelling) and the segment's rows in the mask.

    Two spellings of the positions and the pool rows (``varlen``): the ``seq_info`` table's, its fields loaded as
    ``seq_info[seg, f]`` and the pool row ``slot * C + col`` (``C`` an integer constant of the source, the storage's
    columns), a global layer's ``kv_len`` clamped to the storage rows; and the layout-agnostic one's
    (``bf16_kv_varlen_prefill_attention``), each field a load ``<vector>[seg]`` of its own int32 vector, the pool row
    ``kv_base[seg] + slot * kv_stride[0]`` (the row stride read at run time) and the key range of ``VARLEN_RANGE``."""

    LOOP_ARGS = ("start", "end", "col", "q", "qpos", "live", "m", "l", "acc")
    VARLEN_LOOP_ARGS = (
        "start", "end", "base", "stride", "q", "qpos", "live", "m", "l", "acc"
    )  # fmt: skip
    PROBABILITY_DTYPE = torch.bfloat16
    MASKS_ROWS = True
    CONSTANT_SCALE = True
    SEGMENTS = True

    def __init__(self, device_ir: DeviceIR, varlen: bool = False) -> None:
        super().__init__(device_ir)
        self.varlen = varlen
        self.VARLEN_RANGE = varlen
        if varlen:
            self.LOOP_ARGS = self.VARLEN_LOOP_ARGS
        # set by ``scores``: the pool row index of the KV loop's keys, and its kv head
        self.row: object = None
        self.head = cast("torch.fx.Node", None)

    def field(self, value: object, name: str, what: str) -> None:
        """``value`` is field ``name`` (``_TABLE_FIELDS``) of the program's segment: ``seq_info[seg, f]``, or the
        varlen spelling's ``<vector>[seg]`` (``seg`` 0 in the unsegmented spelling)."""
        if self.varlen:
            self.load(value, _FIELD_VECTORS[name], [self.info_row()], what)
        else:
            self.load(value, "info", [self.info_row(), _TABLE_FIELDS[name]], what)

    def pool_row(self, index: object, what: str) -> tuple[object, torch.fx.Node]:
        """``(row, head)`` of the K/V load index ``[row, kvh, :]``: ``row = slot * C + col`` (``C`` the storage's
        columns, ``col`` the carried column), or in the varlen spelling ``row = base + slot * stride`` (both carried),
        ``slot`` the key, modulo ``LK`` on a ring, ``kvh`` the root's ``tile_h.begin`` (a capture of its value)."""
        if not (isinstance(index, list) and len(index) == 3 and index[2] == ALL):
            raise MatchFailure(what)
        head = self.kv_head_of(index[1], "the kv head")
        for scaled, col in commuted(index[0], _aten.add.Tensor, what):
            try:
                self.carried(col, "base" if self.varlen else "col", what)
                for slot, columns in commuted(scaled, _aten.mul.Tensor, what):
                    try:
                        if self.varlen:
                            self.carried(columns, "stride", what)
                        else:
                            self.constant(columns, "C", what)
                        self.key_slot(through(slot))
                        break
                    except MatchFailure:
                        continue
                else:
                    raise MatchFailure(what)
                return through(index[0]), head
            except MatchFailure:
                continue
        raise MatchFailure(what)

    def scores(self, value: object, what: str) -> None:
        """``value = hl.dot(q, k.T, out_dtype=torch.float32) * F`` with ``k`` the K tile (``key_tile``)."""
        for dot_node, factor in commuted(value, _aten.mul.Tensor, what):
            try:
                q, kt, acc, out_dtype = node_calling(
                    dot_node, matmul_ops.dot, 4, what
                ).args
                if acc is not None or out_dtype != torch.float32:
                    raise MatchFailure(what)
                self.carried(q, "q", what)
                self.key_tile(
                    operand(kt, _aten.permute.default, what, [1, 0]), "the K tile"
                )
                self.score_scale(factor, what)
                return
            except MatchFailure:
                continue
        raise MatchFailure(what)

    def key_tile(self, value: object, what: str) -> None:
        """``value = k_pool[row, kvh, :]``, which sets the pool row the V tile shares."""
        k = node_calling(value, memory_ops.load, 4, what)
        self.row, self.head = self.pool_row(k.args[1], what)
        self.load(k, "k", [self.row, self.head, ALL], what)

    def value_tile(self, value: object, what: str) -> None:
        """``value = v_pool[row, kvh, :]``, the K tile's row."""
        self.load(value, "v", [self.row, self.head, ALL], what)

    def info_row(self) -> object:
        """The program's row of ``seq_info``: the root's ``tile_s.begin``, or 0 in the unsegmented spelling."""
        return 0 if self.segment_block is None else self.segment

    def segment_start(self, value: object, what: str) -> None:
        """``q_start = seq_info[seg, 0]`` (varlen: ``q_start[seg]``) with ``seg = tile_s.begin``."""
        index = node_calling(value, memory_ops.load, 4, what).args[1]
        if not (isinstance(index, list) and len(index) == (1 if self.varlen else 2)):
            raise MatchFailure(what)
        self.segment_index(index[0], what)
        self.field(value, "q_start", what)

    def kv_end(self, value: object, what: str) -> None:
        """``kv_len = seq_info[seg, 3]`` (varlen: ``kv_len[seg]``)."""
        self.field(value, "kv_end", what)

    def query_offset(self, value: object, what: str) -> None:
        """``q_offset = kv_len - q_len`` with ``q_len = seq_info[seg, 1]`` (varlen: ``q_len[seg]``)."""
        kv_end, q_len = node_calling(value, _aten.sub.Tensor, 2, what).args
        self.kv_end(kv_end, what)
        self.field(q_len, "q_len", what)

    def loop_args(
        self, args: Mapping[str, object], query: torch.fx.Node, what: str
    ) -> None:
        """``col = seq_info[seg, 2]`` (varlen: ``base = kv_base[seg]`` and ``stride = kv_stride[0]``) and ``live =
        tile_m.index < q_len``, in the segmented spelling the rows that mask the query load and the output store."""
        if self.varlen:
            self.field(args["base"], "col", what)
            self.load(args["stride"], "kv_stride", [0], what)
        else:
            self.field(args["col"], "col", what)
        index, q_len = node_calling(args["live"], _aten.lt.Tensor, 2, what).args
        require_same(
            node_calling(index, tile_ops.tile_index, 1, what).args[0], query, what
        )
        self.field(q_len, "q_len", what)
        if self.segment_block is not None:
            require_same(args["live"], self.live, what)


def _prove_source(device_ir: DeviceIR) -> tuple[_Proof, bool]:
    """``(proof, sliding)`` when ``device_ir`` is the device IR of ``bf16_kv_prefill_attention`` or of its varlen
    spelling, op for op as it spells it, for either layer kind; else raises ``MatchFailure`` naming the value that
    differs (``KvAttentionProof.prove``: aliases, masking and the operand order of commutative ops are allowed; the
    kernel's only side effect is its output store).  ``sliding``: the source has a window or a ring
    (``proof.windowed``, ``proof.ring``)."""
    return _prove_spellings(device_ir, _Proof)


_ProofT = TypeVar("_ProofT", bound="_Proof")


def _prove_spellings(device_ir: DeviceIR, kind: type[_ProofT]) -> tuple[_ProofT, bool]:
    """``(proof, sliding)`` of ``kind``'s proof in the ``seq_info`` table's spelling or, failing that, in the varlen
    one; raises ``MatchFailure`` naming the values that differ in both."""
    try:
        proof = kind(device_ir)
        return proof, proof.prove(device_ir)
    except MatchFailure as table_error:
        try:
            proof = kind(device_ir, varlen=True)
            return proof, proof.prove(device_ir)
        except MatchFailure as varlen_error:
            raise MatchFailure(
                f"{table_error} (the varlen spelling: {varlen_error})"
            ) from None


class _Q4Proof(_Proof):
    """The BF16-KV pool attention source's proof with the K and V tiles decoded from q4_gs32_zpf16 rows: the codes,
    scales and offsets loaded at the K tile's pool row ``key * C + col`` (``kv_base + key * stride`` in the varlen
    spelling; a global layer's flat history only)."""

    def decoded(self, value: object, roles: tuple[str, str, str], what: str) -> None:
        """``value = q4_gs32_zpf16_tile(<codes>[row, kvh, :], <scales>[row, kvh, :], <offsets>[row, kvh, :], BN, D)``
        with the roles' tensors, at the K tile's row (set by the K tile's codes)."""
        loads = decoded_tile(value, self.block, _HEAD_DIM, what)
        if self.row is None:
            self.row, self.head = self.pool_row(loads.codes.args[1], what)
        for load, role in zip(loads, roles, strict=True):
            self.load(load, role, [self.row, self.head, ALL], what)

    def key_tile(self, value: object, what: str) -> None:
        """``value`` is the K tile decoded at its pool row."""
        self.decoded(value, ("kc", "ks", "ko"), what)

    def value_tile(self, value: object, what: str) -> None:
        """``value`` is the V tile decoded at the K tile's row."""
        self.decoded(value, ("vc", "vs", "vo"), what)


def _prove_q4_source(device_ir: DeviceIR) -> _Q4Proof:
    """The proof of ``q4_kv_prefill_attention`` (or its varlen spelling) in ``device_ir``, op for op as it spells it;
    raises ``MatchFailure`` naming the value that differs.  The source serves a global layer only (``prove`` reports
    no window and no ring)."""
    proof, sliding = _prove_spellings(device_ir, _Q4Proof)
    if sliding:
        raise MatchFailure("a q4_gs32_zpf16 pool with a window or a ring")
    return proof


class _Nvfp4Proof(_Proof):
    """The BF16-KV pool attention source's proof with the K and V tiles decoded from NVFP4 rows: the codes and the
    block scales loaded at the K tile's pool row ``key * C + col`` (``kv_base + key * stride`` in the varlen spelling;
    a global layer's flat history only)."""

    def decoded(self, value: object, roles: tuple[str, str], what: str) -> None:
        """``value = nvfp4_tile(<codes>[row, kvh, :], <scales>[row, kvh, :], BN, D)`` with the roles' tensors, at the K
        tile's row (set by the K tile's codes)."""
        loads = nvfp4_decoded_tile(value, self.block, _HEAD_DIM, what)
        if self.row is None:
            self.row, self.head = self.pool_row(loads.codes.args[1], what)
        for load, role in zip(loads, roles, strict=True):
            self.load(load, role, [self.row, self.head, ALL], what)

    def key_tile(self, value: object, what: str) -> None:
        """``value`` is the K tile decoded at its pool row."""
        self.decoded(value, ("kc", "ks"), what)

    def value_tile(self, value: object, what: str) -> None:
        """``value`` is the V tile decoded at the K tile's row."""
        self.decoded(value, ("vc", "vs"), what)


def _prove_nvfp4_source(device_ir: DeviceIR) -> _Nvfp4Proof:
    """The proof of ``nvfp4_pool_prefill_attention`` (or its varlen spelling) in ``device_ir``, op for op as it spells
    it; raises ``MatchFailure`` naming the value that differs.  The source serves a global layer only."""
    proof, sliding = _prove_spellings(device_ir, _Nvfp4Proof)
    if sliding:
        raise MatchFailure("an NVFP4 pool with a window or a ring")
    return proof


def _aligned_offsets(
    steps: Mapping[sympy.Basic, int], prefix: str
) -> dict[sympy.Basic, sympy.Expr]:
    """Each storage-offset symbol (in elements of its tensor) as an arbitrary multiple of its step, ``step * t``."""
    return {
        sym: sympy.Integer(steps[sym])
        * sympy.Symbol(f"{prefix}_{i}", integer=True, nonnegative=True)
        for i, sym in enumerate(sorted(steps, key=str))
    }


def _storage_offset_symbols(shape_env: ShapeEnv) -> dict[sympy.Basic, Source]:
    """The symbols of the inputs' storage offsets, each with the source of its tensor: those a source names as a
    tensor's ``STORAGE_OFFSET`` (a binding with dynamic shapes, or the probe at symbolic storage offsets)."""
    return {
        sym: source.base
        for sym, sources in shape_env.var_to_sources.items()
        for source in sources
        if isinstance(source, TensorPropertySource)
        and source.prop is TensorProperty.STORAGE_OFFSET
    }


def _offset_guards_hold_when_aligned(
    shape_env: ShapeEnv,
    specialized: set[sympy.Symbol],
    steps: Mapping[sympy.Basic, int],
) -> bool:
    """Whether the trace left each storage-offset symbol of ``steps`` free over every multiple of its step (in elements:
    the alignment the launch serves its tensor at, 16 bytes for a q4_gs32_zpf16 storage, any element offset for the
    others): none specialized or replaced (an equality guard, ``hl.specialize``, pins it), and every guard recorded on
    them true at every such offset.  A bound or a pin limits a proof made on an offset's expression to part of the
    offsets, which neither a binding with static shapes nor a caller replaying a lowered call checks; the divisibility
    a dtype view of a storage guards holds at every aligned offset."""
    symbols = set(steps)
    if any(sym in specialized or shape_env.replace(sym) != sym for sym in symbols):
        return False
    aligned = _aligned_offsets(steps, "q4_guarded")
    return all(
        sympy.simplify(guard.expr.xreplace(aligned)) is sympy.true
        for guard in shape_env.guards
        if guard.expr.free_symbols & symbols
    )


def _offset_from_base(x: torch.Tensor, base: torch.Tensor) -> int | None:
    """The bytes ``x``'s storage offset lies past that of ``base`` (a uint8 tensor) in every call the binding serves, or
    None.  A runtime-length binding's offsets are expressions in the base's offset symbol: their difference must not
    depend on it or on any other symbol (for a byte view at a fp16 view's element offset, the base's offset is even: the
    launch requires its codes 16-byte aligned); ``_q4_layout_holds`` first checks that the trace limits no input's
    storage offset (``_input_offsets_free``).  An input traced at a concrete offset (every input of a static binding;
    with dynamic shapes, one whose dims are all static, and one that starts its storage on a PyTorch that keeps a zero
    offset static) is at the offset it was traced at, which the binding does not key, so the difference is the one the
    source's views give there; the host code checks it in every call (``_check_q4_kv_views_in_host_code``), and the
    binding is probed again with such inputs at symbolic storage offsets, where it is an expression in them as above
    (``q4_kv_attention.check_q4_views_follow_their_storage``)."""
    rel = x.storage_offset() * x.element_size() - base.storage_offset()
    if isinstance(rel, int):
        return rel
    if not isinstance(rel, torch.SymInt):
        return None
    env = CompileEnvironment.current()
    expr = env.shape_env.replace(rel._sympy_())
    base_offset = base.storage_offset()
    base_symbols = (
        env.shape_env.replace(base_offset._sympy_()).free_symbols
        if isinstance(base_offset, torch.SymInt)
        else set()
    )
    if not expr.free_symbols <= base_symbols:
        return None
    value = sympy.simplify(
        expr.xreplace(
            _aligned_offsets(dict.fromkeys(expr.free_symbols, 16), "q4_aligned")
        )
    )
    return int(value) if isinstance(value, sympy.Integer) else None


def _input_offsets_free(
    t: dict[str, torch.Tensor], input_of: Callable[[torch.Tensor], torch.Tensor | None]
) -> bool:
    """Whether the trace left every input's storage-offset symbol free over the offsets the launch serves
    (``_offset_guards_hold_when_aligned``): the two q4_gs32_zpf16 storages at any 16-byte aligned offset, every other
    input at any element offset.  A view may read any input's offset (the query's as well as its storage's)."""
    env = CompileEnvironment.current()
    storages = {
        env.input_sources.get(base)
        for base in (input_of(t["kc"]), input_of(t["vc"]))
        if base is not None
    }
    steps = {
        sym: 16 if source in storages else 1
        for sym, source in _storage_offset_symbols(env.shape_env).items()
    }
    return _offset_guards_hold_when_aligned(env.shape_env, env.specialized_vars, steps)


# A view the source takes of a packed storage: (dtype, shape, strides, byte offset from the storage's start).
_PackedView = tuple[torch.dtype, tuple[int, ...], tuple[int, ...], int]


def _packed_views(
    kv_format: int, rows: int, hkv: int
) -> tuple[int, tuple[dict[str, _PackedView], ...]]:
    """A packed format's row bytes and, per side (K, then V), each view the source takes of the storage of ``rows``
    pool rows: role -> (dtype, shape, strides, byte offset from the storage's start)."""
    if kv_format == KV_FORMAT_Q4_GS32_ZPF16:
        width = Q4_ROW_BYTES
        pairs = (
            torch.float16,
            (rows, hkv, _HEAD_DIM // 32),
            (hkv * width // 2, width // 2, 2),
        )
        q4_sides: tuple[dict[str, _PackedView], ...] = tuple(
            {
                codes: (
                    torch.uint8,
                    (rows, hkv, _HEAD_DIM // 2),
                    (hkv * width, width, 1),
                    0,
                ),
                scales: (*pairs, Q4_PAIRS_BYTES),
                offsets: (*pairs, Q4_PAIRS_BYTES + 2),
            }
            for codes, scales, offsets in (("kc", "ks", "ko"), ("vc", "vs", "vo"))
        )
        return width, q4_sides
    assert kv_format == KV_FORMAT_NVFP4
    width = NVFP4_ROW_BYTES
    nvfp4_sides: tuple[dict[str, _PackedView], ...] = tuple(
        {
            codes: (torch.uint8, (rows, hkv, _HEAD_DIM // 2), (hkv * width, width, 1), 0),
            scales: (torch.float8_e4m3fn, (rows, hkv, _HEAD_DIM // 16), (hkv * width, width, 1), NVFP4_SCALES_BYTES),
        }
        for codes, scales in (("kc", "ks"), ("vc", "vs"))
    )  # fmt: skip
    return width, nvfp4_sides


def _q4_layout_holds(
    t: dict[str, torch.Tensor],
    resolve: Callable[[object], int | None],
    input_of: Callable[[torch.Tensor], torch.Tensor | None],
    storage: tuple[int, ...],
    hkv: int,
    kv_format: int,
) -> bool:
    """The roles' views are the source's views of two packed storage inputs (dense), none of them a lazily negated
    view: for q4_gs32_zpf16, ``uint8 [LK, C, Hkv, D/2 + D/8]`` storage, per side its codes ``[LK * C, Hkv, D/2]`` at the
    rows' first byte and its groups' scales and offsets ``[LK * C, Hkv, D/32]`` fp16 at the rows' bytes ``D/2 + 4g``
    and ``D/2 + 4g + 2``; for NVFP4, ``uint8 [LK, C, Hkv, D/2 + D/16]`` storage, per side its codes at the rows' first
    byte and its block scales ``[LK * C, Hkv, D/16]`` float8_e4m3fn at the rows' bytes ``D/2 + b``.  ``storage``: the
    storage's sizes but the row's bytes, ``(LK, C, Hkv)``, or ``(slots, Hkv)`` for the varlen spelling's flat rows.
    The launch reads the codes view's rows and each row's pairs or scales 64 bytes past its codes; the host code
    checks, in every call, that the other views start there (``_check_q4_kv_views_in_host_code``)."""
    rows = 1
    for size in storage[:-1]:
        rows *= size
    width, sides = _packed_views(kv_format, rows, hkv)
    dense: list[int] = [1]
    for size in reversed((*storage, width)[1:]):
        dense.insert(0, dense[0] * size)
    if not _input_offsets_free(t, input_of):
        log.debug("the trace limits an input's storage offset")
        return False
    for expected in sides:
        codes = next(iter(expected))
        base = input_of(t[codes])
        if base is None or any(input_of(t[r]) is not base for r in expected):
            log.debug("the %s views are not of one storage input", codes)
            return False
        if (
            base.dtype != torch.uint8
            or base.is_neg()
            or tuple(resolve(s) for s in base.shape) != (*storage, width)
            or tuple(resolve(s) for s in base.stride()) != tuple(dense)
        ):  # fmt: skip
            log.debug(
                "the %s storage is not a dense %s uint8 tensor",
                codes,
                [*storage, width],
            )
            return False
        for role, (dtype, shape, stride, offset) in expected.items():
            x = t[role]
            if (
                x.dtype != dtype
                or x.is_neg()
                or tuple(resolve(s) for s in x.shape) != shape
                or tuple(resolve(s) for s in x.stride()) != stride
                or _offset_from_base(x, base) != offset
            ):
                log.debug("the %s view is not the source's view of its storage", role)
                return False
    return True


@dataclasses.dataclass(frozen=True)
class Bf16KvAttentionMatch:
    q: torch.Tensor  # [Hkv, G, Lq, D] bf16 view of q [Hq, Lq, D]
    k: torch.Tensor  # [LK * C, Hkv, D] bf16 view of the K storage [LK, C, Hkv, D] (varlen: [slots, Hkv, D])
    v: torch.Tensor  # the same view of the V storage
    # int32 [S, 4]: the step's segments (read at run time); None in the varlen spelling, which reads the vectors below
    info: torch.Tensor | None
    out: torch.Tensor  # [Hkv, G, Lq, D] bf16 view of the output
    # the score scale F (log2(e) included): a scalar argument of the launch, or a float constant of the source
    scale: torch.SymFloat | float
    window: int  # 0: global layer (flat history; varlen: no window)
    # storage rows: the ring's slots on a sliding layer, the flat history's positions on a global one; varlen: the
    # ring's slots, 0 for none
    lk: int
    columns: int  # storage columns (C), the pool's row stride; 0 in the varlen spelling, whose launch reads it
    hkv: int
    # the query positions; None for a runtime length (``static_shapes=False``): the launch reads the length and the
    # query's and the output's head and row strides at run time (``_dynamic_layout_keyed``)
    lq: int | None
    # the rows of ``seq_info``, S (varlen: the vectors' length)
    segments: int
    # the segmented spelling: every row of ``seq_info`` a segment of rows ``[q_start, q_start + q_len)``; else the
    # first row only, a segment that starts at row 0 and whose launch also writes the rows past it (zeros)
    segmented: bool
    # the storage: KV_FORMAT_BF16 (``k`` / ``v`` the pool views above), KV_FORMAT_Q4_GS32_ZPF16
    # (``q4_kv_attention``) or KV_FORMAT_NVFP4 (``nvfp4_pool_attention``): for the packed formats ``k`` /
    # ``v`` the codes views ``uint8 [LK * C, Hkv, D/2]`` of the packed storage
    kv_format: int = 0
    # the views the host code checks against the codes views (not launch operands): q4_gs32_zpf16's scales and offsets
    # ``float16 [LK * C, Hkv, D/32]``; NVFP4's scales ``float8_e4m3fn [LK * C, Hkv, D/16]`` (``ks``, ``vs``; no
    # offsets)
    ks: torch.Tensor | None = None
    ko: torch.Tensor | None = None
    vs: torch.Tensor | None = None
    vo: torch.Tensor | None = None
    # the varlen spelling (``bf16_kv_varlen_prefill_attention``): the position vectors int32 ``[S]`` (``q_start``
    # None in the one-segment spelling, which does not read it) and the row stride int32 ``[1]``, read at run time
    q_start: torch.Tensor | None = None
    q_len: torch.Tensor | None = None
    kv_len: torch.Tensor | None = None
    kv_base: torch.Tensor | None = None
    kv_stride: torch.Tensor | None = None
    # the vectors' element strides, in the launch's field order (``_VARLEN_FIELDS``; 0 for one not read)
    field_strides: tuple[int, ...] = ()
    # the pool's rows (``LK * C``, varlen: the flat view's rows)
    rows: int = 0

    @property
    def varlen(self) -> bool:
        """The varlen spelling: positions from per-sequence vectors and a run-time row stride."""
        return self.kv_stride is not None

    def positions(self) -> dict[str, torch.Tensor]:
        """The tensors the launch reads the segments from, by role: ``info``, or the varlen spelling's vectors."""
        if self.info is not None:
            return {"info": self.info}
        return {
            role: tensor
            for role in _VARLEN_VECTORS
            if (tensor := getattr(self, role)) is not None
        }

    def tensors(self) -> dict[str, torch.Tensor]:
        """The match's tensors by role."""
        return {
            field.name: value
            for field in dataclasses.fields(self)
            if isinstance(value := getattr(self, field.name), torch.Tensor)
        }


def match_bf16_kv_attention(
    device_ir: DeviceIR,
) -> Bf16KvAttentionMatch | None:
    env = CompileEnvironment.current()
    if not kv_attention_candidate(device_ir, pool_capabilities=PLAN_CAPABILITIES):
        return None
    kv_format = KV_FORMAT_BF16
    roles: tuple[str, ...] = _ROLES
    try:
        proof, sliding = _prove_source(device_ir)
    except MatchFailure as error:
        # the packed pools' spellings of the source (``q4_kv_attention``, ``nvfp4_pool_attention``)
        failures = [f"not the BF16-KV attention source: {error}"]
        proved = None
        for fmt, prove, fmt_roles in (
            (KV_FORMAT_Q4_GS32_ZPF16, _prove_q4_source, _Q4_ROLES),
            (KV_FORMAT_NVFP4, _prove_nvfp4_source, _NVFP4_ROLES),
        ):
            try:
                proved = prove(device_ir), fmt, fmt_roles
                break
            except MatchFailure as packed_error:
                failures.append(
                    f"nor its {'q4_gs32_zpf16' if fmt == KV_FORMAT_Q4_GS32_ZPF16 else 'NVFP4'} spelling: {packed_error}"
                )
        if proved is None:
            log.debug("; ".join(failures))
            return None
        packed_proof, kv_format, roles = proved
        proof, sliding = packed_proof, False
        capability = env.config_spec.target_device_capability
        if capability is None or (
            capability[0] != 12
            and not (
                kv_format == KV_FORMAT_NVFP4 and capability in SM10X_POOL_CAPABILITIES
            )
        ):
            log.debug(
                "the %s KV attention source is unsupported on capability %s",
                "q4_gs32_zpf16" if kv_format == KV_FORMAT_Q4_GS32_ZPF16 else "NVFP4",
                capability,
            )
            return None
    packed = kv_format != KV_FORMAT_BF16
    varlen = proof.varlen
    segmented = proof.segment_block is not None
    vectors: tuple[str, ...] = ()
    if varlen:
        # the varlen spelling reads its positions from vectors (the one-segment spelling not q_start) in place of the
        # seq_info table
        vectors = _VARLEN_VECTORS if segmented else _VARLEN_VECTORS[1:]
        roles = (*(r for r in roles if r != "info"), *vectors)
    assert set(proof.tensors) == set(roles) and proof.scale is not None
    scale = proof.scale if isinstance(proof.scale, float) else proof.scale.meta["val"]
    t = {role: cast("torch.Tensor", proof.tensors[role].meta["val"]) for role in roles}
    if packed:
        # the launch reads the packed rows from the codes views; the host code checks the other views against them
        t["k"], t["v"] = t["kc"], t["vc"]
    resolve = _metadata_resolver(env)

    def shape(x: torch.Tensor) -> tuple[int | None, ...]:
        return tuple(resolve(s) for s in x.shape)

    if varlen:
        segments = resolve(t["q_len"].shape[0]) if t["q_len"].dim() == 1 else None
    else:
        segments = resolve(t["info"].shape[0]) if t["info"].dim() == 2 else None
    if segments is None or segments < 1:
        return None
    # the position groups the launch's grid covers beyond Lq / 4: a segment's last group may be partial
    extra_groups = segments - 1 if segmented else 0
    lq_dim: int | torch.SymInt = t["q"].shape[2]
    # With dynamic shapes the launch takes the query's length at run time, also a fixed length of at least 1 (size 1
    # binds as a constant, and a caller may specialize the length), which then need not be a multiple of 8.  A fixed
    # length whose runtime-length conditions fail takes the static plan's.
    dynamic = False
    if not env.settings.static_shapes and (
        isinstance(lq_dim, torch.SymInt) or (isinstance(lq_dim, int) and lq_dim >= 1)
    ):
        dynamic = _runtime_length_holds(
            env, t, resolve, lq_dim, extra_groups, _SIDE_ROLES.get(kv_format, ())
        )
        if not dynamic and isinstance(lq_dim, torch.SymInt):
            return None
    if dynamic:
        qs = tuple(None if i == 2 else resolve(s) for i, s in enumerate(t["q"].shape))
    else:
        qs = shape(t["q"])
        if None in qs or shape(t["out"]) != qs:
            return None
    if len(qs) != 4 or qs[1] != _GROUPS or qs[3] != _HEAD_DIM:
        return None
    hkv, groups, _, d = cast("tuple[int, int, int | None, int]", qs)
    lq = None if dynamic else cast("int", qs[2])
    if lq is not None:
        if lq <= 0 or lq % 8:
            return None
        units = lq // 4 + extra_groups
        if (units + 3 * min(_MAX_TAIL, units)) * hkv > _MAX_GRID_X:
            log.debug(
                "%d kv heads of %d query rows exceed the launch's grid X", hkv, lq
            )
            return None
    if varlen:
        # a ring of LK slots (none: 0), below 2^31 (the runtime's slots are int32); the pool's rows the flat views'
        # (the codes views' over packed storage)
        lk, columns = proof.constants.get("LK", 0), 0
        rows = resolve(t["k"].shape[0]) if t["k"].dim() == 3 else None
        if (
            rows is None
            or not 0 <= lk < _MAX_POOL_ROWS
            or not 0 < rows < _MAX_POOL_ROWS
        ):
            return None
        positions_ok = all(
            shape(t[r]) == (segments,) for r in vectors if r != "kv_stride"
        ) and shape(t["kv_stride"]) == (1,)
    else:
        lk, columns = proof.constants["LK"], proof.constants["C"]
        if lk <= 0 or columns <= 0 or lk * columns >= _MAX_POOL_ROWS:
            return None
        rows = lk * columns
        positions_ok = shape(t["info"]) == (segments, 4)
    if not positions_ok or (
        not packed
        and (shape(t["k"]) != (rows, hkv, d) or shape(t["v"]) != (rows, hkv, d))
    ):
        log.debug("tensor shapes differ from the pool's")
        return None
    position_roles = vectors if varlen else ("info",)
    dtypes = {"k": torch.bfloat16, "v": torch.bfloat16, "q": torch.bfloat16, "out": torch.bfloat16,
              **dict.fromkeys(position_roles, torch.int32)}  # fmt: skip
    if any(t[r].dtype != dtypes[r] for r in dtypes if not (packed and r in ("k", "v"))):
        log.debug("tensor dtypes differ")
        return None
    storage = (rows, hkv) if varlen else (lk, columns, hkv)
    if packed and not _q4_layout_holds(
        t, resolve, lambda x: _input_of(env, x), storage, hkv, kv_format
    ):
        log.debug(
            "the packed views are not the source's views of two packed storage inputs"
        )
        return None
    dense = ("q", "out") if packed else ("q", "k", "v", "out")
    if not varlen:
        dense = (*dense, "info")
    if lq is not None and not all(contiguous(t[r], resolve) for r in dense):
        log.debug("non-contiguous tensor")
        return None
    field_strides: tuple[int, ...] = ()
    if varlen:
        # The launch bakes each vector's element stride (keyed: the source's specializations), in elements below
        # 2^31.  A launch that reads only element 0 of the vectors (the one-segment spelling, or one segment) reads no
        # stride: 0 there, whatever the vector's.
        if segmented and segments > 1:
            strides = {r: resolve(t[r].stride(0)) for r in _VARLEN_FIELDS if r in t}
        else:
            strides = dict.fromkeys(_VARLEN_FIELDS, 0)
        if any(s is None or not 0 <= s < _MAX_POOL_ROWS for s in strides.values()):
            log.debug("a position vector's stride is not known or not below 2^31")
            return None
        field_strides = tuple(cast("int", strides.get(r, 0)) for r in _VARLEN_FIELDS)
    if not canonical_kv_grid(
        device_ir,
        hkv,
        lq_dim if lq is None else lq,
        resolve,
        segments if segmented else None,
    ):
        log.debug(
            "root grid is not [Hkv, S, Lq] ([Hkv, Lq]) with one kv head (and segment) per program"
        )
        return None
    window = proof.constants.get("W", 0)
    # the table's spelling: a sliding layer has a window and a ring of LK slots, a global layer neither; the varlen
    # spelling: either, each with its constant
    if proof.windowed != (window > 0) or proof.ring != (lk > 0 if varlen else sliding):
        return None
    side: dict[str, torch.Tensor | None] = {
        role: t.get(role) for role in ("ks", "ko", "vs", "vo")
    }
    if not packed:
        side = {}
    varlen_tensors: dict[str, torch.Tensor | None] = (
        {role: t.get(role) for role in _VARLEN_VECTORS} if varlen else {}
    )
    return Bf16KvAttentionMatch(t["q"], t["k"], t["v"], None if varlen else t["info"], t["out"], scale, window, lk,
                                columns, hkv, lq, segments, segmented, kv_format, **side, **varlen_tensors,
                                field_strides=field_strides, rows=rows)  # fmt: skip


def _keyed(env: CompileEnvironment, value: object) -> bool:
    """``value``, a traced size or stride, is the same in every call the binding serves: a literal, or an expression
    in specialized symbols only (``hl.specialize``)."""
    if type(value) is int:
        return True
    if isinstance(value, torch.SymInt):
        expr = env.shape_env.replace(value._sympy_())
        return expr.free_symbols <= env.specialized_vars
    return False


def _same_value(env: CompileEnvironment, a: object, b: object) -> bool:
    """Two traced sizes or strides (ints or SymInts) are equal in every call: their difference simplifies to 0."""

    def expr(value: object) -> sympy.Expr | None:
        if isinstance(value, torch.SymInt):
            return env.shape_env.replace(value._sympy_())
        if type(value) is int:
            return sympy.Integer(value)
        return None

    ea, eb = expr(a), expr(b)
    return (
        ea is not None
        and eb is not None
        and sympy.expand(sympy.Add(ea, sympy.Mul(-1, eb))) == 0
    )


def _storage_owners(env: CompileEnvironment, x: torch.Tensor) -> list[torch.Tensor]:
    """The kernel inputs whose storage ``x`` (an input, a host view of one, or a host allocation: none) uses."""
    ref = StorageWeakRef(x.untyped_storage())
    return [t for t in env.input_sources if StorageWeakRef(t.untyped_storage()) == ref]


def _input_of(env: CompileEnvironment, x: torch.Tensor) -> torch.Tensor | None:
    """The one kernel input whose storage ``x`` (an input or a host view of one) uses, or None; also None when host
    code changed the storage's layout at run time (``tensor_has_runtime_layout``)."""
    if env.tensor_has_runtime_layout(x):
        return None
    owners = _storage_owners(env, x)
    return owners[0] if len(owners) == 1 else None


def _vector_input(env: CompileEnvironment, x: torch.Tensor) -> torch.Tensor | None:
    """The kernel input a varlen position vector is: ``x`` itself when it is an argument (a caller passes the columns
    of one table, so several arguments share a storage), else the one input whose storage it uses (``_input_of``)."""
    if env.tensor_has_runtime_layout(x):
        return None
    if any(t is x for t in env.input_sources):
        return x
    return _input_of(env, x)


def _runtime_length_holds(
    env: CompileEnvironment,
    t: Mapping[str, torch.Tensor],
    resolve: Callable[[object], int | None],
    lq_dim: int | torch.SymInt,
    extra_groups: int = 0,
    side_roles: tuple[str, ...] = (),
) -> bool:
    """The runtime-length launch serves the binding: the query's and the output's dims but the length keyed and
    equal, the output's length the query's, a bounded query, and the layouts the launch bakes in keyed
    (``_dynamic_layout_keyed``).  ``extra_groups``: the position groups the launch's grid covers beyond Lq / 4."""
    q_shape, out_shape = t["q"].shape, t["out"].shape
    if (
        len(q_shape) != 4
        or len(out_shape) != 4
        or not all(_keyed(env, s) for i, s in enumerate(q_shape) if i != 2)
        or not all(_keyed(env, s) for i, s in enumerate(out_shape) if i != 2)
        or any(resolve(a) != resolve(b) for i, (a, b) in enumerate(zip(q_shape, out_shape, strict=True)) if i != 2)
        or not _same_value(env, out_shape[2], lq_dim)
    ):  # fmt: skip
        log.debug(
            "a runtime length needs the query's and output's other dims keyed and equal"
        )
        return False
    hkv = resolve(q_shape[0])
    if hkv is None or hkv < 1:
        return False
    # Only the query needs the int32 element bound for Lq and the grid. Automatic indexing keys each input's
    # width separately (``_dynamic_tensor_key``), even if K or V selects int64 for the binding. Forced int64
    # does not. Keep the static fallback for fixed lengths: it also works without per-call facts.
    most_lq = _INT32_MAX // (_GROUPS * hkv * _HEAD_DIM)
    if env.index_dtype != torch.int32 and not (
        env.settings.index_dtype is None
        and isinstance(lq_dim, torch.SymInt)
        and (length := resolve(lq_dim)) is not None
        and 0 < length <= most_lq
    ):
        log.debug("a runtime query length needs a query under 2^31 elements")
        return False
    if ((most_lq + 3) // 4 + extra_groups + 3 * _MAX_TAIL) * hkv > _MAX_GRID_X:
        log.debug("a runtime query length exceeds the launch's grid X")
        return False
    return _dynamic_layout_keyed(env, t, resolve, side_roles)


def _dynamic_layout_keyed(
    env: CompileEnvironment,
    t: Mapping[str, torch.Tensor],
    resolve: Callable[[object], int | None],
    side_roles: tuple[str, ...] = (),
) -> bool:
    """A runtime-length binding's layouts: what the launch bakes in holds in every call the binding serves.

    The K and V storage and ``seq_info`` are inputs whose sizes are specialized and whose strides are keyed
    (``CompileEnvironment.known_stride``), their views dense row-major; the query is an input whose head count and
    head dim are specialized and whose head dim is contiguous in every call (a known stride of 1).  The launch reads
    the query's length and the query's and the output's q-head and row strides at run time, and addresses q head
    ``16 * kvh + g`` of the ``[H_kv, 16, Lq, D]`` views at the q-head stride: so both views must have a kv-head
    stride 16 times their q-head stride, and a head-dim stride of 1, in every call (the source's
    ``q.view(hkv, groups, lq, d)`` of a query with a contiguous head dim, and the same view of its fresh output,
    ``torch.zeros_like(q)``, or ``torch.empty_like(q)`` in the one-segment spelling).  The output must be a host
    allocation, whose layout the host code computes from the keyed sizes in every call: a caller's output tensor of
    the same sizes could come with other strides, which no key fixes.  The varlen spelling's position vectors are
    inputs (``_vector_input``) of keyed sizes and strides too, at any stride below 2^31: the launch bakes each one's."""
    positions = tuple(r for r in ("info", *_VARLEN_VECTORS) if r in t)
    for role in ("k", "v", *positions):
        base = (
            _input_of(env, t[role])
            if role in ("k", "v", "info")
            else _vector_input(env, t[role])
        )
        if (
            base is None
            or not all(_keyed(env, s) for s in base.shape)
            or any(env.known_stride(base, i) is None for i in range(base.dim()))
            or not all(_keyed(env, s) for s in (*t[role].shape, *t[role].stride()))
            # a packed pool's K and V are codes views (``_q4_layout_holds`` proves their layout); a varlen position
            # vector may have any stride (below 2^31: match_bf16_kv_attention)
            or not (
                (side_roles and role in ("k", "v"))
                or role in _VARLEN_VECTORS
                or contiguous(t[role], resolve)
            )
        ):
            log.debug("the %s layout is not keyed in every call", role)
            return False
    if not all(
        _keyed(env, s)
        for role in side_roles
        for s in (*t[role].shape, *t[role].stride())
    ):
        # the launch reads the pairs or scales at the strides of the codes rows; only each view's start is checked per
        # call
        log.debug("the packed pool's other views' layouts are not keyed in every call")
        return False
    q = _input_of(env, t["q"])
    if (
        q is None
        or q.dim() != 3
        or not (_keyed(env, q.shape[0]) and _keyed(env, q.shape[2]))
        or env.known_stride(q, 2) != 1
    ):
        log.debug("the query's head dim is not contiguous in every call")
        return False
    if _storage_owners(env, t["out"]):
        log.debug("a runtime-length launch needs a fresh output")
        return False
    for role in ("q", "out"):
        view = t[role]
        if not (
            _same_value(env, view.stride(3), 1)
            and _same_value(env, view.stride(0), 16 * view.stride(1))
        ):
            log.debug(
                "the %s view's heads are not where the launch addresses them", role
            )
            return False
    # These are the source's specializations, constants of the generated code, so they hold without the binding's
    # dispatch guards: a caller that renders the code without them, and checks each call's sizes and strides itself
    # (ExecuTorch's dynamic CuTe launch does), gets the plan too.  An input whose strides such a caller declares
    # symbolic is refused when the plan renders (``_layouts_fixed_at_render``).
    return not env._binds_outer_trace_inputs


def _layouts_fixed_at_render(
    env: CompileEnvironment, match: Bf16KvAttentionMatch
) -> bool:
    """A runtime-length launch bakes the K, V and seq_info layouts and the query's head-dim stride, so none of
    their inputs may be one whose strides the code being rendered takes at run time
    (``CompileEnvironment.without_dispatch_guards``' ``symbolic_strides``)."""
    symbolic = env.symbolic_stride_sources
    if not symbolic:
        return True
    for role, x in (
        ("q", match.q),
        ("k", match.k),
        ("v", match.v),
        *match.positions().items(),
    ):
        base = _vector_input(env, x) if role in _VARLEN_VECTORS else _input_of(env, x)
        if base is None or env.input_sources.get(base) in symbolic:
            return False
    return True


def _private_outputs(match: Bf16KvAttentionMatch, *, bound: bool) -> bool:
    """The output is a fresh host allocation (the source's ``torch.zeros_like(q)``) or a kernel argument, with
    storage proven disjoint from every input (``kv_attention_proof.private_outputs``)."""
    return private_outputs(match.tensors(), _OUTPUT_ROLES, bound=bound)


def expose_bf16_kv_attention(device_ir: DeviceIR) -> bool:
    env = CompileEnvironment.current()
    match = match_bf16_kv_attention(device_ir)
    if match is not None and not _private_outputs(match, bound=False):
        log.debug(
            "the output is not a fresh allocation or argument disjoint from the inputs"
        )
        match = None
    cute_env_state(env).bf16_kv_attention_match = match
    if match is None:
        return False
    env.config_spec.cute_bf16_kv_attention_available = True
    env.config_spec.cute_bf16_kv_attention_kv_format = match.kv_format
    return True


@dataclasses.dataclass(frozen=True)
class Bf16KvAttentionPlan:
    root_graph_id: int
    match: Bf16KvAttentionMatch
    bn: int
    rev: bool
    warps: int
    # the CTAs per SM the launch declares to ptxas (``min_blocks_per_mp``)
    ctas: int
    # the last position groups of each kv head that run as tail-split CTAs
    tail: int
    # ``Settings.fast_math``: exp2 may flush results below the normal fp32 range (``ex2.approx.ftz``)
    fast_math: bool


def plan_bf16_kv_attention(
    graphs: Sequence[GraphInfo],
) -> Bf16KvAttentionPlan | None:
    """The whole-root plan of a proved attention, when the binding's exact input sizes and strides hold in every
    call (``env.exact_input_metadata_holds()``: the proof read them), or, for a runtime query length, when every
    layout the launch bakes in does (``_dynamic_layout_keyed``, checked by the match, and none of those inputs' strides
    declared symbolic where the code renders: ``_layouts_fixed_at_render``). An int64 runtime-length binding
    also needs per-call facts so that the host's query check cannot be bypassed. The generic
    lowering cannot compile the kernel, so a proved kernel bound without them does not compile.  The launcher stages
    an operand whose base is not 16-byte aligned (``STAGED_PLAN_OPERANDS``) for the runtime's vector accesses; a
    runtime-length launch reads the query and writes the output in 16-bit units, so only K and V are staged.  Over
    q4_gs32_zpf16 storage the K and V codes views are not staged as operands: the host code stages the whole storage
    (``_check_q4_kv_views_in_host_code``), and the launcher the query and the output as above."""
    env, df = CompileEnvironment.current(), DeviceFunction.current()
    match = cute_env_state(env).bf16_kv_attention_match
    if (
        match is None
        or (match.lq is not None and not env.exact_input_metadata_holds())
        or (match.lq is None and not _layouts_fixed_at_render(env, match))
        # A graph that bypasses the host function cannot rely on its query width check.
        or (
            match.lq is None
            and env.index_dtype == torch.int64
            and not env.per_call_facts_enforced
        )
        or not _private_outputs(match, bound=True)
    ):
        return None
    roots = [g for g in graphs if isinstance(g, RootGraphInfo)]
    if len(roots) != 1:
        return None
    # the config's knobs, and those it omits as normalization fills them (it drops the ones it did not receive)
    knobs = bf16_kv_attention_knobs(
        df.config,
        kv_format=match.kv_format,
        capability=env.config_spec.target_device_capability,
    )
    return Bf16KvAttentionPlan(
        roots[0].graph_id,
        match,
        cast("int", knobs["cute_bf16_kv_attn_bn"]),
        cast("bool", knobs["cute_bf16_kv_attn_rev"]),
        cast("int", knobs["cute_bf16_kv_attn_warps"]),
        cast("int", knobs["cute_bf16_kv_attn_ctas"]),
        cast("int", knobs["cute_bf16_kv_attn_tail"]),
        env.settings.fast_math,
    )


def _check_q4_kv_views_in_host_code(
    df: DeviceFunction, m: Bf16KvAttentionMatch
) -> dict[str, str]:
    """Have the host code check the packed storage's views before every launch and launch on the codes views it
    returns, an under-aligned storage's staged copy among them, in host variables of the compiler's own, named clear of
    the source's names (the source's variables keep their values): for q4_gs32_zpf16 the six views,
    ``_helion_q4_kc, _helion_q4_vc = _helion_q4_kv_check(kc, ks, ko, vc, vs, vo, rows, hkv)`` with the generated
    module importing ``helion.runtime.cute.q4_kv_views.checked_q4_kv_views`` once as ``_helion_q4_kv_check``; for
    NVFP4 the four, ``_helion_q4_kv_check(kc, ks, vc, vs, rows, hkv)`` with ``checked_nvfp4_kv_views`` imported under
    that name (a name clear of the source's, the kernel's own included).  The views past the codes are not launch
    operands: a caller that lowers the call into a graph computes every operand there, and their float16 (q4) or
    float8_e4m3fn (NVFP4) view of uint8 storage is a dtype view ExecuTorch's AOTInductor can only emit as a fallback
    kernel its shims lack.  Returns the host variables of the K and V launch operands by role."""
    host = HostFunction.current()
    if m.kv_format == KV_FORMAT_NVFP4:
        # NVFP4: the codes and scales views of each side (``checked_nvfp4_kv_views``)
        assert m.ks is not None and m.vs is not None
        side_views: tuple[torch.Tensor, ...] = (m.k, m.ks, m.v, m.vs)
        checker = "checked_nvfp4_kv_views"
    else:
        assert (
            m.ks is not None
            and m.ko is not None
            and m.vs is not None
            and m.vo is not None
        )
        side_views = (m.k, m.ks, m.ko, m.v, m.vs, m.vo)
        checker = "checked_q4_kv_views"
    views = ", ".join(host.tensor_argument_origin(t).host_str() for t in side_views)
    check = df.module_helper_name("_helion_q4_kv_check", "_helion_q4_kv_check_")
    k_host = df.module_helper_name("_helion_q4_kc", "_helion_q4_kc_")
    v_host = df.module_helper_name("_helion_q4_vc", "_helion_q4_vc_")
    df.codegen.ensure_module_statements(
        f"from helion.runtime.cute.q4_kv_views import {checker} as {check}"
    )
    df.codegen.host_statements.append(
        statement_from_string(
            f"{k_host}, {v_host} = {check}({views}, {m.rows}, {m.hkv})"
        )
    )
    return {"k": k_host, "v": v_host}


def codegen_bf16_kv_attention(cg: GenerateAST) -> bool:
    df = cg.device_function
    plan = df.cute_state.root_plans.bf16_kv_attention_plan
    if (
        plan is None
        or cg.current_root_graph_info is None
        or cg.current_root_graph_info.graph_id != plan.root_graph_id
    ):
        return False
    m = plan.match
    if m.lq is None and CompileEnvironment.current().index_dtype == torch.int64:
        # The C export records this host function on symbolic inputs without the binding's width key.
        # It verifies the resulting guard for every length served, not just the binding's example.
        host = HostFunction.current()
        q = host.tensor_argument_origin(m.q).host_str()
        error = host.import_from_module(vars(builtins), "RuntimeError").host_str()
        cg.host_statements.append(
            statement_from_string(
                f"if {q}.numel() > {_INT32_MAX}: raise {error}('attention query exceeds int32 indexing')"
            )
        )
    wrapper: dict[str, object] = {"kind": BF16_KV_ATTENTION_KIND}
    # the launch's tensor operands only (over q4_gs32_zpf16 storage, the codes views as K and V): a caller that lowers
    # the call into a graph computes every operand there.  The positions: ``info``, or the varlen spelling's vectors
    # and row stride (``attn_q_start`` ... ``attn_kv_stride``)
    tensors = {"q": m.q, "k": m.k, "v": m.v, **m.positions(), "out": m.out}
    hosts = (
        _check_q4_kv_views_in_host_code(df, m) if m.kv_format != KV_FORMAT_BF16 else {}
    )
    for role, tensor in tensors.items():
        wrapper[f"attn_{role}_name"] = df.tensor_arg(
            tensor, host_str=hosts.get(role)
        ).name
    names = [f"attn_{role}_name" for role in tensors]
    if isinstance(m.scale, float):
        # a constant of the source: the host call passes its value
        wrapper["scale"] = m.scale
    else:
        # F is a symbol (``KvAttentionProof.score_scale``), so its expression is the launch argument's name
        wrapper["attn_scale_name"] = df.literal_expr(m.scale)
        names.append("attn_scale_name")
    wrapper.update(window=m.window, lk=m.lk, columns=m.columns, hkv=m.hkv, lq=m.lq, segments=m.segments,
                   segmented=m.segmented, bn=plan.bn, rev=plan.rev, warps=plan.warps, ctas=plan.ctas, tail=plan.tail,
                   fast_math=plan.fast_math, kv_format=m.kv_format)  # fmt: skip
    # Offline assembly has no launch device. Record the target that justified
    # the larger shared memory budget, leaving existing plans unchanged.
    capability = CompileEnvironment.current().config_spec.target_device_capability
    if capability in SM10X_POOL_CAPABILITIES:
        wrapper["target_sm"] = 10 * capability[0] + capability[1]
    if m.varlen:
        # the varlen spelling: lk the ring's slots (0: none), no columns (the launch reads the row stride), and the
        # position vectors' element strides in the launch's field order
        wrapper.update(varlen=True, rows=m.rows, field_strides=list(m.field_strides))
    codegen_state = cute_codegen_state(cg)
    codegen_state.wrapper_plans.append(wrapper)
    df.placeholder_args.update(cast("str", wrapper[name]) for name in names)
    df.preamble = []
    df.body = [ast.Pass()]
    codegen_state.declare_matmul()
    return True


__all__ = [
    "BF16_KV_ATTENTION_CHOICES",
    "codegen_bf16_kv_attention",
    "expose_bf16_kv_attention",
    "match_bf16_kv_attention",
    "plan_bf16_kv_attention",
]
