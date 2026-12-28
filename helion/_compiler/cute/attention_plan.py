from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING

import torch
import torch.fx

if TYPE_CHECKING:
    import sympy

DENSE_SCORE_KIND = "dense"
CAUSAL_MASK_KIND = "causal_mask"
TENSOR_BIAS_KIND = "tensor_bias"
RELATIVE_BIAS_KIND = "relative_bias"
ALIBI_BIAS_KIND = "alibi_bias"
SLIDING_WINDOW_MASK_KIND = "sliding_window_mask"
PREFIX_LM_MASK_KIND = "prefix_lm_mask"
DOCUMENT_MASK_KIND = "document_mask"
# ``kv_idx >= lb[b, q_idx]`` with the causal conjunct: a per-row KV lower bound
# (FA4 varlen's ``cu_seqlens`` data as a ``[B, S]`` table) lowered as a
# contiguous KV tile range plus a boundary-only per-row range mask (the
# single-warpgroup body walks every KV tile and masks each one). The kind
# folds the causal conjunct, so it is the plan's only mask modifier (a second
# one, including a separately applied causal mask, declines the lowering). A
# row whose bound lies past the row sees no key: the lowering returns 0 for it
# (the FlexAttention / FA4 convention). A row whose bound hides its leading KV
# tiles whole and leaves it a key (a bound of 128 or more, up to the row) gets
# the masked softmax of the keys it sees, as every other row does. For both
# rows the kernel source and the Triton lowering produce NaN when the running
# max starts at ``-inf``: the statements compute ``-inf - -inf`` on a KV tile
# (128 keys at the block sizes that fuse) that holds no key of a row which has
# seen none. As an interval kind it defaults to the fa4 pair body, whose
# normalizer is every fa4 plan's ``rcp.approx.ftz`` of the row sum (plus the
# exp2 pipe split) rather than the ws_overlap body's exact divide: a non-empty
# row's sum is at least about 1 (its row max contributes ``exp2(0)``), so the
# reciprocal is within 1 ulp and the flush-to-zero never fires; an empty row's
# published sum is exactly 0 (``row_kv_begin_row_sum``) and maps to a 0 output
# row.
ROW_KV_BEGIN_MASK_KIND = "row_kv_begin_mask"
SOFTCAP_KIND = "softcap"
# The FlexAttention envelope: a BlockMask-driven KV walk plus the user's
# score_mod / mask_mod captured as pointwise FX regions (``FlexRegion``). A
# flex plan reports this single kind; its structure lives in ``kv_walk``,
# ``score_region`` and ``mask_region`` rather than in modifiers.
FLEX_SCORE_KIND = "flex"
LOWERED_SCORE_KINDS = frozenset(
    {
        CAUSAL_MASK_KIND,
        TENSOR_BIAS_KIND,
        RELATIVE_BIAS_KIND,
        ALIBI_BIAS_KIND,
        SLIDING_WINDOW_MASK_KIND,
        PREFIX_LM_MASK_KIND,
        DOCUMENT_MASK_KIND,
        ROW_KV_BEGIN_MASK_KIND,
        SOFTCAP_KIND,
        FLEX_SCORE_KIND,
    }
)
MASK_SCORE_KINDS = frozenset(
    {
        CAUSAL_MASK_KIND,
        SLIDING_WINDOW_MASK_KIND,
        PREFIX_LM_MASK_KIND,
        DOCUMENT_MASK_KIND,
        ROW_KV_BEGIN_MASK_KIND,
    }
)
SPARSE_TILE_MASK_KINDS = frozenset(
    {
        SLIDING_WINDOW_MASK_KIND,
        PREFIX_LM_MASK_KIND,
        DOCUMENT_MASK_KIND,
        ROW_KV_BEGIN_MASK_KIND,
    }
)
# Symmetric head dims the fused flash path hosts: any multiple of the tcgen05
# K step (16 elements) up to 256. The SMEM tiles take the swizzle the width
# admits (128 B at multiples of 64, 64 B at multiples of 32, else 32 B), the
# TMA boxes and the MMA extents are exact, the TMEM output accumulators take
# ``head_dim`` columns each, so no byte is padded or wasted. The FA4 pair
# body (two 128-row query tiles per CTA: two 128-wide score buffers beside
# two output accumulators in the 512 TMEM columns) hosts widths up to 128;
# above that only the single-query-tile body (``ws_overlap``: one score
# buffer per stage and one 256-column accumulator) fits.
FLASH_HEAD_DIM_STEP = 16
FLASH_HEAD_DIM_MAX = 256
FLASH_PAIR_HEAD_DIM_MAX = 128
# The one asymmetric ``(q/k head dim, v/o head dim)`` pair: the MLA prefill
# shape (192-wide Q/K, 128-wide V/O); only the FA4 topology carries it (sQ and
# the K ring scale with the first dim, the V box, TMEM output and epilogue
# with the second).
FLASH_ASYMMETRIC_HEAD_DIM_PAIRS = frozenset({(192, 128)})


def flash_head_dim_supported(head_dim: int) -> bool:
    """True when ``head_dim`` is a symmetric fused-flash head dim."""
    return (
        FLASH_HEAD_DIM_STEP <= head_dim <= FLASH_HEAD_DIM_MAX
        and head_dim % FLASH_HEAD_DIM_STEP == 0
    )


def flash_head_dims_supported(head_dim: int, head_dim_v: int) -> bool:
    """True when ``(head_dim, head_dim_v)`` is a fused-flash head-dim pair."""
    if head_dim == head_dim_v:
        return flash_head_dim_supported(head_dim)
    return (head_dim, head_dim_v) in FLASH_ASYMMETRIC_HEAD_DIM_PAIRS


def flash_pair_head_dims_supported(head_dim: int, head_dim_v: int) -> bool:
    """True when the FA4 pair body (two query tiles per CTA) hosts the pair:
    its two score buffers and two ``head_dim_v``-wide output accumulators
    share the 512 TMEM columns, so the value width is bounded by 128."""
    return (
        flash_head_dims_supported(head_dim, head_dim_v)
        and head_dim_v <= FLASH_PAIR_HEAD_DIM_MAX
    )


@dataclasses.dataclass(frozen=True)
class AttentionScoreModifier:
    """One tile-local score transform applied after QK and before softmax."""

    kind: str
    tensor_name: str | None = None
    scale_log2: float = 1.0
    value_log2: float | None = None
    window_size: int | None = None
    prefix_length: int | None = None
    index_mode: str | None = None
    index_divisor: int | None = None
    # The kernel's ``fast_math`` setting, recorded by the detector so the
    # flash bodies can be rendered without a compile environment. Only the
    # softcap transform reads it (``tanh.approx`` instead of the exact form).
    fast_math: bool = False


@dataclasses.dataclass(frozen=True)
class FlexKvWalk:
    """BlockMask-driven KV walk of the FlexAttention envelope.

    The four tables are the BlockMask tensors as the kernel receives them:
    counts ``[Bm, Hm, R]`` and 128-wide KV tile ids ``[Bm, Hm, R, L]`` (int32)
    for the partial (masked) and full lists, one row per ``q_block`` query
    rows. ``Bm`` / ``Hm`` may be 1 (broadcast over batch / heads). With
    ``q_block == 128`` the fa4 pair body walks the union of two rows per
    256-row pair, with a per-stage membership status per step; with
    ``q_block == 256`` both stages share one row.
    """

    part_cnt_name: str
    part_idx_name: str
    full_cnt_name: str
    full_idx_name: str
    q_block: int
    kv_block: int
    table_batch: int
    table_heads: int
    # ``kv_block >= kv_seq``: every KV tile is in one block, the walk is dense
    # and the tables are never read (torch's trivial-mask case).
    trivial: bool = False
    # The tables are not kernel arguments: the host derives them from the
    # plan's mask region (``helion.runtime.cute.flash_flex.flex_derived_tables``
    # evaluates the predicate over every 128 x 128 tile pair, cached behind
    # the tensors the region reads and read by the device through a guard
    # that compares those tensors). The four names are then the kernel
    # parameters the derived tables are bound to. A kernel in the collapsed
    # envelope (one static KV loop under a ``where(pred, score, -inf)``
    # stage) walks its KV tiles this way; without a mask region the walk is
    # the trivial one.
    derived: bool = False


_INTEGER_BITS = {
    torch.int8: 8,
    torch.uint8: 8,
    torch.int16: 16,
    torch.int32: 32,
    torch.int64: 64,
}


def integer_cast_keeps_value(
    source: torch.dtype | None, target: torch.dtype | None
) -> bool:
    """Whether converting an integer of dtype ``source`` to ``target`` keeps
    every value: a conversion to int32 or int64 from a dtype that is no
    wider. Any other integer conversion can wrap (``kv_idx.to(torch.uint8)``
    maps key 256 to 0), so an affine form of the region coordinates does not
    survive it."""
    if source is None or target is None:
        return False
    if target not in (torch.int32, torch.int64):
        return False
    bits = _INTEGER_BITS.get(source)
    return bits is not None and bits <= _INTEGER_BITS[target]


@dataclasses.dataclass(frozen=True)
class FlexAuxBuffer:
    """A tensor captured by a flex region (FlexAttention's ``other_buffers``)."""

    name: str
    dtype: torch.dtype
    shape: tuple[int, ...]
    strides: tuple[int, ...]
    # How the load's kv-dependent index relates to the KV lane; drives the
    # renderer's load form (uniform broadcast / 16-byte vector / gather):
    # "row_uniform" | "column_affine" | "head" | "diagonal" | "row_col" |
    # "value" | "general".
    index_class: str = "general"


@dataclasses.dataclass(frozen=True)
class FlexRegion:
    """A captured pointwise FX region of the flex envelope.

    ``graph`` placeholders, in order: ``score`` (fp32), ``b``, ``h``, ``q_idx``,
    ``kv_idx`` (int32), then one per ``AttentionScorePlan.aux_buffers`` entry,
    then one per ``host_scalars`` entry. ``output`` is the region's value: the
    transformed score (fp32) for a score region, the keep predicate (bool) for
    a mask region.
    """

    graph: torch.fx.Graph
    output: torch.fx.Node


@dataclasses.dataclass(frozen=True)
class AttentionScorePlan:
    """Composable score-transform plan for the CuTe flash attention path."""

    head_dim: int
    qk_scale_log2: float
    lse_scale: float = 1.0
    # A per-row KV bound over a running max that starts at a finite sentinel
    # (``attention_match._attention_row_bound_sentinel_start``, set by the
    # codegen detector). The single-warpgroup body does not take such a
    # kernel: ``codegen_attention_flash`` declines a config that resolves to
    # it.
    row_bound_sentinel_start: bool = False
    modifiers: tuple[AttentionScoreModifier, ...] = ()
    # Grouped-query attention: K/V are indexed by ``tile_b.index // kv_group``
    # (``heads_q // heads_kv``), so they carry ``batch // kv_group`` leading
    # entries. ``1`` is plain multi-head attention.
    kv_group: int = 1
    # V/O head dim when it differs from the Q/K head dim (``head_dim`` keeps
    # the Q/K width the softmax scale is derived from); ``None`` is the
    # symmetric case.
    head_dim_v: int | None = None
    # V's layout: ``False`` is the canonical ``v[b, tile_n, :]`` tile (rows of
    # values, the head dim contiguous: an MN-major tcgen05 B operand); ``True``
    # is the pre-transposed ``v[b, :, tile_n]`` tile (the KV axis contiguous:
    # a K-major B operand, the only layout 8-bit tcgen05 operands take, and
    # an admissible one for 16-bit operands). An operand fact the matcher
    # records; a body that does not host it declines the plan.
    v_k_major: bool = False
    # Flex envelope (``FLEX_SCORE_KIND``): Q and K/V lengths (they may differ
    # and need not be multiples of 128), the BlockMask walk and the captured
    # score_mod / mask_mod regions. ``scale_peeled`` records whether the
    # matcher folded the ``qk * scale`` multiply into the PASS2 multiplier
    # (mask-only regions, raw QK units on every tile) or left it in the score
    # region (natural units; the hook runs on every tile and PASS2 applies
    # ``log2(e)``). ``scale_arg`` names the runtime scale symbol when the scale
    # is not a literal.
    q_seq: int | None = None
    kv_seq: int | None = None
    kv_walk: FlexKvWalk | None = None
    score_region: FlexRegion | None = None
    mask_region: FlexRegion | None = None
    aux_buffers: tuple[FlexAuxBuffer, ...] = ()
    host_scalars: tuple[str, ...] = ()
    scale_arg: str | None = None
    scale_peeled: bool = True
    # A runtime softmax scale on a dense body: the traced host SymFloat the
    # kernel multiplies the fp32 scores by (``DeviceFunction.sympy_expr``
    # lifts it as one kernel scalar); ``qk_scale_log2`` is then the
    # compile-time factor that turns it into the exp2-domain scale (1 for an
    # ``exp2`` body, ``log2(e)`` for ``exp``).  None for a literal scale.
    runtime_scale: sympy.Expr | None = None
    # True when the matcher admitted a non-standard literal or dense
    # ``runtime_scale`` plan (not a standard ``1 / sqrt(head_dim)`` literal
    # or flex plan). Used to keep ``effective_probability_log2_shift = 0``
    # on those plans.
    custom_scale: bool = False
    # The flex envelope that is dense attention (``flex_match`` records it):
    # the trivial walk (one KV block covering the sequence, the tables never
    # read) with neither a mask region (torch's ``noop_mask``, a constant-true
    # predicate the matcher drops) nor a score region (the identity
    # ``score_mod``, the scale peeled), over the dense surface's geometry
    # (``q_seq == kv_seq``, a multiple of the 128-row tile, symmetric head
    # dims, contiguous operands).  Every query row attends every key, so the
    # plan takes the dense surface -- its families (the persistent fa4 /
    # ws_overlap bodies, the row programs on small grids), seeds and knobs --
    # instead of the list-walk body; the operands, the LSE and the runtime
    # scale stay the flex envelope's (``is_flex`` holds, ``flex_envelope``
    # does not).  The BlockMask tables are read by neither body: like the
    # trivial walk, the plan relies on FlexAttention's contract that a mask's
    # tables describe its ``mask_mod``.
    flex_dense: bool = False
    # The flex envelope's optional per-row store of the running row max
    # beside the LSE (FlexAttention's ``max_scores``): the factor that turns
    # the log2-unit row max (``row_max * qk_scale_log2``) into the stored
    # value (1.0 for the kernel's own base-2 ``m``, ``ln 2`` for natural
    # units); ``None`` when the kernel stores no row max.
    row_max_scale: float | None = None
    # A flex plan whose kernel starts its running max at a finite sentinel
    # ``m0`` with a row sum ``l0 > 0`` (and a zero accumulator) instead of at
    # ``-inf``: ``(m0 in log2 units, l0)``. The bodies start every row from
    # ``(-inf, 0, 0)`` and finish it with the sentinel's normalizer
    # (``_flash_runtime.sentinel_row_sum``): a row whose largest score is
    # above ``m0`` gets its softmax, as in the kernel (the first such score
    # wipes the start); a row that sees no score above ``m0`` stores what
    # the kernel's start leaves of it (0 below ``m0``, ``acc / (l0 + l)`` at
    # ``m0`` itself). None for a start of ``-inf``.
    sentinel_start: tuple[float, float] | None = None
    # The exp2 pass subtracts the row max from the scores before it applies
    # ``qk_scale_log2`` (``(score - max) * scale``) instead of folding the
    # scaled max into one FMA (``fma(score, scale, -(max * scale))``,
    # ``_flash_runtime.centred_exponent_pair``).  The FMA's subtrahend was
    # rounded, so a row's largest score sits at that rounding error, which
    # grows with the scores (``KNOWN_GAPS.md``,
    # cute-flash-exponent-centring-at-large-scores); subtracting first puts
    # it at exactly 0, as the kernel's ``qk - m`` does, for one more packed
    # operation per pair of scores.  The other scores' exponents are the
    # differences of the raw scores, scaled once: not the kernel's bits
    # (it subtracts two products that it rounded separately), and no less
    # accurate at any size.  Set for a collapsed kernel with a mask-only
    # stage (``collapsed_flex_match``), whose rows had their largest score
    # at 0 on the lowering it had before it was captured.  The dedicated
    # plans keep the FMA.
    centre_before_scale: bool = False
    # The regions' float math is lowered as the kernel's own statements are
    # (the backend's pointwise lowering: libdevice forms outside
    # ``fast_math``), without the hook's tuned identities.  The one there
    # is: fp32 ``tanh`` as ``1 - 2 / (exp2(2 log2(e) y) + 1)``
    # (``flex_score_mod_runtime.tanh_f32``), accurate to an fp32 ulp of 1
    # and so to nothing near 0 (``tanh(2**-30)`` is 0), which a stage can
    # magnify (``qk + 2**32 * tanh(x)``).  Set for a collapsed kernel
    # (``collapsed_flex_match``), whose stage had that lowering before it
    # was captured.
    kernel_math: bool = False

    @property
    def is_flex(self) -> bool:
        return self.kv_walk is not None

    @property
    def flex_envelope(self) -> bool:
        """A flex plan that needs the flex body: a BlockMask list walk, a
        mask region or a score region (``flex_dense`` plans run the dense
        bodies)."""
        return self.is_flex and not self.flex_dense

    @property
    def has_list_walk(self) -> bool:
        """A data-dependent per-item KV list (variable trip count, like the
        causal / pruned-interval plans, but driven by tables)."""
        return self.kv_walk is not None and not self.kv_walk.trivial

    @property
    def flex_has_score_region(self) -> bool:
        return self.is_flex and (self.score_region is not None or not self.scale_peeled)

    @property
    def flex_has_mask_region(self) -> bool:
        return self.is_flex and self.mask_region is not None

    @property
    def value_head_dim(self) -> int:
        return self.head_dim if self.head_dim_v is None else self.head_dim_v

    @property
    def asymmetric_head_dims(self) -> bool:
        return self.value_head_dim != self.head_dim

    @property
    def is_causal(self) -> bool:
        return any(modifier.kind == CAUSAL_MASK_KIND for modifier in self.modifiers)

    @property
    def modifier_kinds(self) -> tuple[str, ...]:
        # A dense flex plan is the dense plan to every surface and body
        # (the flex kind names the list-walk / hook category).
        if self.flex_envelope:
            return (FLEX_SCORE_KIND,)
        if not self.modifiers:
            return (DENSE_SCORE_KIND,)
        return tuple(modifier.kind for modifier in self.modifiers)

    @property
    def tensor_biases(self) -> tuple[AttentionScoreModifier, ...]:
        return tuple(
            modifier for modifier in self.modifiers if modifier.kind == TENSOR_BIAS_KIND
        )

    @property
    def has_tensor_bias(self) -> bool:
        return bool(self.tensor_biases)

    @property
    def alibi_biases(self) -> tuple[AttentionScoreModifier, ...]:
        return tuple(
            modifier for modifier in self.modifiers if modifier.kind == ALIBI_BIAS_KIND
        )

    @property
    def document_masks(self) -> tuple[AttentionScoreModifier, ...]:
        return tuple(
            modifier
            for modifier in self.modifiers
            if modifier.kind == DOCUMENT_MASK_KIND
        )

    @property
    def row_kv_begin_masks(self) -> tuple[AttentionScoreModifier, ...]:
        return tuple(
            modifier
            for modifier in self.modifiers
            if modifier.kind == ROW_KV_BEGIN_MASK_KIND
        )

    @property
    def sliding_window_masks(self) -> tuple[AttentionScoreModifier, ...]:
        return tuple(
            modifier
            for modifier in self.modifiers
            if modifier.kind == SLIDING_WINDOW_MASK_KIND
        )

    @property
    def prefix_lm_masks(self) -> tuple[AttentionScoreModifier, ...]:
        return tuple(
            modifier
            for modifier in self.modifiers
            if modifier.kind == PREFIX_LM_MASK_KIND
        )

    @property
    def has_kv_tile_pruning(self) -> bool:
        return any(
            modifier.kind in SPARSE_TILE_MASK_KINDS for modifier in self.modifiers
        )

    @property
    def has_causal_structure(self) -> bool:
        """Whether every mask kind here only ever keeps keys at or below the
        diagonal (causal, sliding-window, prefix-LM and document masks all do),
        so a work item's KV range is a contiguous interval ending at its own
        tile and the trip count varies per work item."""
        return self.is_causal or self.has_kv_tile_pruning

    @property
    def has_contiguous_kv_interval(self) -> bool:
        """Whether the plan's KV tile pruning is one contiguous ``[first, last]``
        interval per query tile: exactly one mask modifier, so the range
        helpers in ``cute_flash`` can express it (two masks compose into a
        per-tile predicate that is not an interval)."""
        return (
            sum(modifier.kind in MASK_SCORE_KINDS for modifier in self.modifiers) == 1
        )

    @property
    def requires_ws_overlap(self) -> bool:
        """Pruned plans whose active tiles are not one contiguous interval per
        query tile keep the ws_overlap body (its per-tile activity predicate);
        interval plans (including the per-row KV lower bound, whose range
        prelude is evaluated per resident query tile) may also run on the fa4
        pair body (the two families that host KV-tile-pruned masks; the
        resolver pins the rest away)."""
        return self.has_kv_tile_pruning and not self.has_contiguous_kv_interval

    def has_lowering(self) -> bool:
        if self.is_flex:
            # The matcher admits the regions (pure pointwise over the canonical
            # coordinates); a flex plan carries no kind modifiers.
            return not self.modifiers
        seen_mask = False
        for modifier in self.modifiers:
            if modifier.kind in MASK_SCORE_KINDS:
                seen_mask = True
            elif modifier.kind == SOFTCAP_KIND and seen_mask:
                return False
        return (
            all(modifier.kind in LOWERED_SCORE_KINDS for modifier in self.modifiers)
            and len(self.tensor_biases) <= 1
            and len(self.alibi_biases) <= 1
            and len(self.sliding_window_masks) <= 1
            and len(self.prefix_lm_masks) <= 1
            and len(self.document_masks) <= 1
            and len(self.row_kv_begin_masks) <= 1
            # The per-row lower bound owns the KV tile range outright and
            # already carries the causal conjunct: it must be the plan's only
            # mask modifier. Its range prelude is emitted only for the
            # single-interval form, so a second mask (another range-pruned
            # kind or a separately applied causal mask, as chained
            # ``torch.where`` calls produce) would leave the boundary mask and
            # the tile predicate referencing an undefined range.
            and (
                not self.row_kv_begin_masks
                or sum(modifier.kind in MASK_SCORE_KINDS for modifier in self.modifiers)
                == 1
            )
        )


def dense_score_plan(head_dim: int) -> AttentionScorePlan:
    return AttentionScorePlan(
        head_dim=head_dim,
        qk_scale_log2=math.log2(math.e) / math.sqrt(head_dim),
    )


def causal_score_plan(head_dim: int) -> AttentionScorePlan:
    return AttentionScorePlan(
        head_dim=head_dim,
        qk_scale_log2=math.log2(math.e) / math.sqrt(head_dim),
        modifiers=(AttentionScoreModifier(CAUSAL_MASK_KIND),),
    )
